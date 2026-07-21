"""
src/llm/generator.py

LLM-guided solver para ARC.
Soporta:
- OpenAI
- Anthropic
- modelos locales via transformers
"""

from __future__ import annotations

import os
import re
import signal
from typing import Dict, List, Optional, Any


def _format_grid(grid: List[List[int]]) -> str:
    return "\n".join("  " + str(row) for row in grid)


def _build_prompt(task: Dict[str, Any]) -> str:
    train = task.get("train", [])
    test = task.get("test", [])

    examples_text = ""
    for i, ex in enumerate(train):
        h_in = len(ex["input"])
        w_in = len(ex["input"][0]) if ex["input"] else 0
        h_out = len(ex["output"])
        w_out = len(ex["output"][0]) if ex["output"] else 0

        examples_text += f"\nExample {i + 1}:\n"
        examples_text += f"  INPUT ({h_in}x{w_in}):\n"
        examples_text += _format_grid(ex["input"]) + "\n"
        examples_text += f"  OUTPUT ({h_out}x{w_out}):\n"
        examples_text += _format_grid(ex["output"]) + "\n"

    test_text = ""
    for i, ex in enumerate(test):
        h = len(ex["input"])
        w = len(ex["input"][0]) if ex["input"] else 0
        test_text += f"\nTest {i + 1} ({h}x{w}):\n"
        test_text += _format_grid(ex["input"]) + "\n"

    return f"""You are an expert ARC (Abstraction and Reasoning Corpus) puzzle solver.

TRAINING EXAMPLES:
{examples_text}

TEST INPUTS:
{test_text}

Your task:
Infer the transformation rule from the training examples and apply it to each test input.

Think carefully about:
1. Size changes
2. Color mappings
3. Object extraction
4. Symmetry or reflection
5. Repetition / tiling
6. Cropping / compression

STRICT RULES:
- Use only Python standard library and numpy
- No print statements
- No external libraries except numpy
- The function must be named solve_task
- Return a list of predicted output grids, one per test input
- Return None if uncertain

Write only Python code.

Required structure:

import numpy as np

def solve_task(task):
    train = task.get("train", [])
    test = task.get("test", [])

    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = inp
        predictions.append(result.tolist())

    return predictions
"""


def _extract_code(response: str) -> Optional[str]:
    match = re.search(r"```python\s*(.*?)```", response, re.DOTALL)
    if match:
        code = match.group(1).strip()
        if "def solve_task" in code:
            return code

    match = re.search(r"```\s*(.*?)```", response, re.DOTALL)
    if match:
        code = match.group(1).strip()
        if "def solve_task" in code:
            return code

    if "def solve_task" in response:
        idx = response.find("def solve_task")
        return response[idx:].strip()

    return None


def _normalize_predictions(raw: Any) -> Optional[List[List[List[int]]]]:
    if raw is None or not isinstance(raw, list):
        return None

    normalized = []
    try:
        for grid in raw:
            if hasattr(grid, "tolist"):
                grid = grid.tolist()
            if not isinstance(grid, list):
                return None

            norm_grid = []
            for row in grid:
                if hasattr(row, "tolist"):
                    row = row.tolist()
                if not isinstance(row, list):
                    return None
                norm_grid.append([int(c) for c in row])

            normalized.append(norm_grid)
    except Exception:
        return None

    return normalized


def _execute_llm_code(
    code: str,
    task: Dict[str, Any],
    timeout_sec: float = 8.0,
) -> Optional[List[List[List[int]]]]:
    namespace: Dict[str, Any] = {}

    try:
        compiled = compile(code, "<llm_generated>", "exec")
        exec(compiled, namespace)
    except Exception:
        return None

    solve_fn = namespace.get("solve_task")
    if not callable(solve_fn):
        return None

    old_handler = None

    try:
        if hasattr(signal, "SIGALRM"):
            def _handler(signum, frame):
                raise TimeoutError("LLM execution timeout")

            old_handler = signal.signal(signal.SIGALRM, _handler)
            signal.alarm(max(1, int(timeout_sec)))

        result = solve_fn(task)

        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

        return _normalize_predictions(result)

    except Exception:
        try:
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
        except Exception:
            pass
        return None


def _call_openai(prompt: str, model: str = "gpt-4o-mini") -> Optional[str]:
    try:
        import openai

        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            return None

        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.0,
        )
        return response.choices[0].message.content
    except Exception:
        return None


def _call_anthropic(prompt: str) -> Optional[str]:
    try:
        import anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            return None

        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text
    except Exception:
        return None


def _call_local_model(prompt: str) -> Optional[str]:
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        candidate_paths = [
            "/kaggle/input/qwen2-5-coder-7b-instruct/",
            "/kaggle/input/qwen2-5-coder-7b/",
            "/kaggle/input/deepseek-coder-7b/",
            os.environ.get("LLM_MODEL_PATH", ""),
        ]

        model_path = None
        for path in candidate_paths:
            if path and os.path.exists(path):
                model_path = path
                break

        if model_path is None:
            return None

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=3072,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    except Exception:
        return None


class LLMSolver:
    def __init__(
        self,
        timeout_llm: float = 15.0,
        timeout_exec: float = 8.0,
        max_retries: int = 2,
    ):
        self.timeout_llm = timeout_llm
        self.timeout_exec = timeout_exec
        self.max_retries = max_retries
        self._backend = self._detect_backend()

    def _detect_backend(self) -> str:
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"

        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"

        local_paths = [
            "/kaggle/input/qwen2-5-coder-7b-instruct/",
            "/kaggle/input/qwen2-5-coder-7b/",
            "/kaggle/input/deepseek-coder-7b/",
            os.environ.get("LLM_MODEL_PATH", ""),
        ]
        for path in local_paths:
            if path and os.path.exists(path):
                return "local"

        return "none"

    def is_available(self) -> bool:
        return self._backend != "none"

    def _call_backend(self, prompt: str) -> Optional[str]:
        if self._backend == "openai":
            return _call_openai(prompt)
        if self._backend == "anthropic":
            return _call_anthropic(prompt)
        if self._backend == "local":
            return _call_local_model(prompt)
        return None

    def _validate_on_train(self, code: str, train: List[Dict[str, Any]]) -> float:
        if not train:
            return 0.0

        correct = 0
        total = len(train)

        for ex in train:
            mini_task = {
                "train": train,
                "test": [{"input": ex["input"]}],
            }
            preds = _execute_llm_code(code, mini_task, self.timeout_exec)
            if preds and len(preds) > 0 and preds[0] == ex["output"]:
                correct += 1

        return correct / total

    def solve(self, task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.is_available():
            return None

        prompt = _build_prompt(task)
        train = task.get("train", [])
        n_test = len(task.get("test", []))

        for attempt in range(self.max_retries):
            response = self._call_backend(prompt)
            if response is None:
                continue

            code = _extract_code(response)
            if code is None:
                continue

            predictions = _execute_llm_code(
                code=code,
                task=task,
                timeout_sec=self.timeout_exec,
            )
            if predictions is None:
                continue

            if len(predictions) != n_test:
                continue

            train_score = self._validate_on_train(code, train)

            return {
                "test_predictions": predictions,
                "train_score": train_score,
                "code": code,
                "backend": self._backend,
                "attempt": attempt + 1,
            }

        return None


_instance: Optional[LLMSolver] = None


def get_llm_solver() -> LLMSolver:
    global _instance
    if _instance is None:
        _instance = LLMSolver()
    return _instance


def llm_solve(
    task: Dict[str, Any],
    timeout: float = 15.0,
) -> Optional[Dict[str, Any]]:
    solver = get_llm_solver()
    if not solver.is_available():
        return None
    solver.timeout_llm = timeout
    return solver.solve(task)


def llm_is_available() -> bool:
    return get_llm_solver().is_available()