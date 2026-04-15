#!/usr/bin/env python3
"""
src/scripts/generate_llm_solvers.py

Offline LLM solver generation for ARC / ANDES REASONER.
Multi-turn reflection loop with rate limit backoff.

Usage:
    export OPENAI_API_KEY="sk-..."
    export ARC_LLM_MAX_TASKS=20
    export ARC_LLM_MAX_RETRIES=5
    python3 src/scripts/generate_llm_solvers.py
"""

from __future__ import annotations

import os
import re
import sys
import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from src.llm.prompts import ARC_SOLVER_PROMPT
    from src.llm.validator import validate_solver_code
except ImportError:
    from llm.prompts import ARC_SOLVER_PROMPT
    from llm.validator import validate_solver_code

from openai import OpenAI

# Config
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o").strip()
DATASET_PATH = os.getenv(
    "ARC_LLM_DATASET_PATH",
    os.path.join(PROJECT_ROOT, "data", "train", "arc-agi_training_challenges.json"),
)
OUTPUT_DIR = os.getenv(
    "ARC_LLM_OUTPUT_DIR",
    os.path.join(PROJECT_ROOT, "src", "solvers", "llm_generated"),
)
LOG_DIR = os.getenv(
    "ARC_LLM_LOG_DIR",
    os.path.join(PROJECT_ROOT, "artifacts", "llm_generation"),
)
MAX_TASKS = int(os.getenv("ARC_LLM_MAX_TASKS", "100"))
MAX_RETRIES = int(os.getenv("ARC_LLM_MAX_RETRIES", "5"))
SLEEP_BETWEEN = float(os.getenv("ARC_LLM_SLEEP", "1.5"))
TEMPERATURE = float(os.getenv("ARC_LLM_TEMPERATURE", "0.3"))
RATE_LIMIT_WAIT = float(os.getenv("ARC_LLM_RATE_WAIT", "30.0"))
MAX_RATE_RETRIES = int(os.getenv("ARC_LLM_RATE_RETRIES", "3"))

if not OPENAI_API_KEY:
    print("Set OPENAI_API_KEY environment variable")
    sys.exit(1)

client = OpenAI(api_key=OPENAI_API_KEY)


@dataclass
class AttemptRecord:
    task_id: str
    attempt: int
    success: bool
    message: str
    solver_path: Optional[str] = None


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(os.path.join(LOG_DIR, "raw"), exist_ok=True)
    os.makedirs(os.path.join(LOG_DIR, "code"), exist_ok=True)


def safe_write(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def load_tasks(path):
    with open(path, "r") as f:
        return json.load(f)


def shorten_json(obj, max_chars=6000):
    s = json.dumps(obj, ensure_ascii=False, indent=2)
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "\n... [truncated]"


def extract_code(text):
    if not text:
        return ""
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def build_initial_prompt(task):
    train = task.get("train", [])
    test = task.get("test", [])

    train_json = shorten_json(train, max_chars=7000)

    test_shapes = []
    for t in test:
        g = t.get("input", [])
        h = len(g)
        w = len(g[0]) if h else 0
        test_shapes.append({"shape": [h, w]})

    return ARC_SOLVER_PROMPT.format(
        train_examples=train_json,
        test_shape=json.dumps(test_shapes),
    )


def build_feedback_prompt(code, error_msg, task):
    train_json = shorten_json(task.get("train", []), max_chars=5000)

    return (
        "Your previous ARC solver attempt failed validation.\n\n"
        f"ERROR:\n{error_msg}\n\n"
        f"TRAINING EXAMPLES:\n{train_json}\n\n"
        f"YOUR PREVIOUS CODE:\n```python\n{code}\n```\n\n"
        "FIX THE CODE. Requirements:\n"
        "1. Single function: solve_task(task: dict)\n"
        "2. Only numpy allowed (no scipy, pandas, PIL, cv2, etc.)\n"
        "3. No print statements\n"
        "4. Validate against ALL train examples before predicting test\n"
        "5. Return None if you cannot solve it\n"
        "6. Return a list of grids (list of list of list of int)\n\n"
        "THINK AGAIN step by step:\n"
        "- What pattern connects each input to its output?\n"
        "- What went wrong in your previous attempt?\n"
        "- Try a completely different approach if needed.\n\n"
        "Return corrected code only."
    )


def call_llm(messages):
    for retry in range(MAX_RATE_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=2500,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "rate" in error_str.lower():
                wait = RATE_LIMIT_WAIT * (retry + 1)
                print(f"\n   ⏳ Rate limited. Waiting {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
            raise e
    raise Exception("Rate limit exceeded after all retries")


def save_attempt(task_id, attempt_idx, raw_text, code):
    raw_path = os.path.join(LOG_DIR, "raw", f"{task_id}_a{attempt_idx}.txt")
    code_path = os.path.join(LOG_DIR, "code", f"{task_id}_a{attempt_idx}.py")
    safe_write(raw_path, raw_text)
    safe_write(code_path, code)


def save_solver(task_id, code):
    path = os.path.join(OUTPUT_DIR, f"{task_id}.py")
    safe_write(path, code)
    return path


def rebuild_init():
    init_code = (
        '"""\n'
        "src/solvers/llm_generated/__init__.py\n"
        "Auto-loader for offline LLM-generated ARC solvers.\n"
        '"""\n\n'
        "import os\n"
        "import importlib.util\n"
        "from typing import Callable, Dict, Any\n\n"
        "SOLVERS: Dict[str, Callable] = {}\n\n\n"
        "def _load_solver(file_path: str):\n"
        "    try:\n"
        '        name = "llm_" + os.path.basename(file_path).replace(".py", "")\n'
        "        spec = importlib.util.spec_from_file_location(name, file_path)\n"
        "        if spec is None or spec.loader is None:\n"
        "            return None\n"
        "        module = importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(module)\n"
        '        return getattr(module, "solve_task", None)\n'
        "    except Exception:\n"
        "        return None\n\n\n"
        "_DIR = os.path.dirname(__file__)\n\n"
        "for _f in os.listdir(_DIR):\n"
        '    if _f.endswith(".py") and _f != "__init__.py":\n'
        "        _fn = _load_solver(os.path.join(_DIR, _f))\n"
        "        if callable(_fn):\n"
        '            SOLVERS[_f[:-3]] = _fn\n\n\n'
        "def solve_llm_generated_static(task: dict) -> Any:\n"
        '    """Tries every generated solver until one works."""\n'
        "    for tid, fn in SOLVERS.items():\n"
        "        try:\n"
        "            r = fn(task)\n"
        "            if r is not None:\n"
        "                return r\n"
        "        except Exception:\n"
        "            continue\n"
        "    return None\n"
    )
    safe_write(os.path.join(OUTPUT_DIR, "__init__.py"), init_code)


def generate_for_task(task_id, task):
    records = []

    system_msg = {
        "role": "system",
        "content": (
            "You are an expert ARC puzzle solver. "
            "Write precise Python code using only numpy. "
            "Always validate against all training examples. "
            "If your first approach fails, try a completely different strategy."
        ),
    }

    initial_prompt = build_initial_prompt(task)

    conversation = [
        system_msg,
        {"role": "user", "content": initial_prompt},
    ]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw_text = call_llm(conversation)
            code = extract_code(raw_text)
            save_attempt(task_id, attempt, raw_text, code)

            is_valid, msg = validate_solver_code(code, task)

            if is_valid:
                path = save_solver(task_id, code)
                records.append(AttemptRecord(task_id, attempt, True, msg, path))
                return True, records

            records.append(AttemptRecord(task_id, attempt, False, msg))

            feedback = build_feedback_prompt(code, msg, task)
            conversation.append({"role": "assistant", "content": raw_text})
            conversation.append({"role": "user", "content": feedback})

            time.sleep(SLEEP_BETWEEN)

        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            records.append(AttemptRecord(task_id, attempt, False, err_msg))
            if "rate" in str(e).lower() or "429" in str(e):
                time.sleep(RATE_LIMIT_WAIT)
                continue
            break

    return False, records


def main():
    ensure_dirs()
    rebuild_init()

    tasks = load_tasks(DATASET_PATH)
    items = list(tasks.items())[:MAX_TASKS] if MAX_TASKS > 0 else list(tasks.items())

    print(f"{'=' * 60}")
    print(f"  ANDES REASONER - LLM Solver Generator v2.1")
    print(f"{'=' * 60}")
    print(f"  Model:       {OPENAI_MODEL}")
    print(f"  Tasks:       {len(items)}")
    print(f"  Max retries: {MAX_RETRIES}")
    print(f"  Temperature: {TEMPERATURE}")
    print(f"  Rate wait:   {RATE_LIMIT_WAIT}s")
    print(f"  Output dir:  {OUTPUT_DIR}")
    print(f"{'=' * 60}")
    print()

    all_records = []
    wins = 0

    for idx, (task_id, task) in enumerate(items, start=1):
        print(f"[{idx:4d}/{len(items)}] {task_id} ", end="", flush=True)

        ok, records = generate_for_task(task_id, task)
        all_records.extend(records)

        if ok:
            wins += 1
            used = len(records)
            print(f"  -> SOLVED (attempt {used}/{MAX_RETRIES})")
        else:
            last = records[-1].message if records else "?"
            short = last[:60] if len(last) > 60 else last
            print(f"  -> FAILED ({short})")

        if idx % 10 == 0:
            pct = wins / idx * 100
            print(
                f"\n    --- Progress: {wins}/{idx} solved ({pct:.1f}%) ---\n"
            )

    # Save logs
    attempts_path = os.path.join(LOG_DIR, "attempts.json")
    safe_write(
        attempts_path,
        json.dumps([asdict(r) for r in all_records], indent=2),
    )

    errors = {}
    for r in all_records:
        if not r.success:
            errors[r.message] = errors.get(r.message, 0) + 1

    summary = {
        "model": OPENAI_MODEL,
        "tasks": len(items),
        "solved": wins,
        "rate": wins / max(len(items), 1),
        "retries": MAX_RETRIES,
        "temperature": TEMPERATURE,
        "top_errors": sorted(errors.items(), key=lambda x: -x[1])[:15],
    }

    summary_path = os.path.join(LOG_DIR, "summary.json")
    safe_write(summary_path, json.dumps(summary, indent=2))

    rebuild_init()

    print()
    print(f"{'=' * 60}")
    print(f"  RESULTS")
    print(f"{'=' * 60}")
    print(f"  Solved:  {wins}/{len(items)} ({wins / max(len(items), 1):.1%})")
    print(f"  Summary: {summary_path}")
    print(f"  Solvers: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()