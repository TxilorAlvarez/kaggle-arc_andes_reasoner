"""
src/solvers/llm_generated/__init__.py
Auto-loader for offline LLM-generated ARC solvers.
"""

import os
import importlib.util
from typing import Callable, Dict, Any

SOLVERS: Dict[str, Callable] = {}


def _load_solver(file_path: str):
    try:
        name = "llm_" + os.path.basename(file_path).replace(".py", "")
        spec = importlib.util.spec_from_file_location(name, file_path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, "solve_task", None)
    except Exception:
        return None


_DIR = os.path.dirname(__file__)

for _f in os.listdir(_DIR):
    if _f.endswith(".py") and _f != "__init__.py":
        _fn = _load_solver(os.path.join(_DIR, _f))
        if callable(_fn):
            SOLVERS[_f[:-3]] = _fn


def solve_llm_generated_static(task: dict) -> Any:
    """Tries every generated solver until one works."""
    for tid, fn in SOLVERS.items():
        try:
            r = fn(task)
            if r is not None:
                return r
        except Exception:
            continue
    return None
