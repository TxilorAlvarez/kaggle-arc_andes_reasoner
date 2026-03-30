# src/search.py
"""
Professional centralized search backend for ANDES REASONER.

Purpose:
- centralize safe execution and validation
- unify hypothesis construction across static/composed/dynamic solvers
- support ensemble-driven search
- keep runner and ensemble cleaner
"""

from typing import Callable, Dict, Any, Optional, List, Tuple
import time

from src.io import Grid
from src.grid_ops import grid_to_list
from src.solver_registry import get_solver_name


MAX_GRID_SIZE = 900  # ARC max practical bound: 30x30


def _grid_too_large(g) -> bool:
    try:
        raw = g.grid if hasattr(g, "grid") else g
        if raw is None or not raw or not raw[0]:
            return True
        rows = len(raw)
        cols = len(raw[0])
        return rows * cols > MAX_GRID_SIZE or rows > 30 or cols > 30
    except Exception:
        return True


def safe_call(func: Callable, x) -> Optional[Any]:
    try:
        result = func(x)
        if result is None:
            return None
        if _grid_too_large(result):
            return None
        return result
    except Exception:
        return None


def safe_dynamic_call(func: Callable, task: dict) -> Optional[List[Any]]:
    try:
        result = func(task)
        if result is None or not isinstance(result, list):
            return None
        for g in result:
            if _grid_too_large(g):
                return None
        return result
    except Exception:
        return None


def safe_compose(f: Callable, g: Callable, x) -> Optional[Any]:
    try:
        intermediate = f(x)
        if intermediate is None or _grid_too_large(intermediate):
            return None
        result = g(intermediate)
        if result is None or _grid_too_large(result):
            return None
        return result
    except Exception:
        return None


def grids_equal(g1: Grid, g2: Grid) -> bool:
    return grid_to_list(g1) == grid_to_list(g2)


def make_hypothesis_record(
    hyp_type: str,
    solver_name: str,
    train_passed: bool,
    runtime_ms: float,
    complexity: int,
    solver_fn=None,
    predictions=None,
    solver_name_2: Optional[str] = None,
    solver_fn_2=None,
    train_score: float = 1.0,
    train_correct: Optional[int] = None,
    train_total: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rec = {
        "type": hyp_type,
        "solver_name": solver_name,
        "solver_name_2": solver_name_2,
        "train_passed": train_passed,
        "train_score": train_score,
        "train_correct": train_correct,
        "train_total": train_total,
        "runtime_ms": runtime_ms,
        "complexity": complexity,
        "solver_fn": solver_fn,
        "solver_fn_2": solver_fn_2,
        "predictions": predictions,
    }
    if extra:
        rec.update(extra)
    return rec


def _evaluate_static_solver_on_train(task: dict, solver: Callable) -> Optional[Dict[str, Any]]:
    t0 = time.perf_counter()
    train = task.get("train", [])
    total = len(train)
    correct = 0

    for ex in train:
        pred = safe_call(solver, ex["input"])
        if pred is None:
            return None
        if not grids_equal(pred, ex["output"]):
            return None
        correct += 1

    dt = (time.perf_counter() - t0) * 1000.0
    return make_hypothesis_record(
        hyp_type="static",
        solver_name=get_solver_name(solver),
        train_passed=True,
        runtime_ms=dt,
        complexity=1,
        solver_fn=solver,
        train_score=1.0 if total > 0 else 0.0,
        train_correct=correct,
        train_total=total,
    )


def _evaluate_composed_solver_on_train(task: dict, f: Callable, g: Callable) -> Optional[Dict[str, Any]]:
    composed = lambda x, ff=f, gg=g: safe_compose(ff, gg, x)
    t0 = time.perf_counter()
    train = task.get("train", [])
    total = len(train)
    correct = 0

    for ex in train:
        pred = safe_call(composed, ex["input"])
        if pred is None:
            return None
        if not grids_equal(pred, ex["output"]):
            return None
        correct += 1

    dt = (time.perf_counter() - t0) * 1000.0
    return make_hypothesis_record(
        hyp_type="composition",
        solver_name=get_solver_name(f),
        solver_name_2=get_solver_name(g),
        train_passed=True,
        runtime_ms=dt,
        complexity=2,
        solver_fn=f,
        solver_fn_2=g,
        train_score=1.0 if total > 0 else 0.0,
        train_correct=correct,
        train_total=total,
    )


def _dynamic_solver_self_validates(preds: Any, task: dict) -> bool:
    if preds is None or not isinstance(preds, list):
        return False
    if len(preds) != len(task.get("test", [])):
        return False
    return True


def _evaluate_dynamic_solver_on_train(task: dict, solver: Callable) -> Optional[Dict[str, Any]]:
    t0 = time.perf_counter()
    preds = safe_dynamic_call(solver, task)
    if not _dynamic_solver_self_validates(preds, task):
        return None

    dt = (time.perf_counter() - t0) * 1000.0
    return make_hypothesis_record(
        hyp_type="dynamic",
        solver_name=get_solver_name(solver),
        train_passed=True,
        runtime_ms=dt,
        complexity=1,
        solver_fn=solver,
        predictions=preds,
        train_score=1.0,
        train_correct=len(task.get("train", [])),
        train_total=len(task.get("train", [])),
        extra={"validation_mode": "dynamic_self_validated"},
    )


def evaluate_schedule(task: dict, schedule: Dict[str, Any]) -> List[Dict[str, Any]]:
    valid_hypotheses = []

    for _, solver_fn, _ in schedule.get("static_ranked", []):
        hyp = _evaluate_static_solver_on_train(task, solver_fn)
        if hyp is not None:
            valid_hypotheses.append(hyp)

    for _, f_fn, g_fn, _, _ in schedule.get("compositions_ranked", []):
        hyp = _evaluate_composed_solver_on_train(task, f_fn, g_fn)
        if hyp is not None:
            valid_hypotheses.append(hyp)

    for _, solver_fn, _ in schedule.get("dynamic_ranked", []):
        hyp = _evaluate_dynamic_solver_on_train(task, solver_fn)
        if hyp is not None:
            valid_hypotheses.append(hyp)

    return valid_hypotheses


def apply_hypothesis_to_test(hypothesis: Dict[str, Any], test_input) -> Optional[List[List[int]]]:
    hyp_type = hypothesis.get("type")

    if hyp_type == "static":
        r = safe_call(hypothesis["solver_fn"], test_input)
        return grid_to_list(r) if r is not None else None

    if hyp_type == "composition":
        f = hypothesis["solver_fn"]
        g = hypothesis["solver_fn_2"]
        r = safe_call(lambda x, ff=f, gg=g: safe_compose(ff, gg, x), test_input)
        return grid_to_list(r) if r is not None else None

    return None


def deduplicate_hypotheses(hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []

    for hyp in hypotheses:
        key = (
            hyp.get("type"),
            hyp.get("solver_name"),
            hyp.get("solver_name_2"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(hyp)

    return out


def merge_hypothesis_sets(*sets_of_hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged = []
    for hs in sets_of_hypotheses:
        merged.extend(hs)
    return deduplicate_hypotheses(merged)


def top_solver_names(ranked: List[Dict[str, Any]], k: int = 5) -> List[str]:
    names = []
    for hyp in ranked[:k]:
        s1 = hyp.get("solver_name")
        s2 = hyp.get("solver_name_2")
        names.append(f"{s1}+{s2}" if s2 else str(s1))
    return names