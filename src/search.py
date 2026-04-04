"""
Professional centralized search backend for ANDES REASONER.

Upgraded search core:
- exact + partial train validation
- static / composition / dynamic survive with train_score > 0
- better hypothesis records for ranking/diversity
- safer dynamic validation
- merge keeps best hypothesis per solver signature
- designed to increase recall instead of hard-zeroing everything
"""

from typing import Callable, Dict, Any, Optional, List, Tuple
import time

from src.io import Grid
from src.grid_ops import grid_to_list
from src.solver_registry import get_solver_name


MAX_GRID_SIZE = 900
MAX_PARTIAL_HYPOTHESES = 256
MIN_PARTIAL_TRAIN_SCORE = 0.34


def _normalize_grid(g):
    return g.grid if hasattr(g, "grid") else g


def _grid_too_large(g) -> bool:
    try:
        raw = _normalize_grid(g)
        if raw is None or not raw or not raw[0]:
            return True
        rows = len(raw)
        cols = len(raw[0])
        return rows * cols > MAX_GRID_SIZE or rows > 30 or cols > 30
    except Exception:
        return True


def _safe_grid_list(g):
    try:
        return grid_to_list(g)
    except Exception:
        return None


def safe_call(func: Callable, x) -> Optional[Any]:
    try:
        result = func(x)
        if result is None or _grid_too_large(result):
            return None
        return result
    except Exception:
        return None


def safe_dynamic_call(func: Callable, task: dict) -> Optional[Dict[str, Any]]:
    try:
        result = func(task)
        if result is None or not isinstance(result, dict):
            return None

        # standard dynamic contract
        if "train_predictions" in result and "test_predictions" in result:
            return result

        # backward-compat possibility: predictions only for test
        if "predictions" in result and "train_predictions" not in result:
            return {
                "train_predictions": [],
                "test_predictions": result.get("predictions", []),
                **result,
            }

        return None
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
    try:
        return grid_to_list(g1) == grid_to_list(g2)
    except Exception:
        return False


def _shape_of(g) -> Optional[Tuple[int, int]]:
    try:
        raw = _normalize_grid(g)
        if raw is None or not raw:
            return None
        return (len(raw), len(raw[0]) if raw and raw[0] else 0)
    except Exception:
        return None


def _same_shape(g1, g2) -> bool:
    return _shape_of(g1) == _shape_of(g2)


def _count_train_matches(train_preds: List[Any], train_examples: List[Dict[str, Any]]) -> Tuple[int, int]:
    correct = 0
    total = len(train_examples)

    if len(train_preds) != total:
        return 0, total

    for pred, ex in zip(train_preds, train_examples):
        if pred is None:
            continue
        if grids_equal(pred, ex["output"]):
            correct += 1

    return correct, total


def _train_score(correct: int, total: int) -> float:
    return (correct / total) if total > 0 else 0.0


def _is_partial_useful(correct: int, total: int) -> bool:
    if total <= 0:
        return False
    score = correct / total
    if correct <= 0:
        return False
    return score >= MIN_PARTIAL_TRAIN_SCORE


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
        "train_hits": train_correct,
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
    if total == 0:
        return None

    correct = 0
    train_predictions = []
    first_failure_idx = None

    for i, ex in enumerate(train):
        pred = safe_call(solver, ex["input"])
        if pred is None:
            train_predictions.append(None)
            if first_failure_idx is None:
                first_failure_idx = i
            continue

        pred_list = _safe_grid_list(pred)
        train_predictions.append(pred_list)

        if pred_list is not None and pred_list == grid_to_list(ex["output"]):
            correct += 1
        elif first_failure_idx is None:
            first_failure_idx = i

    dt = (time.perf_counter() - t0) * 1000.0
    score = _train_score(correct, total)

    if correct == total:
        return make_hypothesis_record(
            hyp_type="static",
            solver_name=get_solver_name(solver),
            train_passed=True,
            runtime_ms=dt,
            complexity=1,
            solver_fn=solver,
            train_score=score,
            train_correct=correct,
            train_total=total,
            extra={
                "match_mode": "exact",
                "first_failure_idx": None,
                "train_predictions": train_predictions,
            },
        )

    if not _is_partial_useful(correct, total):
        return None

    return make_hypothesis_record(
        hyp_type="static",
        solver_name=get_solver_name(solver),
        train_passed=False,
        runtime_ms=dt,
        complexity=1,
        solver_fn=solver,
        train_score=score,
        train_correct=correct,
        train_total=total,
        extra={
            "match_mode": "partial",
            "first_failure_idx": first_failure_idx,
            "train_predictions": train_predictions,
        },
    )


def _evaluate_composed_solver_on_train(task: dict, f: Callable, g: Callable) -> Optional[Dict[str, Any]]:
    composed = lambda x, ff=f, gg=g: safe_compose(ff, gg, x)
    t0 = time.perf_counter()
    train = task.get("train", [])
    total = len(train)
    if total == 0:
        return None

    correct = 0
    train_predictions = []
    first_failure_idx = None

    for i, ex in enumerate(train):
        pred = safe_call(composed, ex["input"])
        if pred is None:
            train_predictions.append(None)
            if first_failure_idx is None:
                first_failure_idx = i
            continue

        pred_list = _safe_grid_list(pred)
        train_predictions.append(pred_list)

        if pred_list is not None and pred_list == grid_to_list(ex["output"]):
            correct += 1
        elif first_failure_idx is None:
            first_failure_idx = i

    dt = (time.perf_counter() - t0) * 1000.0
    score = _train_score(correct, total)

    if correct == total:
        return make_hypothesis_record(
            hyp_type="composition",
            solver_name=get_solver_name(f),
            solver_name_2=get_solver_name(g),
            train_passed=True,
            runtime_ms=dt,
            complexity=2,
            solver_fn=f,
            solver_fn_2=g,
            train_score=score,
            train_correct=correct,
            train_total=total,
            extra={
                "match_mode": "exact",
                "first_failure_idx": None,
                "train_predictions": train_predictions,
            },
        )

    if not _is_partial_useful(correct, total):
        return None

    return make_hypothesis_record(
        hyp_type="composition",
        solver_name=get_solver_name(f),
        solver_name_2=get_solver_name(g),
        train_passed=False,
        runtime_ms=dt,
        complexity=2,
        solver_fn=f,
        solver_fn_2=g,
        train_score=score,
        train_correct=correct,
        train_total=total,
        extra={
            "match_mode": "partial",
            "first_failure_idx": first_failure_idx,
            "train_predictions": train_predictions,
        },
    )


def _validate_dynamic_predictions(task: dict, result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    train = task.get("train", [])
    test = task.get("test", [])

    train_preds = result.get("train_predictions")
    test_preds = result.get("test_predictions")

    if not isinstance(test_preds, list):
        return None

    if len(test_preds) != len(test):
        return None

    # allow some backward-compat dynamics that don't emit train_predictions
    if train_preds is None:
        train_preds = []

    if not isinstance(train_preds, list):
        return None

    # strict path
    if len(train_preds) == len(train):
        correct = 0
        for pred, ex in zip(train_preds, train):
            if _grid_too_large(pred):
                return None
            if pred == grid_to_list(ex["output"]):
                correct += 1

        for pred in test_preds:
            if _grid_too_large(pred):
                return None

        return {
            "train_correct": correct,
            "train_total": len(train),
            "train_score": _train_score(correct, len(train)),
            "test_predictions": test_preds,
            "train_predictions": train_preds,
            "validation_mode": "dynamic_train_verified",
        }

    # weak path: no train preds supplied or mismatched
    for pred in test_preds:
        if _grid_too_large(pred):
            return None

    return {
        "train_correct": 0,
        "train_total": len(train),
        "train_score": 0.0,
        "test_predictions": test_preds,
        "train_predictions": train_preds,
        "validation_mode": "dynamic_test_only",
    }


def _evaluate_dynamic_solver_on_train(task: dict, solver: Callable) -> Optional[Dict[str, Any]]:
    t0 = time.perf_counter()
    result = safe_dynamic_call(solver, task)
    if result is None:
        return None

    validated = _validate_dynamic_predictions(task, result)
    if validated is None:
        return None

    dt = (time.perf_counter() - t0) * 1000.0
    score = validated["train_score"]
    total = validated["train_total"]
    correct = validated["train_correct"]

    # keep exact
    if score == 1.0 and total > 0:
        return make_hypothesis_record(
            hyp_type="dynamic",
            solver_name=get_solver_name(solver),
            train_passed=True,
            runtime_ms=dt,
            complexity=1,
            solver_fn=solver,
            predictions=validated["test_predictions"],
            train_score=score,
            train_correct=correct,
            train_total=total,
            extra={
                "validation_mode": validated["validation_mode"],
                "train_predictions": validated.get("train_predictions", []),
                "match_mode": "exact",
            },
        )

    # keep useful partial
    if _is_partial_useful(correct, total):
        return make_hypothesis_record(
            hyp_type="dynamic",
            solver_name=get_solver_name(solver),
            train_passed=False,
            runtime_ms=dt,
            complexity=1,
            solver_fn=solver,
            predictions=validated["test_predictions"],
            train_score=score,
            train_correct=correct,
            train_total=total,
            extra={
                "validation_mode": validated["validation_mode"],
                "train_predictions": validated.get("train_predictions", []),
                "match_mode": "partial",
            },
        )

    # optionally keep dynamic test-only only if no train exists
    if total == 0:
        return make_hypothesis_record(
            hyp_type="dynamic",
            solver_name=get_solver_name(solver),
            train_passed=False,
            runtime_ms=dt,
            complexity=1,
            solver_fn=solver,
            predictions=validated["test_predictions"],
            train_score=0.0,
            train_correct=0,
            train_total=0,
            extra={
                "validation_mode": validated["validation_mode"],
                "train_predictions": validated.get("train_predictions", []),
                "match_mode": "test_only",
            },
        )

    return None


def _sort_hypotheses_for_survival(hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        hypotheses,
        key=lambda h: (
            -(h.get("train_score", 0.0)),
            -(h.get("train_correct", 0) or 0),
            h.get("complexity", 999),
            h.get("runtime_ms", 1e18),
            str(h.get("solver_name")),
            str(h.get("solver_name_2")),
        ),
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

    valid_hypotheses = deduplicate_hypotheses(valid_hypotheses)
    valid_hypotheses = _sort_hypotheses_for_survival(valid_hypotheses)

    if len(valid_hypotheses) > MAX_PARTIAL_HYPOTHESES:
        valid_hypotheses = valid_hypotheses[:MAX_PARTIAL_HYPOTHESES]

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

    if hyp_type == "dynamic":
        preds = hypothesis.get("predictions")
        # direct application for dynamic is usually handled outside;
        # keeping this path conservative
        if isinstance(preds, list) and len(preds) == 1:
            return preds[0]
        return None

    return None


def _hypothesis_key(hyp: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        hyp.get("type"),
        hyp.get("solver_name"),
        hyp.get("solver_name_2"),
    )


def _better_hypothesis(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    ka = (
        a.get("train_score", 0.0),
        a.get("train_correct", 0) or 0,
        -(a.get("complexity", 999)),
        -(a.get("runtime_ms", 1e18)),
    )
    kb = (
        b.get("train_score", 0.0),
        b.get("train_correct", 0) or 0,
        -(b.get("complexity", 999)),
        -(b.get("runtime_ms", 1e18)),
    )
    return a if ka >= kb else b


def deduplicate_hypotheses(hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    for hyp in hypotheses:
        key = _hypothesis_key(hyp)
        if key not in best_by_key:
            best_by_key[key] = hyp
        else:
            best_by_key[key] = _better_hypothesis(best_by_key[key], hyp)

    out = list(best_by_key.values())
    return _sort_hypotheses_for_survival(out)


def merge_hypothesis_sets(*sets_of_hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged = []
    for hs in sets_of_hypotheses:
        if hs:
            merged.extend(hs)
    merged = deduplicate_hypotheses(merged)
    if len(merged) > MAX_PARTIAL_HYPOTHESES:
        merged = merged[:MAX_PARTIAL_HYPOTHESES]
    return merged


def top_solver_names(ranked: List[Dict[str, Any]], k: int = 5) -> List[str]:
    names = []
    for hyp in ranked[:k]:
        s1 = hyp.get("solver_name")
        s2 = hyp.get("solver_name_2")
        score = hyp.get("train_score", 0.0)
        label = f"{s1}+{s2}" if s2 else str(s1)
        names.append(f"{label}@{score:.2f}")
    return names