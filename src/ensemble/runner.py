"""
src/ensemble/runner.py

Aggressive but disciplined ensemble runner for ARC / ANDES REASONER.

Objetivo:
- ejecutar solvers estáticos, dinámicos y composiciones de forma controlada
- usar profiling simple de tarea para recortar espacio de búsqueda
- producir dos intentos distintos por test grid
- favorecer hipótesis estructuralmente simples y consistentes en train
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.hypothesis_ranker import rank_hypotheses
from src.search import deduplicate_hypotheses, merge_hypothesis_sets, top_solver_names
from src.solver_registry import get_solver_meta


Grid = List[List[int]]


# ============================================================
# DATA MODELS
# ============================================================

@dataclass
class CandidateHypothesis:
    solver_name: str
    mode: str                    # static | dynamic | composition
    train_predictions: List[Grid]
    test_predictions: List[Grid]
    train_exact: int
    train_total: int
    avg_shape_match: float
    complexity_cost: int
    priority_base: float
    score: float
    meta: Dict[str, Any]


# ============================================================
# BASIC UTILITIES
# ============================================================

def _raw_grid(x):
    return x.grid if hasattr(x, "grid") else x


def _same_shape(a: Grid, b: Grid) -> bool:
    if not a or not b:
        return False
    return len(a) == len(b) and len(a[0]) == len(b[0])


def _grid_shape(g: Grid) -> Tuple[int, int]:
    if not g:
        return (0, 0)
    return (len(g), len(g[0]))


def _grid_equals(a: Grid, b: Grid) -> bool:
    return a == b


def _safe_call_solver(solver_fn, task: dict) -> Optional[Dict[str, Any]]:
    try:
        result = solver_fn(task)
        if not isinstance(result, dict):
            return None
        if "train_predictions" not in result or "test_predictions" not in result:
            return None
        return result
    except Exception:
        return None


# ============================================================
# TASK PROFILING
# ============================================================

def _task_profile(task: dict) -> Dict[str, Any]:
    train = task["train"]

    in_shapes = [_grid_shape(_raw_grid(p["input"])) for p in train]
    out_shapes = [_grid_shape(_raw_grid(p["output"])) for p in train]

    same_shape_all = all(a == b for a, b in zip(in_shapes, out_shapes))
    shape_changes_any = any(a != b for a, b in zip(in_shapes, out_shapes))

    square_inputs = all(h == w for h, w in in_shapes if h > 0 and w > 0)

    profile = {
        "same_shape_all": same_shape_all,
        "shape_changes_any": shape_changes_any,
        "square_inputs": square_inputs,
        "input_shapes": in_shapes,
        "output_shapes": out_shapes,
    }
    return profile


def _profile_allows_solver(profile: Dict[str, Any], solver_name: str) -> bool:
    """
    Gating simple pero útil.
    No elimina demasiado, solo recorta lo absurdo.
    """
    meta = get_solver_meta(solver_name)
    kind = meta.get("kind", "unknown")

    if kind == "identity":
        return True

    if kind == "geometry":
        return profile["same_shape_all"]

    if kind == "object_select":
        return True

    if kind == "crop":
        return profile["shape_changes_any"]

    if kind == "scale":
        return profile["shape_changes_any"]

    if kind == "tile":
        return profile["shape_changes_any"]

    if kind == "dsl":
        return True

    return True


# ============================================================
# CANDIDATE EVALUATION
# ============================================================

def _evaluate_candidate(
    solver_name: str,
    mode: str,
    result: Dict[str, Any],
) -> Optional[CandidateHypothesis]:
    train_preds = result.get("train_predictions", [])
    test_preds = result.get("test_predictions", [])
    train_pairs = result.get("_train_pairs_ref", None)

    if train_pairs is None:
        return None

    train_exact = 0
    shape_matches = 0

    for pred, pair in zip(train_preds, train_pairs):
        gt = _raw_grid(pair["output"])
        if _grid_equals(pred, gt):
            train_exact += 1
        if _same_shape(pred, gt):
            shape_matches += 1

    meta = get_solver_meta(solver_name)
    train_total = len(train_pairs)
    avg_shape_match = shape_matches / train_total if train_total else 0.0
    complexity_cost = int(meta.get("cost", 3))
    priority_base = float(meta.get("priority_base", 0.1))

    # score interno simple y agresivo:
    # primero exactitud train, luego ajuste de forma, luego prioridad, luego simplicidad
    score = (
        100.0 * train_exact
        + 10.0 * avg_shape_match
        + 2.0 * priority_base
        - 1.5 * complexity_cost
    )

    return CandidateHypothesis(
        solver_name=solver_name,
        mode=mode,
        train_predictions=train_preds,
        test_predictions=test_preds,
        train_exact=train_exact,
        train_total=train_total,
        avg_shape_match=avg_shape_match,
        complexity_cost=complexity_cost,
        priority_base=priority_base,
        score=score,
        meta=meta,
    )


def _attach_train_ref(task: dict, result: Dict[str, Any]) -> Dict[str, Any]:
    result["_train_pairs_ref"] = task["train"]
    return result


# ============================================================
# EXECUTION
# ============================================================

def _run_static_solvers(
    task: dict,
    static_solvers: List,
    budget: int,
) -> List[CandidateHypothesis]:
    candidates = []

    for solver_fn in static_solvers[:budget]:
        solver_name = getattr(solver_fn, "__name__", str(solver_fn))
        result = _safe_call_solver(solver_fn, task)
        if result is None:
            continue

        result = _attach_train_ref(task, result)
        candidate = _evaluate_candidate(solver_name, "static", result)
        if candidate is not None:
            candidates.append(candidate)

    return candidates


def _run_dynamic_solvers(
    task: dict,
    dynamic_solvers: List,
    budget: int,
) -> List[CandidateHypothesis]:
    candidates = []

    for solver_fn in dynamic_solvers[:budget]:
        solver_name = getattr(solver_fn, "__name__", str(solver_fn))
        result = _safe_call_solver(solver_fn, task)
        if result is None:
            continue

        result = _attach_train_ref(task, result)
        candidate = _evaluate_candidate(solver_name, "dynamic", result)
        if candidate is not None:
            candidates.append(candidate)

    return candidates


# ============================================================
# ATTEMPT SELECTION
# ============================================================

def _structurally_distinct(a: CandidateHypothesis, b: CandidateHypothesis) -> bool:
    if a.solver_name != b.solver_name:
        return True
    if a.mode != b.mode:
        return True
    if a.meta.get("kind") != b.meta.get("kind"):
        return True
    return False


def _select_attempts(candidates: List[CandidateHypothesis]) -> Tuple[Optional[CandidateHypothesis], Optional[CandidateHypothesis]]:
    if not candidates:
        return None, None

    ordered = sorted(
        candidates,
        key=lambda c: (
            c.train_exact,
            c.avg_shape_match,
            c.priority_base,
            -c.complexity_cost,
            c.score,
        ),
        reverse=True,
    )

    attempt_1 = ordered[0]
    attempt_2 = None

    for cand in ordered[1:]:
        if _structurally_distinct(attempt_1, cand):
            attempt_2 = cand
            break

    if attempt_2 is None and len(ordered) > 1:
        attempt_2 = ordered[1]

    return attempt_1, attempt_2


# ============================================================
# PUBLIC API
# ============================================================

def run_ensemble(
    task: dict,
    solver_bundle: Dict[str, List],
    static_budget: int = 16,
    dynamic_budget: int = 10,
) -> Dict[str, Any]:
    """
    Ejecuta ensemble controlado sobre una task ARC.

    Return:
    {
        "attempt_1": [...],
        "attempt_2": [...],
        "meta": {...}
    }
    """
    static_solvers = solver_bundle.get("static", [])
    dynamic_solvers = solver_bundle.get("dynamic", [])

    profile = _task_profile(task)

    filtered_static = [
        fn for fn in static_solvers
        if _profile_allows_solver(profile, getattr(fn, "__name__", str(fn)))
    ]
    filtered_dynamic = [
        fn for fn in dynamic_solvers
        if _profile_allows_solver(profile, getattr(fn, "__name__", str(fn)))
    ]

    static_candidates = _run_static_solvers(task, filtered_static, static_budget)
    dynamic_candidates = _run_dynamic_solvers(task, filtered_dynamic, dynamic_budget)

    all_candidates = static_candidates + dynamic_candidates

    if not all_candidates:
        test_input = _raw_grid(task["test"][0]["input"])
        return {
            "attempt_1": test_input,
            "attempt_2": test_input,
            "meta": {
                "profile": profile,
                "top_candidates": [],
                "n_candidates": 0,
            },
        }

    attempt_1_h, attempt_2_h = _select_attempts(all_candidates)

    test_idx = 0
    attempt_1 = attempt_1_h.test_predictions[test_idx] if attempt_1_h else _raw_grid(task["test"][0]["input"])
    attempt_2 = attempt_2_h.test_predictions[test_idx] if attempt_2_h else attempt_1

    return {
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "meta": {
            "profile": profile,
            "n_candidates": len(all_candidates),
            "top_candidates": [
                {
                    "solver_name": c.solver_name,
                    "mode": c.mode,
                    "train_exact": c.train_exact,
                    "train_total": c.train_total,
                    "avg_shape_match": c.avg_shape_match,
                    "score": c.score,
                }
                for c in sorted(all_candidates, key=lambda x: x.score, reverse=True)[:5]
            ],
        },
    }