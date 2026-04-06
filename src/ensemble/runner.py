"""
src/ensemble/runner.py

Integrated Ensemble Runner (Unified Brain)

Graph + DSL + Static unified version.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.task_profile import profile_task
from src.hypothesis_ranker import rank_hypotheses
from src.solver_registry import get_solver_meta
from src.dsl.profile_guidance import derive_dsl_bias
from src.dsl.search import solve_dsl_aggressive
from src.solvers.graph_translation_solver import solve_object_translation_graph


Grid = List[List[int]]

# ============================================================
# CONFIG
# ============================================================

DSL_ONLY_MODE = False   # ✅ ahora desactivado
GRAPH_ONLY_MODE = False # ✅ útil para pruebas aisladas


# ============================================================
# Utilities
# ============================================================

def _raw_grid(x):
    return x.grid if hasattr(x, "grid") else x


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
# Candidate Builder
# ============================================================

def _build_hypothesis(
    solver_name: str,
    mode: str,
    result: Dict[str, Any],
    task: dict,
) -> Optional[Dict[str, Any]]:

    train_preds = result.get("train_predictions", [])
    test_preds = result.get("test_predictions", [])

    train_pairs = task.get("train", [])
    train_total = len(train_pairs)

    train_hits = 0

    for pred, pair in zip(train_preds, train_pairs):
        gt = _raw_grid(pair["output"])
        if pred == gt:
            train_hits += 1

    train_score = train_hits / train_total if train_total > 0 else 0.0
    meta = get_solver_meta(solver_name)

    return {
        "solver_name": solver_name,
        "mode": mode,
        "type": mode,
        "train_predictions": train_preds,
        "test_predictions": test_preds,
        "train_hits": train_hits,
        "train_total": train_total,
        "train_score": train_score,
        "train_passed": train_score == 1.0,
        "complexity": meta.get("cost", 3),
        "runtime_ms": 0.0,
    }


# ============================================================
# Main Execution
# ============================================================

def run_ensemble(
    task: dict,
    solver_bundle: Dict[str, List],
    static_budget: int = 16,
    dynamic_budget: int = 10,
    solver_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:

    profile = profile_task(task)
    dsl_bias = derive_dsl_bias(profile)

    hypotheses: List[Dict[str, Any]] = []

    # ========================================================
    # GRAPH ONLY MODE
    # ========================================================
    if GRAPH_ONLY_MODE:
        result = _safe_call_solver(solve_object_translation_graph, task)
        if result:
            hyp = _build_hypothesis(
                "solve_object_translation_graph",
                "dynamic",
                result,
                task,
            )
            if hyp:
                hypotheses.append(hyp)

    # ========================================================
    # DSL ONLY MODE
    # ========================================================
    elif DSL_ONLY_MODE:
        dsl_result = solve_dsl_aggressive(task, dsl_bias=dsl_bias)
        if dsl_result:
            hyp = _build_hypothesis(
                "solve_dsl_aggressive_profiled",
                "dynamic",
                dsl_result,
                task,
            )
            if hyp:
                hypotheses.append(hyp)

    # ========================================================
    # NORMAL MODE (RECOMMENDED)
    # ========================================================
    else:

        # -------------------------
        # Static solvers
        # -------------------------
        static_solvers = solver_bundle.get("static", [])
        for solver_fn in static_solvers[:static_budget]:
            solver_name = getattr(solver_fn, "__name__", str(solver_fn))
            result = _safe_call_solver(solver_fn, task)
            if result:
                hyp = _build_hypothesis(solver_name, "static", result, task)
                if hyp:
                    hypotheses.append(hyp)

        # -------------------------
        # Dynamic solvers
        # -------------------------
        dynamic_solvers = solver_bundle.get("dynamic", [])
        for solver_fn in dynamic_solvers[:dynamic_budget]:
            solver_name = getattr(solver_fn, "__name__", str(solver_fn))
            result = _safe_call_solver(solver_fn, task)
            if result:
                hyp = _build_hypothesis(solver_name, "dynamic", result, task)
                if hyp:
                    hypotheses.append(hyp)

        # -------------------------
        # Graph-based solver
        # -------------------------
        graph_result = _safe_call_solver(solve_object_translation_graph, task)
        if graph_result:
            hyp = _build_hypothesis(
                "solve_object_translation_graph",
                "dynamic",
                graph_result,
                task,
            )
            if hyp:
                hypotheses.append(hyp)

        # -------------------------
        # DSL profiled
        # -------------------------
        dsl_result = solve_dsl_aggressive(task, dsl_bias=dsl_bias)
        if dsl_result:
            hyp = _build_hypothesis(
                "solve_dsl_aggressive_profiled",
                "dynamic",
                dsl_result,
                task,
            )
            if hyp:
                hypotheses.append(hyp)

    # ========================================================
    # Fallback
    # ========================================================
    if not hypotheses:
        test_input = _raw_grid(task["test"][0]["input"])
        return {
            "attempt_1": test_input,
            "attempt_2": test_input,
            "meta": {
                "profile": profile,
                "n_candidates": 0,
            },
        }

    # ========================================================
    # Ranking
    # ========================================================
    ranked = rank_hypotheses(
        valid_hypotheses=hypotheses,
        profile=profile,
        routing={"top_family": None, "top_subfamily": None},
        solver_stats=solver_stats,
    )

    best = ranked[0] if ranked else hypotheses[0]
    attempt_1 = best["test_predictions"][0]

    return {
        "attempt_1": attempt_1,
        "attempt_2": attempt_1,
        "meta": {
            "profile": profile,
            "n_candidates": len(hypotheses),
        },
    }