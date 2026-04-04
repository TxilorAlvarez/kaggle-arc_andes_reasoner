"""
src/ensemble/runner.py

Integrated Ensemble Runner (Unified Brain)

This version:
- Uses full task_profile
- Uses hypothesis_ranker
- Allows partial DSL to compete
- Removes internal conflicting scoring logic
- Keeps budgets and structure
- Keeps API stable
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.task_profile import profile_task
from src.hypothesis_ranker import rank_hypotheses
from src.solver_registry import get_solver_meta


Grid = List[List[int]]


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
# Candidate Extraction
# ============================================================

def _build_hypothesis(
    solver_name: str,
    mode: str,
    result: Dict[str, Any],
    task: dict,
) -> Optional[Dict[str, Any]]:

    train_preds = result.get("train_predictions", [])
    test_preds = result.get("test_predictions", [])

    train_pairs = task["train"]
    train_total = len(train_pairs)

    train_hits = 0
    exact_match_count = 0

    for pred, pair in zip(train_preds, train_pairs):
        gt = _raw_grid(pair["output"])
        if pred == gt:
            train_hits += 1
            exact_match_count += 1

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
        "exact_match_count": exact_match_count,
        "train_passed": train_score == 1.0,
        "complexity": meta.get("cost", 3),
        "runtime_ms": 0.0,  # placeholder
    }


# ============================================================
# Execution Core
# ============================================================

def run_ensemble(
    task: dict,
    solver_bundle: Dict[str, List],
    static_budget: int = 16,
    dynamic_budget: int = 10,
    solver_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:

    static_solvers = solver_bundle.get("static", [])
    dynamic_solvers = solver_bundle.get("dynamic", [])

    # ✅ Use advanced profiling
    profile = profile_task(task)

    hypotheses: List[Dict[str, Any]] = []

    # --------------------------------------------------------
    # Static solvers
    # --------------------------------------------------------
    for solver_fn in static_solvers[:static_budget]:
        solver_name = getattr(solver_fn, "__name__", str(solver_fn))
        result = _safe_call_solver(solver_fn, task)
        if result is None:
            continue

        hyp = _build_hypothesis(solver_name, "static", result, task)
        if hyp:
            hypotheses.append(hyp)

    # --------------------------------------------------------
    # Dynamic solvers (DSL included)
    # --------------------------------------------------------
    for solver_fn in dynamic_solvers[:dynamic_budget]:
        solver_name = getattr(solver_fn, "__name__", str(solver_fn))
        result = _safe_call_solver(solver_fn, task)
        if result is None:
            continue

        hyp = _build_hypothesis(solver_name, "dynamic", result, task)
        if hyp:
            hypotheses.append(hyp)

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # Ranking using FULL structural ranker
    # --------------------------------------------------------
    routing = {
        "top_family": None,
        "top_subfamily": None,
    }

    ranked = rank_hypotheses(
        valid_hypotheses=hypotheses,
        profile=profile,
        routing=routing,
        solver_stats=solver_stats,
    )

    if not ranked:
        best = hypotheses[0]
        attempt_1 = best["test_predictions"][0]
        return {
            "attempt_1": attempt_1,
            "attempt_2": attempt_1,
            "meta": {
                "profile": profile,
                "n_candidates": len(hypotheses),
            },
        }

    attempt_1_h = ranked[0]
    attempt_2_h = None

    for cand in ranked[1:]:
        if cand["solver_name"] != attempt_1_h["solver_name"]:
            attempt_2_h = cand
            break

    if attempt_2_h is None and len(ranked) > 1:
        attempt_2_h = ranked[1]

    attempt_1 = attempt_1_h["test_predictions"][0]
    attempt_2 = (
        attempt_2_h["test_predictions"][0]
        if attempt_2_h
        else attempt_1
    )

    return {
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "meta": {
            "profile": profile,
            "n_candidates": len(hypotheses),
            "top_candidates": ranked[:5],
        },
    }