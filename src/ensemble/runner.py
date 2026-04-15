"""
src/ensemble/runner.py

Integrated Ensemble Runner (Unified Brain)

Static + Dynamic + Graph + DSL + Program Synthesis
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Callable, Tuple

from src.task_profile import profile_task
from src.hypothesis_ranker import rank_hypotheses
from src.solver_registry import get_solver_meta, get_solver_name
from src.family_router import route_families
from src.candidate_scheduler import schedule_candidates
from src.solver_stats import register_hypothesis_result
from src.meta_classifier import MetaClassifier
from src.dsl.profile_guidance import derive_dsl_bias
from src.dsl.search import solve_dsl_aggressive
from src.solvers.graph_translation_solver import solve_object_translation_graph

try:
    from src.ensemble.synthesis.synthesizer import synthesize_program
except ImportError:
    try:
        from ensemble.synthesis.synthesizer import synthesize_program
    except ImportError:
        # Fallback: define a stub function if module not found
        def synthesize_program(task, profile):
            return None

Grid = List[List[int]]

# ============================================================
# CONFIG
# ============================================================

DSL_ONLY_MODE = False
GRAPH_ONLY_MODE = False
SYNTH_ONLY_MODE = False


# ============================================================
# Utilities
# ============================================================

def _raw_grid(x: Any) -> Any:
    return x.grid if hasattr(x, "grid") else x


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _safe_call_solver(
    solver_fn: Callable,
    task: dict,
) -> Tuple[Optional[Dict[str, Any]], float]:
    start = _now_ms()
    try:
        result = solver_fn(task)
        elapsed_ms = _now_ms() - start

        if not isinstance(result, dict):
            return None, elapsed_ms
        if "train_predictions" not in result or "test_predictions" not in result:
            return None, elapsed_ms

        return result, elapsed_ms
    except Exception:
        elapsed_ms = _now_ms() - start
        return None, elapsed_ms


def _is_valid_test_predictions(test_predictions: Any, expected_n: int) -> bool:
    if not isinstance(test_predictions, list):
        return False
    if len(test_predictions) != expected_n:
        return False
    return True


def _build_hypothesis(
    solver_name: str,
    mode: str,
    result: Dict[str, Any],
    task: dict,
    runtime_ms: float,
) -> Optional[Dict[str, Any]]:
    train_preds = result.get("train_predictions", [])
    test_preds = result.get("test_predictions", [])

    train_pairs = task.get("train", [])
    test_pairs = task.get("test", [])
    train_total = len(train_pairs)

    if not _is_valid_test_predictions(test_preds, len(test_pairs)):
        return None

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
        "runtime_ms": runtime_ms,
        "families": meta.get("families", []),
        "subfamilies": meta.get("subfamilies", []),
        "kind": meta.get("kind", "unknown"),
    }


def _build_fallback_result(task: dict, profile: Dict[str, Any], reason: str) -> Dict[str, Any]:
    test_inputs = [_raw_grid(t["input"]) for t in task.get("test", [])]
    attempt_1 = test_inputs[0] if test_inputs else [[0]]
    attempt_2 = attempt_1

    return {
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "meta": {
            "profile": profile,
            "n_candidates": 0,
            "used_fallback": True,
            "fallback_reason": reason,
            "best_solver_name": None,
            "best_type": "fallback",
            "train_score": 0.0,
            "train_passed": False,
            "executed_solvers": [],
        },
    }


# ============================================================
# Main Execution
# ============================================================

def run_ensemble(
    task: dict,
    solver_bundle: Dict[str, List[Callable]],
    static_budget: int = 16,
    dynamic_budget: int = 10,
    solver_stats: Optional[Dict[str, Any]] = None,
    meta_classifier: Optional[MetaClassifier] = None,
    neural_router: Optional[Any] = None,
    neural_features: Optional[List[float]] = None,
    router_signals: Optional[Dict[str, Any]] = None,
    max_compositions: int = 80,
) -> Dict[str, Any]:
    """
    Ejecuta ensemble guiado por routing + scheduling + ranking.
    """
    profile = profile_task(task)
    dsl_bias = derive_dsl_bias(profile)
    hypotheses: List[Dict[str, Any]] = []
    executed_solvers: List[str] = []

    if meta_classifier is None:
        meta_classifier = MetaClassifier()

    # ========================================================
    # Routing
    # ========================================================
    routing = route_families(
        profile=profile,
        solver_stats=solver_stats,
        meta_classifier=meta_classifier,
        neural_router=neural_router,
        neural_features=neural_features,
        router_signals=router_signals,
        normalize=True,
    )

    # Meta-classifier -> solver names
    meta_solver_names: Optional[List[str]] = None
    try:
        # Si el profile puede convertirse a signature dentro del router, el meta ya ayudó arriba.
        # Aquí damos una segunda vía opcional solo por solver ordering.
        signature_builder = getattr(meta_classifier, "rank_solver_names", None)
        if callable(signature_builder):
            # Mejor esfuerzo: solo si family_router pudo construir firma ya influyó.
            # Si luego quieres, se puede exponer _task_signature_from_profile públicamente.
            meta_solver_names = []
    except Exception:
        meta_solver_names = None

    neural_top_solvers = None
    if neural_router is not None and neural_features is not None:
        try:
            if hasattr(neural_router, "predict_top_solvers"):
                neural_top_solvers = neural_router.predict_top_solvers(neural_features, k=8)
        except Exception:
            neural_top_solvers = None

    # ========================================================
    # Special debug modes
    # ========================================================
    if SYNTH_ONLY_MODE:
        start = _now_ms()
        synth_result = synthesize_program(task, profile)
        elapsed = _now_ms() - start
        if synth_result:
            hyp = _build_hypothesis(
                "solve_program_synthesis",
                "dynamic",
                synth_result,
                task,
                runtime_ms=elapsed,
            )
            if hyp:
                hypotheses.append(hyp)

    elif GRAPH_ONLY_MODE:
        graph_result, elapsed = _safe_call_solver(solve_object_translation_graph, task)
        if graph_result:
            hyp = _build_hypothesis(
                "solve_object_translation_graph",
                "dynamic",
                graph_result,
                task,
                runtime_ms=elapsed,
            )
            if hyp:
                hypotheses.append(hyp)

    elif DSL_ONLY_MODE:
        start = _now_ms()
        dsl_result = solve_dsl_aggressive(task, dsl_bias=dsl_bias)
        elapsed = _now_ms() - start
        if dsl_result:
            hyp = _build_hypothesis(
                "solve_dsl_aggressive_profiled",
                "dynamic",
                dsl_result,
                task,
                runtime_ms=elapsed,
            )
            if hyp:
                hypotheses.append(hyp)

    # ========================================================
    # Normal mode
    # ========================================================
    else:
        static_solvers = solver_bundle.get("static", [])
        dynamic_solvers = solver_bundle.get("dynamic", [])

        schedule = schedule_candidates(
            static_solvers=static_solvers,
            dynamic_solvers=dynamic_solvers,
            profile=profile,
            routing=routing,
            solver_stats=solver_stats,
            max_static=static_budget,
            max_dynamic=dynamic_budget,
            max_compositions=max_compositions,
            meta_solver_names=meta_solver_names,
            neural_top_solvers=neural_top_solvers,
            router_signals=router_signals,
            use_solver_priority=True,
        )

        # -------------------------
        # Scheduled static solvers
        # -------------------------
        for _, solver_fn, solver_name in schedule.get("static_ranked", []):
            executed_solvers.append(solver_name)
            result, elapsed = _safe_call_solver(solver_fn, task)
            if result:
                hyp = _build_hypothesis(
                    solver_name,
                    "static",
                    result,
                    task,
                    runtime_ms=elapsed,
                )
                if hyp:
                    hypotheses.append(hyp)
                    if solver_stats is not None:
                        register_hypothesis_result(
                            solver_stats,
                            hypothesis=hyp,
                            won=False,  # el ganador real se determina después del rank
                        )

        # -------------------------
        # Scheduled dynamic solvers
        # -------------------------
        for _, solver_fn, solver_name in schedule.get("dynamic_ranked", []):
            executed_solvers.append(solver_name)
            result, elapsed = _safe_call_solver(solver_fn, task)
            if result:
                hyp = _build_hypothesis(
                    solver_name,
                    "dynamic",
                    result,
                    task,
                    runtime_ms=elapsed,
                )
                if hyp:
                    hypotheses.append(hyp)
                    if solver_stats is not None:
                        register_hypothesis_result(
                            solver_stats,
                            hypothesis=hyp,
                            won=False,
                        )

        # -------------------------
        # Graph solver as extra specialist
        # -------------------------
        if "solve_object_translation_graph" not in executed_solvers:
            graph_result, elapsed = _safe_call_solver(solve_object_translation_graph, task)
            if graph_result:
                executed_solvers.append("solve_object_translation_graph")
                hyp = _build_hypothesis(
                    "solve_object_translation_graph",
                    "dynamic",
                    graph_result,
                    task,
                    runtime_ms=elapsed,
                )
                if hyp:
                    hypotheses.append(hyp)
                    if solver_stats is not None:
                        register_hypothesis_result(
                            solver_stats,
                            hypothesis=hyp,
                            won=False,
                        )

        # -------------------------
        # DSL aggressive as extra specialist
        # -------------------------
        if "solve_dsl_aggressive_profiled" not in executed_solvers:
            start = _now_ms()
            dsl_result = solve_dsl_aggressive(task, dsl_bias=dsl_bias)
            elapsed = _now_ms() - start
            if dsl_result:
                executed_solvers.append("solve_dsl_aggressive_profiled")
                hyp = _build_hypothesis(
                    "solve_dsl_aggressive_profiled",
                    "dynamic",
                    dsl_result,
                    task,
                    runtime_ms=elapsed,
                )
                if hyp:
                    hypotheses.append(hyp)
                    if solver_stats is not None:
                        register_hypothesis_result(
                            solver_stats,
                            hypothesis=hyp,
                            won=False,
                        )

        # -------------------------
        # Program synthesis as last specialist
        # -------------------------
        if "solve_program_synthesis" not in executed_solvers:
            start = _now_ms()
            synth_result = synthesize_program(task, profile)
            elapsed = _now_ms() - start
            if synth_result:
                executed_solvers.append("solve_program_synthesis")
                hyp = _build_hypothesis(
                    "solve_program_synthesis",
                    "dynamic",
                    synth_result,
                    task,
                    runtime_ms=elapsed,
                )
                if hyp:
                    hypotheses.append(hyp)
                    if solver_stats is not None:
                        register_hypothesis_result(
                            solver_stats,
                            hypothesis=hyp,
                            won=False,
                        )

    # ========================================================
    # Fallback
    # ========================================================
    if not hypotheses:
        return _build_fallback_result(task, profile, reason="no_valid_hypotheses")

    # ========================================================
    # Ranking
    # ========================================================
    ranked = rank_hypotheses(
        valid_hypotheses=hypotheses,
        profile=profile,
        routing=routing,
        solver_stats=solver_stats,
    )

    best = ranked[0] if ranked else hypotheses[0]
    best_solver_name = best.get("solver_name")
    best_type = best.get("type", best.get("mode", "unknown"))
    best_train_score = float(best.get("train_score", 0.0))
    best_train_passed = bool(best.get("train_passed", False))

    # Marcar el mejor como ganador empírico del train
    if solver_stats is not None and best_solver_name:
        register_hypothesis_result(
            solver_stats,
            hypothesis=best,
            won=best_train_passed,
        )

    best_test_predictions = best.get("test_predictions", [])
    if not best_test_predictions:
        return _build_fallback_result(
            task,
            profile,
            reason="best_hypothesis_missing_test_predictions",
        )

    attempt_1 = best_test_predictions[0]

    # --------------------------------------------------------
    # Buscar un segundo intento diferente
    # --------------------------------------------------------
    attempt_2 = attempt_1
    second_best_solver_name = None
    second_best_type = None

    for candidate in ranked[1:]:
        candidate_test_predictions = candidate.get("test_predictions", [])
        if not candidate_test_predictions:
            continue

        candidate_attempt = candidate_test_predictions[0]

        if candidate_attempt != attempt_1:
            attempt_2 = candidate_attempt
            second_best_solver_name = candidate.get("solver_name")
            second_best_type = candidate.get("type", candidate.get("mode", "unknown"))
            break

    return {
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "meta": {
            "profile": profile,
            "routing": routing,
            "n_candidates": len(hypotheses),
            "used_fallback": False,
            "fallback_reason": None,
            "best_solver_name": best_solver_name,
            "best_type": best_type,
            "second_best_solver_name": second_best_solver_name,
            "second_best_type": second_best_type,
            "train_score": best_train_score,
            "train_passed": best_train_passed,
            "executed_solvers": executed_solvers,
        },
    }