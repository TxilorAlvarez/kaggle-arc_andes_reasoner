"""
src/ensemble/induction_runner.py

Puente entre InductionEngine y el pipeline principal.
Usa:
1. InductionEngine (con attempt_2 diferenciado)
2. LLM opcional
3. fallback identity

Devuelve predicciones en formato submission.

FIX v2: 
- solve_with_attempts() para attempt_2 diferenciado
- attempt_2 alternativo via engine con depth=2 si exact
- partial threshold subido a 0.60
- LLM result como attempt_2 cuando induction es exact
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any

from src.induction_engine import InductionEngine
from src.llm.generator import llm_solve, llm_is_available
from src.rule_learner import rule_learner_solve



def _to_submission_format(
    test_predictions: List[List[List[int]]],
    attempt_2_predictions: Optional[List[List[List[int]]]] = None,
) -> List[Dict[str, List[List[int]]]]:
    result = []

    for i, pred in enumerate(test_predictions):
        if attempt_2_predictions is not None and i < len(attempt_2_predictions):
            pred2 = attempt_2_predictions[i]
        else:
            pred2 = pred

        result.append({
            "attempt_1": pred,
            "attempt_2": pred2,
        })

    return result


def _fallback_identity(task: Dict[str, Any]) -> List[Dict[str, List[List[int]]]]:
    result = []
    for ex in task.get("test", []):
        inp = ex.get("input", [[0]])
        result.append({
            "attempt_1": inp,
            "attempt_2": inp,
        })
    return result


def _generate_alternative_predictions(
    task: Dict[str, Any],
    primary_predictions: List[List[List[int]]],
    timeout_remaining: float,
) -> Optional[List[List[List[int]]]]:
    """
    Genera predicciones alternativas para attempt_2 usando
    un engine con parámetros diferentes (depth=2, menos nodos).
    """
    if timeout_remaining < 2.0:
        return None

    try:
        alt_engine = InductionEngine(
            timeout=min(timeout_remaining * 0.5, 5.0),
            max_depth=2,
            max_nodes=10000,
            enable_refinement=True,
        )
        alt_result = alt_engine.solve(task)

        if alt_result is None:
            return None

        alt_preds = alt_result.get("test_predictions")
        if alt_preds is None or len(alt_preds) != len(primary_predictions):
            return None

        # Solo usar si es diferente al primary
        is_different = any(
            alt_preds[i] != primary_predictions[i]
            for i in range(len(primary_predictions))
        )

        if is_different:
            return alt_preds

    except Exception:
        pass

    return None



def _try_rule_learner(task, timeout=5.0, max_rules=5):
    """Intenta resolver con rule_learner_solve."""
    try:
        result = rule_learner_solve(task, max_rules=max_rules, timeout=timeout)
        if result is None:
            return None
        train_preds = result.get("train_predictions", [])
        test_preds = result.get("test_predictions", [])
        train_pairs = task.get("train", [])
        if not train_preds or not test_preds:
            return None
        train_hits = sum(1 for pred, pair in zip(train_preds, train_pairs) if pred == pair.get("output"))
        train_score = train_hits / len(train_pairs) if train_pairs else 0.0
        return {
            "test_predictions": test_preds,
            "train_predictions": train_preds,
            "train_score": train_score,
            "partial": train_score < 1.0,
            "program_name": result.get("strategy_name", "rule_learner"),
        }
    except Exception:
        return None

def run_induction_pipeline(
    task: Dict[str, Any],
    timeout_total: float = 20.0,
    use_llm: bool = True,
) -> Tuple[List[Dict[str, List[List[int]]]], Dict[str, Any]]:
    import time
    start_time = time.time()

    meta: Dict[str, Any] = {
        "solve_type": "fallback_induction",
        "program_name": None,
        "train_score": 0.0,
        "induction_tried": False,
        "induction_success": False,
        "llm_tried": False,
        "llm_success": False,
        "analysis": {},
    }

    n_test = len(task.get("test", []))
    if n_test == 0:
        return [], meta

    meta["induction_tried"] = True

    # Try RuleLearner first
    elapsed = time.time() - start_time
    timeout_remaining = max(timeout_total - elapsed, 1.0)
    rule_result = _try_rule_learner(task, timeout=min(timeout_remaining * 0.3, 5.0), max_rules=5)
    if rule_result is not None:
        if rule_result.get("train_score", 0.0) == 1.0:
            meta["solve_type"] = "induction_exact"
            meta["program_name"] = rule_result.get("program_name", "rule_learner")
            meta["train_score"] = 1.0
            meta["induction_success"] = True
            test_preds = rule_result["test_predictions"]
            return _to_submission_format(test_preds, test_preds), meta
        elif rule_result.get("train_score", 0.0) >= 0.6:
            partial_predictions = rule_result["test_predictions"]
            meta["program_name"] = "rule_learner_partial"
            meta["train_score"] = rule_result["train_score"]


    # ── INTENTO 0: RuleLearner (rápido, high precision) ────
    elapsed = time.time() - start_time
    timeout_remaining = max(timeout_total - elapsed, 1.0)
    
    rule_result = _try_rule_learner(task, timeout=min(timeout_remaining * 0.3, 5.0))
    if rule_result is not None:
        if rule_result.get("train_score", 0) == 1.0:
            # Perfect match with rule learner
            meta["solve_type"] = "induction_exact"
            meta["program_name"] = "rule_learner"
            meta["train_score"] = 1.0
            meta["induction_success"] = True
            
            test_preds = rule_result.get("test_predictions")
            return _to_submission_format(test_preds, test_preds), meta
        elif rule_result.get("train_score", 0) >= 0.6:
            # Partial match - save for later
            partial_predictions = rule_result.get("test_predictions")
            meta["program_name"] = "rule_learner_partial"
            meta["train_score"] = rule_result.get("train_score", 0)


    # ── INTENTO 1: InductionEngine principal ──────────────
    engine = InductionEngine(
        timeout=timeout_total * 0.65,
        max_depth=3,
        max_nodes=40000,
        enable_refinement=True,
    )

    result = engine.solve(task)
    partial_predictions = None
    primary_predictions = None

    if result is not None:
        meta["program_name"] = result.get("program_name")
        meta["train_score"] = result.get("train_score", 0.0)
        meta["ops"] = result.get("ops")
        meta["analysis"] = result.get("analysis", {})

        test_predictions = result.get("test_predictions")
        partial = result.get("partial", True)

        if test_predictions is not None and len(test_predictions) == n_test:
            if not partial:
                # ── EXACT: buscar attempt_2 alternativo ───────
                meta["induction_success"] = True
                meta["solve_type"] = "induction_exact"
                primary_predictions = test_predictions

                elapsed = time.time() - start_time
                remaining = timeout_total - elapsed

                # Estrategia 1: Engine alternativo (depth=2)
                alt_preds = _generate_alternative_predictions(
                    task, primary_predictions, remaining
                )

                # Estrategia 2: LLM como attempt_2
                if alt_preds is None and use_llm and llm_is_available():
                    elapsed = time.time() - start_time
                    remaining = timeout_total - elapsed
                    if remaining > 3.0:
                        meta["llm_tried"] = True
                        llm_result = llm_solve(task, timeout=min(remaining * 0.5, 8.0))
                        if llm_result is not None:
                            llm_preds = llm_result.get("test_predictions")
                            llm_score = llm_result.get("train_score", 0.0)
                            if (llm_preds is not None
                                    and len(llm_preds) == n_test
                                    and llm_score >= 0.8):
                                alt_preds = llm_preds

                return _to_submission_format(primary_predictions, alt_preds), meta

            # ── PARTIAL: threshold subido a 0.60 ─────────
            if meta["train_score"] >= 0.60:
                partial_predictions = test_predictions
                meta["solve_type"] = "induction_partial"

    # ── INTENTO 2: LLM como solver principal ──────────────
    if use_llm and llm_is_available():
        elapsed = time.time() - start_time
        remaining = timeout_total - elapsed

        if remaining > 3.0:
            meta["llm_tried"] = True
            llm_result = llm_solve(task, timeout=min(remaining * 0.7, 10.0))

            if llm_result is not None:
                llm_predictions = llm_result.get("test_predictions")
                llm_score = llm_result.get("train_score", 0.0)

                if llm_predictions is not None and len(llm_predictions) == n_test:
                    if llm_score >= meta["train_score"]:
                        meta["llm_success"] = True
                        meta["solve_type"] = "llm"
                        meta["train_score"] = llm_score
                        meta["program_name"] = "llm_generated"

                        # Si tenemos partial de induction, usarlo como attempt_2
                        attempt_2 = partial_predictions if partial_predictions else None
                        return _to_submission_format(llm_predictions, attempt_2), meta

    # ── PARTIAL como último recurso bueno ─────────────────
    if partial_predictions is not None:
        import time
        elapsed = time.time() - start_time
        remaining = timeout_total - elapsed
        alt_preds = _generate_alternative_predictions(task, partial_predictions, remaining)
        return _to_submission_format(partial_predictions, alt_preds), meta

    return _fallback_identity(task), meta


def induction_solve_task(
    task: Dict[str, Any],
    timeout: float = 20.0,
    use_llm: bool = True,
) -> Tuple[List[Dict[str, List[List[int]]]], Dict[str, Any]]:
    try:
        return run_induction_pipeline(
            task=task,
            timeout_total=timeout,
            use_llm=use_llm,
        )
    except Exception as e:
        n_test = max(1, len(task.get("test", [])))
        fallback = [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in range(n_test)]
        meta = {
            "solve_type": "error",
            "error": str(e),
            "train_score": 0.0,
            "program_name": None,
        }
        return fallback, meta
