import json
from typing import Any, Dict, List


def _safe_load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _safe_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def score_submission(submission_path: str, solutions_path: str):
    """
    Calcula score local comparando submission contra solutions.

    Regla:
    una salida cuenta como correcta si attempt_1 o attempt_2
    coincide exactamente con la truth correspondiente.
    """
    sub = _safe_load_json(submission_path)
    sol = _safe_load_json(solutions_path)

    correct = 0
    total = 0
    missing_tasks = 0
    malformed_preds = 0

    for task_id, task_sols in sol.items():
        truths = _safe_list(task_sols)

        if task_id not in sub:
            missing_tasks += 1
            total += len(truths)
            continue

        preds = _safe_list(sub.get(task_id))

        for i, truth in enumerate(truths):
            total += 1

            if i >= len(preds) or not isinstance(preds[i], dict):
                malformed_preds += 1
                continue

            p1 = preds[i].get("attempt_1", [])
            p2 = preds[i].get("attempt_2", [])

            if p1 == truth or p2 == truth:
                correct += 1

    score_pct = (correct / total) * 100 if total > 0 else 0.0

    print(f"🏆 SCORE LOCAL ANDES REASONER: {correct}/{total} correctas ({score_pct:.2f}%)")
    print(f"Missing tasks: {missing_tasks}")
    print(f"Malformed predictions: {malformed_preds}")

    return {
        "correct": correct,
        "total": total,
        "score_pct": score_pct,
        "missing_tasks": missing_tasks,
        "malformed_predictions": malformed_preds,
    }