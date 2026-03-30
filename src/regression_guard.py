# src/regression_guard.py
"""
Fase 12: Regression Guard.

Objetivo:
proteger tareas históricamente resueltas y detectar regresiones entre fases.
"""

import json
import os
from typing import Dict, Any, List


DEFAULT_REGRESSION_PATH = "artifacts/regression_guard.json"


def _ensure_parent_dir(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_regression_guard(path: str = DEFAULT_REGRESSION_PATH) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {"resolved_tasks": {}, "meta": {"version": 1}}

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("resolved_tasks", {})
        data.setdefault("meta", {"version": 1})
        return data
    except Exception:
        return {"resolved_tasks": {}, "meta": {"version": 1}}


def save_regression_guard(data: Dict[str, Any], path: str = DEFAULT_REGRESSION_PATH):
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def update_regression_guard_from_submission(
    submission: Dict[str, Any],
    solved_task_ids: List[str],
    path: str = DEFAULT_REGRESSION_PATH,
):
    """
    Registra task_ids resueltas por una fase.
    """
    guard = load_regression_guard(path)

    for task_id in solved_task_ids:
        guard["resolved_tasks"][task_id] = {
            "tracked": True,
            "n_test_outputs": len(submission.get(task_id, [])),
        }

    save_regression_guard(guard, path)


def compare_against_regression_guard(
    solved_task_ids: List[str],
    path: str = DEFAULT_REGRESSION_PATH,
) -> Dict[str, Any]:
    """
    Compara la lista actual de tasks resueltas con las históricas.
    """
    guard = load_regression_guard(path)
    historical = set(guard.get("resolved_tasks", {}).keys())
    current = set(solved_task_ids)

    lost = sorted(historical - current)
    kept = sorted(historical & current)
    new = sorted(current - historical)

    return {
        "historical_count": len(historical),
        "current_count": len(current),
        "kept_count": len(kept),
        "lost_count": len(lost),
        "new_count": len(new),
        "lost_tasks": lost,
        "new_tasks": new,
        "kept_tasks": kept,
    }