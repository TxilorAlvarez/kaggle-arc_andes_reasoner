# src/regression_guard.py
"""
Regression Guard

Objetivo:
proteger tareas históricamente resueltas y detectar regresiones entre fases.
"""

import json
import os
import time
from typing import Dict, Any, List


DEFAULT_REGRESSION_PATH = "artifacts/regression_guard.json"
REGRESSION_VERSION = 2


def _ensure_parent_dir(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _default_guard() -> Dict[str, Any]:
    return {
        "resolved_tasks": {},
        "meta": {
            "version": REGRESSION_VERSION,
            "updated_at": None,
        },
    }


def load_regression_guard(path: str = DEFAULT_REGRESSION_PATH) -> Dict[str, Any]:
    if not os.path.exists(path):
        return _default_guard()

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            return _default_guard()

        data.setdefault("resolved_tasks", {})
        data.setdefault("meta", {})
        data["meta"].setdefault("version", REGRESSION_VERSION)
        data["meta"].setdefault("updated_at", None)

        if not isinstance(data["resolved_tasks"], dict):
            data["resolved_tasks"] = {}

        return data
    except Exception:
        return _default_guard()


def save_regression_guard(data: Dict[str, Any], path: str = DEFAULT_REGRESSION_PATH):
    data = data if isinstance(data, dict) else _default_guard()
    data.setdefault("resolved_tasks", {})
    data.setdefault("meta", {})
    data["meta"]["version"] = REGRESSION_VERSION
    data["meta"]["updated_at"] = time.time()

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
    Guarda también metadatos simples sobre la salida producida.
    """
    guard = load_regression_guard(path)

    for task_id in solved_task_ids:
        preds = submission.get(task_id, [])
        guard["resolved_tasks"][task_id] = {
            "tracked": True,
            "n_test_outputs": len(preds) if isinstance(preds, list) else 0,
            "updated_at": time.time(),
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
    current = set(solved_task_ids or [])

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


def is_tracked_regression_task(task_id: str, path: str = DEFAULT_REGRESSION_PATH) -> bool:
    """
    Indica si una task está en el historial protegido.
    """
    guard = load_regression_guard(path)
    return task_id in guard.get("resolved_tasks", {})


def get_tracked_tasks(path: str = DEFAULT_REGRESSION_PATH) -> List[str]:
    """
    Retorna lista ordenada de tasks históricamente resueltas.
    """
    guard = load_regression_guard(path)
    return sorted(guard.get("resolved_tasks", {}).keys())