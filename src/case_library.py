# src/case_library.py
"""
Case Library

Memoria episódica de tareas resueltas:
guarda perfil, solver ganador, familia/subfamilia y metadatos útiles
para análisis posterior y routing futuro.
"""

import json
import os
import time
from typing import Dict, Any, Optional

from src.task_profile import profile_task


CASE_LIBRARY_PATH = "artifacts/case_library.json"


def load_case_library(path: str = CASE_LIBRARY_PATH) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_case_library(data: Dict[str, Any], path: str = CASE_LIBRARY_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def record_solved_case(
    task_id: str,
    task: dict,
    family: Optional[str],
    solver_name: Optional[str],
    subfamily: Optional[str] = None,
    best_type: Optional[str] = None,
    elapsed_ms: Optional[float] = None,
    path: str = CASE_LIBRARY_PATH,
):
    data = load_case_library(path)

    try:
        prof = profile_task(task)
    except Exception:
        prof = {}

    data[task_id] = {
        "task_id": task_id,
        "family": family,
        "subfamily": subfamily,
        "solver_name": solver_name,
        "best_type": best_type,
        "elapsed_ms": elapsed_ms,
        "profile": prof,
        "saved_at": time.time(),
    }

    save_case_library(data, path)


def get_case(task_id: str, path: str = CASE_LIBRARY_PATH) -> Optional[Dict[str, Any]]:
    data = load_case_library(path)
    return data.get(task_id)


def get_cases_by_solver(solver_name: str, path: str = CASE_LIBRARY_PATH) -> Dict[str, Any]:
    data = load_case_library(path)
    return {
        task_id: item
        for task_id, item in data.items()
        if isinstance(item, dict) and item.get("solver_name") == solver_name
    }


def get_cases_by_family(family: str, path: str = CASE_LIBRARY_PATH) -> Dict[str, Any]:
    data = load_case_library(path)
    return {
        task_id: item
        for task_id, item in data.items()
        if isinstance(item, dict) and item.get("family") == family
    }