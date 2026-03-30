# src/case_library.py
"""
Fase 10: Case Library

Memoria episódica simple:
guarda tareas resueltas con su perfil y solver/familia ganadora.
"""

import json
import os
from typing import Dict, Any, Optional
from src.task_profile import profile_task


CASE_LIBRARY_PATH = "artifacts/case_library.json"


def load_case_library(path: str = CASE_LIBRARY_PATH) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def save_case_library(data: Dict[str, Any], path: str = CASE_LIBRARY_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def record_solved_case(task_id: str, task: dict, family: str, solver_name: str, path: str = CASE_LIBRARY_PATH):
    data = load_case_library(path)
    data[task_id] = {
        "family": family,
        "solver_name": solver_name,
        "profile": profile_task(task),
    }
    save_case_library(data, path)


def get_case(task_id: str, path: str = CASE_LIBRARY_PATH) -> Optional[Dict[str, Any]]:
    data = load_case_library(path)
    return data.get(task_id)