# src/solvers/dsl_solver.py
from typing import Optional, List, Dict, Any

from src.dsl_search import infer_dsl_program, apply_dsl_program


def solve_dsl_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico basado en DSL-lite.

    Busca un programa corto tipado que explique todos los train pairs
    y lo aplica a los test inputs.
    """
    program = infer_dsl_program(task)
    if program is None:
        return None

    preds = apply_dsl_program(program, task)
    if preds is None:
        return None

    return preds


def inspect_dsl_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Utilidad de depuración:
    retorna el programa inferido sin ejecutar el pipeline completo del ensemble.
    """
    program = infer_dsl_program(task)
    if program is None:
        return None

    return {
        "program_name": program.get("name"),
        "cost": program.get("cost"),
        "n_steps": len(program.get("program_ops", [])),
    }