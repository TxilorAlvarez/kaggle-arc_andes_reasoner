"""
src/dsl/evaluator.py
Ejecutor de programas DSL.
Un programa = secuencia de nombres de primitivas.
"""
from typing import List, Optional, Dict, Any
from src.dsl.primitives import PRIMITIVES_BY_NAME, Grid


Program = List[str]  # ej: ["rotate_90", "mirror_h"]


def apply_program(program: Program, grid: Grid) -> Optional[Grid]:
    """
    Aplica una secuencia de primitivas a un grid.
    Retorna None si cualquier paso falla.
    """
    current = grid
    try:
        for step in program:
            fn = PRIMITIVES_BY_NAME.get(step)
            if fn is None:
                return None
            result = fn(current)
            if result is None:
                return None
            current = result
        return current
    except Exception:
        return None


def program_fits_task(program: Program, task: Dict) -> bool:
    """
    Verifica si un programa resuelve TODOS los pares de entrenamiento.
    """
    for pair in task["train"]:
        inp = pair["input"]
        out = pair["output"]
        pred = apply_program(program, inp)
        if pred != out:
            return False
    return True


def evaluate_program_score(program: Program, task: Dict) -> float:
    """
    Score parcial: fracción de pares de entrenamiento correctos.
    Útil para heurísticas de búsqueda.
    """
    total = len(task["train"])
    if total == 0:
        return 0.0
    correct = 0
    for pair in task["train"]:
        pred = apply_program(program, pair["input"])
        if pred == pair["output"]:
            correct += 1
    return correct / total


def predict_test(program: Program, task: Dict) -> Optional[List[Grid]]:
    """
    Aplicar el programa a todos los inputs de test.
    Retorna lista de predicciones o None si alguna falla.
    """
    preds = []
    for pair in task["test"]:
        pred = apply_program(program, pair["input"])
        if pred is None:
            return None
        preds.append(pred)
    return preds

