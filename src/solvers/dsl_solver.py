from typing import Optional, Dict, Any

from src.dsl.search import infer_dsl_program, apply_dsl_program
from src.grid_ops import grid_to_list


def solve_dsl_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Solver DSL estricto:
    solo devuelve solución si un programa explica perfectamente todos los train pairs.
    """
    try:
        program = infer_dsl_program(task)
        if program is None:
            return None

        preds = apply_dsl_program(program, task)
        if preds is None or not isinstance(preds, dict):
            return None

        train_predictions = preds.get("train_predictions")
        test_predictions = preds.get("test_predictions")

        if not isinstance(train_predictions, list) or not isinstance(test_predictions, list):
            return None

        if len(train_predictions) != len(task["train"]):
            return None

        # validación exacta sobre train
        for pred, ex in zip(train_predictions, task["train"]):
            gt = grid_to_list(ex["output"])
            if pred != gt:
                return None

        if len(test_predictions) != len(task["test"]):
            return None

        return {
            "train_predictions": train_predictions,
            "test_predictions": test_predictions,
            "program_name": program.get("name"),
            "cost": program.get("cost"),
            "n_steps": len(program.get("program_ops", [])),
        }

    except Exception:
        return None


def inspect_dsl_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Inspección ligera de programa DSL inferido.
    """
    try:
        program = infer_dsl_program(task)
        if program is None:
            return None

        return {
            "program_name": program.get("name"),
            "cost": program.get("cost"),
            "n_steps": len(program.get("program_ops", [])),
        }

    except Exception:
        return None