# src/dsl_search.py
"""
Fase 12: Typed DSL search.

Objetivo:
realizar búsqueda enumerativa ligera sobre operaciones tipadas
para capturar transformaciones object-centric y mask-centric.
"""

from typing import List, Dict, Any, Optional, Callable

from src.dsl_ops import DSL_OPS
from src.dsl_types import GRID, OBJECTS, OBJECT, BBOX, MASK


def _grid_to_raw(grid_input):
    return grid_input.grid if hasattr(grid_input, "grid") else grid_input


def _apply_program(program_ops, grid):
    """
    Ejecuta un pequeño programa sobre un grid.
    Cada paso es (op_name, callable)
    """
    env = {"input": grid}
    current = grid

    try:
        for step in program_ops:
            name = step["name"]
            fn = step["fn"]
            mode = step["mode"]

            if mode == "grid":
                current = fn(current)

            elif mode == "objects_from_grid":
                current = fn(grid)

            elif mode == "objects_to_object":
                current = fn(current)

            elif mode == "object_to_bbox":
                current = fn(current)

            elif mode == "grid_and_bbox":
                current = fn(grid, current)

            elif mode == "object_to_grid":
                current = fn(current)

            elif mode == "grid_to_mask":
                current = fn(grid)

            elif mode == "grid_and_mask":
                current = fn(grid, current)

            else:
                return None

            if current is None:
                return None

        return current
    except Exception:
        return None


def _candidate_programs():
    """
    Catálogo pequeño, seguro y de alto retorno.
    """
    op = {d.name: d for d in DSL_OPS}

    programs = [
        # extract_objects -> select_largest -> render_object
        [
            {"name": "extract_objects", "fn": op["extract_objects"].fn, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": op["select_largest"].fn, "mode": "objects_to_object"},
            {"name": "render_object", "fn": op["render_object"].fn, "mode": "object_to_grid"},
        ],
        # extract_objects -> select_smallest -> render_object
        [
            {"name": "extract_objects", "fn": op["extract_objects"].fn, "mode": "objects_from_grid"},
            {"name": "select_smallest", "fn": op["select_smallest"].fn, "mode": "objects_to_object"},
            {"name": "render_object", "fn": op["render_object"].fn, "mode": "object_to_grid"},
        ],
        # extract_objects -> select_unique_color -> render_object
        [
            {"name": "extract_objects", "fn": op["extract_objects"].fn, "mode": "objects_from_grid"},
            {"name": "select_unique_color", "fn": op["select_unique_color"].fn, "mode": "objects_to_object"},
            {"name": "render_object", "fn": op["render_object"].fn, "mode": "object_to_grid"},
        ],
        # extract_objects -> select_largest -> bbox -> crop_bbox
        [
            {"name": "extract_objects", "fn": op["extract_objects"].fn, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": op["select_largest"].fn, "mode": "objects_to_object"},
            {"name": "bbox_of_object", "fn": op["bbox_of_object"].fn, "mode": "object_to_bbox"},
            {"name": "crop_bbox", "fn": op["crop_bbox"].fn, "mode": "grid_and_bbox"},
        ],
        # extract_objects -> select_smallest -> bbox -> crop_bbox
        [
            {"name": "extract_objects", "fn": op["extract_objects"].fn, "mode": "objects_from_grid"},
            {"name": "select_smallest", "fn": op["select_smallest"].fn, "mode": "objects_to_object"},
            {"name": "bbox_of_object", "fn": op["bbox_of_object"].fn, "mode": "object_to_bbox"},
            {"name": "crop_bbox", "fn": op["crop_bbox"].fn, "mode": "grid_and_bbox"},
        ],
        # nonzero_mask -> crop_mask
        [
            {"name": "nonzero_mask", "fn": op["nonzero_mask"].fn, "mode": "grid_to_mask"},
            {"name": "crop_mask", "fn": op["crop_mask"].fn, "mode": "grid_and_mask"},
        ],
    ]

    return programs


def _program_name(program_ops) -> str:
    return " -> ".join(step["name"] for step in program_ops)


def infer_dsl_program(task: dict) -> Optional[Dict[str, Any]]:
    """
    Busca un programa DSL corto que explique todos los train pairs.
    """
    train_pairs = task["train"]
    programs = _candidate_programs()

    valid = []

    for program_ops in programs:
        ok = True

        for pair in train_pairs:
            inp = _grid_to_raw(pair["input"])
            out = _grid_to_raw(pair["output"])

            pred = _apply_program(program_ops, inp)
            if pred is None or pred != out:
                ok = False
                break

        if ok:
            valid.append({
                "name": _program_name(program_ops),
                "program_ops": program_ops,
                "cost": len(program_ops),
            })

    if not valid:
        return None

    valid.sort(key=lambda x: x["cost"])
    return valid[0]


def apply_dsl_program(program_info: Dict[str, Any], task: dict) -> Optional[List[List[List[int]]]]:
    if program_info is None:
        return None

    program_ops = program_info["program_ops"]
    preds = []

    for pair in task["test"]:
        inp = _grid_to_raw(pair["input"])
        pred = _apply_program(program_ops, inp)
        if pred is None:
            return None
        preds.append(pred)

    return preds


def solve_with_dsl(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico DSL-lite.
    """
    program = infer_dsl_program(task)
    if program is None:
        return None
    return apply_dsl_program(program, task)