# src/solvers/color_rules.py

from typing import List, Optional
from src.io import Grid
from src.grid_ops import grid_to_list, grid_size


def infer_color_mapping(train_examples: List[dict]) -> Optional[dict]:
    """Deduce si hay un mapeo de colores exacto entre input y output en el train."""
    mapping = {}

    for ex in train_examples:
        inp = grid_to_list(ex['input'])
        out = grid_to_list(ex['output'])

        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None

        for r in range(len(inp)):
            for c in range(len(inp[0])):
                in_color = inp[r][c]
                out_color = out[r][c]

                if in_color not in mapping:
                    mapping[in_color] = out_color
                elif mapping[in_color] != out_color:
                    return None

    return mapping


def apply_color_mapping(grid: Grid, mapping: dict) -> Grid:
    """Aplica el diccionario de colores aprendido a una nueva grilla."""
    g = grid_to_list(grid)
    out = []
    for row in g:
        out_row = [mapping.get(val, val) for val in row]
        out.append(out_row)
    return Grid(grid=out)


def solve_by_color_mapping(task: dict) -> Optional[List[List[List[int]]]]:
    """Solver a nivel de tarea: Aprende del train y resuelve el test."""
    mapping = infer_color_mapping(task['train'])

    if mapping is None:
        return None

    predictions = []
    for test_input in task['test']:
        pred_grid = apply_color_mapping(test_input, mapping)
        predictions.append(grid_to_list(pred_grid))

    return predictions


def solve_color_permutation_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Aprende permutación arbitraria de colores del train.
    Más general que color_mapping: permite ciclos (A→B→C→A).
    Usa grid_to_list() para manejar tanto Grid como listas crudas.
    """
    train = task['train']

    # Construir mapeo desde TODOS los train pairs
    mapping = {}
    for pair in train:
        inp = grid_to_list(pair['input'])
        out = grid_to_list(pair['output'])

        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None

        for r in range(len(inp)):
            for c in range(len(inp[0])):
                ic, oc = inp[r][c], out[r][c]
                if ic in mapping:
                    if mapping[ic] != oc:
                        return None
                else:
                    mapping[ic] = oc

    if not mapping:
        return None

    # Verificar contra train completo (doble check)
    for pair in train:
        inp = grid_to_list(pair['input'])
        out = grid_to_list(pair['output'])
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if mapping.get(inp[r][c], inp[r][c]) != out[r][c]:
                    return None

    # Aplicar al test
    results = []
    for test_pair in task['test']:
        test_inp = grid_to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
        result = []
        for r in range(len(test_inp)):
            row = []
            for c in range(len(test_inp[0])):
                color = test_inp[r][c]
                row.append(mapping.get(color, color))
            result.append(row)
        results.append(result)

    return results