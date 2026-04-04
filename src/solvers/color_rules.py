from typing import List, Optional, Dict, Any
from src.io import Grid
from src.grid_ops import grid_to_list


def infer_color_mapping(train_examples: List[dict]) -> Optional[dict]:
    mapping = {}

    for ex in train_examples:
        inp = grid_to_list(ex["input"])
        out = grid_to_list(ex["output"])

        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None

        for r in range(len(inp)):
            for c in range(len(inp[0])):
                ic = inp[r][c]
                oc = out[r][c]

                if ic not in mapping:
                    mapping[ic] = oc
                elif mapping[ic] != oc:
                    return None

    return mapping if mapping else None


def apply_color_mapping_grid(grid, mapping: dict) -> List[List[int]]:
    g = grid_to_list(grid)
    return [[mapping.get(v, v) for v in row] for row in g]


def solve_by_color_mapping(task: dict) -> Optional[Dict[str, Any]]:
    mapping = infer_color_mapping(task["train"])
    if mapping is None:
        return None

    train_predictions = []
    for ex in task["train"]:
        pred = apply_color_mapping_grid(ex["input"], mapping)
        if pred != grid_to_list(ex["output"]):
            return None
        train_predictions.append(pred)

    test_predictions = []
    for ex in task["test"]:
        inp = ex["input"] if isinstance(ex, dict) else ex
        pred = apply_color_mapping_grid(inp, mapping)
        test_predictions.append(pred)

    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "solver_mode": "color_mapping_exact",
    }


def solve_color_permutation_task(task: dict) -> Optional[Dict[str, Any]]:
    mapping = infer_color_mapping(task["train"])
    if mapping is None:
        return None

    train_predictions = []
    for ex in task["train"]:
        pred = apply_color_mapping_grid(ex["input"], mapping)
        if pred != grid_to_list(ex["output"]):
            return None
        train_predictions.append(pred)

    test_predictions = []
    for ex in task["test"]:
        inp = ex["input"] if isinstance(ex, dict) else ex
        pred = apply_color_mapping_grid(inp, mapping)
        test_predictions.append(pred)

    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "solver_mode": "color_permutation",
    }