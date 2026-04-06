"""
src/solvers/graph_translation_solver.py

Graph-based object translation solver.
Fase 16 – Relational Solver v1.
"""

from typing import Dict, Any, Optional, List
from src.object_graph import (
    build_object_graph,
    detect_object_translations,
)


Grid = List[List[int]]


def _apply_translation_to_grid(
    grid: Grid,
    translations: List[Dict[str, Any]]
) -> Optional[Grid]:

    h = len(grid)
    w = len(grid[0]) if h else 0

    out = [[0 for _ in range(w)] for _ in range(h)]

    graph = build_object_graph(grid)

    for t in translations:
        obj = graph["objects"][t["id_in"]]
        dx = int(round(t["dx"]))
        dy = int(round(t["dy"]))

        for r, c in obj["cells"]:
            nr = r + dx
            nc = c + dy

            if 0 <= nr < h and 0 <= nc < w:
                out[nr][nc] = obj["color"]
            else:
                return None

    return out


def solve_object_translation_graph(task: dict) -> Optional[Dict[str, Any]]:
    """
    Detecta traslación consistente en train.
    Si existe, la aplica al test.
    """

    train_pairs = task.get("train", [])
    test_pairs = task.get("test", [])

    if not train_pairs or not test_pairs:
        return None

    translations_all = []

    # Detect translation pattern in train
    for pair in train_pairs:
        inp = pair["input"]
        out = pair["output"]

        graph_in = build_object_graph(inp)
        graph_out = build_object_graph(out)

        translations = detect_object_translations(graph_in, graph_out)

        if not translations:
            return None

        translations_all.append(translations)

    # Check consistency across train examples
    first = translations_all[0]

    for other in translations_all[1:]:
        if len(other) != len(first):
            return None

        for t1, t2 in zip(first, other):
            if round(t1["dx"]) != round(t2["dx"]) or round(t1["dy"]) != round(t2["dy"]):
                return None

    # Apply to test
    test_predictions = []

    for pair in test_pairs:
        inp = pair["input"]
        pred = _apply_translation_to_grid(inp, first)
        if pred is None:
            return None
        test_predictions.append(pred)

    train_predictions = []

    for pair in train_pairs:
        inp = pair["input"]
        pred = _apply_translation_to_grid(inp, first)
        if pred is None:
            return None
        train_predictions.append(pred)

    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
    }