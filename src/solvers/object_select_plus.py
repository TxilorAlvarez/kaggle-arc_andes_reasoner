# src/solvers/object_select_plus.py
from typing import Optional, List, Dict, Tuple
from collections import Counter

try:
    from src.io import Grid
except Exception:
    Grid = None


def _to_raw(grid_input):
    return grid_input.grid if hasattr(grid_input, "grid") else grid_input


def _wrap(grid):
    if Grid is not None:
        return Grid(grid=grid)
    return grid


def _make_zero_grid(h: int, w: int) -> List[List[int]]:
    return [[0 for _ in range(w)] for _ in range(h)]


def _extract_objects(grid: List[List[int]], bg: int = 0) -> List[Dict]:
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    objects = []

    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] == bg:
                continue

            color = grid[r][c]
            stack = [(r, c)]
            visited[r][c] = True
            cells = []

            while stack:
                cr, cc = stack.pop()
                cells.append((cr, cc))
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if not visited[nr][nc] and grid[nr][nc] == color:
                            visited[nr][nc] = True
                            stack.append((nr, nc))

            rs = [rr for rr, _ in cells]
            cs = [cc for _, cc in cells]
            r1, r2 = min(rs), max(rs)
            c1, c2 = min(cs), max(cs)

            obj = {
                "color": color,
                "cells": cells,
                "size": len(cells),
                "bbox": (r1, c1, r2, c2),
                "top": r1,
                "bottom": r2,
                "left": c1,
                "right": c2,
            }
            objects.append(obj)

    return objects


def _render_object_cropped(obj: Dict) -> List[List[int]]:
    r1, c1, r2, c2 = obj["bbox"]
    h = r2 - r1 + 1
    w = c2 - c1 + 1
    out = _make_zero_grid(h, w)

    for r, c in obj["cells"]:
        out[r - r1][c - c1] = obj["color"]

    return out


def _select_object(objects: List[Dict], mode: str) -> Optional[Dict]:
    if not objects:
        return None

    if mode == "largest":
        return max(objects, key=lambda o: o["size"])

    if mode == "smallest":
        return min(objects, key=lambda o: o["size"])

    if mode == "topmost":
        return min(objects, key=lambda o: (o["top"], o["left"]))

    if mode == "bottommost":
        return max(objects, key=lambda o: (o["bottom"], -o["left"]))

    if mode == "leftmost":
        return min(objects, key=lambda o: (o["left"], o["top"]))

    if mode == "rightmost":
        return max(objects, key=lambda o: (o["right"], -o["top"]))

    if mode == "unique_color":
        counts = Counter(obj["color"] for obj in objects)
        uniques = [obj for obj in objects if counts[obj["color"]] == 1]
        if len(uniques) != 1:
            return None
        return uniques[0]

    return None


def solve_smallest_object(grid_input) -> Optional["Grid"]:
    grid = _to_raw(grid_input)
    objects = _extract_objects(grid)
    if len(objects) < 1:
        return None

    obj = _select_object(objects, "smallest")
    if obj is None:
        return None

    return _wrap(_render_object_cropped(obj))


def solve_unique_color_object(grid_input) -> Optional["Grid"]:
    grid = _to_raw(grid_input)
    objects = _extract_objects(grid)
    if len(objects) < 1:
        return None

    obj = _select_object(objects, "unique_color")
    if obj is None:
        return None

    return _wrap(_render_object_cropped(obj))


def solve_topmost_object(grid_input) -> Optional["Grid"]:
    grid = _to_raw(grid_input)
    objects = _extract_objects(grid)
    if len(objects) < 1:
        return None

    obj = _select_object(objects, "topmost")
    if obj is None:
        return None

    return _wrap(_render_object_cropped(obj))


def _infer_object_select_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    modes = [
        "largest",
        "smallest",
        "topmost",
        "bottommost",
        "leftmost",
        "rightmost",
        "unique_color",
    ]

    valid_modes = []

    for mode in modes:
        ok = True
        for pair in train_pairs:
            inp = pair["input"]
            out = pair["output"]
            objects = _extract_objects(inp)

            obj = _select_object(objects, mode)
            if obj is None:
                ok = False
                break

            pred = _render_object_cropped(obj)
            if pred != out:
                ok = False
                break

        if ok:
            valid_modes.append(mode)

    if not valid_modes:
        return None

    # Preferencias razonables
    preferred_order = [
        "unique_color",
        "smallest",
        "largest",
        "topmost",
        "leftmost",
        "bottommost",
        "rightmost",
    ]

    for mode in preferred_order:
        if mode in valid_modes:
            return {"mode": mode}

    return {"mode": valid_modes[0]}


def solve_object_select_plus_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico:
    aprende si el output corresponde a seleccionar un objeto por criterio:
    largest/smallest/topmost/leftmost/unique_color/etc.
    """
    train_pairs = []
    for pair in task["train"]:
        train_pairs.append({
            "input": _to_raw(pair["input"]),
            "output": _to_raw(pair["output"]),
        })

    rule = _infer_object_select_rule(train_pairs)
    if rule is None:
        return None

    mode = rule["mode"]
    preds = []

    for pair in task["test"]:
        inp = _to_raw(pair["input"])
        objects = _extract_objects(inp)
        obj = _select_object(objects, mode)
        if obj is None:
            return None
        preds.append(_render_object_cropped(obj))

    return preds