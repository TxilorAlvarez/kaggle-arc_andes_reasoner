# src/solvers/line_projection.py
from typing import Optional, List, Dict, Tuple, Set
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


def _copy_grid(grid):
    return [row[:] for row in grid]


def _nonzero_colors(grid: List[List[int]]) -> Set[int]:
    return set(v for row in grid for v in row if v != 0)


def _rows_with_color(grid: List[List[int]], color: int) -> Set[int]:
    return {r for r, row in enumerate(grid) if color in row}


def _cols_with_color(grid: List[List[int]], color: int) -> Set[int]:
    h, w = len(grid), len(grid[0])
    cols = set()
    for c in range(w):
        for r in range(h):
            if grid[r][c] == color:
                cols.add(c)
                break
    return cols


def _make_zero_grid(h: int, w: int) -> List[List[int]]:
    return [[0 for _ in range(w)] for _ in range(h)]


def _project_intersection(grid: List[List[int]], color: int) -> List[List[int]]:
    """
    Output: marca con `color` las intersecciones entre
    filas y columnas que contienen ese color en input.
    """
    h, w = len(grid), len(grid[0])
    rows = _rows_with_color(grid, color)
    cols = _cols_with_color(grid, color)

    out = _make_zero_grid(h, w)
    for r in rows:
        for c in cols:
            out[r][c] = color
    return out


def _project_full_lines(grid: List[List[int]], color: int) -> List[List[int]]:
    """
    Output: rellena filas y columnas completas asociadas al color.
    """
    h, w = len(grid), len(grid[0])
    rows = _rows_with_color(grid, color)
    cols = _cols_with_color(grid, color)

    out = _make_zero_grid(h, w)

    for r in rows:
        for c in range(w):
            out[r][c] = color

    for c in cols:
        for r in range(h):
            out[r][c] = color

    return out


def solve_line_projection_static(grid_input) -> Optional["Grid"]:
    """
    Solver estático conservador:
    si existe exactamente un color no-cero,
    proyecta intersecciones fila-columna.
    """
    grid = _to_raw(grid_input)
    colors = list(_nonzero_colors(grid))

    if len(colors) != 1:
        return None

    color = colors[0]
    out = _project_intersection(grid, color)

    if out == grid:
        return None

    return _wrap(out)


def _infer_projection_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    """
    Intenta inferir una de dos reglas:
    - intersection
    - full_lines

    Requiere consistencia total en train.
    """
    inferred_mode = None
    inferred_color = None

    for pair in train_pairs:
        inp = pair["input"]
        out = pair["output"]

        colors = list(_nonzero_colors(inp))
        if len(colors) != 1:
            return None

        color = colors[0]
        pred_inter = _project_intersection(inp, color)
        pred_full = _project_full_lines(inp, color)

        mode = None
        if pred_inter == out:
            mode = "intersection"
        elif pred_full == out:
            mode = "full_lines"
        else:
            return None

        if inferred_mode is None:
            inferred_mode = mode
        elif inferred_mode != mode:
            return None

        if inferred_color is None:
            inferred_color = color
        elif inferred_color != color:
            return None

    return {
        "mode": inferred_mode,
        "color": inferred_color,
    }


def solve_line_projection_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico:
    aprende si el output es una proyección de intersecciones
    o de líneas completas según filas/columnas activadas por color.
    """
    train_pairs = []
    for pair in task["train"]:
        train_pairs.append({
            "input": _to_raw(pair["input"]),
            "output": _to_raw(pair["output"]),
        })

    rule = _infer_projection_rule(train_pairs)
    if rule is None:
        return None

    mode = rule["mode"]
    color = rule["color"]

    preds = []
    for pair in task["test"]:
        inp = _to_raw(pair["input"])
        colors = list(_nonzero_colors(inp))
        if len(colors) != 1 or colors[0] != color:
            return None

        if mode == "intersection":
            preds.append(_project_intersection(inp, color))
        elif mode == "full_lines":
            preds.append(_project_full_lines(inp, color))
        else:
            return None

    return preds