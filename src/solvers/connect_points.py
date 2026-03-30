# src/solvers/connect_points.py
from typing import Optional, List, Tuple, Dict
from collections import defaultdict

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


def _collect_points_by_color(grid: List[List[int]]) -> Dict[int, List[Tuple[int, int]]]:
    pts = defaultdict(list)
    h, w = len(grid), len(grid[0])
    for r in range(h):
        for c in range(w):
            v = grid[r][c]
            if v != 0:
                pts[v].append((r, c))
    return dict(pts)


def _draw_line(grid: List[List[int]], p1: Tuple[int, int], p2: Tuple[int, int], color: int) -> bool:
    """
    Dibuja solo si p1 y p2 están alineados horizontal, vertical o diagonal 45°.
    """
    r1, c1 = p1
    r2, c2 = p2

    dr = r2 - r1
    dc = c2 - c1

    changed = False

    if r1 == r2:
        # horizontal
        for c in range(min(c1, c2), max(c1, c2) + 1):
            if grid[r1][c] != color:
                grid[r1][c] = color
                changed = True
        return changed

    if c1 == c2:
        # vertical
        for r in range(min(r1, r2), max(r1, r2) + 1):
            if grid[r][c1] != color:
                grid[r][c1] = color
                changed = True
        return changed

    if abs(dr) == abs(dc):
        # diagonal 45°
        step_r = 1 if dr > 0 else -1
        step_c = 1 if dc > 0 else -1
        r, c = r1, c1
        while True:
            if grid[r][c] != color:
                grid[r][c] = color
                changed = True
            if (r, c) == (r2, c2):
                break
            r += step_r
            c += step_c
        return changed

    return False


def solve_connect_same_color_pairs(grid_input) -> Optional["Grid"]:
    """
    Solver estático conservador:
    si existe exactamente un color con exactamente 2 puntos,
    y están alineados H/V/diag, los conecta.
    """
    grid = _to_raw(grid_input)
    pts_by_color = _collect_points_by_color(grid)

    candidates = [(color, pts) for color, pts in pts_by_color.items() if len(pts) == 2]
    if len(candidates) != 1:
        return None

    color, pts = candidates[0]
    out = _copy_grid(grid)

    changed = _draw_line(out, pts[0], pts[1], color)
    if not changed:
        return None

    return _wrap(out)


def _infer_connect_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    """
    Regla conservadora:
    en todos los train existe exactamente un color con 2 puntos en input,
    y el output equivale a conectarlos con línea del mismo color.
    """
    inferred_mode = None  # "same_color_pairs"

    for pair in train_pairs:
        inp = pair["input"]
        out = pair["output"]

        pts_by_color = _collect_points_by_color(inp)
        candidates = [(color, pts) for color, pts in pts_by_color.items() if len(pts) == 2]

        if len(candidates) != 1:
            return None

        color, pts = candidates[0]
        pred = _copy_grid(inp)
        changed = _draw_line(pred, pts[0], pts[1], color)
        if not changed:
            return None

        if pred != out:
            return None

        if inferred_mode is None:
            inferred_mode = "same_color_pairs"
        elif inferred_mode != "same_color_pairs":
            return None

    return {"mode": inferred_mode}


def solve_connect_aligned_points(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico:
    aprende la regla de conectar dos puntos del mismo color si esa transformación
    explica todos los train.
    """
    train_pairs = []
    for pair in task["train"]:
        train_pairs.append({
            "input": _to_raw(pair["input"]),
            "output": _to_raw(pair["output"]),
        })

    rule = _infer_connect_rule(train_pairs)
    if rule is None:
        return None

    preds = []
    for pair in task["test"]:
        inp = _to_raw(pair["input"])
        pts_by_color = _collect_points_by_color(inp)
        candidates = [(color, pts) for color, pts in pts_by_color.items() if len(pts) == 2]

        if len(candidates) != 1:
            return None

        color, pts = candidates[0]
        out = _copy_grid(inp)
        changed = _draw_line(out, pts[0], pts[1], color)
        if not changed:
            return None

        preds.append(out)

    return preds