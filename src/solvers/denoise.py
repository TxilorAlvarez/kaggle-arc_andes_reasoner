# src/solvers/denoise.py
from typing import Optional, List, Tuple, Dict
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


def _neighbors4(r: int, c: int, h: int, w: int):
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            yield nr, nc


def _component_cells(grid: List[List[int]], start_r: int, start_c: int, visited: List[List[bool]]) -> List[Tuple[int, int]]:
    h, w = len(grid), len(grid[0])
    color = grid[start_r][start_c]
    stack = [(start_r, start_c)]
    visited[start_r][start_c] = True
    comp = []

    while stack:
        r, c = stack.pop()
        comp.append((r, c))
        for nr, nc in _neighbors4(r, c, h, w):
            if not visited[nr][nc] and grid[nr][nc] == color:
                visited[nr][nc] = True
                stack.append((nr, nc))

    return comp


def _find_singleton_components(grid: List[List[int]], bg: int = 0) -> List[Tuple[int, int, int]]:
    """
    Devuelve lista de (r, c, color) para componentes de tamaño 1.
    """
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    out = []

    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] == bg:
                continue
            comp = _component_cells(grid, r, c, visited)
            if len(comp) == 1:
                rr, cc = comp[0]
                out.append((rr, cc, grid[rr][cc]))
    return out


def _majority_neighbor_color(grid: List[List[int]], r: int, c: int) -> Optional[int]:
    h, w = len(grid), len(grid[0])
    vals = [grid[nr][nc] for nr, nc in _neighbors4(r, c, h, w)]
    vals = [v for v in vals if v != grid[r][c]]
    if not vals:
        return None
    cnt = Counter(vals)
    return cnt.most_common(1)[0][0]


def solve_remove_single_pixel_noise(grid_input) -> Optional["Grid"]:
    """
    Solver estático:
    si existe exactamente un componente singleton no-cero y su vecindad sugiere
    un color dominante, lo recolorea.
    """
    grid = _to_raw(grid_input)
    singletons = _find_singleton_components(grid, bg=0)

    if len(singletons) != 1:
        return None

    r, c, color = singletons[0]
    new_color = _majority_neighbor_color(grid, r, c)
    if new_color is None or new_color == color:
        return None

    out = _copy_grid(grid)
    out[r][c] = new_color
    return _wrap(out)


def _infer_singleton_recolor_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    """
    Regla conservadora:
    todos los train tienen exactamente 1 singleton en input,
    y el output solo cambia ese pixel al color mayoritario de la vecindad.
    """
    for pair in train_pairs:
        inp = pair["input"]
        out = pair["output"]

        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None

        diffs = []
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] != out[r][c]:
                    diffs.append((r, c))

        if len(diffs) != 1:
            return None

        singletons = _find_singleton_components(inp, bg=0)
        if len(singletons) != 1:
            return None

        r, c, color = singletons[0]
        if diffs[0] != (r, c):
            return None

        maj = _majority_neighbor_color(inp, r, c)
        if maj is None:
            return None

        if out[r][c] != maj:
            return None

    return {"mode": "singleton_recolor"}


def solve_denoise_singleton_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico task-level:
    si todos los train muestran un solo pixel singleton recoloreado
    por contexto vecinal, aplica al test.
    """
    train_pairs = []
    for pair in task["train"]:
        train_pairs.append({
            "input": _to_raw(pair["input"]),
            "output": _to_raw(pair["output"]),
        })

    rule = _infer_singleton_recolor_rule(train_pairs)
    if rule is None:
        return None

    preds = []
    for pair in task["test"]:
        inp = _to_raw(pair["input"])
        singletons = _find_singleton_components(inp, bg=0)
        if len(singletons) != 1:
            return None

        r, c, color = singletons[0]
        maj = _majority_neighbor_color(inp, r, c)
        if maj is None:
            return None

        out = _copy_grid(inp)
        out[r][c] = maj
        preds.append(out)

    return preds