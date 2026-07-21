"""
Outlier Solver
Heuristics for single-pixel outlier tasks.
"""

from typing import List, Dict, Any, Optional, Tuple

Grid = List[List[int]]


def solve(task: Dict[str, Any]) -> Optional[List[Grid]]:
    train = task.get("train", [])
    test = task.get("test", [])
    if not train or not test:
        return None

    heuristics = [
        _remove_single_pixel_color_outliers,
        _keep_only_single_pixel_outliers,
    ]

    for fn in heuristics:
        if _fits_all_train(train, fn):
            preds = []
            for pair in test:
                inp = _raw_grid(pair.get("input"))
                if inp is None:
                    return None
                pred = fn(inp)
                if pred is None:
                    return None
                preds.append(pred)
            return preds
    return None


def _fits_all_train(train_pairs, fn) -> bool:
    for pair in train_pairs:
        inp = _raw_grid(pair.get("input"))
        out = _raw_grid(pair.get("output"))
        if inp is None or out is None:
            return False
        pred = fn(inp)
        if pred != out:
            return False
    return True


def _raw_grid(grid) -> Optional[Grid]:
    if grid is None:
        return None
    if hasattr(grid, "grid"):
        grid = grid.grid
    if not isinstance(grid, list):
        return None
    out = []
    for row in grid:
        out.append(list(row))
    return out


def _dims(grid: Grid) -> Tuple[int, int]:
    if not grid:
        return 0, 0
    return len(grid), len(grid[0]) if grid else 0


def _neighbors4(r, c, h, w):
    for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
        rr, cc = r + dr, c + dc
        if 0 <= rr < h and 0 <= cc < w:
            yield rr, cc


def _is_singleton(grid: Grid, r: int, c: int) -> bool:
    h, w = _dims(grid)
    color = grid[r][c]
    if color == 0:
        return False
    for rr, cc in _neighbors4(r, c, h, w):
        if grid[rr][cc] == color:
            return False
    return True


def _majority_nonself_neighbor_color(grid: Grid, r: int, c: int) -> int:
    h, w = _dims(grid)
    counts = {}
    for rr, cc in _neighbors4(r, c, h, w):
        color = grid[rr][cc]
        counts[color] = counts.get(color, 0) + 1
    if not counts:
        return 0
    return max(counts, key=counts.get)


def _remove_single_pixel_color_outliers(grid: Grid) -> Optional[Grid]:
    h, w = _dims(grid)
    out = [row[:] for row in grid]
    changed = False
    for r in range(h):
        for c in range(w):
            if _is_singleton(grid, r, c):
                out[r][c] = _majority_nonself_neighbor_color(grid, r, c)
                changed = True
    return out if changed else None


def _keep_only_single_pixel_outliers(grid: Grid) -> Optional[Grid]:
    h, w = _dims(grid)
    out = [[0] * w for _ in range(h)]
    found = False
    for r in range(h):
        for c in range(w):
            if _is_singleton(grid, r, c):
                out[r][c] = grid[r][c]
                found = True
    return out if found else None
