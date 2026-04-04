from typing import List, Tuple
from src.io import Grid


def grid_to_list(grid) -> List[List[int]]:
    """Convierte Grid objeto o lista de listas a lista de listas."""
    if hasattr(grid, 'grid'):
        return [row[:] for row in grid.grid]
    if isinstance(grid, list):
        return [row[:] for row in grid]
    return grid


def grid_size(grid) -> Tuple[int, int]:
    g = grid_to_list(grid)
    return len(g), len(g[0]) if g else 0


def make_grid(h: int, w: int, fill=0) -> Grid:
    return Grid(grid=[[fill] * w for _ in range(h)])
