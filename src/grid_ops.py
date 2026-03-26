from typing import List, Tuple
from src.io import Grid

def grid_to_list(grid: Grid) -> List[List[int]]:
    return [row[:] for row in grid.grid]

def grid_size(grid: Grid) -> Tuple[int, int]:
    g = grid.grid
    return len(g), len(g[0]) if g else 0

def make_grid(h: int, w: int, fill=0) -> Grid:
    return Grid(grid=[[fill] * w for _ in range(h)])