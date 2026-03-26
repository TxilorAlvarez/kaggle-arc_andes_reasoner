from src.io import Grid
from src.grid_ops import grid_to_list

def solve_tile_2x2(grid: Grid) -> Grid:
    """Repite la grilla 2 veces en horizontal y 2 en vertical."""
    g = grid_to_list(grid)
    out = []
    for row in g:
        out.append(row + row)
    return Grid(grid=out + out)

def solve_tile_3x3(grid: Grid) -> Grid:
    """Repite la grilla 3 veces en horizontal y 3 en vertical."""
    g = grid_to_list(grid)
    out = []
    for row in g:
        out.append(row + row + row)
    return Grid(grid=out + out + out)