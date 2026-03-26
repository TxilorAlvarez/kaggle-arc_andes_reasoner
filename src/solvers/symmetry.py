from src.io import Grid
from src.grid_ops import grid_to_list

def solve_mirror_h(grid: Grid) -> Grid:
    """Refleja la imagen horizontalmente (espejo izquierdo-derecho)."""
    g = grid_to_list(grid)
    return Grid(grid=[row[::-1] for row in g])

def solve_mirror_v(grid: Grid) -> Grid:
    """Refleja la imagen verticalmente (espejo arriba-abajo)."""
    g = grid_to_list(grid)
    return Grid(grid=g[::-1])