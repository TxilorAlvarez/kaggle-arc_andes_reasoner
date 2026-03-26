from src.io import Grid
from src.grid_ops import grid_to_list

def identity_solver(grid: Grid) -> Grid:
    """Predicción trivial: copia el input."""
    return Grid(grid=grid_to_list(grid))