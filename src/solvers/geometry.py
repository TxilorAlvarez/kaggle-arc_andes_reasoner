from src.io import Grid
from src.grid_ops import grid_to_list

def solve_rotate_90(grid: Grid) -> Grid:
    """Rota la grilla 90 grados a la derecha."""
    g = grid_to_list(grid)
    # Transponer y revertir filas
    return Grid(grid=[list(row) for row in zip(*g[::-1])])

def solve_rotate_180(grid: Grid) -> Grid:
    """Rota la grilla 180 grados (de cabeza)."""
    g = grid_to_list(grid)
    return Grid(grid=[row[::-1] for row in g[::-1]])

def solve_rotate_270(grid: Grid) -> Grid:
    """Rota la grilla 270 grados a la derecha (o 90 a la izquierda)."""
    g = grid_to_list(grid)
    return Grid(grid=[list(row) for row in zip(*g)][::-1])

def solve_scale_2x(grid: Grid) -> Grid:
    """Hace un 'Zoom In' de 2x. Cada píxel se convierte en un bloque de 2x2."""
    g = grid_to_list(grid)
    out = []
    for row in g:
        new_row = []
        for val in row:
            new_row.extend([val, val])  # Duplica en horizontal
        out.append(new_row)            # Duplica en vertical (línea 1)
        out.append(list(new_row))      # Duplica en vertical (línea 2)
    return Grid(grid=out)