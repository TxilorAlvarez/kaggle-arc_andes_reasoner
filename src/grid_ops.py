from typing import Any, List, Tuple
from src.io import Grid


def grid_to_list(grid: Any) -> List[List[int]]:
    """
    Convierte distintos formatos de grilla a lista de listas de enteros.

    Soporta:
    - objetos Grid con atributo `.grid`
    - objetos con `.tolist()`
    - listas/tuplas de listas/tuplas

    Si no puede convertir, retorna [].
    """
    if grid is None:
        return []

    if hasattr(grid, "grid"):
        grid = grid.grid
    elif hasattr(grid, "tolist"):
        grid = grid.tolist()

    if not isinstance(grid, (list, tuple)):
        return []

    out: List[List[int]] = []
    for row in grid:
        if not isinstance(row, (list, tuple)):
            return []
        try:
            out.append([int(x) for x in row])
        except Exception:
            return []
    return out


def grid_size(grid: Any) -> Tuple[int, int]:
    """
    Retorna (alto, ancho) de la grilla.
    Si la grilla es inválida o vacía, retorna (0, 0).
    """
    g = grid_to_list(grid)
    if not g:
        return 0, 0
    if not g[0]:
        return len(g), 0
    return len(g), len(g[0])


def make_grid(h: int, w: int, fill: int = 0) -> Grid:
    """
    Construye un objeto Grid de tamaño h x w relleno con `fill`.
    """
    h = max(0, int(h))
    w = max(0, int(w))
    fill = int(fill)
    return Grid(grid=[[fill] * w for _ in range(h)])