# src/solvers/object_select.py
"""
Fase 9: Object-centric selection solvers.

Familia de alto valor en ARC:
- seleccionar objeto más pequeño / más grande
- objeto más arriba / abajo / izquierda / derecha
- objeto de color único
- objeto que toca borde / no toca borde

Todos estos son solvers ESTÁTICOS (Grid -> Grid).
Se pueden componer con crop / mirror / rotate / recolor / etc.
"""

from typing import Optional, List, Dict, Any
from src.io import Grid
from src.grid_ops import grid_to_list


# ============================================================
# HELPERS INTERNOS
# ============================================================

def _to_list(x):
    """Convierte Grid o lista cruda a list-of-lists."""
    return grid_to_list(x)


def _bbox_of_cells(cells: List[tuple]) -> tuple:
    """Retorna bounding box (min_r, min_c, max_r, max_c) de una lista de celdas."""
    rows = [r for r, c in cells]
    cols = [c for r, c in cells]
    return min(rows), min(cols), max(rows), max(cols)


def _crop_bbox(grid: List[List[int]], bbox: tuple) -> List[List[int]]:
    """Recorta una grid al bounding box dado."""
    min_r, min_c, max_r, max_c = bbox
    return [row[min_c:max_c + 1] for row in grid[min_r:max_r + 1]]


def _touches_border(cells: List[tuple], h: int, w: int) -> bool:
    """Indica si un objeto toca alguno de los bordes de la grid."""
    for r, c in cells:
        if r == 0 or r == h - 1 or c == 0 or c == w - 1:
            return True
    return False


def _connected_components(grid: List[List[int]], background: int = 0) -> List[Dict[str, Any]]:
    """
    Encuentra componentes conexos 4-neighbor ignorando background.
    Retorna lista de dicts con metadata del objeto.
    """
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    objects = []

    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] == background:
                continue

            color = grid[r][c]
            stack = [(r, c)]
            visited[r][c] = True
            cells = []

            while stack:
                cr, cc = stack.pop()
                cells.append((cr, cc))

                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if not visited[nr][nc] and grid[nr][nc] == color:
                            visited[nr][nc] = True
                            stack.append((nr, nc))

            bbox = _bbox_of_cells(cells)
            min_r, min_c, max_r, max_c = bbox
            obj = {
                "cells": cells,
                "color": color,
                "area": len(cells),
                "bbox": bbox,
                "height": max_r - min_r + 1,
                "width": max_c - min_c + 1,
                "touches_border": _touches_border(cells, h, w),
                "top": min_r,
                "bottom": max_r,
                "left": min_c,
                "right": max_c,
            }
            objects.append(obj)

    return objects


def _extract_object_as_grid(grid: List[List[int]], obj: Dict[str, Any]) -> List[List[int]]:
    """
    Extrae objeto recortado a su bounding box, preservando shape interna
    y poniendo 0 en celdas vacías dentro del bbox.
    """
    min_r, min_c, max_r, max_c = obj["bbox"]
    h = max_r - min_r + 1
    w = max_c - min_c + 1
    out = [[0 for _ in range(w)] for _ in range(h)]

    for r, c in obj["cells"]:
        out[r - min_r][c - min_c] = grid[r][c]

    return out


def _select_unique_by(objects: List[Dict[str, Any]], key: str, reverse: bool = False) -> Optional[Dict[str, Any]]:
    """
    Selecciona objeto con valor único mínimo/máximo según key.
    Si hay empate en el extremo, retorna None.
    """
    if not objects:
        return None

    values = [obj[key] for obj in objects]
    target = max(values) if reverse else min(values)

    winners = [obj for obj in objects if obj[key] == target]
    if len(winners) != 1:
        return None
    return winners[0]


def _select_unique_color_object(objects: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Selecciona el único objeto cuyo color aparece una sola vez entre objetos.
    """
    if not objects:
        return None

    color_counts = {}
    for obj in objects:
        color_counts[obj["color"]] = color_counts.get(obj["color"], 0) + 1

    unique_color_objs = [obj for obj in objects if color_counts[obj["color"]] == 1]
    if len(unique_color_objs) != 1:
        return None

    return unique_color_objs[0]


def _solve_by_selected_object(grid_input, selector_fn) -> Optional[Grid]:
    """
    Helper genérico:
    - parsea objetos
    - selecciona uno
    - lo extrae como grid recortada
    """
    g = _to_list(grid_input)
    objects = _connected_components(g, background=0)

    if not objects:
        return None

    selected = selector_fn(objects)
    if selected is None:
        return None

    return Grid(grid=_extract_object_as_grid(g, selected))


# ============================================================
# SOLVERS ESTÁTICOS (Grid -> Grid)
# ============================================================

def solve_smallest_object(grid_input) -> Optional[Grid]:
    """Extrae el objeto de menor área, si es único."""
    return _solve_by_selected_object(
        grid_input,
        lambda objects: _select_unique_by(objects, "area", reverse=False)
    )


def solve_topmost_object(grid_input) -> Optional[Grid]:
    """Extrae el objeto cuyo bbox empieza más arriba, si es único."""
    return _solve_by_selected_object(
        grid_input,
        lambda objects: _select_unique_by(objects, "top", reverse=False)
    )


def solve_bottommost_object(grid_input) -> Optional[Grid]:
    """Extrae el objeto cuyo bbox termina más abajo, si es único."""
    return _solve_by_selected_object(
        grid_input,
        lambda objects: _select_unique_by(objects, "bottom", reverse=True)
    )


def solve_leftmost_object(grid_input) -> Optional[Grid]:
    """Extrae el objeto más a la izquierda, si es único."""
    return _solve_by_selected_object(
        grid_input,
        lambda objects: _select_unique_by(objects, "left", reverse=False)
    )


def solve_rightmost_object(grid_input) -> Optional[Grid]:
    """Extrae el objeto más a la derecha, si es único."""
    return _solve_by_selected_object(
        grid_input,
        lambda objects: _select_unique_by(objects, "right", reverse=True)
    )


def solve_unique_color_object(grid_input) -> Optional[Grid]:
    """Extrae el objeto cuyo color es único entre todos los objetos."""
    return _solve_by_selected_object(
        grid_input,
        _select_unique_color_object
    )


def solve_object_touching_border(grid_input) -> Optional[Grid]:
    """Extrae el único objeto que toca borde, si existe exactamente uno."""
    return _solve_by_selected_object(
        grid_input,
        lambda objects: (
            [obj for obj in objects if obj["touches_border"]][0]
            if len([obj for obj in objects if obj["touches_border"]]) == 1
            else None
        )
    )


def solve_object_not_touching_border(grid_input) -> Optional[Grid]:
    """Extrae el único objeto que NO toca borde, si existe exactamente uno."""
    return _solve_by_selected_object(
        grid_input,
        lambda objects: (
            [obj for obj in objects if not obj["touches_border"]][0]
            if len([obj for obj in objects if not obj["touches_border"]]) == 1
            else None
        )
    )