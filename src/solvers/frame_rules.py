# src/solvers/frame_rules.py
"""
Fase 10: Frame / Border / Interior family.

Familias frecuentes en ARC:
- detectar marcos rectangulares huecos
- extraer interior de frame
- extraer solo frame
- rellenar interior con color del borde
- seleccionar frame dominante

Incluye:
- solvers estáticos (Grid -> Grid)
- solvers dinámicos (task-level)
"""

from typing import Optional, List, Tuple, Dict, Any
from src.io import Grid
from src.grid_ops import grid_to_list


# ============================================================
# HELPERS INTERNOS
# ============================================================

def _to_list(x):
    """Convierte Grid o lista cruda a list-of-lists."""
    return grid_to_list(x)


def _find_rectangular_frames(grid: List[List[int]]) -> List[Dict[str, Any]]:
    """
    Busca marcos rectangulares huecos de un color uniforme.
    Un frame rectangular cumple:
    - borde del rectángulo = mismo color != 0
    - interior puede ser cualquier cosa
    Retorna lista con metadata.
    """
    h, w = len(grid), len(grid[0])
    frames = []

    for r1 in range(h):
        for c1 in range(w):
            color = grid[r1][c1]
            if color == 0:
                continue

            for r2 in range(r1 + 2, h):       # mínimo altura 3
                for c2 in range(c1 + 2, w):   # mínimo ancho 3
                    # Verificar borde rectangular
                    ok = True

                    # top / bottom
                    for c in range(c1, c2 + 1):
                        if grid[r1][c] != color or grid[r2][c] != color:
                            ok = False
                            break
                    if not ok:
                        continue

                    # left / right
                    for r in range(r1, r2 + 1):
                        if grid[r][c1] != color or grid[r][c2] != color:
                            ok = False
                            break
                    if not ok:
                        continue

                    area = (r2 - r1 + 1) * (c2 - c1 + 1)
                    perimeter_cells = 2 * ((r2 - r1 + 1) + (c2 - c1 + 1)) - 4
                    frames.append({
                        "bbox": (r1, c1, r2, c2),
                        "color": color,
                        "area": area,
                        "perimeter_cells": perimeter_cells,
                        "height": r2 - r1 + 1,
                        "width": c2 - c1 + 1,
                    })

    # Filtrar frames dominados: quedarse con máximos por área y evitar duplicados exactos
    unique = {}
    for fr in frames:
        key = (fr["bbox"], fr["color"])
        unique[key] = fr
    frames = list(unique.values())

    return frames


def _largest_frame(grid: List[List[int]]) -> Optional[Dict[str, Any]]:
    """Retorna el frame de mayor área, si existe."""
    frames = _find_rectangular_frames(grid)
    if not frames:
        return None
    frames.sort(key=lambda x: (x["area"], x["perimeter_cells"]), reverse=True)
    return frames[0]


def _extract_frame_only(grid: List[List[int]], frame: Dict[str, Any]) -> List[List[int]]:
    """Retorna grid del mismo tamaño bbox del frame con solo el borde."""
    r1, c1, r2, c2 = frame["bbox"]
    color = frame["color"]
    h = r2 - r1 + 1
    w = c2 - c1 + 1
    out = [[0 for _ in range(w)] for _ in range(h)]

    for c in range(w):
        out[0][c] = color
        out[h - 1][c] = color
    for r in range(h):
        out[r][0] = color
        out[r][w - 1] = color

    return out


def _extract_frame_interior(grid: List[List[int]], frame: Dict[str, Any]) -> Optional[List[List[int]]]:
    """Extrae interior del frame, sin borde."""
    r1, c1, r2, c2 = frame["bbox"]
    if r2 - r1 < 2 or c2 - c1 < 2:
        return None
    return [row[c1 + 1:c2] for row in grid[r1 + 1:r2]]


def _fill_frame_interior(grid: List[List[int]], frame: Dict[str, Any], fill_color: int) -> List[List[int]]:
    """Rellena interior del frame con color dado, preservando exterior."""
    out = [row[:] for row in grid]
    r1, c1, r2, c2 = frame["bbox"]
    for r in range(r1 + 1, r2):
        for c in range(c1 + 1, c2):
            out[r][c] = fill_color
    return out


# ============================================================
# ESTÁTICOS (Grid -> Grid)
# ============================================================

def solve_extract_largest_frame(grid_input) -> Optional[Grid]:
    """Extrae el mayor frame rectangular como grid recortada a su bbox."""
    g = _to_list(grid_input)
    frame = _largest_frame(g)
    if frame is None:
        return None
    return Grid(grid=_extract_frame_only(g, frame))


def solve_extract_frame_interior(grid_input) -> Optional[Grid]:
    """Extrae interior del mayor frame rectangular."""
    g = _to_list(grid_input)
    frame = _largest_frame(g)
    if frame is None:
        return None
    interior = _extract_frame_interior(g, frame)
    if interior is None:
        return None
    return Grid(grid=interior)


# ============================================================
# DINÁMICOS (task-level)
# ============================================================

def solve_fill_frame_interior_with_border_color_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Si en train el output = input con interior del frame mayor rellenado
    con el mismo color del borde, aplicar al test.
    """
    train = task["train"]

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None

        frame = _largest_frame(inp)
        if frame is None:
            return None

        pred = _fill_frame_interior(inp, frame, frame["color"])
        if pred != out:
            return None

    results = []
    for test_pair in task["test"]:
        test_inp = _to_list(test_pair["input"] if isinstance(test_pair, dict) else test_pair)
        frame = _largest_frame(test_inp)
        if frame is None:
            return None
        results.append(_fill_frame_interior(test_inp, frame, frame["color"]))
    return results


def solve_extract_frame_interior_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Si el output en train es el interior del mayor frame del input,
    aplicar al test.
    """
    train = task["train"]

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        frame = _largest_frame(inp)
        if frame is None:
            return None

        pred = _extract_frame_interior(inp, frame)
        if pred is None or pred != out:
            return None

    results = []
    for test_pair in task["test"]:
        test_inp = _to_list(test_pair["input"] if isinstance(test_pair, dict) else test_pair)
        frame = _largest_frame(test_inp)
        if frame is None:
            return None
        pred = _extract_frame_interior(test_inp, frame)
        if pred is None:
            return None
        results.append(pred)
    return results

def solve_fill_frame_interior_with_constant_color_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Si en train el output = input con interior del frame mayor rellenado
    con un color constante (no necesariamente el del borde), aplicar al test.
    """
    train = task["train"]
    inferred_color = None

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None

        frame = _largest_frame(inp)
        if frame is None:
            return None

        r1, c1, r2, c2 = frame["bbox"]
        interior_colors = set()
        for r in range(r1 + 1, r2):
            for c in range(c1 + 1, c2):
                interior_colors.add(out[r][c])

        if len(interior_colors) != 1:
            return None

        fill_color = next(iter(interior_colors))
        pred = _fill_frame_interior(inp, frame, fill_color)
        if pred != out:
            return None

        if inferred_color is None:
            inferred_color = fill_color
        elif inferred_color != fill_color:
            return None

    if inferred_color is None:
        return None

    results = []
    for test_pair in task["test"]:
        test_inp = _to_list(test_pair["input"] if isinstance(test_pair, dict) else test_pair)
        frame = _largest_frame(test_inp)
        if frame is None:
            return None
        results.append(_fill_frame_interior(test_inp, frame, inferred_color))
    return results
