# src/solvers/contextual_color.py
"""
Fase 10: Contextual color solvers.

Objetivo:
Atacar la mayor bolsa de error:
- mismo tamaño
- contenido casi correcto
- colores incorrectos o faltantes

Familias:
- recolor interior de bbox
- recolor por vecindad mayoritaria
- recolor por presencia en borde
"""

from typing import Optional, List, Dict, Tuple
from src.grid_ops import grid_to_list


# ============================================================
# HELPERS
# ============================================================

def _to_list(x):
    return grid_to_list(x)


def _same_shape(a, b) -> bool:
    return len(a) == len(b) and len(a[0]) == len(b[0])


def _majority_neighbor_color(grid: List[List[int]], r: int, c: int) -> Optional[int]:
    """Color mayoritario 4-neighbor no-cero alrededor de (r,c)."""
    h, w = len(grid), len(grid[0])
    counts = {}
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            color = grid[nr][nc]
            if color != 0:
                counts[color] = counts.get(color, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda x: x[1])[0]


def _bbox_nonzero(grid: List[List[int]]) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box de todos los píxeles no-cero."""
    cells = [(r, c) for r in range(len(grid)) for c in range(len(grid[0])) if grid[r][c] != 0]
    if not cells:
        return None
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs), max(cs)


# ============================================================
# DINÁMICOS (task-level)
# ============================================================

def solve_recolor_inside_bbox_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Detecta si:
    - se conserva shape
    - todos los píxeles dentro del bbox no-zero cambian de color
      de forma consistente
    """
    train = task["train"]
    learned = None  # (source_color, target_color)

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        if not _same_shape(inp, out):
            return None

        bbox = _bbox_nonzero(inp)
        if bbox is None:
            return None
        r1, c1, r2, c2 = bbox

        local_mapping = {}
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                inside = r1 <= r <= r2 and c1 <= c <= c2
                if inside and inp[r][c] != out[r][c]:
                    local_mapping[inp[r][c]] = out[r][c]
                elif not inside and inp[r][c] != out[r][c]:
                    return None

        if not local_mapping:
            return None

        if learned is None:
            learned = local_mapping
        elif learned != local_mapping:
            return None

    if learned is None:
        return None

    results = []
    for test_pair in task["test"]:
        g = _to_list(test_pair["input"] if isinstance(test_pair, dict) else test_pair)
        bbox = _bbox_nonzero(g)
        if bbox is None:
            return None
        r1, c1, r2, c2 = bbox

        out = [row[:] for row in g]
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                out[r][c] = learned.get(g[r][c], g[r][c])
        results.append(out)

    return results


def solve_recolor_by_neighbor_majority_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Si en train ciertos píxeles cambian a color mayoritario de sus vecinos,
    aplicar al test.
    """
    train = task["train"]

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        if not _same_shape(inp, out):
            return None

        pred = [row[:] for row in inp]
        changed_any = False

        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] != out[r][c]:
                    maj = _majority_neighbor_color(inp, r, c)
                    if maj is None or maj != out[r][c]:
                        return None
                    pred[r][c] = maj
                    changed_any = True

        if not changed_any or pred != out:
            return None

    results = []
    for test_pair in task["test"]:
        g = _to_list(test_pair["input"] if isinstance(test_pair, dict) else test_pair)
        out = [row[:] for row in g]
        for r in range(len(g)):
            for c in range(len(g[0])):
                maj = _majority_neighbor_color(g, r, c)
                if maj is not None and g[r][c] != maj:
                    # versión conservadora: solo recolor sobre celdas no-cero aislables
                    out[r][c] = maj
        results.append(out)

    return results


def solve_fill_zero_with_border_color_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Si en train los ceros internos se rellenan con el color dominante del borde,
    aplicar al test.
    """
    train = task["train"]
    learned_color = None

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        if not _same_shape(inp, out):
            return None

        border_counts = {}
        h, w = len(inp), len(inp[0])
        border_cells = []

        for c in range(w):
            border_cells.append(inp[0][c])
            border_cells.append(inp[h - 1][c])
        for r in range(1, h - 1):
            border_cells.append(inp[r][0])
            border_cells.append(inp[r][w - 1])

        for v in border_cells:
            if v != 0:
                border_counts[v] = border_counts.get(v, 0) + 1

        if not border_counts:
            return None

        color = max(border_counts.items(), key=lambda x: x[1])[0]
        if learned_color is None:
            learned_color = color
        elif learned_color != color:
            return None

        pred = [row[:] for row in inp]
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if pred[r][c] == 0:
                    pred[r][c] = color

        if pred != out:
            return None

    if learned_color is None:
        return None

    results = []
    for test_pair in task["test"]:
        g = _to_list(test_pair["input"] if isinstance(test_pair, dict) else test_pair)
        h, w = len(g), len(g[0])
        out = [row[:] for row in g]
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if out[r][c] == 0:
                    out[r][c] = learned_color
        results.append(out)

    return results