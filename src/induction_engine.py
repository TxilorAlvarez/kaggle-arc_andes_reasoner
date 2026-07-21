"""
src/induction_engine.py

ANDES REASONER — InductionEngine v3.0
Paradigma: inducir la regla desde los ejemplos, no buscar en catálogo.

Mejoras:
- mejor cobertura de crop/extract
- identity-shape priorizado
- poda por shape y por hash
- búsqueda menos ciega
- soporte real para mejores candidatos parciales
- refinamiento por recolor
"""

from __future__ import annotations

import time
import hashlib
import json
from collections import Counter, deque
from typing import List, Dict, Any, Optional, Tuple, Callable

Grid = List[List[int]]


# ════════════════════════════════════════════════════════════
# UTILIDADES
# ════════════════════════════════════════════════════════════

def _raw(g) -> Grid:
    if g is None:
        return [[0]]
    if hasattr(g, "tolist"):
        return g.tolist()
    if hasattr(g, "grid"):
        return g.grid
    return g


def _h(g: Grid) -> int:
    return len(g)


def _w(g: Grid) -> int:
    return len(g[0]) if g else 0


def _dims(g: Grid) -> Tuple[int, int]:
    return _h(g), _w(g)


def _copy(g: Grid) -> Grid:
    return [row[:] for row in g]


def _colors(g: Grid) -> set:
    return set(c for row in g for c in row)


def _bg(g: Grid) -> int:
    flat = [c for row in g for c in row]
    return Counter(flat).most_common(1)[0][0] if flat else 0


def _hash(g: Grid) -> str:
    try:
        return hashlib.md5(json.dumps(g, separators=(",", ":")).encode()).hexdigest()[:12]
    except Exception:
        return "err"


# ════════════════════════════════════════════════════════════
# ANÁLISIS DE TAREA
# ════════════════════════════════════════════════════════════

class TaskAnalysis:
    def __init__(self):
        self.size_relation = "unknown"
        self.color_relation = "unknown"
        self.bg_color = 0
        self.n_train = 0
        self.scale_factor = None
        self.color_map = {}
        self.new_colors = set()
        self.input_colors = set()
        self.likely_color_task = False
        self.likely_scale_task = False
        self.likely_crop_task = False
        self.likely_fill_task = False
        self.likely_sym_task = False
        self.in_sizes = []
        self.out_sizes = []
        self.same_shape_all = False
        self.output_smaller_all = False
        self.output_larger_all = False


def analyze_task(train_pairs: List[Dict]) -> TaskAnalysis:
    a = TaskAnalysis()
    a.n_train = len(train_pairs)
    if not train_pairs:
        return a

    in_sizes = []
    out_sizes = []
    all_in = set()
    all_out = set()

    for pair in train_pairs:
        inp = _raw(pair["input"])
        out = _raw(pair["output"])
        in_sizes.append(_dims(inp))
        out_sizes.append(_dims(out))
        all_in.update(_colors(inp))
        all_out.update(_colors(out))

    a.in_sizes = in_sizes
    a.out_sizes = out_sizes
    a.input_colors = all_in
    a.new_colors = all_out - all_in
    a.bg_color = _bg(_raw(train_pairs[0]["input"]))

    same = all(s == t for s, t in zip(in_sizes, out_sizes))
    grows = all(o[0] >= i[0] and o[1] >= i[1] for i, o in zip(in_sizes, out_sizes))
    shrinks = all(o[0] <= i[0] and o[1] <= i[1] for i, o in zip(in_sizes, out_sizes))

    a.same_shape_all = same
    a.output_smaller_all = shrinks and not same
    a.output_larger_all = grows and not same

    if same:
        a.size_relation = "same"
    elif grows:
        a.size_relation = "grow"
        ratios = set()
        for (ih, iw), (oh, ow) in zip(in_sizes, out_sizes):
            if ih > 0 and iw > 0 and oh % ih == 0 and ow % iw == 0:
                rh, rw = oh // ih, ow // iw
                if rh == rw:
                    ratios.add(rh)
        if len(ratios) == 1:
            a.scale_factor = ratios.pop()
    elif shrinks:
        a.size_relation = "shrink"
    else:
        a.size_relation = "change"

    if all_out.issubset(all_in):
        a.color_relation = "same" if all_in == all_out else "subset"
    else:
        a.color_relation = "new"

    if a.size_relation == "same":
        cmap = {}
        ok = True
        for pair in train_pairs:
            inp = _raw(pair["input"])
            out = _raw(pair["output"])
            h, w = _dims(inp)
            for r in range(h):
                for c in range(w):
                    ci, co = inp[r][c], out[r][c]
                    if ci != co:
                        if ci in cmap and cmap[ci] != co:
                            ok = False
                            break
                        cmap[ci] = co
                if not ok:
                    break
            if not ok:
                break
        if ok and cmap:
            a.color_map = cmap

    a.likely_color_task = a.size_relation == "same" and (
        bool(a.color_map) or a.color_relation in ("same", "new")
    )
    a.likely_scale_task = a.size_relation == "grow" and a.scale_factor is not None
    a.likely_crop_task = a.size_relation == "shrink"
    a.likely_fill_task = a.size_relation == "same" and bool(a.new_colors)
    a.likely_sym_task = a.size_relation == "same"

    return a


# ════════════════════════════════════════════════════════════
# PRIMITIVAS
# ════════════════════════════════════════════════════════════

def _identity(g: Grid) -> Grid:
    return _copy(g)


def _rotate90(g: Grid) -> Grid:
    return [list(row) for row in zip(*g[::-1])]


def _rotate180(g: Grid) -> Grid:
    return [row[::-1] for row in g[::-1]]


def _rotate270(g: Grid) -> Grid:
    return [list(row) for row in zip(*g)][::-1]


def _flip_h(g: Grid) -> Grid:
    return [row[::-1] for row in g]


def _flip_v(g: Grid) -> Grid:
    return list(reversed(g))


def _transpose(g: Grid) -> Grid:
    h, w = _h(g), _w(g)
    return [[g[r][c] for r in range(h)] for c in range(w)]


def _scale_nx(g: Grid, n: int) -> Grid:
    return [[c for c in row for _ in range(n)] for row in g for _ in range(n)]


def _crop_content(g: Grid) -> Grid:
    rows = [i for i, row in enumerate(g) if any(c != 0 for c in row)]
    cols = [j for j in range(_w(g)) if any(g[i][j] != 0 for i in range(_h(g)))]
    if not rows or not cols:
        return g
    return [g[r][cols[0]:cols[-1] + 1] for r in rows]


def _crop_non_bg(g: Grid) -> Grid:
    bg = _bg(g)
    rows = [i for i, row in enumerate(g) if any(c != bg for c in row)]
    cols = [j for j in range(_w(g)) if any(g[i][j] != bg for i in range(_h(g)))]
    if not rows or not cols:
        return g
    return [g[r][cols[0]:cols[-1] + 1] for r in rows]


def _crop_to_color(g: Grid, color: int) -> Grid:
    rows = [i for i, row in enumerate(g) if any(c == color for c in row)]
    cols = [j for j in range(_w(g)) if any(g[i][j] == color for i in range(_h(g)))]
    if not rows or not cols:
        return g
    return [g[r][cols[0]:cols[-1] + 1] for r in rows]


def _crop_major_color(g: Grid) -> Grid:
    flat = [c for row in g for c in row]
    if not flat:
        return g
    counts = Counter(flat)
    color = counts.most_common(1)[0][0]
    return _crop_to_color(g, color)


def _fill_enclosed(g: Grid) -> Grid:
    h, w = _h(g), _w(g)
    bg = _bg(g)
    out = _copy(g)
    visited = [[False] * w for _ in range(h)]
    queue = deque()

    for r in range(h):
        for c in [0, w - 1]:
            if g[r][c] == bg and not visited[r][c]:
                visited[r][c] = True
                queue.append((r, c))
    for c in range(w):
        for r in [0, h - 1]:
            if g[r][c] == bg and not visited[r][c]:
                visited[r][c] = True
                queue.append((r, c))

    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and g[nr][nc] == bg:
                visited[nr][nc] = True
                queue.append((nr, nc))

    non_bg = Counter(c for row in g for c in row if c != bg)
    fill_c = non_bg.most_common(1)[0][0] if non_bg else 1

    for r in range(h):
        for c in range(w):
            if g[r][c] == bg and not visited[r][c]:
                out[r][c] = fill_c

    return out


def _extract_objects_same_color(g: Grid) -> List[List[Tuple[int, int]]]:
    bg = _bg(g)
    h, w = _h(g), _w(g)
    visited = [[False] * w for _ in range(h)]
    objects = []

    for sr in range(h):
        for sc in range(w):
            if visited[sr][sc]:
                continue
            if g[sr][sc] == bg:
                visited[sr][sc] = True
                continue

            color = g[sr][sc]
            queue = deque([(sr, sc)])
            visited[sr][sc] = True
            pixels = []

            while queue:
                cr, cc = queue.popleft()
                pixels.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and g[nr][nc] == color:
                        visited[nr][nc] = True
                        queue.append((nr, nc))

            objects.append(pixels)

    return objects


def _render_object(g: Grid, pixels: List[Tuple[int, int]]) -> Grid:
    if not pixels:
        return g
    rs = [r for r, _ in pixels]
    cs = [c for _, c in pixels]
    r1, r2 = min(rs), max(rs)
    c1, c2 = min(cs), max(cs)
    out = [[0] * (c2 - c1 + 1) for _ in range(r2 - r1 + 1)]
    for r, c in pixels:
        out[r - r1][c - c1] = g[r][c]
    return out


def _select_largest(g: Grid) -> Grid:
    objects = _extract_objects_same_color(g)
    if not objects:
        return g
    best = max(objects, key=len)
    return _render_object(g, best)


def _select_smallest(g: Grid) -> Grid:
    objects = _extract_objects_same_color(g)
    if not objects:
        return g
    best = min(objects, key=len)
    return _render_object(g, best)


def _mirror_complete_h(g: Grid) -> Grid:
    out = _copy(g)
    w = _w(g)
    for r in range(_h(g)):
        for c in range(w):
            if out[r][c] == 0:
                out[r][c] = g[r][w - 1 - c]
    return out


def _mirror_complete_v(g: Grid) -> Grid:
    out = _copy(g)
    h = _h(g)
    for r in range(h):
        for c in range(_w(g)):
            if out[r][c] == 0:
                out[r][c] = g[h - 1 - r][c]
    return out


def _make_recolor(fc: int, tc: int) -> Callable:
    def fn(g: Grid) -> Grid:
        return [[tc if cell == fc else cell for cell in row] for row in g]
    fn.__name__ = f"recolor_{fc}_to_{tc}"
    return fn


def _make_color_map(cmap: Dict[int, int]) -> Callable:
    def fn(g: Grid) -> Grid:
        return [[cmap.get(cell, cell) for cell in row] for row in g]
    fn.__name__ = "color_map_auto"
    return fn


def _make_fill_color(fill_c: int) -> Callable:
    def fn(g: Grid) -> Grid:
        h, w = _h(g), _w(g)
        bg = _bg(g)
        out = _copy(g)
        visited = [[False] * w for _ in range(h)]
        queue = deque()

        for r in range(h):
            for c in [0, w - 1]:
                if g[r][c] == bg and not visited[r][c]:
                    visited[r][c] = True
                    queue.append((r, c))
        for c in range(w):
            for r in [0, h - 1]:
                if g[r][c] == bg and not visited[r][c]:
                    visited[r][c] = True
                    queue.append((r, c))

        while queue:
            r, c = queue.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and g[nr][nc] == bg:
                    visited[nr][nc] = True
                    queue.append((nr, nc))

        for r in range(h):
            for c in range(w):
                if g[r][c] == bg and not visited[r][c]:
                    out[r][c] = fill_c

        return out

    fn.__name__ = f"fill_{fill_c}"
    return fn


def _make_scale(n: int) -> Callable:
    def fn(g: Grid) -> Grid:
        return _scale_nx(g, n)
    fn.__name__ = f"scale_{n}x"
    return fn


def _make_tile(n: int) -> Callable:
    def fn(g: Grid) -> Grid:
        row_tiled = [row * n for row in g]
        return row_tiled * n
    fn.__name__ = f"tile_{n}x{n}"
    return fn


def _make_crop_color(color: int) -> Callable:
    def fn(g: Grid) -> Grid:
        return _crop_to_color(g, color)
    fn.__name__ = f"crop_color_{color}"
    return fn


# ════════════════════════════════════════════════════════════
# HIPÓTESIS
# ════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════
# NUEVAS PRIMITIVAS v2 — Near-miss patterns
# ════════════════════════════════════════════════════════════

def _color_map_preserve_isolated(color_map_dict):
    """Color map que preserva píxeles aislados (sin vecinos del mismo color en input)."""
    def _fn(grid: Grid) -> Grid:
        h, w = _dims(grid)
        result = _copy(grid)
        for r in range(h):
            for c in range(w):
                val = grid[r][c]
                if val in color_map_dict:
                    # Contar vecinos del mismo color en input
                    same_neighbors = 0
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = r+dr, c+dc
                        if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] == val:
                            same_neighbors += 1
                    # Solo mapear si tiene al menos 1 vecino del mismo color
                    if same_neighbors > 0:
                        result[r][c] = color_map_dict[val]
                    # Si es aislado, preservar el color original
        return result
    return _fn


def _fill_most_frequent(grid: Grid) -> Grid:
    """Llena toda la grid con el color más frecuente."""
    flat = [c for row in grid for c in row]
    if not flat:
        return grid
    most = Counter(flat).most_common(1)[0][0]
    h, w = _dims(grid)
    return [[most]*w for _ in range(h)]


def _fill_corners(grid: Grid) -> Grid:
    """Llena toda la grid con el color de las esquinas (si son iguales)."""
    h, w = _dims(grid)
    if h == 0 or w == 0:
        return grid
    corners = [grid[0][0], grid[0][w-1], grid[h-1][0], grid[h-1][w-1]]
    most = Counter(corners).most_common(1)[0][0]
    return [[most]*w for _ in range(h)]


def _fill_border_majority(grid: Grid) -> Grid:
    """Llena con el color mayoritario del borde."""
    h, w = _dims(grid)
    if h < 2 or w < 2:
        return grid
    border = []
    for c in range(w):
        border.append(grid[0][c])
        border.append(grid[h-1][c])
    for r in range(1, h-1):
        border.append(grid[r][0])
        border.append(grid[r][w-1])
    most = Counter(border).most_common(1)[0][0]
    return [[most]*w for _ in range(h)]


def _remove_isolated_pixels(grid: Grid) -> Grid:
    """Reemplaza píxeles aislados (sin vecinos del mismo color) con background."""
    h, w = _dims(grid)
    bg = _bg(grid)
    result = _copy(grid)
    for r in range(h):
        for c in range(w):
            val = grid[r][c]
            if val == bg:
                continue
            same = sum(1 for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]
                      if 0<=r+dr<h and 0<=c+dc<w and grid[r+dr][c+dc]==val)
            if same == 0:
                result[r][c] = bg
    return result


def _keep_non_isolated(grid: Grid) -> Grid:
    """Mantiene solo píxeles que tienen al menos un vecino del mismo color."""
    h, w = _dims(grid)
    bg = _bg(grid)
    result = [[bg]*w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            val = grid[r][c]
            same = sum(1 for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]
                      if 0<=r+dr<h and 0<=c+dc<w and grid[r+dr][c+dc]==val)
            if same > 0:
                result[r][c] = val
    return result


def build_hypothesis_space(analysis: TaskAnalysis) -> List[Tuple[str, Callable]]:
    ops: List[Tuple[str, Callable]] = []

    # identity MOVIDO AL FINAL para evitar falsos positivos por background

    if analysis.color_map:
        ops.append(("color_map_auto", _make_color_map(analysis.color_map)))

    if analysis.same_shape_all:
        for fc, tc in analysis.color_map.items():
            ops.append((f"recolor_{fc}_to_{tc}", _make_recolor(fc, tc)))

    if analysis.likely_fill_task:
        for fc in sorted(list(analysis.new_colors)):
            ops.append((f"fill_{fc}", _make_fill_color(fc)))
        ops.append(("fill_enclosed", _fill_enclosed))

    if analysis.likely_crop_task:
        ops.extend([
            ("crop_non_bg", _crop_non_bg),
            ("crop_content", _crop_content),
            ("select_largest", _select_largest),
            ("select_smallest", _select_smallest),
            ("crop_major_color", _crop_major_color),
        ])
        for c in sorted(list(analysis.input_colors)):
            ops.append((f"crop_color_{c}", _make_crop_color(c)))

    if analysis.likely_sym_task:
        ops.extend([
            ("flip_h", _flip_h),
            ("flip_v", _flip_v),
            ("rotate_180", _rotate180),
            ("transpose", _transpose),
            ("mirror_h_complete", _mirror_complete_h),
            ("mirror_v_complete", _mirror_complete_v),
        ])
    else:
        ops.extend([
            ("rotate_90", _rotate90),
            ("rotate_180", _rotate180),
            ("rotate_270", _rotate270),
            ("flip_h", _flip_h),
            ("flip_v", _flip_v),
            ("transpose", _transpose),
        ])

    if analysis.likely_scale_task and analysis.scale_factor:
        ops.insert(0, (f"scale_{analysis.scale_factor}x", _make_scale(analysis.scale_factor)))

    for n in [2, 3, 4]:
        ops.append((f"scale_{n}x", _make_scale(n)))
        ops.append((f"tile_{n}x{n}", _make_tile(n)))


    # ════════════════════════════════════════════════════════════
    # PRIMITIVAS EXTENDIDAS v1.0 (~56 nuevas)
    # ════════════════════════════════════════════════════════════
    from src.primitives_extended import (
        ALL_EXTENDED_OPS,
        make_keep_only_color, make_remove_color,
        make_replace_color, make_repeat_h, make_repeat_v,
        make_add_border,
    )

    # --- Primitivas universales (siempre disponibles) ---
    universal_ops = [
        "gravity_down", "gravity_up", "gravity_left", "gravity_right",
        "reverse_rows", "reverse_cols",
        "remove_border", "extract_interior",
        "outline_objects", "hollow_objects",
        "majority_vote", "invert_colors", "swap_two_colors",
        "remove_noise", "dedup_rows", "dedup_cols",
        "compress_rows", "compress_cols",
        "diag_flip_main", "diag_flip_anti",
        "flood_fill_per_color",
    ]
    for name in universal_ops:
        if name in ALL_EXTENDED_OPS:
            ops.append((name, ALL_EXTENDED_OPS[name]))

    # --- Primitivas condicionales por análisis ---
    if analysis.likely_crop_task or analysis.output_smaller_all:
        for name in ["split_top", "split_bottom", "split_left", "split_right",
                      "quadrant_tl", "quadrant_tr", "quadrant_bl", "quadrant_br",
                      "keep_largest_obj", "keep_smallest_obj",
                      "remove_smallest_obj", "downscale_2x"]:
            if name in ALL_EXTENDED_OPS:
                ops.append((name, ALL_EXTENDED_OPS[name]))

    if analysis.likely_sym_task or analysis.same_shape_all:
        for name in ["mask_and_h", "mask_or_h", "mask_xor_h",
                      "mask_and_v", "mask_or_v", "overlay_halves_h",
                      "fill_border_color", "fill_diagonal",
                      "sort_rows_color", "sort_cols_color", "sort_rows_nonbg"]:
            if name in ALL_EXTENDED_OPS:
                ops.append((name, ALL_EXTENDED_OPS[name]))

    if analysis.likely_scale_task or analysis.output_larger_all:
        for name in ["mirror_tile_h", "mirror_tile_v", "mirror_tile_both"]:
            if name in ALL_EXTENDED_OPS:
                ops.append((name, ALL_EXTENDED_OPS[name]))
        for n in [2, 3]:
            ops.append((f"repeat_h_{n}", make_repeat_h(n)))
            ops.append((f"repeat_v_{n}", make_repeat_v(n)))

    if analysis.size_relation == "change":
        for name in ["count_objects", "color_histogram",
                      "unique_per_row", "unique_per_col",
                      "stack_objects_v", "object_bboxes",
                      "extract_diagonal", "freq_grid"]:
            if name in ALL_EXTENDED_OPS:
                ops.append((name, ALL_EXTENDED_OPS[name]))

    # --- Primitivas parametrizadas por colores de la tarea ---
    for c in sorted(list(analysis.input_colors)):
        ops.append((f"keep_only_{c}", make_keep_only_color(c)))
        ops.append((f"remove_color_{c}", make_remove_color(c)))
        ops.append((f"add_border_{c}", make_add_border(c)))

    if analysis.new_colors:
        for c in sorted(list(analysis.input_colors)):
            for nc in sorted(list(analysis.new_colors)):
                if c != nc:
                    ops.append((f"replace_{c}_with_{nc}", make_replace_color(c, nc)))
    # ════════════════════════════════════════════════════════════
    # NUEVAS PRIMITIVAS v2 — near-miss patterns
    # ════════════════════════════════════════════════════════════
    if analysis.same_shape_all:
        ops.append(("remove_isolated_pixels", _remove_isolated_pixels))
        ops.append(("keep_non_isolated", _keep_non_isolated))
        ops.append(("fill_most_frequent", _fill_most_frequent))
        ops.append(("fill_corners", _fill_corners))
        ops.append(("fill_border_majority", _fill_border_majority))
    
    # Color map preserve isolated (para tareas donde color_map es casi correcto)
    if analysis.color_map:
        ops.append(("color_map_preserve_isolated", _color_map_preserve_isolated(analysis.color_map)))

    # ════════════════════════════════════════════════════════════
    # IDENTITY AL FINAL — solo como último recurso
    # ════════════════════════════════════════════════════════════
    if analysis.same_shape_all:
        ops.append(("identity", _identity))

    seen = set()
    unique = []
    for name, fn in ops:
        if name not in seen:
            seen.add(name)
            unique.append((name, fn))

    return unique


# ════════════════════════════════════════════════════════════
# VALIDACIÓN
# ════════════════════════════════════════════════════════════

def _apply_program(ops: List[Callable], grid: Grid) -> Optional[Grid]:
    current = _raw(grid)
    for fn in ops:
        try:
            current = fn(current)
            if current is None or _h(current) == 0:
                return None
        except Exception:
            return None
    return current


def _validates_all(ops: List[Callable], train_pairs: List[Dict]) -> bool:
    for pair in train_pairs:
        pred = _apply_program(ops, _raw(pair["input"]))
        if pred is None or pred != _raw(pair["output"]):
            return False
    return True


def _partial_score(ops: List[Callable], train_pairs: List[Dict]) -> float:
    total = 0.0
    n = 0
    for pair in train_pairs:
        pred = _apply_program(ops, _raw(pair["input"]))
        gt = _raw(pair["output"])
        n += 1
        if pred is None:
            continue
        if _dims(pred) != _dims(gt):
            continue
        h, w = _dims(gt)
        cells = h * w
        if cells == 0:
            continue
        match = sum(pred[r][c] == gt[r][c] for r in range(h) for c in range(w))
        total += match / cells
    return total / max(n, 1)




def _delta_score(ops: List[Callable], train_pairs: List[Dict]) -> float:
    """
    Score que mide transformación REAL, no coincidencia de background.
    identity con cambios requeridos -> score ~0.0
    """
    total_should_change = 0
    correct_changes = 0
    total_should_preserve = 0
    correct_preserves = 0

    for pair in train_pairs:
        inp = _raw(pair["input"])
        gt = _raw(pair["output"])
        pred = _apply_program(ops, inp)

        if pred is None:
            return 0.0
        if _dims(pred) != _dims(gt):
            return 0.0

        h, w = _dims(gt)
        h_in, w_in = _dims(inp)
        same_shape = (h == h_in and w == w_in)

        for r in range(h):
            for c in range(w):
                gt_val = gt[r][c]
                pred_val = pred[r][c]

                if same_shape and r < h_in and c < w_in:
                    inp_val = inp[r][c]
                    if inp_val != gt_val:  # Celda que DEBE cambiar
                        total_should_change += 1
                        if pred_val == gt_val:
                            correct_changes += 1
                    else:  # Celda que debe preservarse
                        total_should_preserve += 1
                        if pred_val == gt_val:
                            correct_preserves += 1
                else:
                    # Shape diferente: toda celda es "delta"
                    total_should_change += 1
                    if pred_val == gt_val:
                        correct_changes += 1

    if total_should_change == 0:
        # Nada debe cambiar -> identity legítimo
        if total_should_preserve == 0:
            return 1.0
        return correct_preserves / total_should_preserve

    delta_ratio = correct_changes / total_should_change
    preserve_ratio = (correct_preserves / total_should_preserve
                      if total_should_preserve > 0 else 1.0)

    return 0.8 * delta_ratio + 0.2 * preserve_ratio


def _combined_score(ops: List[Callable], train_pairs: List[Dict]) -> float:
    """
    Score combinado: penaliza identity cuando hay cambios requeridos.
    partial_score * (0.2 + 0.8 * delta_score)
    identity con 75% background -> combined ~0.075 en vez de 0.75
    """
    partial = _partial_score(ops, train_pairs)
    delta = _delta_score(ops, train_pairs)

    # Anti-identity gate
    if delta < 0.01:
        any_change = False
        for pair in train_pairs:
            if _raw(pair["input"]) != _raw(pair["output"]):
                any_change = True
                break
        if any_change:
            return min(partial * 0.05, 0.05)  # Cap en 5%

    return partial * (0.2 + 0.8 * delta)


def _shape_direction_ok(
    pred_shape: Tuple[int, int],
    target_shape: Tuple[int, int],
    analysis: TaskAnalysis,
) -> bool:
    ph, pw = pred_shape
    th, tw = target_shape

    if analysis.same_shape_all:
        return (ph, pw) == (th, tw)

    if analysis.output_smaller_all:
        return ph >= th and pw >= tw

    if analysis.output_larger_all:
        return ph <= th and pw <= tw

    return True


# ════════════════════════════════════════════════════════════
# BÚSQUEDA
# ════════════════════════════════════════════════════════════

def _search_best_program(
    train_pairs: List[Dict],
    hypothesis_space: List[Tuple[str, Callable]],
    analysis: TaskAnalysis,
    max_depth: int = 3,
    deadline: Optional[float] = None,
    max_nodes: int = 30000,
) -> Tuple[Optional[List[Tuple[str, Callable]]], Optional[List[Tuple[str, Callable]]], float]:
    """
    Retorna:
      (exact_ops, best_partial_ops, best_partial_score)
    """
    if deadline is None:
        deadline = time.time() + 30.0

    first_in = _raw(train_pairs[0]["input"])
    first_out = _raw(train_pairs[0]["output"])
    target_shape = _dims(first_out)

    visited = set()
    nodes_expanded = 0

    best_partial_ops = None
    best_partial_score = -1.0

    for depth in range(1, max_depth + 1):
        if time.time() > deadline:
            break

        stack: List[List[Tuple[str, Callable]]] = [[]]

        while stack and nodes_expanded < max_nodes:
            if time.time() > deadline:
                return None, best_partial_ops, best_partial_score

            current_ops = stack.pop()
            nodes_expanded += 1

            if len(current_ops) == depth:
                op_fns = [fn for _, fn in current_ops]

                if _validates_all(op_fns, train_pairs):
                    return current_ops, best_partial_ops, best_partial_score

                score = _combined_score(op_fns, train_pairs)
                if score > best_partial_score:
                    best_partial_score = score
                    best_partial_ops = current_ops

                continue

            for name, fn in hypothesis_space:
                if current_ops and current_ops[-1][0] == name:
                    continue

                new_ops = current_ops + [(name, fn)]
                op_fns = [f for _, f in new_ops]

                pred_first = _apply_program(op_fns, first_in)
                if pred_first is None:
                    continue

                if not _shape_direction_ok(_dims(pred_first), target_shape, analysis):
                    continue

                state_key = (len(new_ops), _hash(pred_first))
                if state_key in visited:
                    continue
                visited.add(state_key)

                stack.append(new_ops)

    return None, best_partial_ops, best_partial_score


# ════════════════════════════════════════════════════════════
# REFINAMIENTO
# ════════════════════════════════════════════════════════════

def _refine_with_color_correction(
    base_ops: List[Tuple[str, Callable]],
    train_pairs: List[Dict],
    deadline: float,
) -> Optional[List[Tuple[str, Callable]]]:
    if time.time() > deadline:
        return None

    for pair in train_pairs:
        pred = _apply_program([fn for _, fn in base_ops], _raw(pair["input"]))
        gt = _raw(pair["output"])
        if pred is None:
            return None
        if _dims(pred) != _dims(gt):
            return None

    pair0 = train_pairs[0]
    pred0 = _apply_program([fn for _, fn in base_ops], _raw(pair0["input"]))
    gt0 = _raw(pair0["output"])
    if pred0 is None:
        return None

    cmap = {}
    ok = True
    h, w = _dims(pred0)
    for r in range(h):
        for c in range(w):
            pc, gc = pred0[r][c], gt0[r][c]
            if pc != gc:
                if pc in cmap and cmap[pc] != gc:
                    ok = False
                    break
                cmap[pc] = gc
        if not ok:
            break

    if not ok or not cmap:
        return None

    candidate_ops = base_ops + [("color_correction", _make_color_map(cmap))]
    candidate_fns = [fn for _, fn in candidate_ops]

    if _validates_all(candidate_fns, train_pairs):
        return candidate_ops

    return None


# ════════════════════════════════════════════════════════════
# INDUCTION ENGINE
# ════════════════════════════════════════════════════════════

class InductionEngine:
    """
    Motor principal de inducción de reglas para ARC.
    """

    def __init__(
        self,
        timeout: float = 20.0,
        max_depth: int = 3,
        max_nodes: int = 30000,
        enable_refinement: bool = True,
    ):
        self.timeout = timeout
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.enable_refinement = enable_refinement

    def solve(self, task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        deadline = time.time() + self.timeout
        train_pairs = task.get("train", [])
        test_pairs = task.get("test", [])

        if not train_pairs or not test_pairs:
            return None

        analysis = analyze_task(train_pairs)
        hypothesis_space = build_hypothesis_space(analysis)

        exact_ops, best_partial_ops, best_partial_score = _search_best_program(
            train_pairs=train_pairs,
            hypothesis_space=hypothesis_space,
            analysis=analysis,
            max_depth=self.max_depth,
            deadline=deadline,
            max_nodes=self.max_nodes,
        )

        found_ops = exact_ops

        if found_ops is None and self.enable_refinement and not (time.time() > deadline):
            for name, fn in hypothesis_space[:20]:
                if time.time() > deadline:
                    break
                base_ops = [(name, fn)]
                score = _partial_score([fn], train_pairs)
                if score > 0.50:
                    refined = _refine_with_color_correction(base_ops, train_pairs, deadline)
                    if refined is not None:
                        found_ops = refined
                        break

        if found_ops is None and best_partial_ops is not None and best_partial_score >= 0.35:
            found_ops = best_partial_ops


        if found_ops is None:
            return None

        op_fns = [fn for _, fn in found_ops]
        test_predictions = []

        for pair in test_pairs:
            pred = _apply_program(op_fns, _raw(pair["input"]))
            if pred is None:
                return None
            test_predictions.append(pred)

        train_correct = sum(
            1
            for pair in train_pairs
            if _apply_program(op_fns, _raw(pair["input"])) == _raw(pair["output"])
        )

        train_score = _partial_score(op_fns, train_pairs)
        train_delta = _delta_score(op_fns, train_pairs)
        train_combined = _combined_score(op_fns, train_pairs)
        exact_match_score = train_correct / max(len(train_pairs), 1)
        program_name = " -> ".join(name for name, _ in found_ops)

        return {
            "program_name": program_name,
            "ops": found_ops,
            "test_predictions": test_predictions,
            "train_score": train_score,
            "train_exact_score": exact_match_score,
            "train_correct": train_correct,
            "train_total": len(train_pairs),
            "partial": train_score < 0.999999,
            "train_delta": train_delta,
            "train_combined": train_combined,
            "analysis": {
                "size_relation": analysis.size_relation,
                "color_relation": analysis.color_relation,
                "scale_factor": analysis.scale_factor,
                "n_train": analysis.n_train,
                "color_map": analysis.color_map,
            },
        }

    def solve_with_attempts(
        self,
        task: Dict[str, Any],
    ) -> Tuple[Optional[List], Optional[List]]:
        result = self.solve(task)

        if result and not result.get("partial"):
            preds = result["test_predictions"]
            return preds, preds

        engine2 = InductionEngine(
            timeout=max(3.0, self.timeout * 0.5),
            max_depth=2,
            max_nodes=max(2000, self.max_nodes // 2),
            enable_refinement=True,
        )
        result2 = engine2.solve(task)

        a1 = result["test_predictions"] if result else None
        a2 = result2["test_predictions"] if result2 else None

        if a1 is None and a2 is None:
            return None, None

        return (a1 or a2), (a2 or a1)


# ════════════════════════════════════════════════════════════
# INTERFAZ PUBLICA SIMPLE
# ════════════════════════════════════════════════════════════

_default_engine = InductionEngine(timeout=20.0, max_depth=3, max_nodes=30000)


def induce_and_solve(task: Dict[str, Any], timeout: float = 20.0) -> Optional[Dict[str, Any]]:
    engine = InductionEngine(timeout=timeout, max_depth=3)
    return engine.solve(task)


def induce_solve_attempts(
    task: Dict[str, Any],
    timeout: float = 20.0,
) -> Tuple[Optional[List], Optional[List]]:
    engine = InductionEngine(timeout=timeout, max_depth=3)
    return engine.solve_with_attempts(task)

# ════════════════════════════════════════════════════════════
