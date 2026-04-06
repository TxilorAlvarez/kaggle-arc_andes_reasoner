"""
src/dsl/search.py

DSL search completo y agresivo para ARC-AGI competition.

Exports:
- infer_dsl_program_aggressive
- apply_dsl_program_aggressive
- solve_dsl_aggressive
- solve_with_dsl
- solve_with_dsl_multi
- solve_task_dsl
"""

from typing import List, Dict, Any, Optional, Tuple, Set
import time
import hashlib
import json

from src.dsl.primitives import (
    crop_bbox,
    extract_objects_raw,
    render_object_cropped,
)
from src.dsl_ops import (
    op_translate_to_origin,
    op_duplicate_object_right,
    op_duplicate_object_down,
)

Grid = List[List[int]]
Object = Dict[str, Any]


# ============================================================
# CONFIGURATION
# ============================================================

class SearchConfig:
    MAX_PROGRAM_DEPTH = 7
    BEAM_WIDTH = 200
    TIMEOUT_SEC = 4.0
    TIMEOUT_AGGRESSIVE = 10.0
    PRUNING_ENABLED = False
    BACKTRACK_TRANSFORMS = True
    MAX_BACKTRACK_DEPTH = 4
    CACHE_ENABLED = True
    COST_WEIGHT = 0.5
    GENERALITY_WEIGHT = 3.0
    MAX_PROGRAMS_STANDARD = 2000
    MAX_PROGRAMS_AGGRESSIVE = 1200
    MIN_PARTIAL_SCORE = 0.50

# ============================================================
# DSL FAMILY CLASSIFICATION (Profile-Guided)
# ============================================================

OP_FAMILY_KEYWORDS = {
    "object": ["extract", "select", "render", "bbox"],
    "geometric": ["rot", "flip", "transpose"],
    "color": ["recolor", "swap", "map_colors", "keep_only"],
    "scale": ["upscale", "downscale", "tile"],
    "symmetry": ["sym", "mirror"],
    "gravity": ["gravity"],
    "mask": ["mask", "crop_mask"],
    "panel": ["panel"],
}


def _program_family(program_ops: List[Dict[str, Any]]) -> Set[str]:
    families = set()
    for step in program_ops:
        name = step.get("name", "")
        for fam, keywords in OP_FAMILY_KEYWORDS.items():
            if any(k in name for k in keywords):
                families.add(fam)
    return families

# ============================================================
# SAFE GRID CONVERSION
# ============================================================

def _ensure_raw(grid_input) -> Optional[Grid]:
    """Convierte CUALQUIER representación a List[List[int]]."""
    if grid_input is None:
        return None
    if hasattr(grid_input, "grid"):
        grid_input = grid_input.grid
    if hasattr(grid_input, "tolist"):
        grid_input = grid_input.tolist()
    if isinstance(grid_input, tuple):
        grid_input = [list(row) if isinstance(row, tuple) else row
                      for row in grid_input]
    if isinstance(grid_input, list):
        if len(grid_input) == 0:
            return grid_input
        first = grid_input[0]
        if hasattr(first, "grid"):
            grid_input = [_ensure_raw(row) for row in grid_input]
        elif hasattr(first, "tolist"):
            grid_input = [row.tolist() for row in grid_input]
        elif isinstance(first, tuple):
            grid_input = [list(row) for row in grid_input]
        return grid_input
    return None


def _grid_to_raw(grid_input) -> Grid:
    result = _ensure_raw(grid_input)
    return result if result is not None else [[]]


# ============================================================
# HELPERS
# ============================================================

def _same_grid(a: Grid, b: Grid) -> bool:
    if a is None or b is None:
        return False
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return False
        if ra != rb:
            return False
    return True


def _grid_dims(grid: Grid) -> Tuple[int, int]:
    if not grid:
        return 0, 0
    h = len(grid)
    w = len(grid[0]) if h > 0 and isinstance(grid[0], (list, tuple)) else 0
    return h, w


def _grid_colors(grid: Grid) -> Set[int]:
    colors = set()
    for row in grid:
        for c in row:
            colors.add(c)
    return colors


def _count_nonzero(grid: Grid) -> int:
    return sum(1 for row in grid for c in row if c != 0)


def _program_name(program_ops: List[Dict[str, Any]]) -> str:
    return " -> ".join(step["name"] for step in program_ops)


def _grid_hash(grid: Grid) -> str:
    if grid is None:
        return "None"
    try:
        return hashlib.md5(
            json.dumps(grid, separators=(",", ":")).encode()
        ).hexdigest()
    except (TypeError, ValueError):
        return "unhashable"


def _detect_background(grid: Grid) -> int:
    """Detecta el color de fondo (más frecuente)."""
    grid = _ensure_raw(grid)
    if not grid:
        return 0
    counts: Dict[int, int] = {}
    for row in grid:
        for c in row:
            counts[c] = counts.get(c, 0) + 1
    return max(counts, key=counts.get) if counts else 0


def _train_score_of_program(program_ops: List[Dict[str, Any]], train_pairs: list) -> Tuple[int, int, float]:
    correct = 0
    total = len(train_pairs)
    for pair in train_pairs:
        inp = _ensure_raw(pair["input"])
        out = _ensure_raw(pair["output"])
        pred = _apply_program(program_ops, inp, expected_output=out, use_pruning=False, use_cache=False)
        if pred is not None and _same_grid(pred, out):
            correct += 1
    score = correct / total if total > 0 else 0.0
    return correct, total, score


# ============================================================
# CACHE
# ============================================================

class ResultCache:
    def __init__(self):
        self._cache: Dict[str, Any] = {}
        self._hits = 0
        self._misses = 0

    def get(self, key: str):
        if key in self._cache:
            self._hits += 1
            return self._cache[key], True
        self._misses += 1
        return None, False

    def put(self, key: str, value: Any):
        self._cache[key] = value

    def make_key(self, op_name: str, grid_hash: str) -> str:
        return f"{op_name}::{grid_hash}"

    def clear(self):
        self._cache.clear()
        self._hits = 0
        self._misses = 0


_cache = ResultCache()


# ============================================================
# PRUNING
# ============================================================

class PruningEngine:
    @staticmethod
    def should_prune(grid: Optional[Grid],
                     expected_output: Optional[Grid] = None) -> bool:
        if not SearchConfig.PRUNING_ENABLED:
            return False
        if grid is None:
            return True
        h, w = _grid_dims(grid)
        if h == 0 or w == 0:
            return True
        if h > 100 or w > 100:
            return True
        try:
            first = grid[0][0]
            if all(grid[r][c] == first for r in range(h) for c in range(w)):
                if expected_output is not None:
                    oh, ow = _grid_dims(expected_output)
                    if oh > 0 and ow > 0:
                        ofirst = expected_output[0][0]
                        out_solid = all(
                            expected_output[r][c] == ofirst
                            for r in range(oh) for c in range(ow)
                        )
                        if not out_solid:
                            return True
                elif first == 0:
                    return True
        except (IndexError, TypeError):
            return True
        return False

    @staticmethod
    def should_prune_objects(objects: Optional[list]) -> bool:
        if not SearchConfig.PRUNING_ENABLED:
            return False
        if objects is None or len(objects) == 0:
            return True
        if len(objects) > 200:
            return True
        return False


_pruner = PruningEngine()


# ============================================================
# DSL OPS: EXTRACCIÓN
# ============================================================

def _extract_objects(grid: Grid) -> Optional[list]:
    grid = _ensure_raw(grid)
    if grid is None:
        return None
    try:
        result = extract_objects_raw(grid)
        return result if result else None
    except Exception:
        return None


def _extract_objects_multicolor(grid: Grid) -> Optional[list]:
    grid = _ensure_raw(grid)
    if grid is None:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    visited = [[False] * w for _ in range(h)]
    objects = []

    def flood_fill(sr, sc):
        stack = [(sr, sc)]
        cells = []
        colors = set()
        while stack:
            cr, cc = stack.pop()
            if cr < 0 or cr >= h or cc < 0 or cc >= w:
                continue
            if visited[cr][cc] or grid[cr][cc] == 0:
                continue
            visited[cr][cc] = True
            cells.append((cr, cc))
            colors.add(grid[cr][cc])
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                stack.append((cr + dr, cc + dc))
        return cells, colors

    for r in range(h):
        for c in range(w):
            if not visited[r][c] and grid[r][c] != 0:
                cells, colors = flood_fill(r, c)
                if cells:
                    rs = [cr for cr, _ in cells]
                    cs = [cc for _, cc in cells]
                    obj = {
                        "cells": cells,
                        "colors": colors,
                        "color": max(colors, key=lambda col: sum(
                            1 for cr, cc in cells if grid[cr][cc] == col)),
                        "size": len(cells),
                        "bbox": (min(rs), min(cs), max(rs), max(cs)),
                        "multicolor": len(colors) > 1,
                        "grid_ref": grid,
                    }
                    objects.append(obj)
    return objects if objects else None


def _extract_objects_with_bg(grid: Grid, bg: int) -> Optional[list]:
    """Extrae objetos tratando 'bg' como fondo."""
    grid = _ensure_raw(grid)
    if grid is None:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    visited = [[False] * w for _ in range(h)]
    objects = []

    def flood_fill(sr, sc):
        stack = [(sr, sc)]
        cells = []
        colors = set()
        while stack:
            cr, cc = stack.pop()
            if cr < 0 or cr >= h or cc < 0 or cc >= w:
                continue
            if visited[cr][cc] or grid[cr][cc] == bg:
                continue
            visited[cr][cc] = True
            cells.append((cr, cc))
            colors.add(grid[cr][cc])
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                stack.append((cr + dr, cc + dc))
        return cells, colors

    for r in range(h):
        for c in range(w):
            if not visited[r][c] and grid[r][c] != bg:
                cells, colors = flood_fill(r, c)
                if cells:
                    rs = [cr for cr, _ in cells]
                    cs = [cc for _, cc in cells]
                    obj = {
                        "cells": cells,
                        "colors": colors,
                        "color": max(colors, key=lambda col: sum(
                            1 for cr, cc in cells if grid[cr][cc] == col)),
                        "size": len(cells),
                        "bbox": (min(rs), min(cs), max(rs), max(cs)),
                        "multicolor": len(colors) > 1,
                        "grid_ref": grid,
                    }
                    objects.append(obj)
    return objects if objects else None


# ============================================================
# DSL OPS: SELECCIÓN
# ============================================================

def _select_largest(objects: list) -> Optional[Object]:
    return max(objects, key=lambda o: o.get("size", 0)) if objects else None


def _select_smallest(objects: list) -> Optional[Object]:
    return min(objects, key=lambda o: o.get("size", 0)) if objects else None


def _select_unique_color(objects: list) -> Optional[Object]:
    if not objects:
        return None
    counts: Dict[int, int] = {}
    for obj in objects:
        c = obj.get("color", 0)
        counts[c] = counts.get(c, 0) + 1
    unique = [c for c, n in counts.items() if n == 1]
    if not unique:
        return None
    target = unique[0]
    for obj in objects:
        if obj.get("color", 0) == target:
            return obj
    return None


def _select_most_common_color(objects: list) -> Optional[Object]:
    if not objects:
        return None
    counts: Dict[int, int] = {}
    for obj in objects:
        c = obj.get("color", 0)
        counts[c] = counts.get(c, 0) + 1
    if not counts:
        return None
    mc = max(counts, key=counts.get)
    cands = [o for o in objects if o.get("color", 0) == mc]
    return max(cands, key=lambda o: o.get("size", 0)) if cands else None


def _select_by_position(objects: list, position: str) -> Optional[Object]:
    if not objects:
        return None

    def _ctr(o):
        r1, c1, r2, c2 = o["bbox"]
        return ((r1 + r2) / 2.0, (c1 + c2) / 2.0)

    if position == "topleft":
        return min(objects, key=lambda o: sum(_ctr(o)))
    elif position == "topright":
        return min(objects, key=lambda o: _ctr(o)[0] - _ctr(o)[1])
    elif position == "bottomleft":
        return min(objects, key=lambda o: -_ctr(o)[0] + _ctr(o)[1])
    elif position == "bottomright":
        return max(objects, key=lambda o: sum(_ctr(o)))
    elif position == "center":
        ac = [_ctr(o) for o in objects]
        ar = sum(c[0] for c in ac) / len(ac)
        acol = sum(c[1] for c in ac) / len(ac)
        return min(objects, key=lambda o: (
            (_ctr(o)[0] - ar) ** 2 + (_ctr(o)[1] - acol) ** 2))
    return None


def _select_second_largest(objects: list) -> Optional[Object]:
    if not objects or len(objects) < 2:
        return None
    sorted_objs = sorted(objects, key=lambda o: o.get("size", 0), reverse=True)
    return sorted_objs[1]


def _select_all_except_largest(objects: list) -> Optional[list]:
    if not objects or len(objects) < 2:
        return None
    largest = max(objects, key=lambda o: o.get("size", 0))
    return [o for o in objects if o is not largest]


def _select_all_except_smallest(objects: list) -> Optional[list]:
    if not objects or len(objects) < 2:
        return None
    smallest = min(objects, key=lambda o: o.get("size", 0))
    return [o for o in objects if o is not smallest]


# ============================================================
# DSL OPS: GEOMÉTRICAS
# ============================================================

def _rotate_90(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    return [[grid[h - 1 - c][r] for c in range(h)] for r in range(w)]


def _rotate_180(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    return [[grid[h - 1 - r][w - 1 - c] for c in range(w)] for r in range(h)]


def _rotate_270(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    return [[grid[c][w - 1 - r] for c in range(h)] for r in range(w)]


def _flip_horizontal(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    return [row[::-1] for row in grid]


def _flip_vertical(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    return grid[::-1]


def _transpose(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    return [[grid[r][c] for r in range(h)] for c in range(w)]


# ============================================================
# DSL OPS: COLOR
# ============================================================

def _recolor(grid: Grid, from_c: int, to_c: int) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    return [[to_c if v == from_c else v for v in row] for row in grid]


def _swap_colors(grid: Grid, a: int, b: int) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    return [[b if v == a else (a if v == b else v) for v in row] for row in grid]


def _keep_only_color(grid: Grid, color: int) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    return [[v if v == color else 0 for v in row] for row in grid]


def _remove_color(grid: Grid, color: int) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    return [[0 if v == color else v for v in row] for row in grid]


def _map_colors(grid: Grid, color_map: Dict[int, int]) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    return [[color_map.get(v, v) for v in row] for row in grid]


# ============================================================
# DSL OPS: GRAVEDAD
# ============================================================

def _gravity_down(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    result = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [grid[r][c] for r in range(h) if grid[r][c] != 0]
        for i, val in enumerate(reversed(nz)):
            result[h - 1 - i][c] = val
    return result


def _gravity_up(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    result = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [grid[r][c] for r in range(h) if grid[r][c] != 0]
        for i, val in enumerate(nz):
            result[i][c] = val
    return result


def _gravity_left(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    result = [[0] * w for _ in range(h)]
    for r in range(h):
        nz = [grid[r][c] for c in range(w) if grid[r][c] != 0]
        for i, val in enumerate(nz):
            result[r][i] = val
    return result


def _gravity_right(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    result = [[0] * w for _ in range(h)]
    for r in range(h):
        nz = [grid[r][c] for c in range(w) if grid[r][c] != 0]
        for i, val in enumerate(reversed(nz)):
            result[r][w - 1 - i] = val
    return result


# ============================================================
# DSL OPS: TILING, SCALE, DOWNSCALE
# ============================================================

def _tile_grid(grid: Grid, th: int, tw: int) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    return [[grid[r % h][c % w] for c in range(w * tw)] for r in range(h * th)]


def _upscale(grid: Grid, factor: int) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid or factor < 1:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    return [[grid[r // factor][c // factor] for c in range(w * factor)]
            for r in range(h * factor)]


def _downscale_majority(grid: Grid, factor: int) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid or factor < 2:
        return None
    h, w = _grid_dims(grid)
    if h % factor != 0 or w % factor != 0:
        return None
    nh, nw = h // factor, w // factor
    result = [[0] * nw for _ in range(nh)]
    for r in range(nh):
        for c in range(nw):
            counts: Dict[int, int] = {}
            for dr in range(factor):
                for dc in range(factor):
                    val = grid[r * factor + dr][c * factor + dc]
                    counts[val] = counts.get(val, 0) + 1
            result[r][c] = max(counts, key=counts.get)
    return result


def _downscale_nonzero(grid: Grid, factor: int) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid or factor < 2:
        return None
    h, w = _grid_dims(grid)
    if h % factor != 0 or w % factor != 0:
        return None
    nh, nw = h // factor, w // factor
    result = [[0] * nw for _ in range(nh)]
    for r in range(nh):
        for c in range(nw):
            vals = set()
            for dr in range(factor):
                for dc in range(factor):
                    v = grid[r * factor + dr][c * factor + dc]
                    if v != 0:
                        vals.add(v)
            if len(vals) == 1:
                result[r][c] = vals.pop()
            elif len(vals) > 1:
                counts: Dict[int, int] = {}
                for dr in range(factor):
                    for dc in range(factor):
                        v = grid[r * factor + dr][c * factor + dc]
                        if v != 0:
                            counts[v] = counts.get(v, 0) + 1
                result[r][c] = max(counts, key=counts.get)
    return result


# ============================================================
# DSL OPS: OVERLAY Y LÓGICAS
# ============================================================

def _overlay(base: Grid, over: Grid) -> Optional[Grid]:
    base = _ensure_raw(base)
    over = _ensure_raw(over)
    if not base or not over:
        return None
    h1, w1 = _grid_dims(base)
    h2, w2 = _grid_dims(over)
    if h1 != h2 or w1 != w2:
        return None
    return [[over[r][c] if over[r][c] != 0 else base[r][c]
             for c in range(w1)] for r in range(h1)]


def _grid_and(a: Grid, b: Grid) -> Optional[Grid]:
    a = _ensure_raw(a)
    b = _ensure_raw(b)
    if not a or not b:
        return None
    h1, w1 = _grid_dims(a)
    h2, w2 = _grid_dims(b)
    if h1 != h2 or w1 != w2:
        return None
    return [[a[r][c] if (a[r][c] != 0 and b[r][c] != 0) else 0
             for c in range(w1)] for r in range(h1)]


def _grid_xor(a: Grid, b: Grid) -> Optional[Grid]:
    a = _ensure_raw(a)
    b = _ensure_raw(b)
    if not a or not b:
        return None
    h1, w1 = _grid_dims(a)
    h2, w2 = _grid_dims(b)
    if h1 != h2 or w1 != w2:
        return None
    return [[a[r][c] if a[r][c] != b[r][c] else 0
             for c in range(w1)] for r in range(h1)]


def _grid_diff(a: Grid, b: Grid) -> Optional[Grid]:
    a = _ensure_raw(a)
    b = _ensure_raw(b)
    if not a or not b:
        return None
    h1, w1 = _grid_dims(a)
    h2, w2 = _grid_dims(b)
    if h1 != h2 or w1 != w2:
        return None
    return [[b[r][c] if a[r][c] != b[r][c] else 0
             for c in range(w1)] for r in range(h1)]


# ============================================================
# DSL OPS: SIMETRÍA
# ============================================================

def _complete_horizontal_symmetry(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    result = [row[:] for row in grid]
    for r in range(h):
        for c in range(w):
            mc = w - 1 - c
            if result[r][c] == 0 and result[r][mc] != 0:
                result[r][c] = result[r][mc]
            elif result[r][mc] == 0 and result[r][c] != 0:
                result[r][mc] = result[r][c]
    return result


def _complete_vertical_symmetry(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    result = [row[:] for row in grid]
    for r in range(h):
        mr = h - 1 - r
        for c in range(w):
            if result[r][c] == 0 and result[mr][c] != 0:
                result[r][c] = result[mr][c]
            elif result[mr][c] == 0 and result[r][c] != 0:
                result[mr][c] = result[r][c]
    return result


def _complete_4fold_symmetry(grid: Grid) -> Optional[Grid]:
    result = _complete_horizontal_symmetry(grid)
    if result is None:
        return None
    return _complete_vertical_symmetry(result)


# ============================================================
# DSL OPS: BBOX & CROP
# ============================================================

def _bbox_of_object(obj: Optional[Object]) -> Optional[Tuple[int, int, int, int]]:
    if obj is None:
        return None
    return obj.get("bbox")


def _crop_bbox_op(grid: Grid, bbox) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if bbox is None or grid is None:
        return None
    r1, c1, r2, c2 = bbox
    try:
        return crop_bbox(grid, r1, c1, r2, c2)
    except Exception:
        return None


def _nonzero_bbox(grid: Grid) -> Optional[Tuple[int, int, int, int]]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    rows = [r for r in range(h) if any(grid[r][c] != 0 for c in range(w))]
    cols = [c for c in range(w) if any(grid[r][c] != 0 for r in range(h))]
    if not rows or not cols:
        return None
    return (rows[0], cols[0], rows[-1], cols[-1])


def _crop_to_content(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    bbox = _nonzero_bbox(grid)
    if bbox is None:
        return None
    r1, c1, r2, c2 = bbox
    try:
        return crop_bbox(grid, r1, c1, r2, c2)
    except Exception:
        return None


def _nonzero_mask(grid: Grid) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    return [[1 if grid[r][c] != 0 else 0 for c in range(w)] for r in range(h)]


def _crop_mask(grid: Grid, mask) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    mask = _ensure_raw(mask)
    if not grid or not mask:
        return None
    h, w = _grid_dims(mask)
    if h == 0 or w == 0:
        return grid
    rows = [r for r in range(h) if any(mask[r][c] != 0 for c in range(w))]
    cols = [c for c in range(w) if any(mask[r][c] != 0 for r in range(h))]
    if not rows or not cols:
        return grid
    r1, r2 = rows[0], rows[-1]
    c1, c2 = cols[0], cols[-1]
    try:
        return crop_bbox(grid, r1, c1, r2, c2)
    except Exception:
        return None


# ============================================================
# DSL OPS: RENDER
# ============================================================

def _render_object_safe(obj: Optional[Object]) -> Optional[Grid]:
    if obj is None:
        return None
    try:
        r1, c1, r2, c2 = obj["bbox"]
        h, w = r2 - r1 + 1, c2 - c1 + 1
        if h <= 0 or w <= 0 or h > 100 or w > 100:
            return None
        out = [[0] * w for _ in range(h)]

        if obj.get("multicolor") and obj.get("grid_ref"):
            grid_ref = _ensure_raw(obj["grid_ref"])
            if grid_ref:
                for r, c in obj["cells"]:
                    if 0 <= r - r1 < h and 0 <= c - c1 < w:
                        out[r - r1][c - c1] = grid_ref[r][c]
        else:
            color = obj.get("color", 1)
            for r, c in obj["cells"]:
                if 0 <= r - r1 < h and 0 <= c - c1 < w:
                    out[r - r1][c - c1] = color
        return out
    except Exception:
        return None


def _render_all_objects(grid: Grid, objects: list) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not objects or not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None
    result = [[0] * w for _ in range(h)]
    for obj in objects:
        color = obj.get("color", 1)
        for r, c in obj.get("cells", []):
            if 0 <= r < h and 0 <= c < w:
                if obj.get("multicolor") and obj.get("grid_ref"):
                    ref = _ensure_raw(obj["grid_ref"])
                    if ref:
                        result[r][c] = ref[r][c]
                else:
                    result[r][c] = color
    return result


# ============================================================
# DSL OPS: PANELS Y DIVISION
# ============================================================

def _find_horizontal_dividers(grid: Grid, color: int = 0) -> List[int]:
    grid = _ensure_raw(grid)
    if not grid:
        return []
    h, w = _grid_dims(grid)
    return [r for r in range(h) if all(grid[r][c] == color for c in range(w))]


def _find_vertical_dividers(grid: Grid, color: int = 0) -> List[int]:
    grid = _ensure_raw(grid)
    if not grid:
        return []
    h, w = _grid_dims(grid)
    return [c for c in range(w) if all(grid[r][c] == color for r in range(h))]


def _split_by_dividers(grid: Grid) -> Optional[List[Grid]]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None

    for div_color in range(10):
        h_divs = _find_horizontal_dividers(grid, div_color)
        v_divs = _find_vertical_dividers(grid, div_color)

        if len(h_divs) >= 1 or len(v_divs) >= 1:
            row_bounds = sorted(set([0] + [d + 1 for d in h_divs] + [h]))
            col_bounds = sorted(set([0] + [d + 1 for d in v_divs] + [w]))

            subgrids = []
            for i in range(len(row_bounds) - 1):
                for j in range(len(col_bounds) - 1):
                    r1, r2 = row_bounds[i], row_bounds[i + 1] - 1
                    c1, c2 = col_bounds[j], col_bounds[j + 1] - 1
                    if r1 > r2 or c1 > c2:
                        continue
                    try:
                        sub = crop_bbox(grid, r1, c1, r2, c2)
                    except Exception:
                        continue
                    if sub and any(
                        sub[r][c] != div_color
                        for r in range(len(sub))
                        for c in range(len(sub[0]))
                    ):
                        subgrids.append(sub)

            if len(subgrids) >= 2:
                return subgrids
    return None


def _extract_panels(grid: Grid, n_rows: int, n_cols: int) -> Optional[List[Grid]]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h % n_rows != 0 or w % n_cols != 0:
        return None

    ph, pw = h // n_rows, w // n_cols
    panels = []
    for pr in range(n_rows):
        for pc in range(n_cols):
            r1, c1 = pr * ph, pc * pw
            r2, c2 = r1 + ph - 1, c1 + pw - 1
            try:
                panel = crop_bbox(grid, r1, c1, r2, c2)
                panels.append(panel)
            except Exception:
                return None
    return panels


# ============================================================
# DSL OPS: PATTERN COMPLETION
# ============================================================

def _detect_pattern_period(grid: Grid, axis: str = "row") -> Optional[int]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None

    if axis == "row":
        for p in range(1, h // 2 + 1):
            if h % p == 0:
                match = True
                for i in range(0, h, p):
                    for j in range(p):
                        if grid[i + j] != grid[j]:
                            match = False
                            break
                    if not match:
                        break
                if match:
                    return p
    else:
        for p in range(1, w // 2 + 1):
            if w % p == 0:
                match = True
                for i in range(0, w, p):
                    for j in range(p):
                        if any(grid[r][i + j] != grid[r][j] for r in range(h)):
                            match = False
                            break
                    if not match:
                        break
                if match:
                    return p
    return None


def _repeat_pattern(grid: Grid, times: int, axis: str = "row") -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if not grid:
        return None
    h, w = _grid_dims(grid)
    if h == 0 or w == 0:
        return None

    period = _detect_pattern_period(grid, axis)
    if period is None:
        period = 1

    if axis == "row":
        base = grid[:period]
        return [base[i % period] for i in range(period * times)]
    else:
        result = []
        for r in range(h):
            row = []
            for _ in range(times):
                row.extend(grid[r][:period])
            result.append(row)
        return result


# ============================================================
# PROGRAM EXECUTION
# ============================================================

def _apply_program(
    program_ops: List[Dict[str, Any]],
    grid: Grid,
    expected_output: Optional[Grid] = None,
    use_cache: bool = True,
    use_pruning: bool = False,
) -> Optional[Grid]:
    grid = _ensure_raw(grid)
    if grid is None:
        return None
    if expected_output is not None:
        expected_output = _ensure_raw(expected_output)

    env_grid = grid
    current = grid

    try:
        for step in program_ops:
            fn = step["fn"]
            mode = step["mode"]
            op_name = step.get("name", "?")

            cache_key = None
            if (use_cache and SearchConfig.CACHE_ENABLED
                    and mode in ("grid", "grid_to_mask")):
                src = current if mode == "grid" else env_grid
                if isinstance(src, list):
                    gh = _grid_hash(src)
                    cache_key = _cache.make_key(op_name, gh)
                    cached, found = _cache.get(cache_key)
                    if found:
                        current = cached
                        continue

            if mode == "grid":
                current = fn(current)
            elif mode == "objects_from_grid":
                current = fn(env_grid)
            elif mode == "objects_to_object":
                current = fn(current)
            elif mode == "object_to_bbox":
                current = fn(current)
            elif mode == "grid_and_bbox":
                current = fn(env_grid, current)
            elif mode == "object_to_grid":
                current = fn(current)
            elif mode == "grid_to_mask":
                current = fn(env_grid)
            elif mode == "grid_and_mask":
                current = fn(env_grid, current)
            elif mode == "objects_to_grid":
                current = fn(env_grid, current)
            else:
                return None

            if current is None:
                return None

            if cache_key is not None:
                _cache.put(cache_key, current)

            if use_pruning and SearchConfig.PRUNING_ENABLED:
                if isinstance(current, list) and len(current) > 0:
                    if isinstance(current[0], list):
                        if _pruner.should_prune(current, expected_output):
                            return None
                    elif isinstance(current[0], dict):
                        if _pruner.should_prune_objects(current):
                            return None

        return current

    except Exception:
        return None


# ============================================================
# BACKTRACKING SEARCH
# ============================================================

class BacktrackingSearch:
    TRANSFORMS = [
        ("rot90", _rotate_90),
        ("rot180", _rotate_180),
        ("rot270", _rotate_270),
        ("flip_h", _flip_horizontal),
        ("flip_v", _flip_vertical),
        ("transpose", _transpose),
        ("crop_to_content", _crop_to_content),
    ]

    @classmethod
    def search_with_backtrack(
        cls,
        base_program: List[Dict[str, Any]],
        train_pairs: list,
        max_depth: int = 3,
        deadline: float = None,
    ) -> Optional[List[Dict[str, Any]]]:
        best = None
        best_score = -1.0

        if cls._validates(base_program, train_pairs):
            return base_program

        c, t, s = _train_score_of_program(base_program, train_pairs)
        if s > best_score:
            best = base_program
            best_score = s

        if max_depth <= 0:
            return best if best_score >= SearchConfig.MIN_PARTIAL_SCORE else None

        for name, fn in cls.TRANSFORMS:
            if deadline and time.time() > deadline:
                break
            augmented = base_program + [{"name": name, "fn": fn, "mode": "grid"}]
            if cls._validates(augmented, train_pairs):
                return augmented
            c, t, s = _train_score_of_program(augmented, train_pairs)
            if s > best_score:
                best = augmented
                best_score = s

        if len(base_program) >= 2:
            for name, fn in cls.TRANSFORMS:
                if deadline and time.time() > deadline:
                    break
                augmented = (
                    base_program[:-1]
                    + [{"name": name, "fn": fn, "mode": "grid"}]
                    + [base_program[-1]]
                )
                if cls._validates(augmented, train_pairs):
                    return augmented
                c, t, s = _train_score_of_program(augmented, train_pairs)
                if s > best_score:
                    best = augmented
                    best_score = s

        if max_depth >= 2:
            for name1, fn1 in cls.TRANSFORMS:
                for name2, fn2 in cls.TRANSFORMS:
                    if deadline and time.time() > deadline:
                        break
                    augmented = base_program + [
                        {"name": name1, "fn": fn1, "mode": "grid"},
                        {"name": name2, "fn": fn2, "mode": "grid"},
                    ]
                    if cls._validates(augmented, train_pairs):
                        return augmented
                    c, t, s = _train_score_of_program(augmented, train_pairs)
                    if s > best_score:
                        best = augmented
                        best_score = s

        return best if best_score >= SearchConfig.MIN_PARTIAL_SCORE else None

    @staticmethod
    def _validates(program_ops, train_pairs) -> bool:
        for pair in train_pairs:
            inp = _ensure_raw(pair["input"])
            out = _ensure_raw(pair["output"])
            pred = _apply_program(program_ops, inp, expected_output=out, use_pruning=False, use_cache=False)
            if pred is None or not _same_grid(pred, out):
                return False
        return True


# ============================================================
# HYPOTHESIS MERGING
# ============================================================

class HypothesisMerger:
    @staticmethod
    def generate_compositions() -> List[List[Dict[str, Any]]]:
        extractions = [
            [{"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"}],
            [{"name": "extract_multicolor", "fn": _extract_objects_multicolor, "mode": "objects_from_grid"}],
        ]

        selections_object = [
            [{"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"}],
            [{"name": "select_smallest", "fn": _select_smallest, "mode": "objects_to_object"}],
            [{"name": "select_unique_color", "fn": _select_unique_color, "mode": "objects_to_object"}],
            [{"name": "select_most_common", "fn": _select_most_common_color, "mode": "objects_to_object"}],
            [{"name": "select_second_largest", "fn": _select_second_largest, "mode": "objects_to_object"}],
            [{"name": "select_topleft", "fn": lambda xs: _select_by_position(xs, "topleft"), "mode": "objects_to_object"}],
            [{"name": "select_topright", "fn": lambda xs: _select_by_position(xs, "topright"), "mode": "objects_to_object"}],
            [{"name": "select_bottomleft", "fn": lambda xs: _select_by_position(xs, "bottomleft"), "mode": "objects_to_object"}],
            [{"name": "select_bottomright", "fn": lambda xs: _select_by_position(xs, "bottomright"), "mode": "objects_to_object"}],
            [{"name": "select_center", "fn": lambda xs: _select_by_position(xs, "center"), "mode": "objects_to_object"}],
        ]

        selections_objects = [
            [{"name": "all_except_largest", "fn": _select_all_except_largest, "mode": "objects_to_object"}],
            [{"name": "all_except_smallest", "fn": _select_all_except_smallest, "mode": "objects_to_object"}],
        ]

        renders_direct = [
            [{"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"}],
        ]

        renders_bbox = [
            [
                {"name": "bbox_of_object", "fn": _bbox_of_object, "mode": "object_to_bbox"},
                {"name": "crop_bbox", "fn": _crop_bbox_op, "mode": "grid_and_bbox"},
            ],
        ]

        post_transforms = [
            [],
            [{"name": "rot90", "fn": _rotate_90, "mode": "grid"}],
            [{"name": "rot180", "fn": _rotate_180, "mode": "grid"}],
            [{"name": "rot270", "fn": _rotate_270, "mode": "grid"}],
            [{"name": "flip_h", "fn": _flip_horizontal, "mode": "grid"}],
            [{"name": "flip_v", "fn": _flip_vertical, "mode": "grid"}],
            [{"name": "transpose", "fn": _transpose, "mode": "grid"}],
            [{"name": "crop_to_content", "fn": _crop_to_content, "mode": "grid"}],
            [{"name": "gravity_down", "fn": _gravity_down, "mode": "grid"}],
            [{"name": "gravity_up", "fn": _gravity_up, "mode": "grid"}],
        ]

        programs = []

        for ext in extractions:
            for sel in selections_object:
                for render in renders_direct + renders_bbox:
                    for post in post_transforms:
                        prog = ext + sel + render + post
                        if len(prog) <= SearchConfig.MAX_PROGRAM_DEPTH:
                            programs.append(prog)

        for ext in extractions:
            for sel in selections_object:
                for render in renders_direct + renders_bbox:
                    for t1 in post_transforms[:7]:
                        for t2 in post_transforms[:5]:
                            prog = ext + sel + render + t1 + t2
                            if len(prog) <= SearchConfig.MAX_PROGRAM_DEPTH:
                                programs.append(prog)

        return programs


# ============================================================
# CANDIDATE PROGRAMS
# ============================================================

def _candidate_programs() -> List[List[Dict[str, Any]]]:
    programs = []

    programs.extend([
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"},
            {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
        ],
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_smallest", "fn": _select_smallest, "mode": "objects_to_object"},
            {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
        ],
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_unique_color", "fn": _select_unique_color, "mode": "objects_to_object"},
            {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
        ],
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"},
            {"name": "bbox_of_object", "fn": _bbox_of_object, "mode": "object_to_bbox"},
            {"name": "crop_bbox", "fn": _crop_bbox_op, "mode": "grid_and_bbox"},
        ],
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_smallest", "fn": _select_smallest, "mode": "objects_to_object"},
            {"name": "bbox_of_object", "fn": _bbox_of_object, "mode": "object_to_bbox"},
            {"name": "crop_bbox", "fn": _crop_bbox_op, "mode": "grid_and_bbox"},
        ],
        [
            {"name": "nonzero_mask", "fn": _nonzero_mask, "mode": "grid_to_mask"},
            {"name": "crop_mask", "fn": _crop_mask, "mode": "grid_and_mask"},
        ],
        [
            {"name": "crop_to_content", "fn": _crop_to_content, "mode": "grid"},
        ],
    ])

        # ========================================================
    # 🔥 NEW: Structural Object Transform Candidates
    # ========================================================

    programs.extend([

        # Normalize object to origin
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"},
            {"name": "translate_to_origin", "fn": op_translate_to_origin, "mode": "object_to_grid"},
        ],

        # Duplicate largest object right
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"},
            {"name": "duplicate_object_right", "fn": op_duplicate_object_right, "mode": "object_to_grid"},
        ],

        # Duplicate largest object down
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"},
            {"name": "duplicate_object_down", "fn": op_duplicate_object_down, "mode": "object_to_grid"},
        ],

        # Duplicate smallest object right
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_smallest", "fn": _select_smallest, "mode": "objects_to_object"},
            {"name": "duplicate_object_right", "fn": op_duplicate_object_right, "mode": "object_to_grid"},
        ],
    ])
    
    geometric = [
        ("rot90", _rotate_90), ("rot180", _rotate_180),
        ("rot270", _rotate_270), ("flip_h", _flip_horizontal),
        ("flip_v", _flip_vertical), ("transpose", _transpose),
    ]
    for name, fn in geometric:
        programs.append([{"name": name, "fn": fn, "mode": "grid"}])

    for n1, f1 in geometric:
        for n2, f2 in geometric:
            if n1 != n2:
                programs.append([
                    {"name": n1, "fn": f1, "mode": "grid"},
                    {"name": n2, "fn": f2, "mode": "grid"},
                ])

    for name, fn in geometric:
        programs.append([
            {"name": "crop_to_content", "fn": _crop_to_content, "mode": "grid"},
            {"name": name, "fn": fn, "mode": "grid"},
        ])

    gravity_ops = [
        ("gravity_down", _gravity_down), ("gravity_up", _gravity_up),
        ("gravity_left", _gravity_left), ("gravity_right", _gravity_right),
    ]
    for name, fn in gravity_ops:
        programs.append([{"name": name, "fn": fn, "mode": "grid"}])

    sym_ops = [
        ("complete_h_sym", _complete_horizontal_symmetry),
        ("complete_v_sym", _complete_vertical_symmetry),
        ("complete_4fold_sym", _complete_4fold_symmetry),
    ]
    for name, fn in sym_ops:
        programs.append([{"name": name, "fn": fn, "mode": "grid"}])

    programs.extend(HypothesisMerger.generate_compositions())

    programs.extend([
        [
            {"name": "extract_multicolor", "fn": _extract_objects_multicolor, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"},
            {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
        ],
        [
            {"name": "extract_multicolor", "fn": _extract_objects_multicolor, "mode": "objects_from_grid"},
            {"name": "select_smallest", "fn": _select_smallest, "mode": "objects_to_object"},
            {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
        ],
    ])

    seen = set()
    unique = []
    for prog in programs:
        name = _program_name(prog)
        if name not in seen:
            seen.add(name)
            unique.append(prog)

    return unique


# ============================================================
# AUTO-INFERRED PROGRAMS
# ============================================================

def _generate_color_programs(task: dict) -> List[List[Dict[str, Any]]]:
    train_pairs = task.get("train", [])
    programs = []
    if not train_pairs:
        return programs

    pair = train_pairs[0]
    inp = _ensure_raw(pair["input"])
    out = _ensure_raw(pair["output"])
    if inp is None or out is None:
        return programs

    h1, w1 = _grid_dims(inp)
    h2, w2 = _grid_dims(out)
    if h1 != h2 or w1 != w2:
        return programs

    color_map: Dict[int, Set[int]] = {}
    for r in range(h1):
        for c in range(w1):
            ci, co = inp[r][c], out[r][c]
            if ci != co:
                if ci not in color_map:
                    color_map[ci] = set()
                color_map[ci].add(co)

    for from_c, to_set in color_map.items():
        if len(to_set) == 1:
            to_c = list(to_set)[0]

            def make_recolor(fc=from_c, tc=to_c):
                return lambda g: _recolor(g, fc, tc)

            programs.append([{
                "name": f"recolor_{from_c}_to_{to_c}",
                "fn": make_recolor(),
                "mode": "grid",
            }])

    if len(color_map) == 2:
        colors = list(color_map.keys())
        a, b = colors[0], colors[1]
        if color_map.get(a) == {b} and color_map.get(b) == {a}:
            def make_swap(ca=a, cb=b):
                return lambda g: _swap_colors(g, ca, cb)

            programs.append([{
                "name": f"swap_{a}_{b}",
                "fn": make_swap(),
                "mode": "grid",
            }])

    if color_map:
        simple_map = {k: list(v)[0] for k, v in color_map.items() if len(v) == 1}
        if simple_map:
            def make_map(cm=simple_map):
                return lambda g: _map_colors(g, cm)
            programs.append([{
                "name": "map_colors_auto",
                "fn": make_map(),
                "mode": "grid",
            }])

    for color in range(10):
        preserved = True
        found = False
        for r in range(h1):
            for c in range(w1):
                if inp[r][c] == color:
                    found = True
                    if out[r][c] != color:
                        preserved = False
                        break
            if not preserved:
                break
        if preserved and found:
            programs.append([{
                "name": f"keep_only_{color}",
                "fn": lambda g, col=color: _keep_only_color(g, col),
                "mode": "grid",
            }])

    return programs


def _generate_tiling_programs(task: dict) -> List[List[Dict[str, Any]]]:
    programs = []
    train_pairs = task.get("train", [])
    if not train_pairs:
        return programs

    pair = train_pairs[0]
    inp = _ensure_raw(pair["input"])
    out = _ensure_raw(pair["output"])
    if inp is None or out is None:
        return programs

    hi, wi = _grid_dims(inp)
    ho, wo = _grid_dims(out)
    if hi == 0 or wi == 0:
        return programs

    if ho % hi == 0 and wo % wi == 0:
        th, tw = ho // hi, wo // wi
        if 1 < th <= 10 and 1 < tw <= 10:
            def make_tile(t_h=th, t_w=tw):
                return lambda g: _tile_grid(g, t_h, t_w)
            programs.append([{
                "name": f"tile_{th}x{tw}",
                "fn": make_tile(),
                "mode": "grid",
            }])

    if ho % hi == 0 and wo % wi == 0:
        fh, fw = ho // hi, wo // wi
        if fh == fw and fh > 1 and fh <= 10:
            def make_upscale(f=fh):
                return lambda g: _upscale(g, f)
            programs.append([{
                "name": f"upscale_{fh}x",
                "fn": make_upscale(),
                "mode": "grid",
            }])

    if hi % ho == 0 and wi % wo == 0:
        fd = hi // ho
        if fd > 1 and fd <= 10:
            def make_downscale_maj(f=fd):
                return lambda g: _downscale_majority(g, f)
            programs.append([{
                "name": f"downscale_majority_{fd}x",
                "fn": make_downscale_maj(),
                "mode": "grid",
            }])

            def make_downscale_nz(f=fd):
                return lambda g: _downscale_nonzero(g, f)
            programs.append([{
                "name": f"downscale_nonzero_{fd}x",
                "fn": make_downscale_nz(),
                "mode": "grid",
            }])

    return programs


def _generate_panel_programs(task: dict) -> List[List[Dict[str, Any]]]:
    programs = []
    train_pairs = task.get("train", [])
    if not train_pairs:
        return programs

    pair = train_pairs[0]
    inp = _ensure_raw(pair["input"])
    out = _ensure_raw(pair["output"])
    if inp is None or out is None:
        return programs

    for n_rows, n_cols in [(2, 1), (1, 2), (2, 2), (3, 1), (1, 3), (3, 3)]:
        panels = _extract_panels(inp, n_rows, n_cols)
        if panels is None:
            continue

        for idx, panel in enumerate(panels):
            if _same_grid(panel, out):
                ok = True
                for p in train_pairs[1:]:
                    p_inp = _ensure_raw(p["input"])
                    p_out = _ensure_raw(p["output"])
                    p_panels = _extract_panels(p_inp, n_rows, n_cols)
                    if p_panels is None or idx >= len(p_panels):
                        ok = False
                        break
                    if not _same_grid(p_panels[idx], p_out):
                        ok = False
                        break
                if ok:
                    def make_select_panel(nr=n_rows, nc=n_cols, i=idx):
                        return lambda g: _extract_panels(g, nr, nc)[i] if _extract_panels(g, nr, nc) else None
                    programs.append([{
                        "name": f"panel_{n_rows}x{n_cols}_select_{idx}",
                        "fn": make_select_panel(),
                        "mode": "grid",
                    }])

        if len(panels) >= 2:
            candidate = panels[0]
            for p in panels[1:]:
                candidate = _overlay(candidate, p)
                if candidate is None:
                    break
            if candidate and _same_grid(candidate, out):
                ok = True
                for p in train_pairs[1:]:
                    p_inp = _ensure_raw(p["input"])
                    p_out = _ensure_raw(p["output"])
                    p_panels = _extract_panels(p_inp, n_rows, n_cols)
                    if p_panels is None or len(p_panels) < 2:
                        ok = False
                        break
                    cand = p_panels[0]
                    for pp in p_panels[1:]:
                        cand = _overlay(cand, pp)
                        if cand is None:
                            break
                    if cand is None or not _same_grid(cand, p_out):
                        ok = False
                        break
                if ok:
                    def make_overlay_panels(nr=n_rows, nc=n_cols):
                        def _overlay_all(g):
                            ps = _extract_panels(g, nr, nc)
                            if ps is None or len(ps) == 0:
                                return None
                            result = ps[0]
                            for p in ps[1:]:
                                result = _overlay(result, p)
                                if result is None:
                                    return None
                            return result
                        return _overlay_all

                    programs.append([{
                        "name": f"panel_{n_rows}x{n_cols}_overlay",
                        "fn": make_overlay_panels(),
                        "mode": "grid",
                    }])

    return programs


def _generate_bg_programs(task: dict) -> List[List[Dict[str, Any]]]:
    programs = []
    train_pairs = task.get("train", [])
    if not train_pairs:
        return programs

    pair = train_pairs[0]
    inp = _ensure_raw(pair["input"])
    if inp is None:
        return programs

    bg = _detect_background(inp)

    programs.append([
        {
            "name": f"extract_ignore_bg_{bg}",
            "fn": lambda g, b=bg: _extract_objects_with_bg(g, b),
            "mode": "objects_from_grid",
        },
        {"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"},
        {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
    ])

    programs.append([
        {
            "name": f"extract_ignore_bg_{bg}",
            "fn": lambda g, b=bg: _extract_objects_with_bg(g, b),
            "mode": "objects_from_grid",
        },
        {"name": "select_smallest", "fn": _select_smallest, "mode": "objects_to_object"},
        {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
    ])

    return programs


# ============================================================
# SCORING
# ============================================================

def _score_program(program_ops: List[Dict[str, Any]], train_pairs: list) -> float:
    cost = len(program_ops) * SearchConfig.COST_WEIGHT
    success = 0
    for pair in train_pairs:
        inp = _ensure_raw(pair["input"])
        out = _ensure_raw(pair["output"])
        pred = _apply_program(program_ops, inp, expected_output=out, use_pruning=False, use_cache=False)
        if pred is not None and _same_grid(pred, out):
            success += 1
    generality = (len(train_pairs) - success) * SearchConfig.GENERALITY_WEIGHT
    return cost + generality


# ============================================================
# INFERENCE
# ============================================================

def infer_dsl_program(task: dict) -> Optional[Dict[str, Any]]:
    _cache.clear()
    start_time = time.time()
    deadline = start_time + SearchConfig.TIMEOUT_SEC
    train_pairs = task.get("train", [])
    if not train_pairs:
        return None

    programs = _candidate_programs()
    programs.extend(_generate_color_programs(task))
    programs.extend(_generate_tiling_programs(task))
    programs.extend(_generate_panel_programs(task))
    programs.extend(_generate_bg_programs(task))

    seen = set()
    unique_programs = []
    for p in programs:
        n = _program_name(p)
        if n not in seen:
            seen.add(n)
            unique_programs.append(p)

    valid = []
    best_partial = None
    best_partial_score = -1.0

    for program_ops in unique_programs[:SearchConfig.MAX_PROGRAMS_STANDARD]:
        if time.time() > deadline:
            break

        correct, total, score = _train_score_of_program(program_ops, train_pairs)

        if score == 1.0:
            valid.append({
                "name": _program_name(program_ops),
                "program_ops": program_ops,
                "cost": len(program_ops),
                "score": _score_program(program_ops, train_pairs),
                "train_score": score,
                "train_correct": correct,
                "train_total": total,
            })
        elif score >= SearchConfig.MIN_PARTIAL_SCORE and score > best_partial_score:
            best_partial_score = score
            best_partial = {
                "name": _program_name(program_ops),
                "program_ops": program_ops,
                "cost": len(program_ops),
                "score": _score_program(program_ops, train_pairs),
                "train_score": score,
                "train_correct": correct,
                "train_total": total,
                "partial": True,
            }

    if not valid and SearchConfig.BACKTRACK_TRANSFORMS:
        base_programs = unique_programs[:80]
        for base in base_programs:
            if time.time() > deadline:
                break
            augmented = BacktrackingSearch.search_with_backtrack(
                base,
                train_pairs,
                max_depth=SearchConfig.MAX_BACKTRACK_DEPTH,
                deadline=deadline,
            )
            if augmented is not None:
                correct, total, score = _train_score_of_program(augmented, train_pairs)
                if score == 1.0:
                    valid.append({
                        "name": _program_name(augmented),
                        "program_ops": augmented,
                        "cost": len(augmented),
                        "score": _score_program(augmented, train_pairs),
                        "train_score": score,
                        "train_correct": correct,
                        "train_total": total,
                    })
                    break
                elif score >= SearchConfig.MIN_PARTIAL_SCORE and score > best_partial_score:
                    best_partial_score = score
                    best_partial = {
                        "name": _program_name(augmented),
                        "program_ops": augmented,
                        "cost": len(augmented),
                        "score": _score_program(augmented, train_pairs),
                        "train_score": score,
                        "train_correct": correct,
                        "train_total": total,
                        "partial": True,
                    }

    if valid:
        valid.sort(key=lambda x: (x["score"], x["cost"], x["name"]))
        return valid[0]

    return best_partial


def apply_dsl_program(program_info: Dict[str, Any], task: dict) -> Optional[Dict[str, Any]]:
    if program_info is None:
        return None

    program_ops = program_info["program_ops"]

    train_predictions = []
    for pair in task.get("train", []):
        inp = _ensure_raw(pair["input"])
        pred = _apply_program(program_ops, inp, use_pruning=False)
        if pred is None:
            return None
        train_predictions.append(pred)

    test_predictions = []
    for pair in task.get("test", []):
        inp = _ensure_raw(pair["input"])
        pred = _apply_program(program_ops, inp, use_pruning=False)
        if pred is None:
            return None
        test_predictions.append(pred)

    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "program": [_program_name(program_ops)],
    }


def solve_with_dsl(task: dict) -> Optional[Dict[str, Any]]:
    program = infer_dsl_program(task)
    if program is None:
        return None
    result = apply_dsl_program(program, task)
    if result is None:
        return None
    result["program_info"] = program
    return result


# ============================================================
# AGGRESSIVE SOLVER
# ============================================================

def infer_dsl_program_aggressive(
    task: dict,
    dsl_bias: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    _cache.clear()
    start_time = time.time()
    deadline = start_time + SearchConfig.TIMEOUT_AGGRESSIVE
    train_pairs = task.get("train", [])
    if not train_pairs:
        return None

    programs = _candidate_programs()
    programs.extend(_generate_color_programs(task))
    programs.extend(_generate_tiling_programs(task))
    programs.extend(_generate_panel_programs(task))
    programs.extend(_generate_bg_programs(task))

        # ========================================================
    # PROFILE-GUIDED FILTERING
    # ========================================================

    if dsl_bias is not None:
        allowed = set(dsl_bias.get("allowed_families", []))
        forbidden = set(dsl_bias.get("forbidden_families", []))

        filtered_programs = []

        for prog in programs:
            families = _program_family(prog)

            if allowed and not families.intersection(allowed):
                continue

            if forbidden and families.intersection(forbidden):
                continue

            filtered_programs.append(prog)

        if filtered_programs:
            programs = filtered_programs

    seen = set()
    unique_programs = []
    for p in programs:
        n = _program_name(p)
        if n not in seen:
            seen.add(n)
            unique_programs.append(p)

    best_partial = None
    best_partial_score = -1.0
    # Depth adaptativo
    max_programs = SearchConfig.MAX_PROGRAMS_AGGRESSIVE

    if dsl_bias is not None:
        depth_hint = dsl_bias.get("max_programs")
        if depth_hint is not None:
            max_programs = min(max_programs, depth_hint)

    for program_ops in unique_programs[:max_programs]:
        if time.time() > deadline:
            break

        correct, total, score = _train_score_of_program(program_ops, train_pairs)

        if score == 1.0:
            return {
                "name": _program_name(program_ops),
                "program_ops": program_ops,
                "cost": len(program_ops),
                "score": len(program_ops),
                "train_score": score,
                "train_correct": correct,
                "train_total": total,
                "aggressive": True,
            }

        if score >= SearchConfig.MIN_PARTIAL_SCORE and score > best_partial_score:
            best_partial_score = score
            best_partial = {
                "name": _program_name(program_ops),
                "program_ops": program_ops,
                "cost": len(program_ops),
                "score": len(program_ops) + (1.0 - score),
                "train_score": score,
                "train_correct": correct,
                "train_total": total,
                "aggressive": True,
                "partial": True,
            }

    base_candidates = [
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_largest", "fn": _select_largest, "mode": "objects_to_object"},
            {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
        ],
        [
            {"name": "extract_objects", "fn": _extract_objects, "mode": "objects_from_grid"},
            {"name": "select_smallest", "fn": _select_smallest, "mode": "objects_to_object"},
            {"name": "render_object", "fn": _render_object_safe, "mode": "object_to_grid"},
        ],
        [
            {"name": "nonzero_mask", "fn": _nonzero_mask, "mode": "grid_to_mask"},
            {"name": "crop_mask", "fn": _crop_mask, "mode": "grid_and_mask"},
        ],
    ]

    for base in base_candidates:
        if time.time() > deadline:
            break
        augmented = BacktrackingSearch.search_with_backtrack(
            base, train_pairs, max_depth=3, deadline=deadline
        )
        if augmented:
            correct, total, score = _train_score_of_program(augmented, train_pairs)
            if score == 1.0:
                return {
                    "name": _program_name(augmented),
                    "program_ops": augmented,
                    "cost": len(augmented),
                    "score": len(augmented),
                    "train_score": score,
                    "train_correct": correct,
                    "train_total": total,
                    "aggressive": True,
                }
            if score >= SearchConfig.MIN_PARTIAL_SCORE and score > best_partial_score:
                best_partial_score = score
                best_partial = {
                    "name": _program_name(augmented),
                    "program_ops": augmented,
                    "cost": len(augmented),
                    "score": len(augmented) + (1.0 - score),
                    "train_score": score,
                    "train_correct": correct,
                    "train_total": total,
                    "aggressive": True,
                    "partial": True,
                }

    return best_partial


def apply_dsl_program_aggressive(program_info: Dict[str, Any], task: dict) -> Optional[Dict[str, Any]]:
    if program_info is None:
        return None

    program_ops = program_info["program_ops"]

    train_predictions = []
    for pair in task.get("train", []):
        inp = _ensure_raw(pair["input"])
        pred = _apply_program(program_ops, inp, use_pruning=False, use_cache=True)
        if pred is None:
            return None
        train_predictions.append(pred)

    test_predictions = []
    for pair in task.get("test", []):
        inp = _ensure_raw(pair["input"])
        pred = _apply_program(program_ops, inp, use_pruning=False, use_cache=True)
        if pred is None:
            return None
        test_predictions.append(pred)

    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "program": [_program_name(program_ops)],
        "aggressive": True,
    }


def solve_dsl_aggressive(
    task: dict,
    dsl_bias: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    program = infer_dsl_program_aggressive(task, dsl_bias=dsl_bias)
    if program is None:
        return None

    result = apply_dsl_program_aggressive(program, task)
    if result is None:
        return None

    result["program_info"] = program
    return result


# ============================================================
# MULTI-STRATEGY SOLVER
# ============================================================

def solve_with_dsl_multi(task: dict) -> Optional[Dict[str, Any]]:
    result = solve_dsl_aggressive(task, dsl_bias=None)
    if result is not None:
        return result

    result = solve_with_dsl(task)
    if result is not None:
        return result

    train_pairs = task.get("train", [])
    if not train_pairs:
        return None

    try:
        first_inp = _ensure_raw(train_pairs[0]["input"])
        first_out = _ensure_raw(train_pairs[0]["output"])
        if first_inp is None or first_out is None:
            return None
    except Exception:
        return None

    return None

# ============================================================
# ALIAS PÚBLICO - requerido por el runner
# ============================================================

def solve_task_dsl(task: dict) -> Optional[Dict[str, Any]]:
    """
    Alias público principal. Intenta múltiples estrategias DSL.
    Retorna dict con test_predictions o None.
    """
    return solve_with_dsl_multi(task)

# ============================================================
# PATRONES AVANZADOS
# ============================================================

def _copy_grid(g: Grid) -> Grid:
    g = _ensure_raw(g)
    return [row[:] for row in g] if g else g


def pad_to_square(g: Grid) -> Grid:
    g = _ensure_raw(g)
    if not g:
        return g

    h, w = _grid_dims(g)
    if h == w:
        return g

    size = max(h, w)
    result = [[0] * size for _ in range(size)]

    for r in range(h):
        for c in range(w):
            result[r][c] = g[r][c]

    return result


def remove_single_pixels(g: Grid) -> Grid:
    g = _ensure_raw(g)
    if not g:
        return g

    result = _copy_grid(g)
    h, w = _grid_dims(g)

    for r in range(h):
        for c in range(w):
            if result[r][c] == 0:
                continue

            neighbors = 0
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    if result[nr][nc] != 0:
                        neighbors += 1

            if neighbors == 0:
                result[r][c] = 0

    return result


def connect_diagonals(g: Grid) -> Grid:
    g = _ensure_raw(g)
    if not g:
        return g

    result = _copy_grid(g)
    h, w = _grid_dims(g)

    for r in range(h - 1):
        for c in range(w - 1):
            if result[r][c] != 0 and result[r + 1][c + 1] != 0:
                if result[r][c + 1] == 0:
                    result[r][c + 1] = result[r][c]
                if result[r + 1][c] == 0:
                    result[r + 1][c] = result[r][c]

    return result


def mirror_left_to_right_full(g: Grid) -> Grid:
    g = _ensure_raw(g)
    if not g:
        return g

    h, w = _grid_dims(g)

    if w % 2 != 0:
        return g

    half = w // 2
    result = _copy_grid(g)

    for r in range(h):
        for c in range(half):
            result[r][c] = result[r][w - 1 - c]

    return result


def count_colors_as_grid(g: Grid) -> Grid:
    from collections import Counter

    g = _ensure_raw(g)
    if not g:
        return g

    flat = [c for row in g for c in row if c != 0]
    counts = Counter(flat)

    if not counts:
        return g

    max_count = max(counts.values())
    result = []

    for color, count in sorted(counts.items()):
        row = [color] * count + [0] * (max_count - count)
        result.append(row)

    return result