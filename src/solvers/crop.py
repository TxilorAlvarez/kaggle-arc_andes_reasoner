"""
crop.py — ANDES REASONER Crop Solver Pro

Solver estratégico para tareas ARC de recorte/extracción.

Cubre:
- crop de contenido no-background
- background no-cero
- crop preservando subgrid real
- crop como máscara de foreground
- crop por objeto:
    - largest
    - smallest
    - topmost
    - bottommost
    - leftmost
    - rightmost
    - unique color
    - most/least frequent color object
    - by explicit color
- crop por bbox de color
- crop interior de frame/borde
- crop por márgenes fijos aprendidos
- crop por filas/columnas no-background o no-uniformes
- crop + transform:
    - rotate
    - mirror
    - transpose
- validación estricta en train para task solvers

Compatibilidad:
- solve_crop(grid) mantiene API original single-grid.
- solve_crop_task(task) retorna dict dinámico.
- solve(task) acepta task dict o grid.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Set
from collections import Counter


try:
    from src.io import Grid as IOGrid
except Exception:
    IOGrid = None

try:
    from src.grid_ops import grid_to_list
except Exception:
    grid_to_list = None

try:
    from src.objects import find_objects as external_find_objects
except Exception:
    external_find_objects = None


RawGrid = List[List[int]]
Object = Dict[str, Any]
Program = Callable[[RawGrid], Optional[RawGrid]]
NamedProgram = Tuple[str, Program, int, Dict[str, Any]]


# ============================================================
# NORMALIZATION / BASIC UTILS
# ============================================================

def _to_grid(grid: Any) -> Optional[RawGrid]:
    if grid is None:
        return None

    if hasattr(grid, "grid"):
        grid = grid.grid

    if hasattr(grid, "tolist"):
        try:
            grid = grid.tolist()
        except Exception:
            pass

    if grid_to_list is not None:
        try:
            grid = grid_to_list(grid)
        except Exception:
            pass

    if not isinstance(grid, list) or not grid:
        return None

    out: RawGrid = []

    for row in grid:
        if hasattr(row, "tolist"):
            try:
                row = row.tolist()
            except Exception:
                pass

        if isinstance(row, tuple):
            row = list(row)

        if not isinstance(row, list):
            return None

        try:
            out.append([int(x) for x in row])
        except Exception:
            return None

    if not out or not out[0]:
        return None

    w = len(out[0])
    if w <= 0:
        return None

    if any(len(row) != w for row in out):
        return None

    return out


def _wrap(grid: RawGrid) -> Any:
    if IOGrid is not None:
        try:
            return IOGrid(grid=grid)
        except Exception:
            pass
    return grid


def _valid_grid(grid: Any) -> bool:
    g = _to_grid(grid)
    return (
        isinstance(g, list)
        and len(g) > 0
        and isinstance(g[0], list)
        and len(g[0]) > 0
        and all(isinstance(row, list) and len(row) == len(g[0]) for row in g)
    )


def _dims(grid: RawGrid) -> Tuple[int, int]:
    return len(grid), len(grid[0]) if grid and grid[0] else 0


def _clone(grid: RawGrid) -> RawGrid:
    return [row[:] for row in grid]


def _make_canvas(h: int, w: int, fill: int = 0) -> RawGrid:
    return [[int(fill) for _ in range(w)] for _ in range(h)]


def _colors(grid: RawGrid) -> Set[int]:
    return set(int(v) for row in grid for v in row)


def _detect_background(grid: RawGrid) -> int:
    counts = Counter()

    for row in grid:
        for v in row:
            counts[int(v)] += 1

    return counts.most_common(1)[0][0] if counts else 0


def _background_candidates(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
) -> List[int]:
    vals = [0]

    for g in train_inputs + train_outputs + test_inputs:
        vals.append(_detect_background(g))

    return list(dict.fromkeys(vals))


def _all_colors(grids: List[RawGrid]) -> List[int]:
    s: Set[int] = set()
    for g in grids:
        s |= _colors(g)
    return sorted(s)


def _extract_task_grids(task: dict) -> Optional[Tuple[List[RawGrid], List[RawGrid], List[RawGrid]]]:
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_inputs: List[RawGrid] = []
    train_outputs: List[RawGrid] = []
    test_inputs: List[RawGrid] = []

    for ex in train:
        inp = _to_grid(ex.get("input"))
        out = _to_grid(ex.get("output"))

        if inp is None or out is None:
            return None

        train_inputs.append(inp)
        train_outputs.append(out)

    for ex in test:
        inp = _to_grid(ex.get("input") if isinstance(ex, dict) else ex)

        if inp is None:
            return None

        test_inputs.append(inp)

    return train_inputs, train_outputs, test_inputs


# ============================================================
# CROP BASICS
# ============================================================

def _crop_bbox(grid: RawGrid, bbox: Tuple[int, int, int, int]) -> Optional[RawGrid]:
    h, w = _dims(grid)
    r1, c1, r2, c2 = bbox

    if r1 < 0 or c1 < 0 or r2 >= h or c2 >= w:
        return None

    if r2 < r1 or c2 < c1:
        return None

    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def _bbox_of_cells(cells: List[Tuple[int, int]]) -> Optional[Tuple[int, int, int, int]]:
    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]

    return min(rs), min(cs), max(rs), max(cs)


def _content_bbox(grid: RawGrid, bg: int = 0) -> Optional[Tuple[int, int, int, int]]:
    h, w = _dims(grid)
    cells = [
        (r, c)
        for r in range(h)
        for c in range(w)
        if int(grid[r][c]) != int(bg)
    ]
    return _bbox_of_cells(cells)


def _crop_content(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    bbox = _content_bbox(grid, bg)
    if bbox is None:
        return None
    return _crop_bbox(grid, bbox)


def _crop_content_mask(grid: RawGrid, bg: int = 0, out_bg: int = 0) -> Optional[RawGrid]:
    bbox = _content_bbox(grid, bg)
    if bbox is None:
        return None

    r1, c1, r2, c2 = bbox
    out = _make_canvas(r2 - r1 + 1, c2 - c1 + 1, out_bg)

    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            if int(grid[r][c]) != int(bg):
                out[r - r1][c - c1] = int(grid[r][c])

    return out


def _crop_color_bbox(grid: RawGrid, color: int) -> Optional[RawGrid]:
    h, w = _dims(grid)
    cells = [
        (r, c)
        for r in range(h)
        for c in range(w)
        if int(grid[r][c]) == int(color)
    ]

    bbox = _bbox_of_cells(cells)
    if bbox is None:
        return None

    return _crop_bbox(grid, bbox)


def _crop_color_mask(grid: RawGrid, color: int, out_bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    cells = [
        (r, c)
        for r in range(h)
        for c in range(w)
        if int(grid[r][c]) == int(color)
    ]

    bbox = _bbox_of_cells(cells)
    if bbox is None:
        return None

    r1, c1, r2, c2 = bbox
    out = _make_canvas(r2 - r1 + 1, c2 - c1 + 1, out_bg)

    for r, c in cells:
        out[r - r1][c - c1] = int(color)

    return out


def _crop_margin(
    grid: RawGrid,
    top: int = 0,
    bottom: int = 0,
    left: int = 0,
    right: int = 0,
) -> Optional[RawGrid]:
    h, w = _dims(grid)

    r1 = top
    r2 = h - bottom
    c1 = left
    c2 = w - right

    if r1 < 0 or c1 < 0:
        return None

    if r2 <= r1 or c2 <= c1:
        return None

    return [row[c1:c2] for row in grid[r1:r2]]


def _crop_rows_cols(grid: RawGrid, rows: List[int], cols: List[int]) -> Optional[RawGrid]:
    h, w = _dims(grid)

    if not rows or not cols:
        return None

    if any(r < 0 or r >= h for r in rows):
        return None

    if any(c < 0 or c >= w for c in cols):
        return None

    return [[grid[r][c] for c in cols] for r in rows]


# ============================================================
# TRANSFORMS
# ============================================================

def _identity(g: RawGrid) -> RawGrid:
    return _clone(g)


def _mirror_h(g: RawGrid) -> RawGrid:
    return [row[::-1] for row in g]


def _mirror_v(g: RawGrid) -> RawGrid:
    return g[::-1]


def _rot90(g: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*g[::-1])]


def _rot180(g: RawGrid) -> RawGrid:
    return [row[::-1] for row in g[::-1]]


def _rot270(g: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*g)][::-1]


def _transpose(g: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*g)]


def _anti_transpose(g: RawGrid) -> RawGrid:
    return _rot180(_transpose(g))


def _transforms() -> List[Tuple[str, Callable[[RawGrid], RawGrid]]]:
    return [
        ("identity", _identity),
        ("mirror_h", _mirror_h),
        ("mirror_v", _mirror_v),
        ("rot90", _rot90),
        ("rot180", _rot180),
        ("rot270", _rot270),
        ("transpose", _transpose),
        ("anti_transpose", _anti_transpose),
    ]


# ============================================================
# OBJECT EXTRACTION
# ============================================================

def _standardize_obj(obj: Object) -> Optional[Object]:
    pixels = obj.get("pixels") or obj.get("cells")
    if not pixels:
        return None

    color = obj.get("color", obj.get("value", None))
    if color is None:
        return None

    pixels = [(int(r), int(c)) for r, c in pixels]
    color = int(color)

    rs = [r for r, _ in pixels]
    cs = [c for _, c in pixels]

    return {
        "pixels": pixels,
        "cells": pixels,
        "color": color,
        "size": len(pixels),
        "bbox": (min(rs), min(cs), max(rs), max(cs)),
    }


def _find_objects_custom(grid: RawGrid, bg: int = 0) -> List[Object]:
    h, w = _dims(grid)
    visited = [[False] * w for _ in range(h)]
    objects: List[Object] = []

    for r in range(h):
        for c in range(w):
            if visited[r][c]:
                continue

            if int(grid[r][c]) == int(bg):
                visited[r][c] = True
                continue

            color = int(grid[r][c])
            stack = [(r, c)]
            visited[r][c] = True
            pixels = []

            while stack:
                cr, cc = stack.pop()
                pixels.append((cr, cc))

                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc

                    if not (0 <= nr < h and 0 <= nc < w):
                        continue

                    if visited[nr][nc]:
                        continue

                    if int(grid[nr][nc]) != color:
                        continue

                    visited[nr][nc] = True
                    stack.append((nr, nc))

            obj = _standardize_obj({
                "pixels": pixels,
                "color": color,
            })

            if obj is not None:
                objects.append(obj)

    return objects


def _find_objects_safe(grid: RawGrid, bg: int = 0) -> List[Object]:
    if external_find_objects is not None and bg == 0:
        try:
            objs = external_find_objects(grid, bg_color=0)
            out = []
            for obj in objs:
                so = _standardize_obj(obj)
                if so is not None:
                    out.append(so)
            if out:
                return out
        except Exception:
            pass

    return _find_objects_custom(grid, bg)


def _obj_bbox(obj: Object) -> Tuple[int, int, int, int]:
    b = obj["bbox"]
    return int(b[0]), int(b[1]), int(b[2]), int(b[3])


def _obj_size(obj: Object) -> int:
    return int(obj.get("size", len(obj.get("pixels", []))))


def _obj_color(obj: Object) -> int:
    return int(obj["color"])


def _obj_top_left(obj: Object) -> Tuple[int, int]:
    r1, c1, _, _ = _obj_bbox(obj)
    return r1, c1


def _render_object_mask(obj: Object, out_bg: int = 0, color: Optional[int] = None) -> RawGrid:
    r1, c1, r2, c2 = _obj_bbox(obj)
    out = _make_canvas(r2 - r1 + 1, c2 - c1 + 1, out_bg)
    paint = _obj_color(obj) if color is None else int(color)

    for r, c in obj["pixels"]:
        out[r - r1][c - c1] = paint

    return out


def _crop_object_preserve(grid: RawGrid, obj: Object) -> Optional[RawGrid]:
    return _crop_bbox(grid, _obj_bbox(obj))


# ============================================================
# OBJECT SELECTORS
# ============================================================

def _select_largest(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_obj_size(o), -_obj_top_left(o)[0], -_obj_top_left(o)[1])) if objs else None


def _select_smallest(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_obj_size(o), _obj_top_left(o)[0], _obj_top_left(o)[1])) if objs else None


def _select_topmost(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_obj_bbox(o)[0], _obj_bbox(o)[1])) if objs else None


def _select_bottommost(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_obj_bbox(o)[2], -_obj_bbox(o)[1])) if objs else None


def _select_leftmost(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_obj_bbox(o)[1], _obj_bbox(o)[0])) if objs else None


def _select_rightmost(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_obj_bbox(o)[3], -_obj_bbox(o)[0])) if objs else None


def _select_unique_color(objs: List[Object]) -> Optional[Object]:
    if not objs:
        return None

    freq = Counter(_obj_color(o) for o in objs)
    cands = [o for o in objs if freq[_obj_color(o)] == 1]

    return cands[0] if len(cands) == 1 else None


def _select_most_frequent_color_object(objs: List[Object]) -> Optional[Object]:
    if not objs:
        return None

    freq = Counter(_obj_color(o) for o in objs)
    max_count = max(freq.values())
    colors = [c for c, n in freq.items() if n == max_count]

    if len(colors) != 1:
        return None

    cands = [o for o in objs if _obj_color(o) == colors[0]]
    return max(cands, key=lambda o: _obj_size(o)) if cands else None


def _select_least_frequent_color_object(objs: List[Object]) -> Optional[Object]:
    if not objs:
        return None

    freq = Counter(_obj_color(o) for o in objs)
    min_count = min(freq.values())
    colors = [c for c, n in freq.items() if n == min_count]

    if len(colors) != 1:
        return None

    cands = [o for o in objs if _obj_color(o) == colors[0]]
    return max(cands, key=lambda o: _obj_size(o)) if cands else None


def _select_by_color_factory(color: int) -> Callable[[List[Object]], Optional[Object]]:
    def _select(objs: List[Object]) -> Optional[Object]:
        cands = [o for o in objs if _obj_color(o) == int(color)]
        if len(cands) != 1:
            return None
        return cands[0]
    return _select


def _selectors(extra_colors: Optional[List[int]] = None) -> List[Tuple[str, Callable[[List[Object]], Optional[Object]]]]:
    out: List[Tuple[str, Callable[[List[Object]], Optional[Object]]]] = [
        ("largest", _select_largest),
        ("smallest", _select_smallest),
        ("topmost", _select_topmost),
        ("bottommost", _select_bottommost),
        ("leftmost", _select_leftmost),
        ("rightmost", _select_rightmost),
        ("unique_color", _select_unique_color),
        ("most_frequent_color_object", _select_most_frequent_color_object),
        ("least_frequent_color_object", _select_least_frequent_color_object),
    ]

    for c in extra_colors or []:
        out.append((f"color_{c}", _select_by_color_factory(c)))

    return out


# ============================================================
# FRAME / ROW-COL HELPERS
# ============================================================

def _is_uniform_row(grid: RawGrid, r: int) -> bool:
    return len(set(int(x) for x in grid[r])) == 1


def _is_uniform_col(grid: RawGrid, c: int) -> bool:
    h, _ = _dims(grid)
    return len(set(int(grid[r][c]) for r in range(h))) == 1


def _strip_uniform_border(grid: RawGrid) -> Optional[RawGrid]:
    h, w = _dims(grid)
    top = 0
    bottom = h - 1
    left = 0
    right = w - 1

    changed = False

    while top <= bottom and _is_uniform_row(grid, top):
        top += 1
        changed = True

    while bottom >= top and _is_uniform_row(grid, bottom):
        bottom -= 1
        changed = True

    while left <= right and _is_uniform_col(grid, left):
        left += 1
        changed = True

    while right >= left and _is_uniform_col(grid, right):
        right -= 1
        changed = True

    if not changed:
        return None

    if top > bottom or left > right:
        return None

    return [row[left:right + 1] for row in grid[top:bottom + 1]]


def _strip_same_color_border(grid: RawGrid, border_color: Optional[int] = None) -> Optional[RawGrid]:
    h, w = _dims(grid)

    if h <= 2 or w <= 2:
        return None

    if border_color is None:
        border_vals = []
        border_vals.extend(grid[0])
        border_vals.extend(grid[-1])
        for r in range(1, h - 1):
            border_vals.append(grid[r][0])
            border_vals.append(grid[r][-1])
        border_color = Counter(int(v) for v in border_vals).most_common(1)[0][0]

    # Require full outer border to be this color.
    if any(int(v) != int(border_color) for v in grid[0]):
        return None
    if any(int(v) != int(border_color) for v in grid[-1]):
        return None
    if any(int(grid[r][0]) != int(border_color) for r in range(h)):
        return None
    if any(int(grid[r][-1]) != int(border_color) for r in range(h)):
        return None

    return [row[1:-1] for row in grid[1:-1]]


def _non_bg_rows(grid: RawGrid, bg: int) -> List[int]:
    return [
        r for r, row in enumerate(grid)
        if any(int(v) != int(bg) for v in row)
    ]


def _non_bg_cols(grid: RawGrid, bg: int) -> List[int]:
    h, w = _dims(grid)
    return [
        c for c in range(w)
        if any(int(grid[r][c]) != int(bg) for r in range(h))
    ]


def _non_uniform_rows(grid: RawGrid) -> List[int]:
    return [
        r for r, row in enumerate(grid)
        if len(set(int(v) for v in row)) > 1
    ]


def _non_uniform_cols(grid: RawGrid) -> List[int]:
    h, w = _dims(grid)
    return [
        c for c in range(w)
        if len(set(int(grid[r][c]) for r in range(h))) > 1
    ]


# ============================================================
# VALIDATION
# ============================================================

def _program_changed_input(train_inputs: List[RawGrid], preds: List[RawGrid]) -> bool:
    for inp, pred in zip(train_inputs, preds):
        if _dims(inp) != _dims(pred):
            return True
        if inp != pred:
            return True
    return False


def _validate_program_exact(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    program: Program,
    require_changed: bool = True,
) -> Optional[List[RawGrid]]:
    preds: List[RawGrid] = []

    for inp, out in zip(train_inputs, train_outputs):
        pred = program(inp)

        if pred is None:
            return None

        if not _valid_grid(pred):
            return None

        if pred != out:
            return None

        preds.append(pred)

    if require_changed and not _program_changed_input(train_inputs, preds):
        return None

    return preds


def _predict_test(test_inputs: List[RawGrid], program: Program) -> Optional[List[RawGrid]]:
    preds: List[RawGrid] = []

    for inp in test_inputs:
        pred = program(inp)

        if pred is None:
            return None

        if not _valid_grid(pred):
            return None

        preds.append(pred)

    return preds


def _build_result(
    train_predictions: List[RawGrid],
    test_predictions: List[RawGrid],
    engine_mode: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "engine_mode": engine_mode,
        "solver_mode": engine_mode,
        "train_score": 1.0,
    }

    if meta:
        result.update(meta)

    return result


# ============================================================
# PROGRAM GENERATORS
# ============================================================

def _generate_content_crop_programs(
    bg_candidates: List[int],
    out_bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        def _make_preserve(bg=bg) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                return _crop_content(grid, bg)
            return _program

        programs.append((
            f"crop_content_preserve_bg{bg}",
            _make_preserve(),
            120,
            {"crop_mode": "content_preserve", "bg": bg},
        ))

        for out_bg in out_bg_candidates:
            def _make_mask(bg=bg, out_bg=out_bg) -> Program:
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    return _crop_content_mask(grid, bg, out_bg)
                return _program

            programs.append((
                f"crop_content_mask_bg{bg}_outbg{out_bg}",
                _make_mask(),
                105,
                {"crop_mode": "content_mask", "bg": bg, "out_bg": out_bg},
            ))

    return programs


def _generate_crop_transform_programs(
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for tname, tf in _transforms():
            if tname == "identity":
                continue

            def _make(bg=bg, tf=tf) -> Program:
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    crop = _crop_content(grid, bg)
                    if crop is None:
                        return None
                    try:
                        return tf(crop)
                    except Exception:
                        return None
                return _program

            programs.append((
                f"crop_content_transform_{tname}_bg{bg}",
                _make(),
                90,
                {"crop_mode": "content_transform", "transform": tname, "bg": bg},
            ))

    return programs


def _generate_margin_programs() -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for top in range(0, 5):
        for bottom in range(0, 5):
            for left in range(0, 5):
                for right in range(0, 5):
                    if top == bottom == left == right == 0:
                        continue

                    def _make(top=top, bottom=bottom, left=left, right=right) -> Program:
                        def _program(grid: RawGrid) -> Optional[RawGrid]:
                            return _crop_margin(grid, top, bottom, left, right)
                        return _program

                    programs.append((
                        f"crop_margin_t{top}_b{bottom}_l{left}_r{right}",
                        _make(),
                        80,
                        {"crop_mode": "margin", "margins": [top, bottom, left, right]},
                    ))

    return programs


def _generate_frame_programs(all_colors: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    programs.append((
        "crop_strip_uniform_border",
        _strip_uniform_border,
        95,
        {"crop_mode": "strip_uniform_border"},
    ))

    def _auto_border(grid: RawGrid) -> Optional[RawGrid]:
        return _strip_same_color_border(grid, None)

    programs.append((
        "crop_strip_same_color_outer_border_auto",
        _auto_border,
        100,
        {"crop_mode": "strip_same_color_outer_border_auto"},
    ))

    for color in all_colors:
        def _make(color=color) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                return _strip_same_color_border(grid, color)
            return _program

        programs.append((
            f"crop_strip_same_color_outer_border_{color}",
            _make(),
            90,
            {"crop_mode": "strip_same_color_outer_border", "border_color": color},
        ))

    return programs


def _generate_row_col_crop_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        def _make_non_bg(bg=bg) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                rows = _non_bg_rows(grid, bg)
                cols = _non_bg_cols(grid, bg)
                return _crop_rows_cols(grid, rows, cols)
            return _program

        programs.append((
            f"crop_rows_cols_non_bg_bg{bg}",
            _make_non_bg(),
            110,
            {"crop_mode": "rows_cols_non_bg", "bg": bg},
        ))

    def _make_non_uniform() -> Program:
        def _program(grid: RawGrid) -> Optional[RawGrid]:
            rows = _non_uniform_rows(grid)
            cols = _non_uniform_cols(grid)
            return _crop_rows_cols(grid, rows, cols)
        return _program

    programs.append((
        "crop_rows_cols_non_uniform",
        _make_non_uniform(),
        85,
        {"crop_mode": "rows_cols_non_uniform"},
    ))

    return programs


def _generate_color_bbox_programs(
    all_colors: List[int],
    out_bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for color in all_colors:
        def _make_preserve(color=color) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                return _crop_color_bbox(grid, color)
            return _program

        programs.append((
            f"crop_color_bbox_preserve_{color}",
            _make_preserve(),
            80,
            {"crop_mode": "color_bbox_preserve", "color": color},
        ))

        for out_bg in out_bg_candidates:
            def _make_mask(color=color, out_bg=out_bg) -> Program:
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    return _crop_color_mask(grid, color, out_bg)
                return _program

            programs.append((
                f"crop_color_bbox_mask_{color}_outbg{out_bg}",
                _make_mask(),
                75,
                {"crop_mode": "color_bbox_mask", "color": color, "out_bg": out_bg},
            ))

    return programs


def _generate_object_crop_programs(
    bg_candidates: List[int],
    out_bg_candidates: List[int],
    all_colors: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for selector_name, selector in _selectors(all_colors):
            def _make_preserve(bg=bg, selector=selector) -> Program:
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    objs = _find_objects_safe(grid, bg)
                    obj = selector(objs)
                    if obj is None:
                        return None
                    return _crop_object_preserve(grid, obj)
                return _program

            programs.append((
                f"crop_object_{selector_name}_preserve_bg{bg}",
                _make_preserve(),
                90,
                {"crop_mode": "object_preserve", "selector": selector_name, "bg": bg},
            ))

            for out_bg in out_bg_candidates:
                def _make_mask(bg=bg, out_bg=out_bg, selector=selector) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        objs = _find_objects_safe(grid, bg)
                        obj = selector(objs)
                        if obj is None:
                            return None
                        return _render_object_mask(obj, out_bg=out_bg)
                    return _program

                programs.append((
                    f"crop_object_{selector_name}_mask_bg{bg}_outbg{out_bg}",
                    _make_mask(),
                    85,
                    {
                        "crop_mode": "object_mask",
                        "selector": selector_name,
                        "bg": bg,
                        "out_bg": out_bg,
                    },
                ))

            # Object crop + transform.
            for tname, tf in _transforms():
                if tname == "identity":
                    continue

                def _make_transform(bg=bg, selector=selector, tf=tf) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        objs = _find_objects_safe(grid, bg)
                        obj = selector(objs)
                        if obj is None:
                            return None
                        crop = _crop_object_preserve(grid, obj)
                        if crop is None:
                            return None
                        return tf(crop)
                    return _program

                programs.append((
                    f"crop_object_{selector_name}_transform_{tname}_bg{bg}",
                    _make_transform(),
                    70,
                    {
                        "crop_mode": "object_transform",
                        "selector": selector_name,
                        "transform": tname,
                        "bg": bg,
                    },
                ))

    return programs


def _generate_fixed_output_shape_crop_programs(
    train_outputs: List[RawGrid],
) -> List[NamedProgram]:
    """
    Learns simple crop-to-fixed-shape from start/end/center.
    Useful when output size is constant across train.
    """
    programs: List[NamedProgram] = []

    if not train_outputs:
        return programs

    shapes = [_dims(out) for out in train_outputs]

    if not all(s == shapes[0] for s in shapes):
        return programs

    oh, ow = shapes[0]

    row_modes = ["start", "end", "center"]
    col_modes = ["start", "end", "center"]

    def _indices(n: int, k: int, mode: str) -> Optional[List[int]]:
        if k <= 0 or k > n:
            return None

        if mode == "start":
            s = 0
        elif mode == "end":
            s = n - k
        elif mode == "center":
            s = (n - k) // 2
        else:
            return None

        return list(range(s, s + k))

    for rm in row_modes:
        for cm in col_modes:
            def _make(rm=rm, cm=cm) -> Program:
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    h, w = _dims(grid)
                    rows = _indices(h, oh, rm)
                    cols = _indices(w, ow, cm)
                    if rows is None or cols is None:
                        return None
                    return _crop_rows_cols(grid, rows, cols)
                return _program

            programs.append((
                f"crop_fixed_shape_{oh}x{ow}_{rm}_{cm}",
                _make(),
                65,
                {"crop_mode": "fixed_shape_position", "shape": [oh, ow], "row_mode": rm, "col_mode": cm},
            ))

    return programs


def _generate_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)
    out_bg_candidates = list(dict.fromkeys([0] + [_detect_background(g) for g in train_outputs]))
    all_colors = _all_colors(train_inputs + train_outputs + test_inputs)

    programs.extend(_generate_content_crop_programs(bg_candidates, out_bg_candidates))
    programs.extend(_generate_crop_transform_programs(bg_candidates))
    programs.extend(_generate_frame_programs(all_colors))
    programs.extend(_generate_row_col_crop_programs(bg_candidates))
    programs.extend(_generate_color_bbox_programs(all_colors, out_bg_candidates))
    programs.extend(_generate_object_crop_programs(bg_candidates, out_bg_candidates, all_colors))
    programs.extend(_generate_margin_programs())
    programs.extend(_generate_fixed_output_shape_crop_programs(train_outputs))

    return programs


# ============================================================
# PUBLIC SINGLE-GRID API
# ============================================================

def solve_crop(grid: Any) -> Any:
    """
    Recorta la imagen eliminando bordes de background.

    Mantiene compatibilidad con tu versión original:
    - usa bg=0 por defecto;
    - retorna Grid si está disponible.
    """
    g = _to_grid(grid)

    if g is None:
        return None

    cropped = _crop_content(g, bg=0)

    if cropped is None:
        return _wrap(g)

    return _wrap(cropped)


def solve_crop_auto_bg(grid: Any) -> Any:
    """
    Single-grid helper con background detectado por frecuencia.
    """
    g = _to_grid(grid)

    if g is None:
        return None

    bg = _detect_background(g)
    cropped = _crop_content(g, bg=bg)

    if cropped is None:
        return _wrap(g)

    return _wrap(cropped)


def solve_crop_largest_object(grid: Any) -> Any:
    g = _to_grid(grid)

    if g is None:
        return None

    bg = _detect_background(g)
    objs = _find_objects_safe(g, bg)
    obj = _select_largest(objs)

    if obj is None:
        return None

    crop = _crop_object_preserve(g, obj)

    if crop is None:
        return None

    return _wrap(crop)


# ============================================================
# TASK SOLVER
# ============================================================

def solve_crop_task(task: dict) -> Optional[Dict[str, Any]]:
    grids = _extract_task_grids(task)

    if grids is None:
        return None

    train_inputs, train_outputs, test_inputs = grids
    programs = _generate_programs(train_inputs, train_outputs, test_inputs)

    if not programs:
        return None

    valid_candidates = []

    for name, program, priority, meta in programs:
        train_preds = _validate_program_exact(
            train_inputs,
            train_outputs,
            program,
            require_changed=True,
        )

        if train_preds is None:
            continue

        test_preds = _predict_test(test_inputs, program)

        if test_preds is None:
            continue

        valid_candidates.append((
            priority,
            name,
            meta,
            train_preds,
            test_preds,
        ))

    if not valid_candidates:
        return None

    valid_candidates.sort(key=lambda x: x[0], reverse=True)

    priority, name, meta, train_predictions, test_predictions = valid_candidates[0]

    return _build_result(
        train_predictions=train_predictions,
        test_predictions=test_predictions,
        engine_mode=name,
        meta=meta,
    )


def solve_crop_predictions(task: dict) -> Optional[List[RawGrid]]:
    """
    Variante que retorna solo test_predictions, por si algún registry espera List[Grid].
    """
    result = solve_crop_task(task)

    if result is None:
        return None

    return result.get("test_predictions")


# ============================================================
# COMPATIBILITY ALIASES
# ============================================================

def solve_crop_content_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_crop_task(task)


def solve_crop_objects_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_crop_task(task)


def solve_crop_object_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_crop_task(task)


def solve_crop_by_object_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_crop_task(task)


def solve_extraction_crop_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_crop_task(task)


def solve_crop_solver(task: dict) -> Optional[Dict[str, Any]]:
    return solve_crop_task(task)


def crop_solver(task: dict) -> Optional[Dict[str, Any]]:
    return solve_crop_task(task)


def analyze_crop(task: dict) -> Optional[Dict[str, Any]]:
    return solve_crop_task(task)


def solve(task_or_grid: Any) -> Any:
    """
    Flexible:
    - Si recibe task dict con train/test, usa solver dinámico.
    - Si recibe grid, usa solve_crop single-grid.
    """
    if isinstance(task_or_grid, dict) and "train" in task_or_grid and "test" in task_or_grid:
        return solve_crop_task(task_or_grid)

    return solve_crop(task_or_grid)


__all__ = [
    # single-grid
    "solve_crop",
    "solve_crop_auto_bg",
    "solve_crop_largest_object",

    # task
    "solve_crop_task",
    "solve_crop_predictions",
    "solve_crop_content_task",
    "solve_crop_objects_task",
    "solve_crop_object_task",
    "solve_crop_by_object_task",
    "solve_extraction_crop_task",
    "solve_crop_solver",
    "crop_solver",
    "analyze_crop",
    "solve",
]