"""
Object Relation Solver v2

Train-validated heuristic/inductive solver for ARC tasks involving relations
between multiple objects.

Design goals:
- Do NOT return predictions unless a candidate program exactly validates on train.
- Prefer learned object programs over blind fallbacks.
- Cover common object-relation patterns:
    - select object
    - crop selected object
    - keep selected object on same canvas
    - move selected object to origin
    - recolor selected object
    - rotate / flip selected object crop
    - crop all foreground content
    - object-wise translate / recolor / delete rules
    - draw straight line between aligned objects
    - support non-zero backgrounds

Pipeline entry:
    solve(task) -> Optional[List[Grid]]
"""

from typing import List, Dict, Any, Optional, Tuple, Callable, Set
from collections import Counter, defaultdict
from itertools import combinations


Grid = List[List[int]]
Object = Dict[str, Any]
Program = Callable[[Grid], Optional[Grid]]


# ============================================================
# PUBLIC API
# ============================================================

def solve(task: Dict[str, Any]) -> Optional[List[Grid]]:
    """
    Entry point expected by the solver pipeline.
    Returns a list of predictions for the test examples, or None.

    Important:
    This solver is train-validated. It only returns predictions if one learned
    candidate reproduces every train output exactly.
    """
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_inputs = []
    train_outputs = []
    test_inputs = []

    for pair in train:
        inp = _raw_grid(pair.get("input"))
        out = _raw_grid(pair.get("output"))
        if not _valid_grid(inp) or not _valid_grid(out):
            return None
        train_inputs.append(inp)
        train_outputs.append(out)

    for pair in test:
        inp = _raw_grid(pair.get("input"))
        if not _valid_grid(inp):
            return None
        test_inputs.append(inp)

    candidates = _generate_candidate_programs(train_inputs, train_outputs, test_inputs)

    for name, program in candidates:
        if _fits_all_train_grids(train_inputs, train_outputs, program):
            preds: List[Grid] = []
            ok = True

            for inp in test_inputs:
                pred = program(inp)
                if not _valid_grid(pred):
                    ok = False
                    break
                preds.append(pred)

            if ok:
                return preds

    return None


def analyze_object_relations(task: Dict[str, Any]) -> Optional[List[Grid]]:
    return solve(task)


def solve_object_relation_task(task: Dict[str, Any]) -> Optional[List[Grid]]:
    return solve(task)


def solve_object_relations(task: Dict[str, Any]) -> Optional[List[Grid]]:
    return solve(task)


# ============================================================
# GRID BASICS
# ============================================================

def _raw_grid(grid: Any) -> Optional[Grid]:
    if grid is None:
        return None

    if hasattr(grid, "grid"):
        grid = grid.grid

    if hasattr(grid, "tolist"):
        grid = grid.tolist()

    if not isinstance(grid, list):
        return None

    if len(grid) == 0:
        return None

    out: Grid = []

    for row in grid:
        if hasattr(row, "tolist"):
            row = row.tolist()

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

    width = len(out[0])
    if any(len(row) != width for row in out):
        return None

    return out


def _valid_grid(grid: Any) -> bool:
    return (
        isinstance(grid, list)
        and len(grid) > 0
        and isinstance(grid[0], list)
        and len(grid[0]) > 0
        and all(isinstance(row, list) and len(row) == len(grid[0]) for row in grid)
    )


def _dims(grid: Grid) -> Tuple[int, int]:
    if not grid:
        return 0, 0
    return len(grid), len(grid[0]) if grid[0] else 0


def _shape(grid: Grid) -> Tuple[int, int]:
    return _dims(grid)


def _clone(grid: Grid) -> Grid:
    return [row[:] for row in grid]


def _make_canvas(h: int, w: int, fill: int = 0) -> Grid:
    return [[int(fill) for _ in range(w)] for _ in range(h)]


def _colors(grid: Grid) -> Set[int]:
    return set(int(v) for row in grid for v in row)


def _detect_background(grid: Grid) -> int:
    cnt = Counter()
    for row in grid:
        for v in row:
            cnt[int(v)] += 1
    return cnt.most_common(1)[0][0] if cnt else 0


def _background_candidates(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    test_inputs: List[Grid],
) -> List[int]:
    vals: List[int] = [0]

    for g in train_inputs + train_outputs + test_inputs:
        vals.append(_detect_background(g))

    return list(dict.fromkeys(vals))


def _output_background_candidates(train_outputs: List[Grid]) -> List[int]:
    vals: List[int] = [0]

    for g in train_outputs:
        vals.append(_detect_background(g))

    return list(dict.fromkeys(vals))


def _fits_all_train_grids(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    program: Program,
) -> bool:
    for inp, out in zip(train_inputs, train_outputs):
        pred = program(inp)

        if pred is None:
            return False

        if pred != out:
            return False

    return True


# ============================================================
# OBJECT EXTRACTION
# ============================================================

def _extract_objects(grid: Grid, background: int = 0) -> List[Object]:
    """
    Extract 4-connected monochrome objects, ignoring background.
    """
    h, w = _dims(grid)

    if h <= 0 or w <= 0:
        return []

    visited = [[False] * w for _ in range(h)]
    objects: List[Object] = []

    for r in range(h):
        for c in range(w):
            if visited[r][c]:
                continue

            if int(grid[r][c]) == int(background):
                visited[r][c] = True
                continue

            obj = _flood_fill_same_color(grid, r, c, visited, background)

            if obj is not None:
                objects.append(obj)

    objects.sort(key=lambda o: (_bbox(o)[0], _bbox(o)[1], _size(o), _color(o)))

    return objects


def _flood_fill_same_color(
    grid: Grid,
    sr: int,
    sc: int,
    visited: List[List[bool]],
    background: int,
) -> Optional[Object]:
    h, w = _dims(grid)
    color = int(grid[sr][sc])

    if color == int(background):
        return None

    stack = [(sr, sc)]
    cells: List[Tuple[int, int]] = []

    while stack:
        r, c = stack.pop()

        if not (0 <= r < h and 0 <= c < w):
            continue

        if visited[r][c]:
            continue

        if int(grid[r][c]) != color:
            continue

        visited[r][c] = True
        cells.append((r, c))

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc]:
                if int(grid[nr][nc]) == color:
                    stack.append((nr, nc))

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    r1, c1, r2, c2 = min(rs), min(cs), max(rs), max(cs)

    return {
        "color": color,
        "cells": cells,
        "pixels": cells,
        "size": len(cells),
        "bbox": (r1, c1, r2, c2),
    }


def _foreground_cells(grid: Grid, background: int = 0) -> List[Tuple[int, int]]:
    h, w = _dims(grid)
    return [
        (r, c)
        for r in range(h)
        for c in range(w)
        if int(grid[r][c]) != int(background)
    ]


# ============================================================
# OBJECT FEATURES
# ============================================================

def _cells(obj: Object) -> List[Tuple[int, int]]:
    return list(obj.get("cells") or obj.get("pixels") or [])


def _color(obj: Object) -> int:
    return int(obj["color"])


def _size(obj: Object) -> int:
    return int(obj.get("size", len(_cells(obj))))


def _bbox(obj: Object) -> Tuple[int, int, int, int]:
    if "bbox" in obj:
        b = obj["bbox"]
        return int(b[0]), int(b[1]), int(b[2]), int(b[3])

    cells = _cells(obj)
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs), max(cs)


def _top_left(obj: Object) -> Tuple[int, int]:
    r1, c1, _, _ = _bbox(obj)
    return r1, c1


def _height_width(obj: Object) -> Tuple[int, int]:
    r1, c1, r2, c2 = _bbox(obj)
    return r2 - r1 + 1, c2 - c1 + 1


def _shape_signature(obj: Object) -> Tuple[Tuple[int, int], ...]:
    r1, c1, _, _ = _bbox(obj)
    return tuple(sorted((r - r1, c - c1) for r, c in _cells(obj)))


def _extended_signature(obj: Object) -> Tuple[Any, ...]:
    return (_color(obj), _shape_signature(obj), _size(obj), _height_width(obj))


def _shape_only_key(obj: Object) -> Tuple[Any, ...]:
    return (_shape_signature(obj), _size(obj), _height_width(obj))


def _color_key(obj: Object) -> int:
    return _color(obj)


def _size_key(obj: Object) -> int:
    return _size(obj)


def _dims_key(obj: Object) -> Tuple[int, int]:
    return _height_width(obj)


def _bbox_area(obj: Object) -> int:
    h, w = _height_width(obj)
    return h * w


def _center2(obj: Object) -> Tuple[int, int]:
    """
    Twice-center, avoiding floats.
    """
    r1, c1, r2, c2 = _bbox(obj)
    return r1 + r2, c1 + c2


def _same_shape(a: Object, b: Object) -> bool:
    return _shape_signature(a) == _shape_signature(b)


def _translation_between(a: Object, b: Object) -> Tuple[int, int]:
    ar, ac = _top_left(a)
    br, bc = _top_left(b)
    return br - ar, bc - ac


def _object_distance(a: Object, b: Object) -> int:
    ar, ac = _top_left(a)
    br, bc = _top_left(b)
    return abs(ar - br) + abs(ac - bc)


# ============================================================
# RENDERING
# ============================================================

def _paint_object(
    canvas: Grid,
    obj: Object,
    dr: int = 0,
    dc: int = 0,
    color: Optional[int] = None,
) -> None:
    h, w = _dims(canvas)
    paint_color = _color(obj) if color is None else int(color)

    for r, c in _cells(obj):
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            canvas[nr][nc] = paint_color


def _render_object_cropped(
    obj: Object,
    fill: int = 0,
    color: Optional[int] = None,
) -> Grid:
    r1, c1, r2, c2 = _bbox(obj)
    h = r2 - r1 + 1
    w = c2 - c1 + 1
    out = _make_canvas(h, w, fill)
    paint_color = _color(obj) if color is None else int(color)

    for r, c in _cells(obj):
        out[r - r1][c - c1] = paint_color

    return out


def _render_object_same_canvas(
    grid: Grid,
    obj: Object,
    fill: int = 0,
    color: Optional[int] = None,
) -> Grid:
    h, w = _dims(grid)
    out = _make_canvas(h, w, fill)
    _paint_object(out, obj, 0, 0, color)
    return out


def _render_object_to_origin_same_canvas(
    grid: Grid,
    obj: Object,
    fill: int = 0,
    color: Optional[int] = None,
) -> Grid:
    h, w = _dims(grid)
    out = _make_canvas(h, w, fill)
    r1, c1, _, _ = _bbox(obj)
    _paint_object(out, obj, -r1, -c1, color)
    return out


def _crop_subgrid(grid: Grid, bbox: Tuple[int, int, int, int]) -> Grid:
    r1, c1, r2, c2 = bbox
    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def _crop_content(grid: Grid, background: int = 0) -> Optional[Grid]:
    cells = _foreground_cells(grid, background)

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return _crop_subgrid(grid, (min(rs), min(cs), max(rs), max(cs)))


def _crop_content_mask(grid: Grid, background: int = 0, out_bg: int = 0) -> Optional[Grid]:
    cells = _foreground_cells(grid, background)

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    r1, c1, r2, c2 = min(rs), min(cs), max(rs), max(cs)

    out = _make_canvas(r2 - r1 + 1, c2 - c1 + 1, out_bg)

    for r, c in cells:
        out[r - r1][c - c1] = grid[r][c]

    return out


# ============================================================
# GRID TRANSFORMS
# ============================================================

def _rot90(g: Grid) -> Grid:
    return [list(row) for row in zip(*g[::-1])]


def _rot180(g: Grid) -> Grid:
    return [row[::-1] for row in g[::-1]]


def _rot270(g: Grid) -> Grid:
    return [list(row) for row in zip(*g)][::-1]


def _flip_h(g: Grid) -> Grid:
    return [row[::-1] for row in g]


def _flip_v(g: Grid) -> Grid:
    return g[::-1]


def _transpose(g: Grid) -> Grid:
    return [list(row) for row in zip(*g)]


def _identity_grid(g: Grid) -> Grid:
    return _clone(g)


def _grid_transforms() -> List[Tuple[str, Callable[[Grid], Grid]]]:
    return [
        ("identity", _identity_grid),
        ("rot90", _rot90),
        ("rot180", _rot180),
        ("rot270", _rot270),
        ("flip_h", _flip_h),
        ("flip_v", _flip_v),
        ("transpose", _transpose),
    ]


# ============================================================
# SELECTORS
# ============================================================

def _select_largest(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_size(o), -_bbox(o)[0], -_bbox(o)[1])) if objs else None


def _select_smallest(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_size(o), _bbox(o)[0], _bbox(o)[1])) if objs else None


def _select_topmost(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_bbox(o)[0], _bbox(o)[1])) if objs else None


def _select_bottommost(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_bbox(o)[2], -_bbox(o)[1])) if objs else None


def _select_leftmost(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_bbox(o)[1], _bbox(o)[0])) if objs else None


def _select_rightmost(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_bbox(o)[3], -_bbox(o)[0])) if objs else None


def _select_unique_color(objs: List[Object]) -> Optional[Object]:
    if not objs:
        return None

    freq = Counter(_color(o) for o in objs)
    cands = [o for o in objs if freq[_color(o)] == 1]

    return cands[0] if len(cands) == 1 else None


def _select_most_frequent_color_object(objs: List[Object]) -> Optional[Object]:
    if not objs:
        return None

    freq = Counter(_color(o) for o in objs)
    max_count = max(freq.values())
    colors = [c for c, n in freq.items() if n == max_count]

    if len(colors) != 1:
        return None

    cands = [o for o in objs if _color(o) == colors[0]]
    return max(cands, key=lambda o: (_size(o), -_bbox(o)[0], -_bbox(o)[1])) if cands else None


def _select_least_frequent_color_object(objs: List[Object]) -> Optional[Object]:
    if not objs:
        return None

    freq = Counter(_color(o) for o in objs)
    min_count = min(freq.values())
    colors = [c for c, n in freq.items() if n == min_count]

    if len(colors) != 1:
        return None

    cands = [o for o in objs if _color(o) == colors[0]]
    return max(cands, key=lambda o: (_size(o), -_bbox(o)[0], -_bbox(o)[1])) if cands else None


def _select_second_largest(objs: List[Object]) -> Optional[Object]:
    if len(objs) < 2:
        return None

    ordered = sorted(objs, key=lambda o: (_size(o), -_bbox(o)[0], -_bbox(o)[1]), reverse=True)
    return ordered[1]


def _select_largest_bbox_area(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_bbox_area(o), _size(o))) if objs else None


def _select_smallest_bbox_area(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_bbox_area(o), _size(o))) if objs else None


def _select_by_color_factory(color: int) -> Callable[[List[Object]], Optional[Object]]:
    def _fn(objs: List[Object]) -> Optional[Object]:
        cands = [o for o in objs if _color(o) == int(color)]
        if len(cands) != 1:
            return None
        return cands[0]
    return _fn


def _base_selectors(extra_colors: Optional[Set[int]] = None) -> List[Tuple[str, Callable[[List[Object]], Optional[Object]]]]:
    selectors: List[Tuple[str, Callable[[List[Object]], Optional[Object]]]] = [
        ("largest", _select_largest),
        ("smallest", _select_smallest),
        ("topmost", _select_topmost),
        ("bottommost", _select_bottommost),
        ("leftmost", _select_leftmost),
        ("rightmost", _select_rightmost),
        ("unique_color", _select_unique_color),
        ("most_frequent_color_object", _select_most_frequent_color_object),
        ("least_frequent_color_object", _select_least_frequent_color_object),
        ("second_largest", _select_second_largest),
        ("largest_bbox_area", _select_largest_bbox_area),
        ("smallest_bbox_area", _select_smallest_bbox_area),
    ]

    for c in sorted(extra_colors or set()):
        selectors.append((f"color_{c}", _select_by_color_factory(c)))

    return selectors


# ============================================================
# CANDIDATE PROGRAM GENERATION
# ============================================================

def _generate_candidate_programs(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    test_inputs: List[Grid],
) -> List[Tuple[str, Program]]:
    candidates: List[Tuple[str, Program]] = []

    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)
    out_bg_candidates = _output_background_candidates(train_outputs)

    output_colors: Set[int] = set()
    input_colors: Set[int] = set()

    for g in train_outputs:
        output_colors |= _colors(g)

    for g in train_inputs:
        input_colors |= _colors(g)

    fixed_recolor_candidates = sorted((output_colors | input_colors) & set(range(10)))

    # 1) Whole-grid simple transforms.
    candidates.extend(_generate_whole_grid_transform_programs())

    # 2) Content crop programs.
    for bg in bg_candidates:
        for out_bg in out_bg_candidates:
            candidates.extend(_generate_content_crop_programs(bg, out_bg))

    # 3) Selected object programs.
    for bg in bg_candidates:
        for out_bg in out_bg_candidates:
            candidates.extend(
                _generate_selected_object_programs(
                    background=bg,
                    out_background=out_bg,
                    extra_colors=output_colors | input_colors,
                    fixed_recolor_candidates=fixed_recolor_candidates,
                )
            )

    # 4) Object-wise mapping programs.
    for bg in bg_candidates:
        for out_bg in out_bg_candidates:
            candidates.extend(
                _generate_object_rule_programs(
                    train_inputs=train_inputs,
                    train_outputs=train_outputs,
                    test_inputs=test_inputs,
                    background=bg,
                    out_background=out_bg,
                )
            )

    # 5) Relation line-drawing programs.
    for bg in bg_candidates:
        candidates.extend(
            _generate_line_relation_programs(
                train_inputs=train_inputs,
                train_outputs=train_outputs,
                background=bg,
                color_candidates=fixed_recolor_candidates,
            )
        )

    # 6) Constant output as very last resort, but still train-validated.
    # Useful for rare ARC tasks where all train outputs are identical.
    candidates.extend(_generate_constant_output_programs(train_outputs))

    return candidates


# ============================================================
# WHOLE GRID PROGRAMS
# ============================================================

def _generate_whole_grid_transform_programs() -> List[Tuple[str, Program]]:
    candidates: List[Tuple[str, Program]] = []

    for name, tf in _grid_transforms():
        if name == "identity":
            continue

        def _make(tf: Callable[[Grid], Grid]) -> Program:
            def _program(grid: Grid) -> Optional[Grid]:
                return tf(grid)
            return _program

        candidates.append((f"whole_grid_{name}", _make(tf)))

    return candidates


# ============================================================
# CONTENT CROP PROGRAMS
# ============================================================

def _generate_content_crop_programs(background: int, out_background: int) -> List[Tuple[str, Program]]:
    candidates: List[Tuple[str, Program]] = []

    def crop_preserve(grid: Grid) -> Optional[Grid]:
        return _crop_content(grid, background)

    def crop_mask(grid: Grid) -> Optional[Grid]:
        return _crop_content_mask(grid, background, out_background)

    candidates.append((f"crop_content_preserve_bg{background}", crop_preserve))
    candidates.append((f"crop_content_mask_bg{background}_outbg{out_background}", crop_mask))

    return candidates


# ============================================================
# SELECTED OBJECT PROGRAMS
# ============================================================

def _generate_selected_object_programs(
    background: int,
    out_background: int,
    extra_colors: Set[int],
    fixed_recolor_candidates: List[int],
) -> List[Tuple[str, Program]]:
    candidates: List[Tuple[str, Program]] = []

    selectors = _base_selectors(extra_colors)

    color_modes: List[Tuple[str, Optional[int]]] = [("orig_color", None)]
    for c in fixed_recolor_candidates:
        color_modes.append((f"recolor_{c}", c))

    for selector_name, selector in selectors:
        for color_name, fixed_color in color_modes:

            def _make_crop(
                selector: Callable[[List[Object]], Optional[Object]],
                fixed_color: Optional[int],
            ) -> Program:
                def _program(grid: Grid) -> Optional[Grid]:
                    objs = _extract_objects(grid, background)
                    obj = selector(objs)
                    if obj is None:
                        return None
                    return _render_object_cropped(obj, fill=out_background, color=fixed_color)
                return _program

            candidates.append((
                f"select_{selector_name}_crop_{color_name}_bg{background}_outbg{out_background}",
                _make_crop(selector, fixed_color),
            ))

            def _make_same_canvas(
                selector: Callable[[List[Object]], Optional[Object]],
                fixed_color: Optional[int],
            ) -> Program:
                def _program(grid: Grid) -> Optional[Grid]:
                    objs = _extract_objects(grid, background)
                    obj = selector(objs)
                    if obj is None:
                        return None
                    return _render_object_same_canvas(grid, obj, fill=out_background, color=fixed_color)
                return _program

            candidates.append((
                f"select_{selector_name}_same_canvas_{color_name}_bg{background}_outbg{out_background}",
                _make_same_canvas(selector, fixed_color),
            ))

            def _make_origin(
                selector: Callable[[List[Object]], Optional[Object]],
                fixed_color: Optional[int],
            ) -> Program:
                def _program(grid: Grid) -> Optional[Grid]:
                    objs = _extract_objects(grid, background)
                    obj = selector(objs)
                    if obj is None:
                        return None
                    return _render_object_to_origin_same_canvas(grid, obj, fill=out_background, color=fixed_color)
                return _program

            candidates.append((
                f"select_{selector_name}_origin_same_canvas_{color_name}_bg{background}_outbg{out_background}",
                _make_origin(selector, fixed_color),
            ))

        # Preserve raw bbox subgrid. This can keep holes/background inside bbox.
        def _make_bbox_preserve(
            selector: Callable[[List[Object]], Optional[Object]],
        ) -> Program:
            def _program(grid: Grid) -> Optional[Grid]:
                objs = _extract_objects(grid, background)
                obj = selector(objs)
                if obj is None:
                    return None
                return _crop_subgrid(grid, _bbox(obj))
            return _program

        candidates.append((
            f"select_{selector_name}_bbox_preserve_bg{background}",
            _make_bbox_preserve(selector),
        ))

        # Geometric transforms of selected object crop.
        for tf_name, tf in _grid_transforms():
            if tf_name == "identity":
                continue

            def _make_transformed_crop(
                selector: Callable[[List[Object]], Optional[Object]],
                tf: Callable[[Grid], Grid],
            ) -> Program:
                def _program(grid: Grid) -> Optional[Grid]:
                    objs = _extract_objects(grid, background)
                    obj = selector(objs)
                    if obj is None:
                        return None
                    crop = _render_object_cropped(obj, fill=out_background, color=None)
                    return tf(crop)
                return _program

            candidates.append((
                f"select_{selector_name}_crop_transform_{tf_name}_bg{background}_outbg{out_background}",
                _make_transformed_crop(selector, tf),
            ))

    return candidates


# ============================================================
# OBJECT RULE PROGRAMS
# ============================================================

Rule = Tuple[str, int, int, int]


def _generate_object_rule_programs(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    test_inputs: List[Grid],
    background: int,
    out_background: int,
) -> List[Tuple[str, Program]]:
    candidates: List[Tuple[str, Program]] = []

    key_fns: List[Tuple[str, Callable[[Object], Any], bool]] = [
        ("extended", _extended_signature, True),
        ("shape", _shape_only_key, True),
        ("color", _color_key, False),
        ("size", _size_key, False),
        ("dims", _dims_key, False),
    ]

    train_pairs: List[Tuple[List[Object], List[Object]]] = []

    for inp, out in zip(train_inputs, train_outputs):
        in_objs = _extract_objects(inp, background)
        out_objs = _extract_objects(out, out_background)

        if not in_objs:
            return candidates

        # Empty outputs are better handled elsewhere; skip here.
        if not out_objs:
            return candidates

        train_pairs.append((in_objs, out_objs))

    for key_name, key_fn, require_same_shape in key_fns:
        rules = _learn_rules_by_key(train_pairs, key_fn, require_same_shape=require_same_shape)

        if not rules:
            continue

        if _rules_are_trivial(rules):
            continue

        if not _test_objects_covered(test_inputs, rules, key_fn, background):
            continue

        def _make_same_canvas(
            rules: Dict[Any, Rule],
            key_fn: Callable[[Object], Any],
        ) -> Program:
            def _program(grid: Grid) -> Optional[Grid]:
                return _apply_rules_same_canvas(
                    grid,
                    rules,
                    key_fn,
                    background=background,
                    out_background=out_background,
                )
            return _program

        candidates.append((
            f"object_rules_same_canvas_by_{key_name}_bg{background}_outbg{out_background}",
            _make_same_canvas(rules, key_fn),
        ))

        def _make_cropped(
            rules: Dict[Any, Rule],
            key_fn: Callable[[Object], Any],
        ) -> Program:
            def _program(grid: Grid) -> Optional[Grid]:
                rendered = _apply_rules_same_canvas(
                    grid,
                    rules,
                    key_fn,
                    background=background,
                    out_background=out_background,
                )
                return _crop_content_mask(rendered, out_background, out_background)
            return _program

        candidates.append((
            f"object_rules_cropped_by_{key_name}_bg{background}_outbg{out_background}",
            _make_cropped(rules, key_fn),
        ))

    return candidates


def _learn_rules_by_key(
    train_pairs: List[Tuple[List[Object], List[Object]]],
    key_fn: Callable[[Object], Any],
    require_same_shape: bool = True,
) -> Optional[Dict[Any, Rule]]:
    global_rules: Dict[Any, Rule] = {}

    for in_objs, out_objs in train_pairs:
        used_out: Set[int] = set()
        local_rules: Dict[Any, Rule] = {}

        ordered_inputs = sorted(
            in_objs,
            key=lambda o: (_size(o), _bbox(o)[0], _bbox(o)[1]),
            reverse=True,
        )

        for in_obj in ordered_inputs:
            key = key_fn(in_obj)
            out_obj = _best_matching_output_object(
                in_obj,
                out_objs,
                used_out,
                require_same_shape=require_same_shape,
            )

            rule = _extract_rule(in_obj, out_obj)

            if key in local_rules and local_rules[key] != rule:
                return None

            local_rules[key] = rule

        for key, rule in local_rules.items():
            if key in global_rules and global_rules[key] != rule:
                return None

            global_rules[key] = rule

    return global_rules if global_rules else None


def _best_matching_output_object(
    in_obj: Object,
    out_objs: List[Object],
    used_out: Set[int],
    require_same_shape: bool = True,
) -> Optional[Object]:
    candidates: List[Tuple[Tuple[int, int, int, int], int, Object]] = []

    for idx, out_obj in enumerate(out_objs):
        if idx in used_out:
            continue

        if require_same_shape and not _same_shape(in_obj, out_obj):
            continue

        shape_penalty = 0 if _same_shape(in_obj, out_obj) else 1
        size_penalty = 0 if _size(in_obj) == _size(out_obj) else 1
        color_penalty = 0 if _color(in_obj) == _color(out_obj) else 1
        dist = _object_distance(in_obj, out_obj)

        candidates.append(((shape_penalty, size_penalty, color_penalty, dist), idx, out_obj))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    _, idx, obj = candidates[0]
    used_out.add(idx)

    return obj


def _extract_rule(in_obj: Object, out_obj: Optional[Object]) -> Rule:
    if out_obj is None:
        return ("delete", 0, 0, 0)

    dr, dc = _translation_between(in_obj, out_obj)
    in_color = _color(in_obj)
    out_color = _color(out_obj)

    if dr == 0 and dc == 0 and in_color == out_color:
        return ("identity", 0, 0, in_color)

    if dr == 0 and dc == 0 and in_color != out_color:
        return ("recolor", 0, 0, out_color)

    if in_color == out_color:
        return ("translate", dr, dc, in_color)

    return ("move_recolor", dr, dc, out_color)


def _rules_are_trivial(rules: Dict[Any, Rule]) -> bool:
    if not rules:
        return True

    modes = [rule[0] for rule in rules.values()]

    if all(m == "identity" for m in modes):
        return True

    if len(rules) == 1 and modes[0] == "delete":
        return True

    return False


def _test_objects_covered(
    test_inputs: List[Grid],
    rules: Dict[Any, Rule],
    key_fn: Callable[[Object], Any],
    background: int,
) -> bool:
    for grid in test_inputs:
        objs = _extract_objects(grid, background)

        if not objs:
            return False

        for obj in objs:
            if key_fn(obj) not in rules:
                return False

    return True


def _apply_rules_same_canvas(
    grid: Grid,
    rules: Dict[Any, Rule],
    key_fn: Callable[[Object], Any],
    background: int = 0,
    out_background: int = 0,
) -> Grid:
    h, w = _dims(grid)
    out = _make_canvas(h, w, out_background)

    objs = _extract_objects(grid, background)
    objs.sort(key=lambda o: (_size(o), _bbox(o)[0], _bbox(o)[1]), reverse=True)

    for obj in objs:
        key = key_fn(obj)
        rule = rules.get(key)

        if rule is None:
            continue

        mode, dr, dc, new_color = rule

        if mode == "delete":
            continue

        if mode == "identity":
            _paint_object(out, obj, 0, 0, _color(obj))
        elif mode == "recolor":
            _paint_object(out, obj, 0, 0, new_color)
        elif mode == "translate":
            _paint_object(out, obj, dr, dc, _color(obj))
        elif mode == "move_recolor":
            _paint_object(out, obj, dr, dc, new_color)

    return out


# ============================================================
# LINE RELATION PROGRAMS
# ============================================================

def _generate_line_relation_programs(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    background: int,
    color_candidates: List[int],
) -> List[Tuple[str, Program]]:
    """
    Generate programs that draw a horizontal or vertical line between two
    aligned objects while preserving the input grid.

    This is intentionally conservative and train-validated.
    """
    candidates: List[Tuple[str, Program]] = []

    pair_selectors = [
        ("nearest_aligned", _select_nearest_aligned_pair),
        ("farthest_aligned", _select_farthest_aligned_pair),
        ("largest_two_aligned", _select_largest_two_aligned_pair),
    ]

    line_color_modes: List[Tuple[str, Optional[int]]] = [
        ("left_or_top_color", None),
    ]

    for c in color_candidates:
        line_color_modes.append((f"fixed_{c}", c))

    for pair_name, pair_selector in pair_selectors:
        for color_name, fixed_color in line_color_modes:

            def _make(
                pair_selector: Callable[[List[Object]], Optional[Tuple[Object, Object]]],
                fixed_color: Optional[int],
            ) -> Program:
                def _program(grid: Grid) -> Optional[Grid]:
                    objs = _extract_objects(grid, background)

                    if len(objs) < 2:
                        return None

                    pair = pair_selector(objs)

                    if pair is None:
                        return None

                    a, b = pair
                    line_cells = _line_gap_between_objects(a, b)

                    if not line_cells:
                        return None

                    out = _clone(grid)
                    color = _color(a) if fixed_color is None else int(fixed_color)

                    h, w = _dims(out)
                    for r, c in line_cells:
                        if 0 <= r < h and 0 <= c < w:
                            out[r][c] = color

                    return out

                return _program

            candidates.append((
                f"draw_line_{pair_name}_{color_name}_bg{background}",
                _make(pair_selector, fixed_color),
            ))

    return candidates


def _aligned_orientation(a: Object, b: Object) -> Optional[str]:
    ar1, ac1, ar2, ac2 = _bbox(a)
    br1, bc1, br2, bc2 = _bbox(b)

    row_overlap = max(ar1, br1) <= min(ar2, br2)
    col_overlap = max(ac1, bc1) <= min(ac2, bc2)

    if row_overlap and ac2 < bc1:
        return "horizontal"

    if row_overlap and bc2 < ac1:
        return "horizontal"

    if col_overlap and ar2 < br1:
        return "vertical"

    if col_overlap and br2 < ar1:
        return "vertical"

    return None


def _line_gap_between_objects(a: Object, b: Object) -> List[Tuple[int, int]]:
    orientation = _aligned_orientation(a, b)

    if orientation is None:
        return []

    ar1, ac1, ar2, ac2 = _bbox(a)
    br1, bc1, br2, bc2 = _bbox(b)

    cells: List[Tuple[int, int]] = []

    if orientation == "horizontal":
        row_start = max(ar1, br1)
        row_end = min(ar2, br2)
        r = (row_start + row_end) // 2

        if ac2 < bc1:
            c_start, c_end = ac2 + 1, bc1 - 1
        else:
            c_start, c_end = bc2 + 1, ac1 - 1

        for c in range(c_start, c_end + 1):
            cells.append((r, c))

    elif orientation == "vertical":
        col_start = max(ac1, bc1)
        col_end = min(ac2, bc2)
        c = (col_start + col_end) // 2

        if ar2 < br1:
            r_start, r_end = ar2 + 1, br1 - 1
        else:
            r_start, r_end = br2 + 1, ar1 - 1

        for r in range(r_start, r_end + 1):
            cells.append((r, c))

    return cells


def _aligned_pairs(objs: List[Object]) -> List[Tuple[Object, Object]]:
    pairs = []

    for a, b in combinations(objs, 2):
        if _aligned_orientation(a, b) is not None:
            pairs.append((a, b))

    return pairs


def _pair_gap_distance(pair: Tuple[Object, Object]) -> int:
    a, b = pair
    cells = _line_gap_between_objects(a, b)
    return len(cells)


def _select_nearest_aligned_pair(objs: List[Object]) -> Optional[Tuple[Object, Object]]:
    pairs = _aligned_pairs(objs)

    if not pairs:
        return None

    pairs.sort(key=lambda p: (_pair_gap_distance(p), -_size(p[0]) - _size(p[1])))
    return _ordered_pair_left_top_first(pairs[0])


def _select_farthest_aligned_pair(objs: List[Object]) -> Optional[Tuple[Object, Object]]:
    pairs = _aligned_pairs(objs)

    if not pairs:
        return None

    pairs.sort(key=lambda p: (_pair_gap_distance(p), _size(p[0]) + _size(p[1])), reverse=True)
    return _ordered_pair_left_top_first(pairs[0])


def _select_largest_two_aligned_pair(objs: List[Object]) -> Optional[Tuple[Object, Object]]:
    pairs = _aligned_pairs(objs)

    if not pairs:
        return None

    pairs.sort(key=lambda p: (_size(p[0]) + _size(p[1]), -_pair_gap_distance(p)), reverse=True)
    return _ordered_pair_left_top_first(pairs[0])


def _ordered_pair_left_top_first(pair: Tuple[Object, Object]) -> Tuple[Object, Object]:
    a, b = pair
    ar1, ac1, ar2, ac2 = _bbox(a)
    br1, bc1, br2, bc2 = _bbox(b)

    if ac1 < bc1:
        return a, b

    if ac1 > bc1:
        return b, a

    if ar1 <= br1:
        return a, b

    return b, a


# ============================================================
# CONSTANT OUTPUT PROGRAMS
# ============================================================

def _generate_constant_output_programs(train_outputs: List[Grid]) -> List[Tuple[str, Program]]:
    """
    Very conservative final candidate.

    If all train outputs are exactly identical, this can solve rare ARC tasks
    where the answer is a fixed pattern independent of input.
    """
    candidates: List[Tuple[str, Program]] = []

    if not train_outputs:
        return candidates

    first = train_outputs[0]

    if all(out == first for out in train_outputs):
        const = _clone(first)

        def _program(_: Grid) -> Optional[Grid]:
            return _clone(const)

        candidates.append(("constant_train_output", _program))

    return candidates