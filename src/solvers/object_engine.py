"""
ANDES REASONER - Object Engine v5

Motor dinámico objeto-a-objeto con validación estricta en train.

Objetivo:
- Aumentar capacidad real en tareas ARC de objetos.
- No devolver predicciones si no validan exactamente en train.
- Cubrir transformaciones comunes:
  - seleccionar objeto
  - recolor
  - translate
  - move + recolor
  - delete
  - crop de objeto
  - reglas por color / shape / size / bbox / posición
  - background no-cero

API principal:
    solve_object_mapping_by_color_task(task)

Retorna:
{
    "train_predictions": [...],
    "test_predictions": [...],
    "engine_mode": "...",
}
o None.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any, Callable
from collections import Counter

from src.grid_ops import grid_to_list
from src.objects import find_objects


Grid = List[List[int]]
Object = Dict[str, Any]
Rule = Tuple[str, int, int, int]


# ============================================================
# GRID / NORMALIZATION
# ============================================================

def _normalize_grid(g: Any) -> Grid:
    if g is None:
        return [[0]]
    if hasattr(g, "grid"):
        g = g.grid
    if hasattr(g, "tolist"):
        g = g.tolist()
    try:
        return grid_to_list(g)
    except Exception:
        return g


def _valid_grid(g: Any) -> bool:
    try:
        g = _normalize_grid(g)
        return isinstance(g, list) and len(g) > 0 and isinstance(g[0], list) and len(g[0]) > 0
    except Exception:
        return False


def _grid_shape(g: Any) -> Tuple[int, int]:
    raw = _normalize_grid(g)
    return len(raw), len(raw[0]) if raw and raw[0] else 0


def _same_grid(a: Any, b: Any) -> bool:
    return _normalize_grid(a) == _normalize_grid(b)


def _make_canvas(h: int, w: int, fill: int = 0) -> Grid:
    return [[fill for _ in range(w)] for _ in range(h)]


def _detect_background(grid: Grid) -> int:
    counts = Counter()
    for row in grid:
        for v in row:
            counts[int(v)] += 1
    return counts.most_common(1)[0][0] if counts else 0


def _grid_colors(grid: Grid) -> set:
    return set(int(c) for row in grid for c in row)


# ============================================================
# OBJECT EXTRACTION
# ============================================================

def _standardize_obj(obj: Object) -> Optional[Object]:
    if obj is None:
        return None

    pixels = obj.get("pixels")
    if not pixels:
        return None

    color = obj.get("color")
    if color is None:
        color = obj.get("value", 0)

    pixels = [(int(r), int(c)) for r, c in pixels]
    color = int(color)

    rs = [r for r, _ in pixels]
    cs = [c for _, c in pixels]

    return {
        "pixels": pixels,
        "color": color,
        "bbox": (min(rs), min(cs), max(rs), max(cs)),
        "size": len(pixels),
    }


def _find_objects_bg(grid: Grid, bg: int = 0) -> List[Object]:
    """
    Connected components by color, treating bg as background.
    Uses custom extraction to support non-zero bg consistently.
    """
    grid = _normalize_grid(grid)
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    objects: List[Object] = []

    for r in range(h):
        for c in range(w):
            if visited[r][c] or int(grid[r][c]) == bg:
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

            obj = _standardize_obj({"pixels": pixels, "color": color})
            if obj is not None:
                objects.append(obj)

    return objects


def _find_objects_safe(grid: Any, bg: int = 0) -> List[Object]:
    grid = _normalize_grid(grid)

    if bg != 0:
        return _find_objects_bg(grid, bg)

    try:
        objs = find_objects(grid)
        out = []
        for obj in objs:
            so = _standardize_obj(obj)
            if so is not None:
                out.append(so)
        return out
    except Exception:
        return _find_objects_bg(grid, 0)


# ============================================================
# OBJECT FEATURES
# ============================================================

def _get_pixels(obj: Object) -> List[Tuple[int, int]]:
    return obj["pixels"]


def _get_color(obj: Object) -> int:
    return int(obj["color"])


def _get_size(obj: Object) -> int:
    return int(obj.get("size", len(_get_pixels(obj))))


def _get_bbox(obj: Object) -> Tuple[int, int, int, int]:
    if "bbox" in obj:
        return tuple(obj["bbox"])
    pixels = _get_pixels(obj)
    rs = [r for r, _ in pixels]
    cs = [c for _, c in pixels]
    return min(rs), min(cs), max(rs), max(cs)


def _get_top_left(obj: Object) -> Tuple[int, int]:
    r1, c1, _, _ = _get_bbox(obj)
    return r1, c1


def _get_bottom_right(obj: Object) -> Tuple[int, int]:
    _, _, r2, c2 = _get_bbox(obj)
    return r2, c2


def _get_height_width(obj: Object) -> Tuple[int, int]:
    r1, c1, r2, c2 = _get_bbox(obj)
    return r2 - r1 + 1, c2 - c1 + 1


def _get_shape(obj: Object) -> Tuple[Tuple[int, int], ...]:
    pixels = _get_pixels(obj)
    r1, c1, _, _ = _get_bbox(obj)
    return tuple(sorted((r - r1, c - c1) for r, c in pixels))


def _shape_signature(obj: Object) -> Tuple[Any, ...]:
    return (_get_shape(obj), _get_size(obj))


def _color_shape_signature(obj: Object) -> Tuple[Any, ...]:
    return (_get_color(obj), _get_shape(obj), _get_size(obj))


def _extended_signature(obj: Object) -> Tuple[Any, ...]:
    h, w = _get_height_width(obj)
    return (_get_color(obj), _get_shape(obj), _get_size(obj), h, w)


def _color_only_key(obj: Object) -> int:
    return _get_color(obj)


def _size_key(obj: Object) -> int:
    return _get_size(obj)


def _bbox_dims_key(obj: Object) -> Tuple[int, int]:
    return _get_height_width(obj)


def _size_bucket_key(obj: Object) -> str:
    s = _get_size(obj)
    if s == 1:
        return "single"
    if s <= 4:
        return "tiny"
    if s <= 9:
        return "small"
    if s <= 25:
        return "medium"
    return "large"


def _position_bucket_key(obj: Object) -> str:
    r, c = _get_top_left(obj)
    return f"r{r // 5}_c{c // 5}"


def _quadrant_key_factory(grid_shape: Tuple[int, int]) -> Callable[[Object], str]:
    h, w = grid_shape

    def _key(obj: Object) -> str:
        r, c = _get_top_left(obj)
        qr = 0 if r < h / 2 else 1
        qc = 0 if c < w / 2 else 1
        return f"q{qr}{qc}"

    return _key


def _same_shape(a: Object, b: Object) -> bool:
    return _get_shape(a) == _get_shape(b)


def _same_size(a: Object, b: Object) -> bool:
    return _get_size(a) == _get_size(b)


def _translation_between(in_obj: Object, out_obj: Object) -> Tuple[int, int]:
    r1, c1 = _get_top_left(in_obj)
    r2, c2 = _get_top_left(out_obj)
    return r2 - r1, c2 - c1


def _candidate_distance(in_obj: Object, out_obj: Object) -> int:
    r1, c1 = _get_top_left(in_obj)
    r2, c2 = _get_top_left(out_obj)
    return abs(r2 - r1) + abs(c2 - c1)


# ============================================================
# PAINTING
# ============================================================

def _paint_object(grid: Grid, obj: Object, dr: int, dc: int, new_color: int) -> None:
    h, w = len(grid), len(grid[0])
    for r, c in _get_pixels(obj):
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            grid[nr][nc] = int(new_color)


def _paint_object_normalized(grid: Grid, obj: Object, anchor_r: int, anchor_c: int, new_color: int) -> None:
    h, w = len(grid), len(grid[0])
    r1, c1 = _get_top_left(obj)

    for r, c in _get_pixels(obj):
        nr = anchor_r + (r - r1)
        nc = anchor_c + (c - c1)
        if 0 <= nr < h and 0 <= nc < w:
            grid[nr][nc] = int(new_color)


def _crop_object_bbox(obj: Object, color: Optional[int] = None) -> Grid:
    r1, c1, r2, c2 = _get_bbox(obj)
    h = r2 - r1 + 1
    w = c2 - c1 + 1
    fill_color = _get_color(obj) if color is None else int(color)
    out = _make_canvas(h, w, 0)

    for r, c in _get_pixels(obj):
        out[r - r1][c - c1] = fill_color

    return out


def _crop_to_painted(grid: Grid, bg_color: int = 0) -> Optional[Grid]:
    h, w = len(grid), len(grid[0])
    rows = [r for r in range(h) if any(grid[r][c] != bg_color for c in range(w))]
    cols = [c for c in range(w) if any(grid[r][c] != bg_color for r in range(h))]

    if not rows or not cols:
        return None

    r1, r2 = rows[0], rows[-1]
    c1, c2 = cols[0], cols[-1]
    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def _is_empty_grid(grid: Grid, bg_color: int = 0) -> bool:
    return all(all(c == bg_color for c in row) for row in grid)


# ============================================================
# MATCHING / RULES
# ============================================================

def _match_score(in_obj: Object, out_obj: Object) -> Tuple[int, int, int, int]:
    shape_penalty = 0 if _same_shape(in_obj, out_obj) else 1
    size_penalty = 0 if _same_size(in_obj, out_obj) else 1
    color_penalty = 0 if _get_color(in_obj) == _get_color(out_obj) else 1
    dist = _candidate_distance(in_obj, out_obj)
    return shape_penalty, size_penalty, color_penalty, dist


def _best_matching_output_object(
    in_obj: Object,
    out_objs: List[Object],
    used_out_ids: set,
    require_same_shape: bool = True,
) -> Optional[Object]:
    candidates = []

    for idx, out_obj in enumerate(out_objs):
        if idx in used_out_ids:
            continue
        if require_same_shape and not _same_shape(in_obj, out_obj):
            continue
        candidates.append((idx, out_obj))

    if not candidates:
        return None

    candidates.sort(key=lambda pair: (_match_score(in_obj, pair[1]), _get_color(pair[1])))
    idx, obj = candidates[0]
    used_out_ids.add(idx)
    return obj


def _extract_rule(in_obj: Object, out_obj: Optional[Object]) -> Rule:
    if out_obj is None:
        return ("delete", 0, 0, 0)

    dr, dc = _translation_between(in_obj, out_obj)
    in_color = _get_color(in_obj)
    out_color = _get_color(out_obj)

    if dr == 0 and dc == 0 and in_color == out_color:
        return ("identity", 0, 0, out_color)
    if dr == 0 and dc == 0 and in_color != out_color:
        return ("recolor", 0, 0, out_color)
    if (dr != 0 or dc != 0) and in_color == out_color:
        return ("translate", dr, dc, in_color)

    return ("move_recolor", dr, dc, out_color)


def _learn_rules_by_key(
    train_pairs: List[Tuple[List[Object], List[Object]]],
    key_fn: Callable[[Object], Any],
    require_same_shape: bool = True,
) -> Optional[Dict[Any, Rule]]:
    global_rules: Dict[Any, Rule] = {}

    for in_objs, out_objs in train_pairs:
        if not in_objs:
            return None

        local_rules: Dict[Any, Rule] = {}
        used_out_ids = set()

        in_objs_sorted = sorted(
            in_objs,
            key=lambda o: (_get_size(o), _get_top_left(o)[0], _get_top_left(o)[1]),
            reverse=True,
        )

        for in_obj in in_objs_sorted:
            key = key_fn(in_obj)
            matched = _best_matching_output_object(
                in_obj,
                out_objs,
                used_out_ids,
                require_same_shape=require_same_shape,
            )
            rule = _extract_rule(in_obj, matched)

            if key in local_rules and local_rules[key] != rule:
                return None
            local_rules[key] = rule

        for key, rule in local_rules.items():
            if key in global_rules and global_rules[key] != rule:
                return None
            global_rules[key] = rule

    return global_rules if global_rules else None


def _rules_are_trivial(rules: Dict[Any, Rule]) -> bool:
    if not rules:
        return True

    modes = [r[0] for r in rules.values()]

    if all(m == "identity" for m in modes):
        return True

    if len(rules) == 1 and modes[0] == "delete":
        return True

    return False


# ============================================================
# RULE APPLICATION
# ============================================================

def _apply_rules_to_grid(
    input_grid: Any,
    rules: Dict[Any, Rule],
    key_fn: Callable[[Object], Any],
    bg_color: int = 0,
    out_bg_color: Optional[int] = None,
) -> Grid:
    in_grid = _normalize_grid(input_grid)
    h, w = len(in_grid), len(in_grid[0])
    fill = bg_color if out_bg_color is None else out_bg_color
    out_grid = _make_canvas(h, w, fill)

    objs = _find_objects_safe(in_grid, bg_color)
    objs.sort(
        key=lambda o: (_get_size(o), _get_top_left(o)[0], _get_top_left(o)[1]),
        reverse=True,
    )

    for obj in objs:
        key = key_fn(obj)
        rule = rules.get(key)

        if rule is None:
            continue

        mode, dr, dc, new_color = rule

        if mode == "delete":
            continue
        if mode == "identity":
            _paint_object(out_grid, obj, 0, 0, _get_color(obj))
        elif mode == "recolor":
            _paint_object(out_grid, obj, 0, 0, new_color)
        elif mode == "translate":
            _paint_object(out_grid, obj, dr, dc, _get_color(obj))
        elif mode == "move_recolor":
            _paint_object(out_grid, obj, dr, dc, new_color)

    return out_grid


def _apply_rules_and_crop(
    input_grid: Any,
    rules: Dict[Any, Rule],
    key_fn: Callable[[Object], Any],
    bg_color: int = 0,
    out_bg_color: Optional[int] = None,
) -> Optional[Grid]:
    result = _apply_rules_to_grid(input_grid, rules, key_fn, bg_color, out_bg_color)
    return _crop_to_painted(result, out_bg_color if out_bg_color is not None else bg_color)


# ============================================================
# SELECTORS
# ============================================================

def _select_largest(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_get_size(o), -_get_top_left(o)[0], -_get_top_left(o)[1])) if objs else None


def _select_smallest(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_get_size(o), _get_top_left(o)[0], _get_top_left(o)[1])) if objs else None


def _select_topmost(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_get_top_left(o)[0], _get_top_left(o)[1])) if objs else None


def _select_bottommost(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_get_top_left(o)[0], -_get_top_left(o)[1])) if objs else None


def _select_leftmost(objs: List[Object]) -> Optional[Object]:
    return min(objs, key=lambda o: (_get_top_left(o)[1], _get_top_left(o)[0])) if objs else None


def _select_rightmost(objs: List[Object]) -> Optional[Object]:
    return max(objs, key=lambda o: (_get_top_left(o)[1], -_get_top_left(o)[0])) if objs else None


def _select_unique_color(objs: List[Object]) -> Optional[Object]:
    if not objs:
        return None
    freq = Counter(_get_color(o) for o in objs)
    uniq = [o for o in objs if freq[_get_color(o)] == 1]
    return uniq[0] if len(uniq) == 1 else None


def _select_most_frequent_color(objs: List[Object]) -> Optional[Object]:
    if not objs:
        return None
    freq = Counter(_get_color(o) for o in objs)
    max_color = freq.most_common(1)[0][0]
    cands = [o for o in objs if _get_color(o) == max_color]
    return max(cands, key=lambda o: _get_size(o)) if cands else None


def _select_second_largest(objs: List[Object]) -> Optional[Object]:
    if len(objs) < 2:
        return None
    return sorted(objs, key=lambda o: _get_size(o), reverse=True)[1]


def _selector_map() -> Dict[str, Callable[[List[Object]], Optional[Object]]]:
    return {
        "largest": _select_largest,
        "smallest": _select_smallest,
        "topmost": _select_topmost,
        "bottommost": _select_bottommost,
        "leftmost": _select_leftmost,
        "rightmost": _select_rightmost,
        "unique_color": _select_unique_color,
        "most_frequent_color": _select_most_frequent_color,
        "second_largest": _select_second_largest,
    }


# ============================================================
# SINGLE OBJECT PROGRAMS
# ============================================================

def _render_selected_same_canvas(input_grid: Any, selected: Object, out_color: int, bg_color: int = 0) -> Grid:
    in_grid = _normalize_grid(input_grid)
    h, w = len(in_grid), len(in_grid[0])
    out = _make_canvas(h, w, bg_color)
    _paint_object(out, selected, 0, 0, out_color)
    return out


def _render_selected_cropped_bbox(selected: Object, out_color: int) -> Grid:
    return _crop_object_bbox(selected, color=out_color)


def _apply_single_object_program(input_grid: Any, program: Dict[str, Any]) -> Optional[Grid]:
    in_grid = _normalize_grid(input_grid)
    bg_color = int(program.get("bg_color", 0))
    objs = _find_objects_safe(in_grid, bg_color)

    if not objs:
        return None

    selector_fn = _selector_map().get(program["selector_name"])
    if selector_fn is None:
        return None

    selected = selector_fn(objs)
    if selected is None:
        return None

    use_orig = bool(program.get("use_original_color", False))
    out_color = _get_color(selected) if use_orig else int(program["out_color"])
    output_mode = program["output_mode"]

    if output_mode == "same_canvas":
        return _render_selected_same_canvas(in_grid, selected, out_color, bg_color=program.get("out_bg_color", 0))

    if output_mode == "cropped_bbox":
        return _render_selected_cropped_bbox(selected, out_color)

    return None


def _predict_train_with_program(train_inputs: List[Any], program: Dict[str, Any]) -> Optional[List[Grid]]:
    preds = []
    for inp in train_inputs:
        pred = _apply_single_object_program(inp, program)
        if pred is None:
            return None
        preds.append(pred)
    return preds


def _learn_single_object_program(
    train_pairs: List[Tuple[List[Object], List[Object]]],
    train_inputs: List[Any],
    train_outputs: List[Any],
    bg_color: int = 0,
    out_bg_color: int = 0,
) -> Optional[Dict[str, Any]]:
    selectors = _selector_map()
    output_modes = ["same_canvas", "cropped_bbox"]
    valid_programs = []

    for selector_name, selector_fn in selectors.items():
        for output_mode in output_modes:
            learned_color = None
            use_original_color = None
            ok = True

            for in_objs, out_objs in train_pairs:
                sel = selector_fn(in_objs)
                if sel is None:
                    ok = False
                    break

                if len(out_objs) != 1:
                    ok = False
                    break

                out_obj = out_objs[0]

                if not _same_shape(sel, out_obj):
                    ok = False
                    break

                out_color = _get_color(out_obj)
                sel_color = _get_color(sel)

                if learned_color is None:
                    learned_color = out_color
                    use_original_color = (out_color == sel_color)
                else:
                    if use_original_color and out_color != sel_color:
                        ok = False
                        break
                    if not use_original_color and learned_color != out_color:
                        ok = False
                        break

            if ok and learned_color is not None:
                prog = {
                    "selector_name": selector_name,
                    "output_mode": output_mode,
                    "out_color": learned_color,
                    "use_original_color": use_original_color,
                    "bg_color": bg_color,
                    "out_bg_color": out_bg_color,
                }

                preds = _predict_train_with_program(train_inputs, prog)
                if _all_train_match(preds, train_outputs):
                    valid_programs.append(prog)

    return valid_programs[0] if valid_programs else None


# ============================================================
# TRAIN VALIDATION
# ============================================================

def _all_train_match(preds: Optional[List[Grid]], train_outputs: List[Any]) -> bool:
    if preds is None:
        return False
    if len(preds) != len(train_outputs):
        return False
    for p, y in zip(preds, train_outputs):
        if _normalize_grid(p) != _normalize_grid(y):
            return False
    return True


def _predict_train_with_rule(
    train_inputs: List[Any],
    rules: Dict[Any, Rule],
    key_fn: Callable[[Object], Any],
    bg_color: int = 0,
    out_bg_color: Optional[int] = None,
) -> List[Grid]:
    return [
        _apply_rules_to_grid(inp, rules, key_fn, bg_color, out_bg_color)
        for inp in train_inputs
    ]


def _all_test_objects_covered(
    test: List[Dict[str, Any]],
    rules: Dict[Any, Rule],
    key_fn: Callable[[Object], Any],
    bg_color: int = 0,
) -> bool:
    for ex in test:
        in_grid = _normalize_grid(ex["input"])
        objs = _find_objects_safe(in_grid, bg_color)
        if not objs:
            return False
        for obj in objs:
            if key_fn(obj) not in rules:
                return False
    return True


# ============================================================
# KEY-FN TRY ROUTINE
# ============================================================

def _try_key_fn(
    key_fn: Callable[[Object], Any],
    key_name: str,
    train_pairs: List[Tuple[List[Object], List[Object]]],
    train_inputs: List[Any],
    train_outputs: List[Any],
    test: List[Dict[str, Any]],
    same_canvas_required: bool,
    require_same_shape: bool = True,
    bg_color: int = 0,
    out_bg_color: Optional[int] = None,
    require_test_coverage: bool = True,
) -> Optional[Dict[str, Any]]:

    rules = _learn_rules_by_key(
        train_pairs,
        key_fn,
        require_same_shape=require_same_shape,
    )

    if rules is None:
        return None

    if _rules_are_trivial(rules):
        return None

    if require_test_coverage and not _all_test_objects_covered(test, rules, key_fn, bg_color):
        return None

    # Mode 1: same canvas
    if same_canvas_required:
        train_preds = _predict_train_with_rule(
            train_inputs,
            rules,
            key_fn,
            bg_color=bg_color,
            out_bg_color=out_bg_color,
        )

        if _all_train_match(train_preds, train_outputs):
            test_preds = [
                _apply_rules_to_grid(
                    ex["input"],
                    rules,
                    key_fn,
                    bg_color=bg_color,
                    out_bg_color=out_bg_color,
                )
                for ex in test
            ]

            if any(_is_empty_grid(p, out_bg_color if out_bg_color is not None else bg_color) for p in test_preds):
                return None

            return {
                "train_predictions": train_preds,
                "test_predictions": test_preds,
                "engine_mode": f"rule_by_{key_name}",
            }

    # Mode 2: cropped output
    train_preds_crop = []

    for inp, out in zip(train_inputs, train_outputs):
        pred = _apply_rules_and_crop(
            inp,
            rules,
            key_fn,
            bg_color=bg_color,
            out_bg_color=out_bg_color,
        )
        if pred is None:
            return None
        if pred != _normalize_grid(out):
            return None
        train_preds_crop.append(pred)

    if train_preds_crop:
        test_preds = []
        for ex in test:
            pred = _apply_rules_and_crop(
                ex["input"],
                rules,
                key_fn,
                bg_color=bg_color,
                out_bg_color=out_bg_color,
            )
            if pred is None:
                return None
            test_preds.append(pred)

        return {
            "train_predictions": train_preds_crop,
            "test_predictions": test_preds,
            "engine_mode": f"rule_by_{key_name}_cropped",
        }

    return None


# ============================================================
# EMPTY / DELETE-ALL PROGRAMS
# ============================================================

def _is_all_bg_grid(grid: Any, bg_color: int = 0) -> bool:
    g = _normalize_grid(grid)
    return all(all(int(c) == int(bg_color) for c in row) for row in g)


def _apply_empty_output_program(input_grid: Any, program: Dict[str, Any]) -> Grid:
    bg_color = int(program.get("out_bg_color", 0))
    mode = program["mode"]

    if mode == "same_canvas":
        h, w = _grid_shape(input_grid)
        return _make_canvas(h, w, bg_color)

    if mode == "constant_shape":
        h, w = program["shape"]
        return _make_canvas(h, w, bg_color)

    raise ValueError(f"Unknown empty output program mode: {mode}")


def _learn_empty_output_program(
    train_inputs: List[Any],
    train_outputs: List[Any],
    out_bg_color: int = 0,
) -> Optional[Dict[str, Any]]:
    """
    Learns safe delete-all programs.

    Handles cases where every training output is an all-background grid.
    Two safe modes:
      - same_canvas: output shape equals input shape for every train example.
      - constant_shape: all outputs share the same fixed shape.
    """
    if not train_outputs:
        return None

    if not all(_is_all_bg_grid(out, out_bg_color) for out in train_outputs):
        return None

    input_shapes = [_grid_shape(inp) for inp in train_inputs]
    output_shapes = [_grid_shape(out) for out in train_outputs]

    if all(inp_s == out_s for inp_s, out_s in zip(input_shapes, output_shapes)):
        program = {
            "mode": "same_canvas",
            "out_bg_color": out_bg_color,
        }
    elif len(set(output_shapes)) == 1:
        program = {
            "mode": "constant_shape",
            "shape": output_shapes[0],
            "out_bg_color": out_bg_color,
        }
    else:
        return None

    preds = [_apply_empty_output_program(inp, program) for inp in train_inputs]

    if not _all_train_match(preds, train_outputs):
        return None

    return program


def _try_empty_output_program(
    train_inputs: List[Any],
    train_outputs: List[Any],
    test: List[Dict[str, Any]],
    out_bg_color: int = 0,
) -> Optional[Dict[str, Any]]:
    program = _learn_empty_output_program(
        train_inputs,
        train_outputs,
        out_bg_color=out_bg_color,
    )

    if program is None:
        return None

    train_preds = [_apply_empty_output_program(inp, program) for inp in train_inputs]

    if not _all_train_match(train_preds, train_outputs):
        return None

    test_preds = [
        _apply_empty_output_program(ex["input"], program)
        for ex in test
    ]

    return {
        "train_predictions": train_preds,
        "test_predictions": test_preds,
        "engine_mode": f"empty_output_{program['mode']}_outbg{out_bg_color}",
    }