"""
ANDES REASONER - Object Engine v3

Motor dinámico objeto-a-objeto con mayor recall estructural.

Capacidades:
- matching por shape / color+shape / firma extendida
- reglas por objeto:
  - identity
  - recolor
  - translate
  - move_recolor
  - delete
- modos de salida:
  - same_canvas
  - selected_object_blank_same_size
  - selected_object_cropped_bbox
- selección de un solo objeto por:
  - largest
  - smallest
  - topmost
  - leftmost
  - rightmost
  - bottommost
  - unique_color

Contrato:
- entrypoint principal:
    solve_object_mapping_by_color_task(task)

Salida:
{
    "train_predictions": [...],
    "test_predictions": [...],
    "engine_mode": "..."
}
o None
"""

from typing import Dict, List, Optional, Tuple, Any, Callable

from src.grid_ops import grid_to_list
from src.objects import find_objects


# ============================================================
# BASIC OBJECT FEATURES
# ============================================================

def _normalize_grid(g):
    return g.grid if hasattr(g, "grid") else g


def _grid_shape(g) -> Tuple[int, int]:
    raw = _normalize_grid(g)
    return len(raw), len(raw[0])


def _get_pixels(obj) -> List[Tuple[int, int]]:
    return obj["pixels"]


def _get_color(obj) -> int:
    return obj["color"]


def _get_size(obj) -> int:
    return len(_get_pixels(obj))


def _get_top_left(obj) -> Tuple[int, int]:
    pixels = _get_pixels(obj)
    return min(r for r, c in pixels), min(c for r, c in pixels)


def _get_bottom_right(obj) -> Tuple[int, int]:
    pixels = _get_pixels(obj)
    return max(r for r, c in pixels), max(c for r, c in pixels)


def _get_bbox(obj) -> Tuple[int, int, int, int]:
    pixels = _get_pixels(obj)
    rs = [r for r, _ in pixels]
    cs = [c for _, c in pixels]
    return min(rs), min(cs), max(rs), max(cs)


def _get_height_width(obj) -> Tuple[int, int]:
    r1, c1, r2, c2 = _get_bbox(obj)
    return (r2 - r1 + 1), (c2 - c1 + 1)


def _get_shape(obj) -> Tuple[Tuple[int, int], ...]:
    pixels = _get_pixels(obj)
    min_r = min(r for r, _ in pixels)
    min_c = min(c for _, c in pixels)
    return tuple(sorted((r - min_r, c - min_c) for r, c in pixels))


def _shape_signature(obj) -> Tuple[Any, ...]:
    return (_get_shape(obj), _get_size(obj))


def _color_shape_signature(obj) -> Tuple[Any, ...]:
    return (_get_color(obj), _get_shape(obj), _get_size(obj))


def _extended_signature(obj) -> Tuple[Any, ...]:
    h, w = _get_height_width(obj)
    return (_get_color(obj), _get_shape(obj), _get_size(obj), h, w)


def _translation_between(in_obj, out_obj) -> Tuple[int, int]:
    r1, c1 = _get_top_left(in_obj)
    r2, c2 = _get_top_left(out_obj)
    return (r2 - r1, c2 - c1)


def _same_shape(in_obj, out_obj) -> bool:
    return _get_shape(in_obj) == _get_shape(out_obj)


def _candidate_distance(in_obj, out_obj) -> int:
    r1, c1 = _get_top_left(in_obj)
    r2, c2 = _get_top_left(out_obj)
    return abs(r2 - r1) + abs(c2 - c1)


def _same_size(in_obj, out_obj) -> bool:
    return _get_size(in_obj) == _get_size(out_obj)


# ============================================================
# PAINTING / CANVAS
# ============================================================

def _make_canvas(h: int, w: int, fill: int = 0) -> List[List[int]]:
    return [[fill for _ in range(w)] for _ in range(h)]


def _paint_object(grid: List[List[int]], obj: dict, dr: int, dc: int, new_color: int) -> None:
    h, w = len(grid), len(grid[0])
    for r, c in _get_pixels(obj):
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            grid[nr][nc] = new_color


def _paint_object_normalized(grid: List[List[int]], obj: dict, anchor_r: int, anchor_c: int, new_color: int) -> None:
    h, w = len(grid), len(grid[0])
    top_r, top_c = _get_top_left(obj)
    for r, c in _get_pixels(obj):
        nr = anchor_r + (r - top_r)
        nc = anchor_c + (c - top_c)
        if 0 <= nr < h and 0 <= nc < w:
            grid[nr][nc] = new_color


def _crop_object_bbox(obj: dict, color: Optional[int] = None) -> List[List[int]]:
    r1, c1, r2, c2 = _get_bbox(obj)
    h = r2 - r1 + 1
    w = c2 - c1 + 1
    fill_color = _get_color(obj) if color is None else color
    out = _make_canvas(h, w, 0)
    for r, c in _get_pixels(obj):
        out[r - r1][c - c1] = fill_color
    return out


# ============================================================
# MATCHING
# ============================================================

def _match_score(in_obj: dict, out_obj: dict) -> Tuple[int, int, int, int]:
    shape_penalty = 0 if _same_shape(in_obj, out_obj) else 1
    size_penalty = 0 if _same_size(in_obj, out_obj) else 1
    color_penalty = 0 if _get_color(in_obj) == _get_color(out_obj) else 1
    dist = _candidate_distance(in_obj, out_obj)
    return (shape_penalty, size_penalty, color_penalty, dist)


def _best_matching_output_object(
    in_obj: dict,
    out_objs: List[dict],
    used_out_ids: set,
    require_same_shape: bool = True,
) -> Optional[dict]:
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


# ============================================================
# RULE REPRESENTATION
# ============================================================

def _extract_rule(in_obj: dict, out_obj: Optional[dict]) -> Tuple[str, int, int, int]:
    """
    Reglas:
      ("delete", 0, 0, 0)
      ("identity", 0, 0, color)
      ("recolor", 0, 0, new_color)
      ("translate", dr, dc, original_color)
      ("move_recolor", dr, dc, new_color)
    """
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


# ============================================================
# RULE LEARNING
# ============================================================

def _learn_rules_by_key(
    train_pairs: List[Tuple[List[dict], List[dict]]],
    key_fn,
    require_same_shape: bool = True,
) -> Optional[Dict[Any, Tuple[str, int, int, int]]]:
    global_rules: Dict[Any, Tuple[str, int, int, int]] = {}

    for in_objs, out_objs in train_pairs:
        local_rules: Dict[Any, Tuple[str, int, int, int]] = {}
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

            if key not in local_rules:
                local_rules[key] = rule
            else:
                if local_rules[key] != rule:
                    return None

        for key, rule in local_rules.items():
            if key in global_rules and global_rules[key] != rule:
                return None
            global_rules[key] = rule

    return global_rules if global_rules else None


# ============================================================
# SINGLE OBJECT SELECTORS
# ============================================================

def _select_largest(objs: List[dict]) -> Optional[dict]:
    if not objs:
        return None
    return max(objs, key=lambda o: (_get_size(o), -_get_top_left(o)[0], -_get_top_left(o)[1]))


def _select_smallest(objs: List[dict]) -> Optional[dict]:
    if not objs:
        return None
    return min(objs, key=lambda o: (_get_size(o), _get_top_left(o)[0], _get_top_left(o)[1]))


def _select_topmost(objs: List[dict]) -> Optional[dict]:
    if not objs:
        return None
    return min(objs, key=lambda o: (_get_top_left(o)[0], _get_top_left(o)[1]))


def _select_leftmost(objs: List[dict]) -> Optional[dict]:
    if not objs:
        return None
    return min(objs, key=lambda o: (_get_top_left(o)[1], _get_top_left(o)[0]))


def _select_rightmost(objs: List[dict]) -> Optional[dict]:
    if not objs:
        return None
    return max(objs, key=lambda o: (_get_top_left(o)[1], -_get_top_left(o)[0]))


def _select_bottommost(objs: List[dict]) -> Optional[dict]:
    if not objs:
        return None
    return max(objs, key=lambda o: (_get_top_left(o)[0], -_get_top_left(o)[1]))


def _select_unique_color(objs: List[dict]) -> Optional[dict]:
    if not objs:
        return None
    freq = {}
    for o in objs:
        freq[o["color"]] = freq.get(o["color"], 0) + 1
    uniq = [o for o in objs if freq[o["color"]] == 1]
    if len(uniq) != 1:
        return None
    return uniq[0]


def _selector_map() -> Dict[str, Callable[[List[dict]], Optional[dict]]]:
    return {
        "largest": _select_largest,
        "smallest": _select_smallest,
        "topmost": _select_topmost,
        "leftmost": _select_leftmost,
        "rightmost": _select_rightmost,
        "bottommost": _select_bottommost,
        "unique_color": _select_unique_color,
    }


# ============================================================
# SELECTOR TRANSFORMS
# ============================================================

def _render_selected_same_canvas(input_grid, selected: dict, out_color: int) -> List[List[int]]:
    in_grid = grid_to_list(input_grid)
    h, w = len(in_grid), len(in_grid[0])
    out = _make_canvas(h, w, 0)
    _paint_object(out, selected, 0, 0, out_color)
    return out


def _render_selected_cropped_bbox(selected: dict, out_color: int) -> List[List[int]]:
    return _crop_object_bbox(selected, color=out_color)


def _learn_single_object_program(
    train_pairs: List[Tuple[List[dict], List[dict]]],
) -> Optional[Dict[str, Any]]:
    selectors = _selector_map()
    output_modes = [
        "same_canvas",
        "cropped_bbox",
    ]

    valid_programs = []

    for selector_name, selector_fn in selectors.items():
        for output_mode in output_modes:
            learned_color = None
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

                # shape debe coincidir con el seleccionado
                if not _same_shape(sel, out_obj):
                    ok = False
                    break

                out_color = _get_color(out_obj)
                if learned_color is None:
                    learned_color = out_color
                elif learned_color != out_color:
                    ok = False
                    break

                if output_mode == "same_canvas":
                    # output mantiene mismo tamaño global que input
                    pass
                elif output_mode == "cropped_bbox":
                    pass

            if ok and learned_color is not None:
                valid_programs.append({
                    "selector_name": selector_name,
                    "output_mode": output_mode,
                    "out_color": learned_color,
                })

    if len(valid_programs) == 1:
        return valid_programs[0]

    return None


def _apply_single_object_program(input_grid, program: Dict[str, Any]) -> Optional[List[List[int]]]:
    in_grid = grid_to_list(input_grid)
    objs = find_objects(in_grid)
    if not objs:
        return None

    selector_fn = _selector_map().get(program["selector_name"])
    if selector_fn is None:
        return None

    selected = selector_fn(objs)
    if selected is None:
        return None

    out_color = program["out_color"]
    output_mode = program["output_mode"]

    if output_mode == "same_canvas":
        return _render_selected_same_canvas(in_grid, selected, out_color)

    if output_mode == "cropped_bbox":
        return _render_selected_cropped_bbox(selected, out_color)

    return None


# ============================================================
# APPLICATION
# ============================================================

def _apply_rules_to_grid(
    input_grid,
    rules: Dict[Any, Tuple[str, int, int, int]],
    key_fn,
) -> List[List[int]]:
    in_grid = grid_to_list(input_grid)
    h, w = len(in_grid), len(in_grid[0])
    out_grid = _make_canvas(h, w, 0)

    test_objs = find_objects(in_grid)
    test_objs.sort(key=lambda o: (_get_size(o), _get_top_left(o)[0], _get_top_left(o)[1]), reverse=True)

    for obj in test_objs:
        key = key_fn(obj)
        rule = rules.get(key)

        if rule is None:
            continue

        mode, dr, dc, new_color = rule

        if mode == "delete":
            continue
        elif mode == "identity":
            _paint_object(out_grid, obj, 0, 0, new_color)
        elif mode == "recolor":
            _paint_object(out_grid, obj, 0, 0, new_color)
        elif mode == "translate":
            _paint_object(out_grid, obj, dr, dc, _get_color(obj))
        elif mode == "move_recolor":
            _paint_object(out_grid, obj, dr, dc, new_color)

    return out_grid


# ============================================================
# TRAIN VALIDATION
# ============================================================

def _predict_train_with_rule(train_inputs, rules, key_fn) -> List[List[List[int]]]:
    return [_apply_rules_to_grid(inp, rules, key_fn) for inp in train_inputs]


def _predict_train_with_program(train_inputs, program) -> Optional[List[List[List[int]]]]:
    preds = []
    for inp in train_inputs:
        pred = _apply_single_object_program(inp, program)
        if pred is None:
            return None
        preds.append(pred)
    return preds


def _all_train_match(preds: List[List[List[int]]], train_outputs) -> bool:
    if preds is None:
        return False
    if len(preds) != len(train_outputs):
        return False
    for p, y in zip(preds, train_outputs):
        if p != grid_to_list(y):
            return False
    return True


# ============================================================
# MAIN SOLVER
# ============================================================

def solve_object_mapping_by_color_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_pairs = []
    train_inputs = []
    train_outputs = []

    same_canvas_required = True
    for ex in train:
        in_g = _normalize_grid(ex["input"])
        out_g = _normalize_grid(ex["output"])
        if len(in_g) != len(out_g) or len(in_g[0]) != len(out_g[0]):
            same_canvas_required = False

    for ex in train:
        in_grid = _normalize_grid(ex["input"])
        out_grid = _normalize_grid(ex["output"])

        in_objs = find_objects(in_grid)
        out_objs = find_objects(out_grid)

        train_pairs.append((in_objs, out_objs))
        train_inputs.append(ex["input"])
        train_outputs.append(ex["output"])

    # ---------------------------------------------------------
    # Intento 1: regla por SHAPE
    # ---------------------------------------------------------
    if same_canvas_required:
        rules = _learn_rules_by_key(train_pairs, _shape_signature, require_same_shape=True)
        if rules is not None:
            train_preds = _predict_train_with_rule(train_inputs, rules, _shape_signature)
            if _all_train_match(train_preds, train_outputs):
                test_preds = [_apply_rules_to_grid(ex["input"], rules, _shape_signature) for ex in test]
                return {
                    "train_predictions": train_preds,
                    "test_predictions": test_preds,
                    "engine_mode": "rule_by_shape",
                }

    # ---------------------------------------------------------
    # Intento 2: regla por COLOR+SHAPE
    # ---------------------------------------------------------
    if same_canvas_required:
        rules = _learn_rules_by_key(train_pairs, _color_shape_signature, require_same_shape=True)
        if rules is not None:
            train_preds = _predict_train_with_rule(train_inputs, rules, _color_shape_signature)
            if _all_train_match(train_preds, train_outputs):
                test_preds = [_apply_rules_to_grid(ex["input"], rules, _color_shape_signature) for ex in test]
                return {
                    "train_predictions": train_preds,
                    "test_predictions": test_preds,
                    "engine_mode": "rule_by_color_shape",
                }

    # ---------------------------------------------------------
    # Intento 3: regla por firma extendida
    # ---------------------------------------------------------
    if same_canvas_required:
        rules = _learn_rules_by_key(train_pairs, _extended_signature, require_same_shape=True)
        if rules is not None:
            train_preds = _predict_train_with_rule(train_inputs, rules, _extended_signature)
            if _all_train_match(train_preds, train_outputs):
                test_preds = [_apply_rules_to_grid(ex["input"], rules, _extended_signature) for ex in test]
                return {
                    "train_predictions": train_preds,
                    "test_predictions": test_preds,
                    "engine_mode": "rule_by_extended_signature",
                }

    # ---------------------------------------------------------
    # Intento 4: programa de selección de un solo objeto
    # ---------------------------------------------------------
    program = _learn_single_object_program(train_pairs)
    if program is not None:
        train_preds = _predict_train_with_program(train_inputs, program)
        if _all_train_match(train_preds, train_outputs):
            test_preds = []
            for ex in test:
                pred = _apply_single_object_program(ex["input"], program)
                if pred is None:
                    return None
                test_preds.append(pred)
            return {
                "train_predictions": train_preds,
                "test_predictions": test_preds,
                "engine_mode": f"single_object_program_{program['selector_name']}_{program['output_mode']}",
            }

    return None