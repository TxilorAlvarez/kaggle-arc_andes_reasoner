"""
ANDES REASONER - Object Engine v4

Motor dinámico objeto-a-objeto con mayor recall estructural.

v4 additions (Fase 13):
- Match by COLOR alone (Intento 5) — for tasks where shapes change
- Match by SIZE (Intento 6) — rule depends on object size
- Match by POSITION bucket (Intento 7) — rule depends on location
- Background-aware extraction (Intento 8) — detect non-zero bg
- Crop-to-painted output mode (Intento 9) — output smaller than input
- Relaxed shape matching with per-pair color mapping (Intento 10)
"""

from typing import Dict, List, Optional, Tuple, Any, Callable, Set
from collections import Counter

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


def _color_only_key(obj) -> int:
    return _get_color(obj)


def _size_key(obj) -> int:
    return _get_size(obj)


def _size_bucket_key(obj) -> str:
    """Bucket sizes into categories for more general matching."""
    s = _get_size(obj)
    if s == 1:
        return "single"
    elif s <= 4:
        return "tiny"
    elif s <= 9:
        return "small"
    elif s <= 25:
        return "medium"
    else:
        return "large"


def _position_bucket_key(obj) -> str:
    """Classify object by its quadrant position."""
    r, c = _get_top_left(obj)
    return f"r{r // 5}_c{c // 5}"


def _bbox_dims_key(obj) -> Tuple[int, int]:
    """Key by bounding box dimensions (height, width)."""
    return _get_height_width(obj)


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


def _crop_to_painted(grid: List[List[int]]) -> Optional[List[List[int]]]:
    """Crop grid to the bounding box of all non-zero cells."""
    h, w = len(grid), len(grid[0])
    rows_with_content = [r for r in range(h) if any(grid[r][c] != 0 for c in range(w))]
    cols_with_content = [c for c in range(w) if any(grid[r][c] != 0 for r in range(h))]
    if not rows_with_content or not cols_with_content:
        return None
    r1, r2 = rows_with_content[0], rows_with_content[-1]
    c1, c2 = cols_with_content[0], cols_with_content[-1]
    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


# ============================================================
# BACKGROUND DETECTION
# ============================================================

def _detect_background(grid: List[List[int]]) -> int:
    """Detect background color (most frequent color)."""
    counts: Counter = Counter()
    for row in grid:
        for v in row:
            counts[v] += 1
    if not counts:
        return 0
    return counts.most_common(1)[0][0]


def _find_objects_with_bg(grid: List[List[int]], bg: int) -> List[dict]:
    """Find connected components treating bg as background."""
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    objects = []

    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] == bg:
                continue
            color = grid[r][c]
            stack = [(r, c)]
            visited[r][c] = True
            pixels = []
            while stack:
                cr, cc = stack.pop()
                pixels.append((cr, cc))
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and grid[nr][nc] == color:
                        visited[nr][nc] = True
                        stack.append((nr, nc))
            objects.append({"pixels": pixels, "color": color})

    return objects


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
                in_obj, out_objs, used_out_ids,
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
    return max(objs, key=lambda o: (_get_size(o), -_get_top_left(o)[0], -_get_top_left(o)[1])) if objs else None


def _select_smallest(objs: List[dict]) -> Optional[dict]:
    return min(objs, key=lambda o: (_get_size(o), _get_top_left(o)[0], _get_top_left(o)[1])) if objs else None


def _select_topmost(objs: List[dict]) -> Optional[dict]:
    return min(objs, key=lambda o: (_get_top_left(o)[0], _get_top_left(o)[1])) if objs else None


def _select_leftmost(objs: List[dict]) -> Optional[dict]:
    return min(objs, key=lambda o: (_get_top_left(o)[1], _get_top_left(o)[0])) if objs else None


def _select_rightmost(objs: List[dict]) -> Optional[dict]:
    return max(objs, key=lambda o: (_get_top_left(o)[1], -_get_top_left(o)[0])) if objs else None


def _select_bottommost(objs: List[dict]) -> Optional[dict]:
    return max(objs, key=lambda o: (_get_top_left(o)[0], -_get_top_left(o)[1])) if objs else None


def _select_unique_color(objs: List[dict]) -> Optional[dict]:
    if not objs:
        return None
    freq = {}
    for o in objs:
        freq[o["color"]] = freq.get(o["color"], 0) + 1
    uniq = [o for o in objs if freq[o["color"]] == 1]
    return uniq[0] if len(uniq) == 1 else None


def _select_most_frequent_color(objs: List[dict]) -> Optional[dict]:
    """Select the object whose color appears most frequently."""
    if not objs:
        return None
    freq = {}
    for o in objs:
        freq[o["color"]] = freq.get(o["color"], 0) + 1
    max_color = max(freq, key=freq.get)
    cands = [o for o in objs if o["color"] == max_color]
    return max(cands, key=lambda o: _get_size(o)) if cands else None


def _select_second_largest(objs: List[dict]) -> Optional[dict]:
    """Select the second largest object."""
    if not objs or len(objs) < 2:
        return None
    sorted_objs = sorted(objs, key=lambda o: _get_size(o), reverse=True)
    return sorted_objs[1]


def _selector_map() -> Dict[str, Callable[[List[dict]], Optional[dict]]]:
    return {
        "largest": _select_largest,
        "smallest": _select_smallest,
        "topmost": _select_topmost,
        "leftmost": _select_leftmost,
        "rightmost": _select_rightmost,
        "bottommost": _select_bottommost,
        "unique_color": _select_unique_color,
        "most_frequent_color": _select_most_frequent_color,
        "second_largest": _select_second_largest,
    }


# ============================================================
# SELECTOR / SINGLE-OBJECT PROGRAMS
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
    train_inputs=None,
    train_outputs=None,
) -> Optional[Dict[str, Any]]:
    selectors = _selector_map()
    output_modes = ["same_canvas", "cropped_bbox"]

    valid_programs = []

    for selector_name, selector_fn in selectors.items():
        for output_mode in output_modes:
            learned_color = None
            use_original_color = None
            ok = True

            for idx, (in_objs, out_objs) in enumerate(train_pairs):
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
                elif use_original_color:
                    if out_color != sel_color:
                        ok = False
                        break
                elif learned_color != out_color:
                    ok = False
                    break

            if ok and learned_color is not None:
                valid_programs.append({
                    "selector_name": selector_name,
                    "output_mode": output_mode,
                    "out_color": learned_color,
                    "use_original_color": use_original_color,
                })

    # Validate on train if we have the data
    if train_inputs and train_outputs and valid_programs:
        validated = []
        for prog in valid_programs:
            preds = _predict_train_with_program(train_inputs, prog)
            if _all_train_match(preds, train_outputs):
                validated.append(prog)
        if len(validated) == 1:
            return validated[0]
        if len(validated) > 1:
            return validated[0]  # pick first
        return None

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

    use_orig = program.get("use_original_color", False)
    out_color = _get_color(selected) if use_orig else program["out_color"]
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
    input_grid, rules, key_fn, bg_color: int = 0,
) -> List[List[int]]:
    in_grid = grid_to_list(input_grid)
    h, w = len(in_grid), len(in_grid[0])
    out_grid = _make_canvas(h, w, bg_color)

    if bg_color == 0:
        test_objs = find_objects(in_grid)
    else:
        test_objs = _find_objects_with_bg(in_grid, bg_color)

    test_objs.sort(
        key=lambda o: (_get_size(o), _get_top_left(o)[0], _get_top_left(o)[1]),
        reverse=True,
    )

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


def _apply_rules_and_crop(
    input_grid, rules, key_fn, bg_color: int = 0,
) -> Optional[List[List[int]]]:
    """Apply rules then crop to non-zero content."""
    result = _apply_rules_to_grid(input_grid, rules, key_fn, bg_color)
    return _crop_to_painted(result)


# ============================================================
# TRAIN VALIDATION
# ============================================================

def _predict_train_with_rule(train_inputs, rules, key_fn, bg_color=0) -> List[List[List[int]]]:
    return [_apply_rules_to_grid(inp, rules, key_fn, bg_color) for inp in train_inputs]


def _predict_train_with_program(train_inputs, program) -> Optional[List[List[List[int]]]]:
    preds = []
    for inp in train_inputs:
        pred = _apply_single_object_program(inp, program)
        if pred is None:
            return None
        preds.append(pred)
    return preds


def _all_train_match(preds, train_outputs) -> bool:
    if preds is None:
        return False
    if len(preds) != len(train_outputs):
        return False
    for p, y in zip(preds, train_outputs):
        if p != grid_to_list(y):
            return False
    return True


# ============================================================
# TEST COVERAGE CHECK
# ============================================================

def _all_test_objects_covered(test, rules, key_fn, bg_color=0):
    """Verifica que TODOS los objetos del test tengan regla aprendida."""
    for ex in test:
        in_grid = grid_to_list(_normalize_grid(ex["input"]))
        if bg_color == 0:
            objs = find_objects(in_grid)
        else:
            objs = _find_objects_with_bg(in_grid, bg_color)
        for obj in objs:
            key = key_fn(obj)
            if key not in rules:
                return False
    return True


def _rules_are_trivial(rules) -> bool:
    """Detecta reglas triviales que probablemente son coincidencia."""
    if not rules:
        return True
    # Si TODAS las reglas son identity → probablemente falso positivo
    if all(v[0] == "identity" for v in rules.values()):
        return True
    # Si solo hay 1 regla y es delete → output vacío, improbable
    if len(rules) == 1 and list(rules.values())[0][0] == "delete":
        return True

    return False
# ============================================================
# v4 HELPER: Try a key function with all output modes
# ============================================================

def _try_key_fn(
    key_fn,
    key_name: str,
    train_pairs,
    train_inputs,
    train_outputs,
    test,
    same_canvas_required: bool,
    require_same_shape: bool = True,
    bg_color: int = 0,
) -> Optional[Dict[str, Any]]:
    """
    Try learning rules with a given key function.
    Tests both same_canvas and crop-to-painted output modes.
    Returns result dict or None.
    """
    rules = _learn_rules_by_key(
        train_pairs, key_fn, require_same_shape=require_same_shape,
    )
    if rules is None:
        return None
    if _rules_are_trivial(rules):
        return None
    if not _all_test_objects_covered(test, rules, key_fn, bg_color):
        return None

    # Mode 1: same canvas
    if same_canvas_required:
        train_preds = _predict_train_with_rule(train_inputs, rules, key_fn, bg_color)
        if _all_train_match(train_preds, train_outputs):
            test_preds = [
                _apply_rules_to_grid(ex["input"], rules, key_fn, bg_color)
                for ex in test
            ]
            # FIX 3: Verificar que el output no sea vacío
            for pred in test_preds:
                if all(all(c == bg_color for c in row) for row in pred):
                    return None  # Output completamente vacío
            # ==========================================
            return {
                "train_predictions": train_preds,
                "test_predictions": test_preds,
                "engine_mode": f"rule_by_{key_name}",
            }

    # Mode 2: apply rules then crop to painted region
    train_preds_crop = []
    all_match = True
    for inp, out in zip(train_inputs, train_outputs):
        pred = _apply_rules_and_crop(inp, rules, key_fn, bg_color)
        if pred is None or pred != grid_to_list(out):
            all_match = False
            break
        train_preds_crop.append(pred)

    if all_match and train_preds_crop:
        test_preds = []
        for ex in test:
            pred = _apply_rules_and_crop(ex["input"], rules, key_fn, bg_color)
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
    result = _try_key_fn(
        _shape_signature, "shape",
        train_pairs, train_inputs, train_outputs, test,
        same_canvas_required, require_same_shape=True,
    )
    if result:
        return result

    # ---------------------------------------------------------
    # Intento 2: regla por COLOR+SHAPE
    # ---------------------------------------------------------
    result = _try_key_fn(
        _color_shape_signature, "color_shape",
        train_pairs, train_inputs, train_outputs, test,
        same_canvas_required, require_same_shape=True,
    )
    if result:
        return result

    # ---------------------------------------------------------
    # Intento 3: regla por firma extendida
    # ---------------------------------------------------------
    result = _try_key_fn(
        _extended_signature, "extended_signature",
        train_pairs, train_inputs, train_outputs, test,
        same_canvas_required, require_same_shape=True,
    )
    if result:
        return result

    # ---------------------------------------------------------
    # Intento 4: programa de selección de un solo objeto
    # ---------------------------------------------------------
    program = _learn_single_object_program(
        train_pairs, train_inputs, train_outputs,
    )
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
                "engine_mode": f"single_object_{program['selector_name']}_{program['output_mode']}",
            }
        
    # Intentos 5-
    n_train = len(train_pairs)
    min_train_for_relaxed = 3                                 

    # FIX: Verificar consistencia en cantidad de objetos por ejemplo
    obj_counts_in = [len(pair[0]) for pair in train_pairs]
    obj_counts_out = [len(pair[1]) for pair in train_pairs]
    objects_consistent = (
        max(obj_counts_in) - min(obj_counts_in) <= 1 and      
        max(obj_counts_out) - min(obj_counts_out) <= 1        
    )

    if n_train >= min_train_for_relaxed and objects_consistent:
        # Intento 5: regla por COLOR solamente
        result = _try_key_fn(
            _color_only_key, "color_only",
            train_pairs, train_inputs, train_outputs, test,
            same_canvas_required, require_same_shape=False,
        )
        if result:
            return result

        # Intento 6: regla por SIZE
        result = _try_key_fn(
            _size_key, "size",
            train_pairs, train_inputs, train_outputs, test,
            same_canvas_required, require_same_shape=False,
        )
        if result:
            return result

        # Intento 7: regla por BBOX DIMENSIONS
        result = _try_key_fn(
            _bbox_dims_key, "bbox_dims",
            train_pairs, train_inputs, train_outputs, test,
            same_canvas_required, require_same_shape=False,
        )
        if result:
            return result

    # Intento 8: background-aware extraction
    bg_color = _detect_background(grid_to_list(_normalize_grid(train[0]["input"])))
    if bg_color != 0:
        bg_consistent = True                               
        bg_train_pairs = []
        for ex in train:
            in_grid = grid_to_list(_normalize_grid(ex["input"]))
            out_grid = grid_to_list(_normalize_grid(ex["output"]))
            in_objs = _find_objects_with_bg(in_grid, bg_color)
            out_objs = _find_objects_with_bg(out_grid, bg_color)
            if not in_objs or not out_objs:                
                bg_consistent = False                     
                break                                     
            bg_train_pairs.append((in_objs, out_objs))

        if bg_consistent:                                
            for key_fn, key_name, req_shape in [
                (_shape_signature, "bg_shape", True),
                (_color_shape_signature, "bg_color_shape", True),
                (_color_only_key, "bg_color_only", False),
                (_size_key, "bg_size", False),
            ]:
                result = _try_key_fn(
                    key_fn, key_name,
                    bg_train_pairs, train_inputs, train_outputs, test,
                    same_canvas_required, require_same_shape=req_shape,
                    bg_color=bg_color,
                )
                if result:
                    return result
    # Intento 9: size_bucket
    result = _try_key_fn(
        _size_bucket_key, "size_bucket",
        train_pairs, train_inputs, train_outputs, test,
        same_canvas_required, require_same_shape=False,
    )
    if result:
        return result

    return None