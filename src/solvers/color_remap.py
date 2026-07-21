"""
color_remap.py — ANDES REASONER Color Remap Pro

Robust train-validated solver for ARC color remapping tasks.

Covers:
- Exact global color-to-color remap.
- Transform + remap:
    - identity
    - mirror horizontal / vertical
    - rotations
    - transpose / anti-transpose
- Crop-content + transform + remap.
- Margin crop + remap.
- Color permutation / collapse.
- Role-based remap:
    - by color frequency rank
    - background vs foreground
    - background + non-background frequency rank
- 1x1 color selection tasks.
- Safe train validation to avoid noisy false positives.
- Unknown test colors default to identity only after train validation.

Expected return format:
{
    "train_predictions": [...],
    "test_predictions": [...],
    "engine_mode": "...",
    "mapping": {...},
    "train_score": float,
}
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import permutations
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


Grid = List[List[int]]
Array = np.ndarray
Program = Callable[[Array], Optional[Array]]


# ============================================================
# BASIC UTILS
# ============================================================

def _raw(g: Any) -> Any:
    """Normalize possible Grid wrappers / numpy arrays / lists."""
    if g is None:
        return None

    if hasattr(g, "grid"):
        g = g.grid

    if hasattr(g, "tolist"):
        try:
            g = g.tolist()
        except Exception:
            pass

    return g


def _to_np(g: Any) -> Optional[np.ndarray]:
    g = _raw(g)

    if g is None:
        return None

    try:
        arr = np.array(g, dtype=int)

        if arr.ndim != 2:
            return None

        if arr.size == 0:
            return None

        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return None

        return arr
    except Exception:
        return None


def _shape(arr: np.ndarray) -> Tuple[int, int]:
    return int(arr.shape[0]), int(arr.shape[1])


def _colors(arr: np.ndarray) -> set:
    return set(int(x) for x in arr.flatten())


def _clone(arr: np.ndarray) -> np.ndarray:
    return np.array(arr, copy=True, dtype=int)


def _detect_background(arr: np.ndarray) -> int:
    values = [int(x) for x in arr.flatten()]

    if not values:
        return 0

    return Counter(values).most_common(1)[0][0]


def _background_candidates(train_inputs: List[Array], train_outputs: List[Array], test_inputs: List[Array]) -> List[int]:
    vals = [0]

    for g in train_inputs + train_outputs + test_inputs:
        vals.append(_detect_background(g))

    return list(dict.fromkeys(vals))


def _apply_color_map_np(grid: np.ndarray, mapping: Dict[int, int], unknown_identity: bool = True) -> np.ndarray:
    """
    Apply color mapping to numpy grid.

    Unknown colors:
        - stay unchanged if unknown_identity=True.
        - become 0 otherwise.
    """
    result = np.array(grid, copy=True, dtype=int)
    h, w = result.shape

    for r in range(h):
        for c in range(w):
            v = int(result[r, c])

            if v in mapping:
                result[r, c] = int(mapping[v])
            elif unknown_identity:
                result[r, c] = v
            else:
                result[r, c] = 0

    return result


def _score_np(pred: np.ndarray, target: np.ndarray) -> float:
    if pred is None or target is None:
        return 0.0

    if pred.shape != target.shape:
        return 0.0

    return float(np.mean(pred == target))


def _is_identity(mapping: Dict[int, int]) -> bool:
    return bool(mapping) and all(int(k) == int(v) for k, v in mapping.items())


def _is_trivial_mapping(mapping: Dict[int, int]) -> bool:
    if not mapping:
        return True

    if _is_identity(mapping):
        return True

    if len(mapping) == 1 and int(next(iter(mapping.keys()))) == int(next(iter(mapping.values()))):
        return True

    return False


def _grid_list(arr: np.ndarray) -> Grid:
    return np.array(arr, dtype=int).tolist()


def _valid_array(arr: Any) -> bool:
    return isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.size > 0


def _program_changed_input(train_inputs: List[Array], preds: List[Array]) -> bool:
    for inp, pred in zip(train_inputs, preds):
        if inp.shape != pred.shape:
            return True

        if not np.array_equal(inp, pred):
            return True

    return False


# ============================================================
# GRID TRANSFORMS
# ============================================================

def _identity(arr: Array) -> Array:
    return _clone(arr)


def _mirror_h(arr: Array) -> Array:
    return np.fliplr(arr)


def _mirror_v(arr: Array) -> Array:
    return np.flipud(arr)


def _rot90(arr: Array) -> Array:
    return np.rot90(arr, k=1)


def _rot180(arr: Array) -> Array:
    return np.rot90(arr, k=2)


def _rot270(arr: Array) -> Array:
    return np.rot90(arr, k=3)


def _transpose(arr: Array) -> Array:
    return arr.T


def _anti_transpose(arr: Array) -> Array:
    return np.rot90(arr.T, k=2)


def _basic_transforms() -> List[Tuple[str, Callable[[Array], Array]]]:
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
# CROP HELPERS
# ============================================================

def _crop_content(arr: Array, bg: int = 0) -> Optional[Array]:
    h, w = arr.shape
    cells = []

    for r in range(h):
        for c in range(w):
            if int(arr[r, c]) != int(bg):
                cells.append((r, c))

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]

    r1, r2 = min(rs), max(rs)
    c1, c2 = min(cs), max(cs)

    return np.array(arr[r1:r2 + 1, c1:c2 + 1], copy=True, dtype=int)


def _crop_margin(
    arr: Array,
    top: int = 0,
    bottom: int = 0,
    left: int = 0,
    right: int = 0,
) -> Optional[Array]:
    h, w = arr.shape

    r1 = top
    r2 = h - bottom
    c1 = left
    c2 = w - right

    if r1 < 0 or c1 < 0:
        return None

    if r2 <= r1 or c2 <= c1:
        return None

    return np.array(arr[r1:r2, c1:c2], copy=True, dtype=int)


# ============================================================
# STRICT COLOR MAP LEARNING
# ============================================================

def _learn_strict_map_from_arrays(src: np.ndarray, dst: np.ndarray) -> Optional[Dict[int, int]]:
    """
    Learn exact pixelwise color mapping from one source/target pair.
    Returns None if inconsistent.
    """
    if src.shape != dst.shape:
        return None

    mapping: Dict[int, int] = {}
    h, w = src.shape

    for r in range(h):
        for c in range(w):
            iv = int(src[r, c])
            ov = int(dst[r, c])

            if iv in mapping and mapping[iv] != ov:
                return None

            mapping[iv] = ov

    return mapping


def _learn_global_strict_map_from_sources(
    sources: List[np.ndarray],
    targets: List[np.ndarray],
    allow_identity: bool = False,
) -> Optional[Dict[int, int]]:
    """
    Learn one exact source-color -> target-color map consistent across all train examples.
    """
    if len(sources) != len(targets):
        return None

    mapping: Dict[int, int] = {}

    for src, dst in zip(sources, targets):
        if src.shape != dst.shape:
            return None

        local = _learn_strict_map_from_arrays(src, dst)

        if local is None:
            return None

        for k, v in local.items():
            if k in mapping and mapping[k] != v:
                return None

            mapping[int(k)] = int(v)

    if not allow_identity and _is_trivial_mapping(mapping):
        return None

    return mapping


# Backward-compatible helper name.
def _learn_strict_map(input_grid: np.ndarray, output_grid: np.ndarray) -> Optional[Dict[int, int]]:
    return _learn_strict_map_from_arrays(input_grid, output_grid)


def _learn_global_strict_map(train_pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[Dict[int, int]]:
    sources = [inp for inp, _ in train_pairs]
    targets = [out for _, out in train_pairs]
    return _learn_global_strict_map_from_sources(sources, targets, allow_identity=False)


# ============================================================
# MAJORITY / TOLERANT MAP
# ============================================================

def _learn_majority_map(
    train_pairs: List[Tuple[np.ndarray, np.ndarray]],
    min_confidence_per_color: float = 0.80,
) -> Optional[Dict[int, int]]:
    """
    Learn in_color -> most_common out_color across all aligned pixels.

    Main solver still prefers exact validation.
    This exists for compatibility and optional soft usage.
    """
    counts: Dict[int, Counter] = defaultdict(Counter)

    for inp, out in train_pairs:
        if inp.shape != out.shape:
            return None

        h, w = inp.shape

        for r in range(h):
            for c in range(w):
                iv = int(inp[r, c])
                ov = int(out[r, c])
                counts[iv][ov] += 1

    mapping: Dict[int, int] = {}

    for iv, counter in counts.items():
        total = sum(counter.values())

        if total <= 0:
            continue

        ov, n = counter.most_common(1)[0]
        confidence = n / total

        if confidence >= min_confidence_per_color:
            mapping[int(iv)] = int(ov)

    if _is_trivial_mapping(mapping):
        return None

    return mapping


# ============================================================
# PERMUTATION / COLLAPSE MAPS
# ============================================================

def _learn_permutation_map(
    train_pairs: List[Tuple[np.ndarray, np.ndarray]],
    max_palette: int = 7,
) -> Optional[Dict[int, int]]:
    """
    Try bijective color permutation between input colors and output colors.

    Kept small to avoid combinatorial blowup.
    """
    input_colors = set()
    output_colors = set()

    for inp, out in train_pairs:
        if inp.shape != out.shape:
            return None

        input_colors |= _colors(inp)
        output_colors |= _colors(out)

    if not input_colors or not output_colors:
        return None

    if len(input_colors) != len(output_colors):
        return None

    if len(input_colors) > max_palette:
        return None

    in_list = sorted(input_colors)
    out_list = sorted(output_colors)

    best_map = None
    best_score = -1.0

    for perm in permutations(out_list):
        mapping = {int(i): int(o) for i, o in zip(in_list, perm)}

        if _is_trivial_mapping(mapping):
            continue

        scores = []

        for inp, out in train_pairs:
            pred = _apply_color_map_np(inp, mapping)
            scores.append(_score_np(pred, out))

        avg = sum(scores) / len(scores) if scores else 0.0

        if avg > best_score:
            best_score = avg
            best_map = mapping

        if best_score >= 1.0:
            break

    return best_map


def _learn_collapse_map(train_pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Optional[Dict[int, int]]:
    """
    Learn many-to-one mappings, e.g. all non-background colors become one color.
    """
    mapping = _learn_majority_map(train_pairs, min_confidence_per_color=0.90)

    if mapping is None:
        return None

    in_colors = set()
    out_colors = set()

    for inp, out in train_pairs:
        in_colors |= _colors(inp)
        out_colors |= _colors(out)

    if len(out_colors) > len(in_colors):
        return None

    if _is_trivial_mapping(mapping):
        return None

    return mapping


# ============================================================
# ROLE-BASED COLOR REMAP
# ============================================================

RoleKey = Tuple[str, int]


def _color_counts(arr: Array) -> Counter:
    return Counter(int(x) for x in arr.flatten())


def _roles_for_colors(arr: Array, mode: str, bg: int = 0) -> Optional[Dict[int, RoleKey]]:
    """
    Assign a role key to each color in an array.

    Modes:
    - freq_desc: most frequent color gets rank 0.
    - freq_asc: least frequent color gets rank 0.
    - bg_fg: background vs foreground.
    - bg_then_freq_desc: background fixed, non-bg ranked by frequency.
    - bg_then_freq_asc: background fixed, non-bg ranked by inverse frequency.
    """
    counts = _color_counts(arr)

    if not counts:
        return None

    roles: Dict[int, RoleKey] = {}

    if mode == "freq_desc":
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for idx, (color, _) in enumerate(ordered):
            roles[int(color)] = ("freq_desc", idx)
        return roles

    if mode == "freq_asc":
        ordered = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
        for idx, (color, _) in enumerate(ordered):
            roles[int(color)] = ("freq_asc", idx)
        return roles

    if mode == "bg_fg":
        for color in counts:
            if int(color) == int(bg):
                roles[int(color)] = ("bg_fg", 0)
            else:
                roles[int(color)] = ("bg_fg", 1)
        return roles

    if mode == "bg_then_freq_desc":
        roles[int(bg)] = ("bg", 0)
        non_bg = [(c, n) for c, n in counts.items() if int(c) != int(bg)]
        ordered = sorted(non_bg, key=lambda kv: (-kv[1], kv[0]))

        for idx, (color, _) in enumerate(ordered):
            roles[int(color)] = ("nonbg_freq_desc", idx)

        return roles

    if mode == "bg_then_freq_asc":
        roles[int(bg)] = ("bg", 0)
        non_bg = [(c, n) for c, n in counts.items() if int(c) != int(bg)]
        ordered = sorted(non_bg, key=lambda kv: (kv[1], kv[0]))

        for idx, (color, _) in enumerate(ordered):
            roles[int(color)] = ("nonbg_freq_asc", idx)

        return roles

    return None


def _learn_role_map_from_sources(
    sources: List[Array],
    targets: List[Array],
    mode: str,
    bg: int = 0,
) -> Optional[Dict[RoleKey, int]]:
    """
    Learn role_key -> output_color using aligned pixels.

    Example:
        "most frequent color" -> 0
        "least frequent non-bg color" -> 2
    """
    role_mapping: Dict[RoleKey, int] = {}

    for src, dst in zip(sources, targets):
        if src.shape != dst.shape:
            return None

        roles = _roles_for_colors(src, mode, bg)

        if roles is None:
            return None

        h, w = src.shape

        for r in range(h):
            for c in range(w):
                sv = int(src[r, c])
                ov = int(dst[r, c])

                key = roles.get(sv)

                if key is None:
                    return None

                if key in role_mapping and role_mapping[key] != ov:
                    return None

                role_mapping[key] = ov

    if not role_mapping:
        return None

    return role_mapping


def _apply_role_map(
    src: Array,
    role_mapping: Dict[RoleKey, int],
    mode: str,
    bg: int = 0,
) -> Optional[Array]:
    roles = _roles_for_colors(src, mode, bg)

    if roles is None:
        return None

    out = np.array(src, copy=True, dtype=int)
    h, w = src.shape

    for r in range(h):
        for c in range(w):
            sv = int(src[r, c])
            key = roles.get(sv)

            if key is None:
                return None

            if key in role_mapping:
                out[r, c] = int(role_mapping[key])
            else:
                # Unknown role on test stays unchanged.
                out[r, c] = sv

    return out


def _role_mapping_to_serializable(mapping: Dict[RoleKey, int]) -> Dict[str, int]:
    return {f"{k[0]}:{k[1]}": int(v) for k, v in mapping.items()}


# ============================================================
# COLOR SELECTION 1x1
# ============================================================

def _select_color(arr: Array, selector: str, bg: int = 0) -> Optional[int]:
    counts = _color_counts(arr)

    if not counts:
        return None

    if selector == "background":
        return int(_detect_background(arr))

    if selector == "most_frequent":
        return int(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0])

    if selector == "least_frequent":
        return int(sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[0][0])

    non_bg = [(c, n) for c, n in counts.items() if int(c) != int(bg)]

    if selector == "most_frequent_non_bg":
        if not non_bg:
            return None
        return int(sorted(non_bg, key=lambda kv: (-kv[1], kv[0]))[0][0])

    if selector == "least_frequent_non_bg":
        if not non_bg:
            return None
        return int(sorted(non_bg, key=lambda kv: (kv[1], kv[0]))[0][0])

    if selector == "unique_color":
        unique = [c for c, n in counts.items() if n == 1]
        if len(unique) == 1:
            return int(unique[0])
        return None

    if selector == "unique_non_bg_color":
        unique = [c for c, n in non_bg if n == 1]
        if len(unique) == 1:
            return int(unique[0])
        return None

    return None


def _learn_1x1_color_selection_programs(
    train_inputs: List[Array],
    train_outputs: List[Array],
    test_inputs: List[Array],
    bg_candidates: List[int],
) -> List[Tuple[str, Program, Dict[str, Any], int]]:
    """
    Learn programs where output is a 1x1 grid representing a selected color.

    Modes:
    - output selected color itself.
    - output fixed learned color for selector.
    """
    programs: List[Tuple[str, Program, Dict[str, Any], int]] = []

    if not all(out.shape == (1, 1) for out in train_outputs):
        return programs

    selectors = [
        "background",
        "most_frequent",
        "least_frequent",
        "most_frequent_non_bg",
        "least_frequent_non_bg",
        "unique_color",
        "unique_non_bg_color",
    ]

    for bg in bg_candidates:
        for selector in selectors:
            selected_train: List[int] = []
            valid = True

            for inp in train_inputs:
                c = _select_color(inp, selector, bg)

                if c is None:
                    valid = False
                    break

                selected_train.append(int(c))

            if not valid:
                continue

            target_values = [int(out[0, 0]) for out in train_outputs]

            # Mode A: output selected color unchanged.
            if all(s == t for s, t in zip(selected_train, target_values)):
                def _make(selector: str, bg: int) -> Program:
                    def _program(arr: Array) -> Optional[Array]:
                        c = _select_color(arr, selector, bg)
                        if c is None:
                            return None
                        return np.array([[int(c)]], dtype=int)
                    return _program

                programs.append((
                    f"select_color_1x1_{selector}_orig_bg{bg}",
                    _make(selector, bg),
                    {"selector": selector, "mode": "original_color", "bg": bg},
                    50,
                ))

            # Mode B: output fixed color.
            if len(set(target_values)) == 1:
                fixed = target_values[0]

                def _make_fixed(selector: str, bg: int, fixed: int) -> Program:
                    def _program(arr: Array) -> Optional[Array]:
                        c = _select_color(arr, selector, bg)
                        if c is None:
                            return None
                        return np.array([[int(fixed)]], dtype=int)
                    return _program

                programs.append((
                    f"select_color_1x1_{selector}_fixed{fixed}_bg{bg}",
                    _make_fixed(selector, bg, fixed),
                    {"selector": selector, "mode": "fixed", "fixed": fixed, "bg": bg},
                    40,
                ))

    return programs


# ============================================================
# VALIDATION
# ============================================================

def _validate_mapping(
    train_pairs: List[Tuple[np.ndarray, np.ndarray]],
    mapping: Dict[int, int],
    min_pair_score: float = 1.0,
    min_avg_score: float = 1.0,
) -> Tuple[bool, float, List[Grid]]:
    """
    Backward-compatible validation for simple input -> output mappings.
    """
    if not mapping or _is_trivial_mapping(mapping):
        return False, 0.0, []

    scores = []
    train_predictions: List[Grid] = []

    for inp, out in train_pairs:
        if inp.shape != out.shape:
            return False, 0.0, []

        pred = _apply_color_map_np(inp, mapping)
        score = _score_np(pred, out)
        scores.append(score)
        train_predictions.append(pred.tolist())

        if score < min_pair_score:
            return False, sum(scores) / len(scores), train_predictions

    avg = sum(scores) / len(scores) if scores else 0.0

    if avg < min_avg_score:
        return False, avg, train_predictions

    changed = False
    for inp, pred_list in zip([p[0] for p in train_pairs], train_predictions):
        pred = np.array(pred_list, dtype=int)
        if inp.shape != pred.shape or not np.array_equal(inp, pred):
            changed = True
            break

    if not changed:
        return False, avg, train_predictions

    return True, avg, train_predictions


def _validate_program_exact(
    train_inputs: List[Array],
    train_outputs: List[Array],
    program: Program,
) -> Optional[List[Array]]:
    preds: List[Array] = []

    for inp, out in zip(train_inputs, train_outputs):
        pred = program(inp)

        if pred is None:
            return None

        if not _valid_array(pred):
            return None

        if pred.shape != out.shape:
            return None

        if not np.array_equal(pred, out):
            return None

        preds.append(np.array(pred, copy=True, dtype=int))

    if not _program_changed_input(train_inputs, preds):
        return None

    return preds


def _apply_program_to_test(test_inputs: List[Array], program: Program) -> Optional[List[Array]]:
    preds: List[Array] = []

    for inp in test_inputs:
        pred = program(inp)

        if pred is None:
            return None

        if not _valid_array(pred):
            return None

        preds.append(np.array(pred, copy=True, dtype=int))

    return preds


def _apply_to_test(test: List[Dict[str, Any]], mapping: Dict[int, int]) -> Optional[List[Grid]]:
    preds: List[Grid] = []

    for ex in test:
        inp = _to_np(ex.get("input"))

        if inp is None:
            return None

        pred = _apply_color_map_np(inp, mapping)
        preds.append(pred.tolist())

    return preds


# ============================================================
# PROGRAM GENERATION
# ============================================================

def _generate_transform_remap_programs(
    train_inputs: List[Array],
    train_outputs: List[Array],
) -> List[Tuple[str, Program, Dict[str, Any], int]]:
    programs: List[Tuple[str, Program, Dict[str, Any], int]] = []

    for tname, tf in _basic_transforms():
        sources: List[Array] = []
        valid = True

        for inp in train_inputs:
            try:
                sources.append(np.array(tf(inp), copy=True, dtype=int))
            except Exception:
                valid = False
                break

        if not valid:
            continue

        mapping = _learn_global_strict_map_from_sources(
            sources,
            train_outputs,
            allow_identity=(tname != "identity"),
        )

        if mapping is None:
            continue

        def _make(tf: Callable[[Array], Array], mapping: Dict[int, int]) -> Program:
            def _program(arr: Array) -> Optional[Array]:
                try:
                    src = np.array(tf(arr), copy=True, dtype=int)
                    return _apply_color_map_np(src, mapping, unknown_identity=True)
                except Exception:
                    return None
            return _program

        priority = 100 if tname == "identity" else 90

        programs.append((
            f"transform_remap_{tname}",
            _make(tf, mapping),
            {"mapping": {int(k): int(v) for k, v in mapping.items()}, "transform": tname},
            priority,
        ))

    return programs


def _generate_crop_transform_remap_programs(
    train_inputs: List[Array],
    train_outputs: List[Array],
    bg_candidates: List[int],
) -> List[Tuple[str, Program, Dict[str, Any], int]]:
    programs: List[Tuple[str, Program, Dict[str, Any], int]] = []

    for bg in bg_candidates:
        for tname, tf in _basic_transforms():
            sources: List[Array] = []
            valid = True

            for inp in train_inputs:
                crop = _crop_content(inp, bg)

                if crop is None:
                    valid = False
                    break

                try:
                    sources.append(np.array(tf(crop), copy=True, dtype=int))
                except Exception:
                    valid = False
                    break

            if not valid:
                continue

            mapping = _learn_global_strict_map_from_sources(
                sources,
                train_outputs,
                allow_identity=True,
            )

            if mapping is None:
                continue

            def _make(bg: int, tf: Callable[[Array], Array], mapping: Dict[int, int]) -> Program:
                def _program(arr: Array) -> Optional[Array]:
                    crop = _crop_content(arr, bg)

                    if crop is None:
                        return None

                    try:
                        src = np.array(tf(crop), copy=True, dtype=int)
                        return _apply_color_map_np(src, mapping, unknown_identity=True)
                    except Exception:
                        return None

                return _program

            programs.append((
                f"crop_content_transform_remap_{tname}_bg{bg}",
                _make(bg, tf, mapping),
                {
                    "mapping": {int(k): int(v) for k, v in mapping.items()},
                    "transform": tname,
                    "bg": bg,
                },
                80,
            ))

    return programs


def _generate_margin_crop_remap_programs(
    train_inputs: List[Array],
    train_outputs: List[Array],
) -> List[Tuple[str, Program, Dict[str, Any], int]]:
    programs: List[Tuple[str, Program, Dict[str, Any], int]] = []

    margin_values = [1, 2, 3]

    for top in [0, 1, 2, 3]:
        for bottom in [0, 1, 2, 3]:
            for left in [0, 1, 2, 3]:
                for right in [0, 1, 2, 3]:
                    if top == bottom == left == right == 0:
                        continue

                    if top not in margin_values and bottom not in margin_values and left not in margin_values and right not in margin_values:
                        continue

                    sources: List[Array] = []
                    valid = True

                    for inp in train_inputs:
                        crop = _crop_margin(inp, top, bottom, left, right)

                        if crop is None:
                            valid = False
                            break

                        sources.append(crop)

                    if not valid:
                        continue

                    mapping = _learn_global_strict_map_from_sources(
                        sources,
                        train_outputs,
                        allow_identity=True,
                    )

                    if mapping is None:
                        continue

                    def _make(top: int, bottom: int, left: int, right: int, mapping: Dict[int, int]) -> Program:
                        def _program(arr: Array) -> Optional[Array]:
                            crop = _crop_margin(arr, top, bottom, left, right)

                            if crop is None:
                                return None

                            return _apply_color_map_np(crop, mapping, unknown_identity=True)

                        return _program

                    programs.append((
                        f"margin_crop_remap_t{top}_b{bottom}_l{left}_r{right}",
                        _make(top, bottom, left, right, mapping),
                        {
                            "mapping": {int(k): int(v) for k, v in mapping.items()},
                            "margins": [top, bottom, left, right],
                        },
                        60,
                    ))

    return programs


def _generate_role_remap_programs(
    train_inputs: List[Array],
    train_outputs: List[Array],
    bg_candidates: List[int],
) -> List[Tuple[str, Program, Dict[str, Any], int]]:
    programs: List[Tuple[str, Program, Dict[str, Any], int]] = []

    role_modes = [
        "freq_desc",
        "freq_asc",
        "bg_fg",
        "bg_then_freq_desc",
        "bg_then_freq_asc",
    ]

    for bg in bg_candidates:
        for tname, tf in _basic_transforms():
            sources: List[Array] = []
            valid = True

            for inp in train_inputs:
                try:
                    sources.append(np.array(tf(inp), copy=True, dtype=int))
                except Exception:
                    valid = False
                    break

            if not valid:
                continue

            for mode in role_modes:
                role_mapping = _learn_role_map_from_sources(
                    sources,
                    train_outputs,
                    mode=mode,
                    bg=bg,
                )

                if role_mapping is None:
                    continue

                def _make(tf: Callable[[Array], Array], role_mapping: Dict[RoleKey, int], mode: str, bg: int) -> Program:
                    def _program(arr: Array) -> Optional[Array]:
                        try:
                            src = np.array(tf(arr), copy=True, dtype=int)
                        except Exception:
                            return None

                        return _apply_role_map(src, role_mapping, mode=mode, bg=bg)

                    return _program

                programs.append((
                    f"role_remap_{mode}_{tname}_bg{bg}",
                    _make(tf, role_mapping, mode, bg),
                    {
                        "role_mapping": _role_mapping_to_serializable(role_mapping),
                        "role_mode": mode,
                        "transform": tname,
                        "bg": bg,
                    },
                    70,
                ))

    return programs


def _generate_crop_role_remap_programs(
    train_inputs: List[Array],
    train_outputs: List[Array],
    bg_candidates: List[int],
) -> List[Tuple[str, Program, Dict[str, Any], int]]:
    programs: List[Tuple[str, Program, Dict[str, Any], int]] = []

    role_modes = [
        "freq_desc",
        "freq_asc",
        "bg_fg",
        "bg_then_freq_desc",
        "bg_then_freq_asc",
    ]

    for bg in bg_candidates:
        for tname, tf in _basic_transforms():
            sources: List[Array] = []
            valid = True

            for inp in train_inputs:
                crop = _crop_content(inp, bg)

                if crop is None:
                    valid = False
                    break

                try:
                    sources.append(np.array(tf(crop), copy=True, dtype=int))
                except Exception:
                    valid = False
                    break

            if not valid:
                continue

            for mode in role_modes:
                role_mapping = _learn_role_map_from_sources(
                    sources,
                    train_outputs,
                    mode=mode,
                    bg=bg,
                )

                if role_mapping is None:
                    continue

                def _make(bg: int, tf: Callable[[Array], Array], role_mapping: Dict[RoleKey, int], mode: str) -> Program:
                    def _program(arr: Array) -> Optional[Array]:
                        crop = _crop_content(arr, bg)

                        if crop is None:
                            return None

                        try:
                            src = np.array(tf(crop), copy=True, dtype=int)
                        except Exception:
                            return None

                        return _apply_role_map(src, role_mapping, mode=mode, bg=bg)

                    return _program

                programs.append((
                    f"crop_role_remap_{mode}_{tname}_bg{bg}",
                    _make(bg, tf, role_mapping, mode),
                    {
                        "role_mapping": _role_mapping_to_serializable(role_mapping),
                        "role_mode": mode,
                        "transform": tname,
                        "bg": bg,
                    },
                    65,
                ))

    return programs


def _generate_simple_legacy_maps(
    train_pairs: List[Tuple[Array, Array]],
) -> List[Tuple[str, Program, Dict[str, Any], int]]:
    """
    Legacy learners:
    - strict
    - permutation
    - collapse

    They are all exact-validated later.
    """
    programs: List[Tuple[str, Program, Dict[str, Any], int]] = []

    learners = [
        ("strict", _learn_global_strict_map, 110),
        ("permutation", _learn_permutation_map, 95),
        ("collapse", _learn_collapse_map, 85),
    ]

    for name, learner, priority in learners:
        mapping = learner(train_pairs)

        if mapping is None:
            continue

        if _is_trivial_mapping(mapping):
            continue

        def _make(mapping: Dict[int, int]) -> Program:
            def _program(arr: Array) -> Optional[Array]:
                return _apply_color_map_np(arr, mapping, unknown_identity=True)
            return _program

        programs.append((
            f"color_remap_{name}",
            _make(mapping),
            {"mapping": {int(k): int(v) for k, v in mapping.items()}},
            priority,
        ))

    return programs


# ============================================================
# MAIN SOLVER
# ============================================================

def solve_color_remap(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Dynamic solver.

    Conservative strategy:
    - Generate many candidate remap programs.
    - Keep only programs that reproduce every train output exactly.
    - Return the highest-priority exact candidate.
    """
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_inputs: List[Array] = []
    train_outputs: List[Array] = []
    test_inputs: List[Array] = []

    for ex in train:
        inp = _to_np(ex.get("input"))
        out = _to_np(ex.get("output"))

        if inp is None or out is None:
            return None

        train_inputs.append(inp)
        train_outputs.append(out)

    for ex in test:
        inp = _to_np(ex.get("input"))

        if inp is None:
            return None

        test_inputs.append(inp)

    train_pairs = list(zip(train_inputs, train_outputs))
    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)

    candidates: List[Tuple[str, Program, Dict[str, Any], int]] = []

    # 1. Legacy direct maps.
    # Requires same shape internally.
    candidates.extend(_generate_simple_legacy_maps(train_pairs))

    # 2. Transform + remap.
    candidates.extend(_generate_transform_remap_programs(train_inputs, train_outputs))

    # 3. Crop content + transform + remap.
    candidates.extend(_generate_crop_transform_remap_programs(train_inputs, train_outputs, bg_candidates))

    # 4. Margin crop + remap.
    candidates.extend(_generate_margin_crop_remap_programs(train_inputs, train_outputs))

    # 5. Role-based remap.
    candidates.extend(_generate_role_remap_programs(train_inputs, train_outputs, bg_candidates))

    # 6. Crop + role-based remap.
    candidates.extend(_generate_crop_role_remap_programs(train_inputs, train_outputs, bg_candidates))

    # 7. 1x1 color selection.
    candidates.extend(_learn_1x1_color_selection_programs(train_inputs, train_outputs, test_inputs, bg_candidates))

    if not candidates:
        return None

    valid_candidates = []

    for engine_mode, program, meta, priority in candidates:
        train_preds_np = _validate_program_exact(train_inputs, train_outputs, program)

        if train_preds_np is None:
            continue

        test_preds_np = _apply_program_to_test(test_inputs, program)

        if test_preds_np is None:
            continue

        train_predictions = [_grid_list(p) for p in train_preds_np]
        test_predictions = [_grid_list(p) for p in test_preds_np]

        valid_candidates.append((
            priority,
            engine_mode,
            meta,
            train_predictions,
            test_predictions,
        ))

    if not valid_candidates:
        return None

    # Prefer specific/high-confidence modes.
    valid_candidates.sort(key=lambda x: x[0], reverse=True)

    priority, engine_mode, meta, train_predictions, test_predictions = valid_candidates[0]

    result: Dict[str, Any] = {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "engine_mode": engine_mode,
        "train_score": 1.0,
    }

    if "mapping" in meta:
        result["mapping"] = meta["mapping"]
    elif "role_mapping" in meta:
        result["mapping"] = meta["role_mapping"]
    else:
        result["mapping"] = meta

    # Add useful trace metadata.
    for k, v in meta.items():
        if k not in result:
            result[k] = v

    return result


# ============================================================
# OPTIONAL SOFT SOLVER
# ============================================================

def solve_color_remap_soft(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Optional tolerant mode.

    This is intentionally NOT used by solve() because ARC scoring punishes
    noisy guesses. Use only if your scheduler has a separate partial channel.
    """
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_pairs: List[Tuple[np.ndarray, np.ndarray]] = []

    for ex in train:
        inp = _to_np(ex.get("input"))
        out = _to_np(ex.get("output"))

        if inp is None or out is None:
            return None

        if inp.shape != out.shape:
            return None

        train_pairs.append((inp, out))

    mapping = _learn_majority_map(train_pairs, min_confidence_per_color=0.85)

    if mapping is None:
        return None

    ok, avg, train_preds = _validate_mapping(
        train_pairs,
        mapping,
        min_pair_score=0.95,
        min_avg_score=0.97,
    )

    if not ok:
        return None

    test_predictions = _apply_to_test(test, mapping)

    if test_predictions is None:
        return None

    return {
        "train_predictions": train_preds,
        "test_predictions": test_predictions,
        "engine_mode": "color_remap_soft_majority",
        "mapping": {int(k): int(v) for k, v in mapping.items()},
        "train_score": float(avg),
        "partial": avg < 1.0,
    }


# ============================================================
# COMPATIBILITY ALIASES
# ============================================================

def solve_color_remap_task(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return solve_color_remap(task)


def solve_color_mapping_task(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return solve_color_remap(task)


def solve_color_mapping(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return solve_color_remap(task)


def solve_recolor_task(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return solve_color_remap(task)


def solve(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return solve_color_remap(task)


__all__ = [
    "solve_color_remap",
    "solve_color_remap_task",
    "solve_color_mapping_task",
    "solve_color_mapping",
    "solve_recolor_task",
    "solve_color_remap_soft",
    "solve",
]