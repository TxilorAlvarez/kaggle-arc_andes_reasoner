# src/task_profile.py
"""
Fase 12+: Learning-Guided Advanced Task Profiler.

Objetivo:
extraer señales estructurales, cromáticas, espaciales, repetitivas,
objetuales y relacionales para priorizar familias de solvers
y reducir búsqueda innecesaria.

Extensiones Fase 12:
- mask reasoning
- projection
- object correspondence
- DSL-lite candidacy

Fixes Fase 13:
- scale_factor at profile level (was referenced but never generated)
- color mapping type detection (identity, permutation, swap, recolor)
- grid_area, color_count, palette_in/out at profile level (needed by TaskSignature)
- object_size_variance aggregation
- palette_reduced / palette_expanded flags
"""

from typing import Dict, Any, List, Optional, Tuple
from collections import Counter
from src.grid_ops import grid_to_list

try:
    from src.object_correspondence import analyze_object_correspondence, summarize_correspondence
    HAS_CORRESPONDENCE = True
except Exception:
    HAS_CORRESPONDENCE = False


GridLike = List[List[int]]


# =========================================================
# UTILIDADES BASE
# =========================================================

def _colors(grid: GridLike) -> set:
    return set(grid[r][c] for r in range(len(grid)) for c in range(len(grid[0])))


def _nonzero_colors(grid: GridLike) -> set:
    return set(v for row in grid for v in row if v != 0)


def _color_histogram(grid: GridLike) -> Counter:
    return Counter(v for row in grid for v in row)


def _dominant_nonzero_color(grid: GridLike) -> Optional[int]:
    vals = [v for row in grid for v in row if v != 0]
    if not vals:
        return None
    cnt = Counter(vals)
    return cnt.most_common(1)[0][0]


def _count_nonzero(grid: GridLike) -> int:
    return sum(1 for row in grid for v in row if v != 0)


def _density(grid: GridLike) -> float:
    h, w = len(grid), len(grid[0])
    if h * w == 0:
        return 0.0
    return _count_nonzero(grid) / (h * w)


def _bbox_nonzero(grid: GridLike) -> Optional[Tuple[int, int, int, int]]:
    cells = [(r, c) for r in range(len(grid)) for c in range(len(grid[0])) if grid[r][c] != 0]
    if not cells:
        return None
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs), max(cs)


def _bbox_shape(bbox: Optional[Tuple[int, int, int, int]]) -> Optional[Tuple[int, int]]:
    if bbox is None:
        return None
    r1, c1, r2, c2 = bbox
    return (r2 - r1 + 1, c2 - c1 + 1)


def _has_empty_rows_or_cols(grid: GridLike) -> bool:
    h, w = len(grid), len(grid[0])
    empty_rows = any(all(grid[r][c] == 0 for c in range(w)) for r in range(h))
    empty_cols = any(all(grid[r][c] == 0 for r in range(h)) for c in range(w))
    return empty_rows or empty_cols


def _count_components(grid: GridLike, bg: int = 0) -> int:
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    count = 0

    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] == bg:
                continue
            count += 1
            color = grid[r][c]
            stack = [(r, c)]
            visited[r][c] = True

            while stack:
                cr, cc = stack.pop()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if not visited[nr][nc] and grid[nr][nc] == color:
                            visited[nr][nc] = True
                            stack.append((nr, nc))
    return count


def _component_sizes(grid: GridLike, bg: int = 0) -> List[int]:
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    sizes = []

    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] == bg:
                continue

            color = grid[r][c]
            stack = [(r, c)]
            visited[r][c] = True
            size = 0

            while stack:
                cr, cc = stack.pop()
                size += 1
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if not visited[nr][nc] and grid[nr][nc] == color:
                            visited[nr][nc] = True
                            stack.append((nr, nc))
            sizes.append(size)

    return sorted(sizes)


def _has_singleton_component(grid: GridLike, bg: int = 0) -> bool:
    sizes = _component_sizes(grid, bg=bg)
    return any(s == 1 for s in sizes)


def _has_rare_nonzero_color(grid: GridLike) -> bool:
    vals = [v for row in grid for v in row if v != 0]
    if not vals:
        return False
    cnt = Counter(vals)
    return any(n == 1 for _, n in cnt.items())


def _is_h_symmetric(grid: GridLike) -> bool:
    h, w = len(grid), len(grid[0])
    for r in range(h):
        for c in range(w // 2):
            if grid[r][c] != grid[r][w - 1 - c]:
                return False
    return True


def _is_v_symmetric(grid: GridLike) -> bool:
    h, w = len(grid), len(grid[0])
    for r in range(h // 2):
        for c in range(w):
            if grid[r][c] != grid[h - 1 - r][c]:
                return False
    return True


def _row_repetition_score(grid: GridLike) -> float:
    rows = [tuple(row) for row in grid]
    if not rows:
        return 0.0
    cnt = Counter(rows)
    return cnt.most_common(1)[0][1] / len(rows)


def _col_repetition_score(grid: GridLike) -> float:
    h, w = len(grid), len(grid[0])
    cols = [tuple(grid[r][c] for r in range(h)) for c in range(w)]
    if not cols:
        return 0.0
    cnt = Counter(cols)
    return cnt.most_common(1)[0][1] / len(cols)


def _has_basic_frame(grid: GridLike) -> bool:
    h, w = len(grid), len(grid[0])
    if h < 3 or w < 3:
        return False

    border = []
    for c in range(w):
        border.append(grid[0][c])
        border.append(grid[h - 1][c])
    for r in range(1, h - 1):
        border.append(grid[r][0])
        border.append(grid[r][w - 1])

    non_zero = [v for v in border if v != 0]
    if not non_zero:
        return False

    dominant = max(set(non_zero), key=non_zero.count)
    ratio = non_zero.count(dominant) / len(non_zero)
    return ratio >= 0.7


def _border_nonzero_ratio(grid: GridLike) -> float:
    h, w = len(grid), len(grid[0])
    if h == 0 or w == 0:
        return 0.0

    border_cells = []
    for c in range(w):
        border_cells.append(grid[0][c])
        if h > 1:
            border_cells.append(grid[h - 1][c])

    for r in range(1, h - 1):
        border_cells.append(grid[r][0])
        if w > 1:
            border_cells.append(grid[r][w - 1])

    if not border_cells:
        return 0.0

    nonzero = sum(1 for v in border_cells if v != 0)
    return nonzero / len(border_cells)


def _interior_nonzero_ratio(grid: GridLike) -> float:
    h, w = len(grid), len(grid[0])
    if h <= 2 or w <= 2:
        return 0.0

    cells = [grid[r][c] for r in range(1, h - 1) for c in range(1, w - 1)]
    if not cells:
        return 0.0

    nonzero = sum(1 for v in cells if v != 0)
    return nonzero / len(cells)


def _same_shape(a: GridLike, b: GridLike) -> bool:
    return len(a) == len(b) and len(a[0]) == len(b[0])


def _same_nonzero_count(a: GridLike, b: GridLike) -> bool:
    return _count_nonzero(a) == _count_nonzero(b)


def _possible_color_change_only(inp: GridLike, out: GridLike) -> bool:
    return _same_shape(inp, out) and _count_nonzero(inp) == _count_nonzero(out)


def _possible_tiling_signal(grid: GridLike) -> bool:
    return _row_repetition_score(grid) >= 0.5 or _col_repetition_score(grid) >= 0.5


def _safe_ratio(a: int, b: int) -> float:
    return (a / b) if b else 0.0


def _possible_projection_signal(grid: GridLike) -> bool:
    h, w = len(grid), len(grid[0])
    nonzero = _count_nonzero(grid)
    if nonzero == 0:
        return False

    rows_active = sum(1 for r in range(h) if any(grid[r][c] != 0 for c in range(w)))
    cols_active = sum(1 for c in range(w) if any(grid[r][c] != 0 for r in range(h)))

    row_ratio = rows_active / h if h else 0.0
    col_ratio = cols_active / w if w else 0.0
    density = _density(grid)

    return density <= 0.25 and (row_ratio <= 0.5 or col_ratio <= 0.5)


def _possible_mask_signal(inp: GridLike, out: GridLike) -> bool:
    bbox_in = _bbox_nonzero(inp)
    bbox_out = _bbox_nonzero(out)
    if bbox_in is None or bbox_out is None:
        return False

    shape_out = _bbox_shape(bbox_out)
    out_shape = (len(out), len(out[0]))
    bbox_in_shape = _bbox_shape(bbox_in)

    if shape_out == out_shape:
        return True

    if bbox_in_shape == out_shape:
        return True

    return False


def _possible_dsl_candidate(pair_info: Dict[str, Any]) -> bool:
    if pair_info["output_smaller"] and pair_info["inp_components"] >= 1:
        return True
    if pair_info["bbox_shape_preserved"] and not pair_info["same_palette"]:
        return True
    if pair_info["same_component_size_multiset"] and not pair_info["same_palette"]:
        return True
    return False


# =========================================================
# NUEVAS FUNCIONES FASE 13 — COLOR MAPPING DETECTION
# =========================================================

def _detect_color_mapping(inp: GridLike, out: GridLike) -> Optional[Dict[int, int]]:
    """
    Detecta si hay un mapeo de color consistente pixel-a-pixel entre inp y out.
    Retorna el mapping dict {color_in: color_out} si es consistente, None si no.
    Requiere same_shape.
    """
    if len(inp) != len(out) or len(inp[0]) != len(out[0]):
        return None

    mapping: Dict[int, int] = {}
    for r in range(len(inp)):
        for c in range(len(inp[0])):
            ci = inp[r][c]
            co = out[r][c]
            if ci in mapping:
                if mapping[ci] != co:
                    return None  # inconsistent mapping
            else:
                mapping[ci] = co
    return mapping


def _classify_color_mapping(mapping: Optional[Dict[int, int]]) -> str:
    """
    Clasifica el tipo de color mapping:
    - "identity": no cambia nada
    - "swap_2": intercambia exactamente 2 colores
    - "permutation": bijección completa (todos los colores cambian)
    - "recolor_partial": algunos colores cambian, no es bijección
    - "collapse": múltiples colores mapean al mismo (no invertible)
    - "none": no hay mapping consistente
    """
    if mapping is None:
        return "none"

    changes = {k: v for k, v in mapping.items() if k != v}

    if len(changes) == 0:
        return "identity"

    # Check if it's a swap of exactly 2 colors
    if len(changes) == 2:
        keys = list(changes.keys())
        if changes[keys[0]] == keys[1] and changes[keys[1]] == keys[0]:
            return "swap_2"

    # Check if bijective (permutation)
    out_vals = list(mapping.values())
    if len(out_vals) == len(set(out_vals)):
        if len(changes) == len(mapping):
            return "permutation"
        else:
            return "recolor_partial"

    # Multiple inputs map to same output — collapse
    return "collapse"


def _detect_consistent_color_mapping_across_pairs(
    pairs_raw: List[Dict[str, Any]],
    train: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Checks if all training pairs have a consistent color mapping type,
    and if the actual mapping is the same across pairs.
    """
    mappings = []
    types = []

    for pair in train:
        inp = grid_to_list(pair["input"])
        out = grid_to_list(pair["output"])
        m = _detect_color_mapping(inp, out)
        mappings.append(m)
        types.append(_classify_color_mapping(m))

    # All same type?
    consistent_type = len(set(types)) == 1
    mapping_type = types[0] if consistent_type else "mixed"

    # All same actual mapping?
    same_mapping = False
    if all(m is not None for m in mappings):
        same_mapping = all(m == mappings[0] for m in mappings)

    # Count changed colors (average)
    n_changed = []
    for m in mappings:
        if m is not None:
            n_changed.append(sum(1 for k, v in m.items() if k != v))
    avg_changed = sum(n_changed) / len(n_changed) if n_changed else 0

    return {
        "has_consistent_mapping": all(m is not None for m in mappings),
        "mapping_type": mapping_type,
        "consistent_type": consistent_type,
        "same_mapping_across_pairs": same_mapping,
        "avg_colors_changed": avg_changed,
        "mappings": mappings,
    }


def _compute_object_size_variance(pairs: List[Dict[str, Any]]) -> float:
    """Variance of component sizes across all input grids."""
    all_sizes = []
    for p in pairs:
        all_sizes.extend(p.get("inp_component_sizes", []))
    if len(all_sizes) < 2:
        return 0.0
    mean = sum(all_sizes) / len(all_sizes)
    variance = sum((s - mean) ** 2 for s in all_sizes) / len(all_sizes)
    return variance


# =========================================================
# MAIN PROFILER
# =========================================================

def profile_task(task: dict) -> Dict[str, Any]:
    train = task["train"]
    pairs = []

    # Accumulators for profile-level aggregation
    all_colors_in: set = set()
    all_colors_out: set = set()
    grid_areas_in: List[float] = []
    grid_areas_out: List[float] = []
    input_shapes: List[Tuple[int, int]] = []
    output_shapes: List[Tuple[int, int]] = []

    for pair in train:
        inp = grid_to_list(pair["input"])
        out = grid_to_list(pair["output"])

        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = len(out), len(out[0])

        colors_in = _colors(inp)
        colors_out = _colors(out)

        # Accumulate for profile-level
        all_colors_in |= _nonzero_colors(inp)
        all_colors_out |= _nonzero_colors(out)
        grid_areas_in.append(float(h_in * w_in))
        grid_areas_out.append(float(h_out * w_out))
        input_shapes.append((h_in, w_in))
        output_shapes.append((h_out, w_out))

        bbox_in = _bbox_nonzero(inp)
        bbox_out = _bbox_nonzero(out)

        comp_sizes_in = _component_sizes(inp)
        comp_sizes_out = _component_sizes(out)

        pair_info = {
            "input_shape": (h_in, w_in),
            "output_shape": (h_out, w_out),
            "same_shape": (h_in == h_out and w_in == w_out),
            "output_smaller": (h_out < h_in or w_out < w_in),
            "output_larger": (h_out > h_in or w_out > w_in),
            "same_palette": colors_in == colors_out,
            "new_colors_in_output": len(colors_out - colors_in),
            "lost_colors": len(colors_in - colors_out),
            "h_ratio": _safe_ratio(h_out, h_in),
            "w_ratio": _safe_ratio(w_out, w_in),

            "inp_components": _count_components(inp),
            "out_components": _count_components(out),
            "same_component_count": _count_components(inp) == _count_components(out),

            "inp_component_sizes": comp_sizes_in,
            "out_component_sizes": comp_sizes_out,
            "same_component_size_multiset": comp_sizes_in == comp_sizes_out,

            "inp_has_empty_rows_cols": _has_empty_rows_or_cols(inp),
            "out_has_empty_rows_cols": _has_empty_rows_or_cols(out),

            "inp_has_frame": _has_basic_frame(inp),
            "out_has_frame": _has_basic_frame(out),

            "inp_border_nonzero_ratio": _border_nonzero_ratio(inp),
            "out_border_nonzero_ratio": _border_nonzero_ratio(out),
            "inp_interior_nonzero_ratio": _interior_nonzero_ratio(inp),
            "out_interior_nonzero_ratio": _interior_nonzero_ratio(out),

            "inp_bbox": bbox_in,
            "out_bbox": bbox_out,
            "inp_bbox_shape": _bbox_shape(bbox_in),
            "out_bbox_shape": _bbox_shape(bbox_out),

            "n_colors_in": len(_nonzero_colors(inp)),
            "n_colors_out": len(_nonzero_colors(out)),
            "dominant_color_in": _dominant_nonzero_color(inp),
            "dominant_color_out": _dominant_nonzero_color(out),
            "dominant_color_changed": _dominant_nonzero_color(inp) != _dominant_nonzero_color(out),

            "inp_nonzero_count": _count_nonzero(inp),
            "out_nonzero_count": _count_nonzero(out),
            "same_nonzero_count": _same_nonzero_count(inp, out),

            "inp_density": _density(inp),
            "out_density": _density(out),
            "density_delta": abs(_density(out) - _density(inp)),

            "inp_h_symmetry": _is_h_symmetric(inp),
            "inp_v_symmetry": _is_v_symmetric(inp),
            "out_h_symmetry": _is_h_symmetric(out),
            "out_v_symmetry": _is_v_symmetric(out),

            "inp_row_repetition": _row_repetition_score(inp),
            "inp_col_repetition": _col_repetition_score(inp),
            "out_row_repetition": _row_repetition_score(out),
            "out_col_repetition": _col_repetition_score(out),
            "inp_possible_tiling": _possible_tiling_signal(inp),
            "out_possible_tiling": _possible_tiling_signal(out),

            "inp_has_singleton_component": _has_singleton_component(inp),
            "out_has_singleton_component": _has_singleton_component(out),
            "inp_has_rare_nonzero_color": _has_rare_nonzero_color(inp),
            "out_has_rare_nonzero_color": _has_rare_nonzero_color(out),

            "possible_color_change_only": _possible_color_change_only(inp, out),
            "bbox_shape_preserved": _bbox_shape(bbox_in) == _bbox_shape(bbox_out),

            # Fase 12 signals
            "possible_projection_inp": _possible_projection_signal(inp),
            "possible_projection_out": _possible_projection_signal(out),
            "possible_mask_rule": _possible_mask_signal(inp, out),
            "possible_dsl_candidate": False,  # filled below
        }

        pair_info["possible_dsl_candidate"] = _possible_dsl_candidate(pair_info)

        # Object correspondence
        if HAS_CORRESPONDENCE:
            try:
                corr = analyze_object_correspondence(inp, out)
                corr_summary = summarize_correspondence(corr)
                pair_info["correspondence"] = corr_summary
                pair_info["has_correspondence_signal"] = corr_summary["matched_objects"] > 0
                pair_info["translated_matches"] = corr_summary["translated_matches"]
                pair_info["recolored_matches"] = corr_summary["recolored_matches"]
                pair_info["same_shape_matches"] = corr_summary["same_shape_matches"]
                pair_info["match_ratio"] = corr_summary["match_ratio"]
            except Exception:
                pair_info["correspondence"] = None
                pair_info["has_correspondence_signal"] = False
                pair_info["translated_matches"] = 0
                pair_info["recolored_matches"] = 0
                pair_info["same_shape_matches"] = 0
                pair_info["match_ratio"] = 0.0
        else:
            pair_info["correspondence"] = None
            pair_info["has_correspondence_signal"] = False
            pair_info["translated_matches"] = 0
            pair_info["recolored_matches"] = 0
            pair_info["same_shape_matches"] = 0
            pair_info["match_ratio"] = 0.0

        pairs.append(pair_info)

    # =========================================================
    # FASE 13: SCALE FACTOR DETECTION
    # =========================================================
    h_ratios = [p["h_ratio"] for p in pairs if p["h_ratio"] > 0]
    w_ratios = [p["w_ratio"] for p in pairs if p["w_ratio"] > 0]

    consistent_scale = False
    scale_factor = None
    if h_ratios and w_ratios:
        h_set = set(round(r, 4) for r in h_ratios)
        w_set = set(round(r, 4) for r in w_ratios)
        if len(h_set) == 1 and len(w_set) == 1:
            h_val = h_ratios[0]
            w_val = w_ratios[0]
            if abs(h_val - w_val) < 0.01:  # square scaling
                consistent_scale = True
                scale_factor = round(h_val, 4)
                # Try to detect integer scale
                if abs(h_val - round(h_val)) < 0.01:
                    scale_factor = int(round(h_val))

    # =========================================================
    # FASE 13: COLOR MAPPING ANALYSIS
    # =========================================================
    color_mapping_info = _detect_consistent_color_mapping_across_pairs(pairs, train)

    # =========================================================
    # FASE 13: AGGREGATE STATISTICS
    # =========================================================
    object_size_variance = _compute_object_size_variance(pairs)

    n_colors_in_per_pair = [p["n_colors_in"] for p in pairs]
    n_colors_out_per_pair = [p["n_colors_out"] for p in pairs]

    # Palette relations
    palette_reduced = all(
        p["n_colors_out"] < p["n_colors_in"] for p in pairs
        if p["n_colors_in"] > 0
    )
    palette_expanded = all(
        p["n_colors_out"] > p["n_colors_in"] for p in pairs
        if p["n_colors_in"] > 0
    )

    # =========================================================
    # BUILD PROFILE
    # =========================================================
    profile = {
        "n_train": len(train),
        "all_same_shape": all(p["same_shape"] for p in pairs),
        "all_output_smaller": all(p["output_smaller"] for p in pairs),
        "all_output_larger": all(p["output_larger"] for p in pairs),
        "all_same_palette": all(p["same_palette"] for p in pairs),

        "all_same_nonzero_count": all(p["same_nonzero_count"] for p in pairs),
        "all_bbox_shape_preserved": all(
            p["bbox_shape_preserved"]
            for p in pairs
            if p["inp_bbox_shape"] and p["out_bbox_shape"]
        ),
        "all_same_component_count": all(p["same_component_count"] for p in pairs),
        "all_same_component_size_multiset": all(p["same_component_size_multiset"] for p in pairs),

        "any_frame_in_input": any(p["inp_has_frame"] for p in pairs),
        "any_frame_in_output": any(p["out_has_frame"] for p in pairs),

        "any_empty_rows_cols_in_input": any(p["inp_has_empty_rows_cols"] for p in pairs),
        "any_empty_rows_cols_in_output": any(p["out_has_empty_rows_cols"] for p in pairs),

        "any_singleton_in_input": any(p["inp_has_singleton_component"] for p in pairs),
        "any_singleton_in_output": any(p["out_has_singleton_component"] for p in pairs),

        "any_rare_color_in_input": any(p["inp_has_rare_nonzero_color"] for p in pairs),
        "any_rare_color_in_output": any(p["out_has_rare_nonzero_color"] for p in pairs),

        "any_tiling_signal_in_input": any(p["inp_possible_tiling"] for p in pairs),
        "any_tiling_signal_in_output": any(p["out_possible_tiling"] for p in pairs),

        "any_projection_signal_in_input": any(p["possible_projection_inp"] for p in pairs),
        "any_projection_signal_in_output": any(p["possible_projection_out"] for p in pairs),

        "any_mask_signal": any(p["possible_mask_rule"] for p in pairs),
        "any_dsl_candidate": any(p["possible_dsl_candidate"] for p in pairs),

        "any_correspondence_signal": any(p["has_correspondence_signal"] for p in pairs),
        "any_translation_signal": any(p["translated_matches"] > 0 for p in pairs),
        "any_recolor_correspondence_signal": any(p["recolored_matches"] > 0 for p in pairs),

        "component_change": any(p["inp_components"] != p["out_components"] for p in pairs),
        "dominant_color_change": any(p["dominant_color_changed"] for p in pairs),

        "likely_color_only": all(p["possible_color_change_only"] for p in pairs),

        # =========================================================
        # FASE 13: NEW PROFILE-LEVEL FIELDS
        # =========================================================

        # Scale factor (fixes BUG: router referenced this but it never existed)
        "consistent_scale": consistent_scale,
        "scale_factor": scale_factor,

        # Color mapping analysis (enables targeted color solvers)
        "color_mapping_type": color_mapping_info["mapping_type"],
        "has_consistent_color_mapping": color_mapping_info["has_consistent_mapping"],
        "same_color_mapping_across_pairs": color_mapping_info["same_mapping_across_pairs"],
        "consistent_mapping_type": color_mapping_info["consistent_type"],
        "avg_colors_changed": color_mapping_info["avg_colors_changed"],
        "color_mappings": color_mapping_info["mappings"],

        # Aggregated stats (fixes BUG: TaskSignature referenced these but never existed)
        "color_palette_in": sorted(all_colors_in),
        "color_palette_out": sorted(all_colors_out),
        "color_count_in": len(all_colors_in),
        "color_count_out": len(all_colors_out),
        "palette_reduced": palette_reduced,
        "palette_expanded": palette_expanded,
        "grid_area_in_mean": sum(grid_areas_in) / len(grid_areas_in) if grid_areas_in else 0.0,
        "grid_area_out_mean": sum(grid_areas_out) / len(grid_areas_out) if grid_areas_out else 0.0,
        "object_size_variance": object_size_variance,
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,

        # Original pair data
        "pairs": pairs,
        "families": [],
        "subfamilies": [],
    }

        # =========================================================
    # FAMILY CLASSIFICATION — Fase 13: STRICTER thresholds
    # Before: 80% of tasks got "object_relation", 77.8% got "outlier"
    # After: Families only assigned when signal is STRONG
    # =========================================================
    families = []
    subfamilies = []

    # shape_preserving: ALL pairs must have same shape AND same palette
    if profile["all_same_shape"] and profile["all_same_palette"]:
        families.append("shape_preserving")

    # color_contextual: ALL pairs same shape but palette differs
    if profile["all_same_shape"] and not profile["all_same_palette"]:
        families.append("color_contextual")

    # extraction: ALL outputs smaller (not just "some")
    if profile["all_output_smaller"]:
        families.append("extraction")

    # expansion: ALL outputs larger
    if profile["all_output_larger"]:
        families.append("expansion")

    # frame: MAJORITY of pairs have frame signal (not just "any")
    frame_count = sum(1 for p in pairs if p["inp_has_frame"] or p["out_has_frame"])
    if frame_count >= len(pairs) * 0.6:  # was: any()
        families.append("frame")

    # object_relation: ALL pairs have different component count (not just "any")
    if all(p["inp_components"] != p["out_components"] for p in pairs):
        families.append("object_relation")

    # compression: MAJORITY of pairs have empty rows/cols
    compress_count = sum(
        1 for p in pairs
        if p["inp_has_empty_rows_cols"] or p["out_has_empty_rows_cols"]
    )
    if compress_count >= len(pairs) * 0.6:  # was: any()
        families.append("compression")

    # pattern: MAJORITY of pairs have tiling signal
    tiling_count = sum(
        1 for p in pairs
        if p["inp_possible_tiling"] or p["out_possible_tiling"]
    )
    if tiling_count >= len(pairs) * 0.5:  # was: any()
        families.append("pattern")

    # outlier: ALL inputs have singleton/rare (not just "any")
    # This was triggering for 77.8% of tasks!
    if all(
        p["inp_has_singleton_component"] or p["inp_has_rare_nonzero_color"]
        for p in pairs
    ):
        families.append("outlier")

    # Fase 12 families — also stricter
    mask_count = sum(1 for p in pairs if p["possible_mask_rule"])
    if mask_count >= len(pairs) * 0.6:  # was: any()
        families.append("mask")

    proj_count = sum(
        1 for p in pairs
        if p["possible_projection_inp"] or p["possible_projection_out"]
    )
    if proj_count >= len(pairs) * 0.5:  # was: any()
        families.append("projection")

    if profile["any_correspondence_signal"] or profile["any_translation_signal"] or profile["any_recolor_correspondence_signal"]:
        families.append("correspondence")

    dsl_count = sum(1 for p in pairs if p["possible_dsl_candidate"])
    if dsl_count >= len(pairs) * 0.5:  # was: any()
        families.append("dsl")

    # Fase 13: scale family
    if consistent_scale and scale_factor is not None and scale_factor != 1:
        families.append("scale")

  
    # =========================================================
    # SUBFAMILY CLASSIFICATION
    # =========================================================
    if profile["likely_color_only"] and not profile["all_same_palette"]:
        subfamilies.append("color_swap_global")

    if profile["any_frame_in_input"] and not profile["all_same_palette"]:
        subfamilies.append("color_inside_outside")

    if profile["any_frame_in_input"] or profile["any_frame_in_output"]:
        subfamilies.append("frame_interior_fill")

    if profile["all_output_smaller"] and (
        profile["any_empty_rows_cols_in_input"] or profile["any_empty_rows_cols_in_output"]
    ):
        subfamilies.append("crop_or_compress")

    if profile["all_output_larger"] and profile["any_tiling_signal_in_input"]:
        subfamilies.append("tile_or_repeat")

    if profile["any_singleton_in_input"] or profile["any_rare_color_in_input"]:
        subfamilies.append("single_pixel_outlier")

    if profile["all_same_shape"] and profile["all_same_component_count"] and profile["dominant_color_change"]:
        subfamilies.append("recolor_by_object_or_context")

    if profile["component_change"] and profile["all_same_shape"]:
        subfamilies.append("object_rearrangement")

    if profile["any_mask_signal"] and profile["all_output_smaller"]:
        subfamilies.append("crop_or_compress")

    if profile["any_projection_signal_in_input"] or profile["any_projection_signal_in_output"]:
        subfamilies.append("projection_lines")

    if profile["any_translation_signal"]:
        subfamilies.append("object_translation")

    if profile["any_recolor_correspondence_signal"]:
        subfamilies.append("object_recolor_correspondence")

    if profile["any_dsl_candidate"]:
        subfamilies.append("dsl_candidate")

    # Fase 13: color mapping subfamilies
    cmt = profile["color_mapping_type"]
    if cmt == "swap_2":
        subfamilies.append("color_swap_2")
    elif cmt == "permutation":
        subfamilies.append("color_permutation")
    elif cmt == "recolor_partial":
        subfamilies.append("color_recolor_partial")
    elif cmt == "collapse":
        subfamilies.append("color_collapse")

    if consistent_scale:
        if isinstance(scale_factor, int) and scale_factor >= 2:
            subfamilies.append(f"scale_{scale_factor}x")

    profile["families"] = sorted(set(families))
    profile["subfamilies"] = sorted(set(subfamilies))
    return profile