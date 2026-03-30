# src/task_profile.py
"""
Fase 12: Learning-Guided Advanced Task Profiler.

Objetivo:
extraer señales estructurales, cromáticas, espaciales, repetitivas,
objetuales y relacionales para priorizar familias de solvers
y reducir búsqueda innecesaria.

Extensiones Fase 12:
- mask reasoning
- projection
- object correspondence
- DSL-lite candidacy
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
    """
    Heurística simple: existe color dominante no-cero en el borde externo.
    """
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
    """
    Heurística: pocas celdas activas pero filas/columnas muy marcadas.
    """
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
    """
    Heurística para tasks basadas en máscaras / crop estructural.
    """
    bbox_in = _bbox_nonzero(inp)
    bbox_out = _bbox_nonzero(out)
    if bbox_in is None or bbox_out is None:
        return False

    shape_out = _bbox_shape(bbox_out)
    out_shape = (len(out), len(out[0]))
    bbox_in_shape = _bbox_shape(bbox_in)

    # output parece crop directo o extraction basada en región activa
    if shape_out == out_shape:
        return True

    if bbox_in_shape == out_shape:
        return True

    return False


def _possible_dsl_candidate(pair_info: Dict[str, Any]) -> bool:
    """
    Heurística para activar DSL-lite:
    - output smaller / extraction
    - cambio de objetos o bbox
    - transformaciones estructurales no triviales
    """
    if pair_info["output_smaller"] and pair_info["inp_components"] >= 1:
        return True
    if pair_info["bbox_shape_preserved"] and not pair_info["same_palette"]:
        return True
    if pair_info["same_component_size_multiset"] and not pair_info["same_palette"]:
        return True
    return False


def profile_task(task: dict) -> Dict[str, Any]:
    train = task["train"]
    pairs = []

    for pair in train:
        inp = grid_to_list(pair["input"])
        out = grid_to_list(pair["output"])

        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = len(out), len(out[0])

        colors_in = _colors(inp)
        colors_out = _colors(out)

        bbox_in = _bbox_nonzero(inp)
        bbox_out = _bbox_nonzero(out)

        comp_sizes_in = _component_sizes(inp)
        comp_sizes_out = _component_sizes(out)

        pair_info = {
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

            # Nuevas señales Fase 12
            "possible_projection_inp": _possible_projection_signal(inp),
            "possible_projection_out": _possible_projection_signal(out),
            "possible_mask_rule": _possible_mask_signal(inp, out),
            "possible_dsl_candidate": False,  # se llena abajo
        }

        pair_info["possible_dsl_candidate"] = _possible_dsl_candidate(pair_info)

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
        "pairs": pairs,
        "families": [],
        "subfamilies": [],
    }

    families = []
    subfamilies = []

    # =========================================================
    # FAMILIAS BASE
    # =========================================================
    if profile["all_same_shape"] and profile["all_same_palette"]:
        families.append("shape_preserving")

    if profile["all_same_shape"] and not profile["all_same_palette"]:
        families.append("color_contextual")

    if profile["all_output_smaller"]:
        families.append("extraction")

    if profile["all_output_larger"]:
        families.append("expansion")

    if profile["any_frame_in_input"] or profile["any_frame_in_output"]:
        families.append("frame")

    if profile["component_change"]:
        families.append("object_relation")

    if profile["any_empty_rows_cols_in_input"] or profile["any_empty_rows_cols_in_output"]:
        families.append("compression")

    if profile["any_tiling_signal_in_input"] or profile["any_tiling_signal_in_output"]:
        families.append("pattern")

    if profile["any_singleton_in_input"] or profile["any_rare_color_in_input"]:
        families.append("outlier")

    # =========================================================
    # FAMILIAS NUEVAS FASE 12
    # =========================================================
    if profile["any_mask_signal"]:
        families.append("mask")

    if profile["any_projection_signal_in_input"] or profile["any_projection_signal_in_output"]:
        families.append("projection")

    if profile["any_correspondence_signal"] or profile["any_translation_signal"] or profile["any_recolor_correspondence_signal"]:
        families.append("correspondence")

    if profile["any_dsl_candidate"]:
        families.append("dsl")

    # =========================================================
    # SUBFAMILIAS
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

    # Nuevas subfamilias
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

    profile["families"] = sorted(set(families))
    profile["subfamilies"] = sorted(set(subfamilies))
    return profile