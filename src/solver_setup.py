"""
src/solver_setup.py

Centralized solver loading for ANDES REASONER.
REESCRITO: imports granulares (1 función = 1 try/except).

Fase 13: Added 6 new contextual_color solvers.
"""

from typing import Dict, List, Callable
from src.run_config import RunConfig

def _dedupe_preserve_order(funcs: List) -> List:
    seen = set()
    out = []
    for fn in funcs:
        name = getattr(fn, "__name__", str(fn))
        if name in seen:
            continue
        seen.add(name)
        out.append(fn)
    return out


def _try_import(module_path: str, func_name: str, report: List[str]):
    """Importa UNA función de forma segura. Retorna callable o None."""
    try:
        import importlib
        mod = importlib.import_module(module_path)
        fn = getattr(mod, func_name, None)
        if fn is not None and callable(fn):
            return fn
        report.append(f"⚠️  {func_name} not found in {module_path}")
        return None
    except Exception as e:
        report.append(f"⚠️  {func_name} from {module_path}: {e}")
        return None


def build_solver_bundle(config: RunConfig) -> Dict[str, List]:
    static_solvers: List[Callable] = []
    dynamic_solvers: List[Callable] = []
    report_lines: List[str] = []

    def _add_static(module: str, name: str):
        fn = _try_import(module, name, report_lines)
        if fn:
            static_solvers.append(fn)

    def _add_dynamic(module: str, name: str):
        fn = _try_import(module, name, report_lines)
        if fn:
            dynamic_solvers.append(fn)

    # ============================================================
    # BASE STATIC
    # ============================================================
    _add_static("src.solvers.identity", "solve_grid_overlay_dynamic")
    _add_static("src.solvers.crop", "solve_crop")
    _add_static("src.solvers.symmetry", "solve_mirror_h")
    _add_static("src.solvers.symmetry", "solve_mirror_v")
    _add_static("src.solvers.object_transform", "solve_largest_object")
    _add_static("src.solvers.tiling", "solve_tile_2x2")
    _add_static("src.solvers.tiling", "solve_tile_3x3")
    _add_static("src.solvers.geometry", "solve_rotate_90")
    _add_static("src.solvers.geometry", "solve_rotate_180")
    _add_static("src.solvers.geometry", "solve_rotate_270")
    _add_static("src.solvers.geometry", "solve_scale_2x")
    _add_static("src.solvers.geometry", "solve_transpose")

    report_lines.append(f"✅ Base static: {len(static_solvers)}")

    # ============================================================
    # LLM-GENERATED STATIC
    # ============================================================
    if config.allow_llm_generated_static:
        pass  # LLM generated solvers removed

    # ============================================================
    # CONSTRUCTION
    # ============================================================
    _add_static("src.solvers.construction", "solve_fill_enclosed")
    _add_static("src.solvers.construction", "solve_gravity_down")
    _add_static("src.solvers.construction", "solve_gravity_up")
    _add_dynamic("src.solvers.construction", "solve_pixel_outlier_task")
    _add_dynamic("src.solvers.construction", "solve_diagonal_fill_task")

    # ============================================================
    # GEOMETRY DYNAMIC
    # ============================================================
    _add_dynamic("src.solvers.geometry", "solve_scale_dynamic_task")
    _add_dynamic("src.solvers.geometry", "solve_downscale_task")
    _add_dynamic("src.solvers.geometry", "solve_extract_subgrid_task")

    # ============================================================
    # COLOR (color_rules + contextual_color)
    # ============================================================
    _add_dynamic("src.solvers.color_rules", "solve_by_color_mapping")
    _add_dynamic("src.solvers.color_rules", "solve_color_permutation_task")

    # Contextual color — existing solvers
    _add_dynamic("src.solvers.contextual_color", "solve_recolor_inside_bbox_task")
    _add_dynamic("src.solvers.contextual_color", "solve_recolor_by_neighbor_majority_task")
    _add_dynamic("src.solvers.contextual_color", "solve_fill_zero_with_border_color_task")
    _add_dynamic("src.solvers.contextual_color", "solve_recolor_by_indicator")

    # Contextual color — Fase 13 NEW solvers
    _add_dynamic("src.solvers.contextual_color", "solve_global_color_map_task")
    _add_dynamic("src.solvers.contextual_color", "solve_fill_enclosed_regions_task")
    _add_dynamic("src.solvers.contextual_color", "solve_symmetry_completion_task")
    _add_dynamic("src.solvers.contextual_color", "solve_majority_color_fill_task")
    _add_dynamic("src.solvers.contextual_color", "solve_replace_color_pair_task")
    _add_dynamic("src.solvers.contextual_color", "solve_color_by_neighbor_count_task")
    
    # === NUEVO SOLVER (Fase A) ===
    _add_dynamic("src.solvers.grid_panel", "solve_grid_panel_task")
    _add_dynamic("src.solvers.tiling_compression", "solve_repeating_tile_compression")
    _add_dynamic("src.solvers.tiling_compression", "solve_repeating_tile_expansion")
    _add_dynamic("src.solvers.pixel_diff_rule", "solve_pixel_diff_rule")

    # ============================================================
    # PATTERNS (megamódulo)
    # ============================================================
    _add_static("src.solvers.patterns", "solve_border")
    _add_static("src.solvers.patterns", "solve_inner")
    _add_static("src.solvers.patterns", "solve_denoise")
    _add_static("src.solvers.patterns", "solve_remove_empty_rows_cols")
    _add_static("src.solvers.patterns", "solve_replace_minority")
    _add_static("src.solvers.patterns", "solve_gravity_left")
    _add_static("src.solvers.patterns", "solve_gravity_right")
    _add_dynamic("src.solvers.patterns", "solve_overlay_and_task")
    _add_dynamic("src.solvers.patterns", "solve_overlay_or_task")
    _add_dynamic("src.solvers.patterns", "solve_overlay_xor_task")
    _add_dynamic("src.solvers.patterns", "solve_majority_panels_task")
    _add_dynamic("src.solvers.patterns", "solve_connect_horizontal_task")
    _add_dynamic("src.solvers.patterns", "solve_connect_vertical_task")
    _add_dynamic("src.solvers.patterns", "solve_swap_two_colors_task")
    _add_dynamic("src.solvers.patterns", "solve_repeat_input_pattern_task")

    # ============================================================
    # OBJECT SELECTION
    # ============================================================
    _add_static("src.solvers.object_select", "solve_smallest_object")
    _add_static("src.solvers.object_select", "solve_topmost_object")
    _add_static("src.solvers.object_select", "solve_bottommost_object")
    _add_static("src.solvers.object_select", "solve_leftmost_object")
    _add_static("src.solvers.object_select", "solve_rightmost_object")
    _add_static("src.solvers.object_select", "solve_unique_color_object")
    _add_static("src.solvers.object_select", "solve_object_touching_border")
    _add_static("src.solvers.object_select", "solve_object_not_touching_border")

    # ============================================================
    # OBJECT SELECT PLUS
    # ============================================================
    _add_dynamic("src.solvers.object_select_plus", "solve_object_select_plus_task")

    # ============================================================
    # FRAME RULES
    # ============================================================
    _add_static("src.solvers.frame_rules", "solve_extract_largest_frame")
    _add_static("src.solvers.frame_rules", "solve_extract_frame_interior")
    _add_dynamic("src.solvers.frame_rules", "solve_fill_frame_interior_with_border_color_task")
    _add_dynamic("src.solvers.frame_rules", "solve_extract_frame_interior_task")

    # ============================================================
    # INSIDE / OUTSIDE
    # ============================================================
    _add_static("src.solvers.inside_outside", "solve_inside_fill_static")
    _add_dynamic("src.solvers.inside_outside", "solve_inside_outside_recolor")

    # ============================================================
    # CONNECT POINTS
    # ============================================================
    _add_static("src.solvers.connect_points", "solve_connect_same_color_pairs")
    _add_dynamic("src.solvers.connect_points", "solve_connect_aligned_points")

    # ============================================================
    # DENOISE
    # ============================================================
    _add_static("src.solvers.denoise", "solve_remove_single_pixel_noise")
    _add_dynamic("src.solvers.denoise", "solve_denoise_singleton_task")

    # ============================================================
    # LINE PROJECTION
    # ============================================================
    _add_static("src.solvers.line_projection", "solve_line_projection_static")
    _add_dynamic("src.solvers.line_projection", "solve_line_projection_task")

    # ============================================================
    # MINIMAL TILE
    # ============================================================
    _add_static("src.solvers.minimal_tile", "solve_extract_minimal_tile")
    _add_dynamic("src.solvers.minimal_tile", "solve_minimal_tile_task")

    # ============================================================
    # DSL
    # ============================================================
    _add_dynamic("src.solvers.dsl_solver", "solve_dsl_task")
    _add_dynamic("src.solvers.dsl_solver", "solve_dsl_task_soft")
    _add_dynamic("src.solvers.dsl_solver", "solve_dsl_aggressive_profiled")

    # ============================================================
    # MASK OPS
    # ============================================================
    _add_static("src.solvers.mask_ops", "solve_crop_nonzero_mask")
    _add_static("src.solvers.mask_ops", "solve_extract_dominant_color_mask")
    _add_static("src.solvers.mask_ops", "solve_union_two_colors_mask")
    _add_dynamic("src.solvers.mask_ops", "solve_mask_rule_task")

    # ============================================================
    # OBJECT CORRESPONDENCE (fuera de solvers/)
    # ============================================================
    _add_dynamic("src.object_correspondence", "solve_object_translation_task")
    _add_dynamic("src.object_correspondence", "solve_object_recolor_correspondence_task")
    _add_dynamic("src.object_correspondence", "solve_object_move_recolor_correspondence_task")
    _add_dynamic("src.object_correspondence", "solve_object_delete_correspondence_task")
    _add_dynamic("src.object_correspondence", "solve_single_object_selection_task")

    # ============================================================
    # OBJECT ENGINE
    # ============================================================
    _add_dynamic("src.solvers.object_engine", "solve_object_mapping_by_color_task")
    _add_dynamic("src.solvers.object_relocator", "solve_object_relocator")
    _add_dynamic("src.solvers.marker_extract", "solve_marker_extract")
    _add_dynamic("src.solvers.diamond_center", "solve_diamond_center")
    _add_dynamic("src.solvers.diagonal_extrapolate", "solve_diagonal_extrapolate")
    _add_dynamic("src.solvers.key_color_remove", "solve_key_color_remove")
    _add_dynamic("src.solvers.arrow_opposite_first_non7", "solve_arrow_opposite_first_non7")
    _add_dynamic("src.solvers.move_toward", "solve_move_toward")
    _add_dynamic("src.solvers.arrow_opposite_first_non7", "solve_arrow_opposite_first_non7")
    _add_dynamic("src.solvers.move_toward", "solve_move_toward")

    # ============================================================
    # OBJECT DTR (Decompose-Transform-Recompose) - MEGA SOLVER
    # ============================================================
    _add_dynamic("src.solvers.object_dtr", "solve_object_dtr")
    _add_dynamic("src.solvers.object_dtr_v2", "solve_object_dtr_v2")
    _add_dynamic("src.solvers.pattern_engine", "solve_pattern_engine")
    _add_dynamic("src.solvers.fill_patterns", "solve_fill_patterns")

    # ============================================================
    # GRAPH TRANSLATION
    # ============================================================
    _add_dynamic("src.solvers.graph_translation_solver", "solve_object_translation_graph")

    # ============================================================
    # PROGRAM SYNTHESIS
    # ============================================================
    _add_dynamic("src.solvers.object_transform", "solve_program_synthesis")

    # ============================================================
    # FINAL CLEANUP
    # ============================================================
    static_solvers = _dedupe_preserve_order(static_solvers)
    dynamic_solvers = _dedupe_preserve_order(dynamic_solvers)

    report_lines.append(f"📌 Final static unique: {len(static_solvers)}")
    report_lines.append(f"📌 Final dynamic unique: {len(dynamic_solvers)}")

    return {
        "static": static_solvers,
        "dynamic": dynamic_solvers,
        "report_lines": report_lines,
    }