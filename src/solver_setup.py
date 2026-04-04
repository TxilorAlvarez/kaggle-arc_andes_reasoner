"""
Centralized solver loading for ANDES REASONER.

Purpose:
- keep runners clean
- separate execution policy from solver imports
- support local research and Kaggle-safe submission modes
- centralize solver inventory growth
- make integration failures visible
"""

from typing import Dict, List
from src.run_config import RunConfig

def _dedupe_preserve_order(funcs: List):
    seen = set()
    out = []
    for fn in funcs:
        name = getattr(fn, "__name__", str(fn))
        if name in seen:
            continue
        seen.add(name)
        out.append(fn)
    return out


def build_solver_bundle(config: RunConfig) -> Dict[str, List]:
    static_solvers = []
    dynamic_solvers = []
    report_lines = []

    # ============================================================
    # BASE SOLVERS
    # ============================================================
    from src.solvers.identity import identity_solver
    from src.solvers.crop import solve_crop
    from src.solvers.symmetry import solve_mirror_h, solve_mirror_v
    from src.solvers.object_transform import solve_largest_object
    from src.solvers.tiling import solve_tile_2x2, solve_tile_3x3
    from src.solvers.dsl_solver import solve_dsl_task_soft
    from src.solvers.geometry import (
        solve_rotate_90,
        solve_rotate_180,
        solve_rotate_270,
        solve_scale_2x,
        solve_transpose,
    )

    base_static = [
        identity_solver,
        solve_crop,
        solve_mirror_h,
        solve_mirror_v,
        solve_largest_object,
        solve_tile_2x2,
        solve_tile_3x3,
        solve_rotate_90,
        solve_rotate_180,
        solve_rotate_270,
        solve_scale_2x,
        solve_transpose,
    ]
    static_solvers.extend(base_static)
    dynamic_solvers.append(solve_dsl_task_soft)
    report_lines.append(f"✅ Base static solvers: {len(base_static)}")

    # ============================================================
    # LLM-GENERATED STATIC SOLVERS
    # ============================================================
    if config.allow_llm_generated_static:
        try:
            from src.solvers.llm_generated import solve_alternating_tile, solve_self_tiling

            llm_static = [solve_alternating_tile, solve_self_tiling]
            static_solvers.extend(llm_static)
            report_lines.append(f"✅ LLM-generated static solvers: {len(llm_static)}")
        except ImportError as e:
            report_lines.append(f"⚠️  LLM-generated static solvers unavailable: {e}")
    else:
        report_lines.append("🚫 LLM-generated static solvers disabled by config")

    # ============================================================
    # CONSTRUCTIVE
    # ============================================================
    try:
        from src.solvers.construction import (
            solve_fill_enclosed,
            solve_gravity_down,
            solve_gravity_up,
            solve_pixel_outlier_task,
            solve_diagonal_fill_task,
        )

        static_part = [solve_fill_enclosed, solve_gravity_down, solve_gravity_up]
        dynamic_part = [solve_pixel_outlier_task, solve_diagonal_fill_task]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Constructive: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Constructive unavailable: {e}")

    # ============================================================
    # GEOMETRY DYNAMIC
    # ============================================================
    try:
        from src.solvers.geometry import (
            solve_scale_dynamic_task,
            solve_downscale_task,
            solve_extract_subgrid_task,
        )

        dyn = [
            solve_scale_dynamic_task,
            solve_downscale_task,
            solve_extract_subgrid_task,
        ]
        dynamic_solvers.extend(dyn)
        report_lines.append(f"✅ Geometry dynamic: {len(dyn)}")
    except ImportError as e:
        report_lines.append(f"⚠️  Geometry dynamic unavailable: {e}")

    # ============================================================
    # COLOR
    # ============================================================
    try:
        from src.solvers.color_rules import (
            solve_by_color_mapping,
            solve_color_permutation_task,
        )
        from src.solvers.contextual_color import (
            solve_recolor_inside_bbox_task,
            solve_recolor_by_neighbor_majority_task,
            solve_fill_zero_with_border_color_task,
        )

        dyn = [
            solve_by_color_mapping,
            solve_color_permutation_task,
            solve_recolor_inside_bbox_task,
            solve_recolor_by_neighbor_majority_task,
            solve_fill_zero_with_border_color_task,
        ]
        dynamic_solvers.extend(dyn)
        report_lines.append(f"✅ Color dynamic: {len(dyn)}")
    except (ImportError, AttributeError) as e:
        report_lines.append(f"⚠️  Color dynamic unavailable: {e}")

    # ============================================================
    # PATTERNS
    # ============================================================
    try:
        from src.solvers.patterns import (
            solve_border,
            solve_inner,
            solve_denoise,
            solve_remove_empty_rows_cols,
            solve_replace_minority,
            solve_gravity_left,
            solve_gravity_right,
            solve_overlay_and_task,
            solve_overlay_or_task,
            solve_overlay_xor_task,
            solve_majority_panels_task,
            solve_connect_horizontal_task,
            solve_connect_vertical_task,
            solve_swap_two_colors_task,
            solve_repeat_input_pattern_task,
        )

        static_part = [
            solve_border,
            solve_inner,
            solve_denoise,
            solve_remove_empty_rows_cols,
            solve_replace_minority,
            solve_gravity_left,
            solve_gravity_right,
        ]
        dynamic_part = [
            solve_overlay_and_task,
            solve_overlay_or_task,
            solve_overlay_xor_task,
            solve_majority_panels_task,
            solve_connect_horizontal_task,
            solve_connect_vertical_task,
            solve_swap_two_colors_task,
            solve_repeat_input_pattern_task,
        ]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Patterns: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Patterns unavailable: {e}")

    # ============================================================
    # OBJECT SELECTION
    # ============================================================
    try:
        from src.solvers.object_select import (
            solve_smallest_object,
            solve_topmost_object,
            solve_bottommost_object,
            solve_leftmost_object,
            solve_rightmost_object,
            solve_unique_color_object,
            solve_object_touching_border,
            solve_object_not_touching_border,
        )

        static_part = [
            solve_smallest_object,
            solve_topmost_object,
            solve_bottommost_object,
            solve_leftmost_object,
            solve_rightmost_object,
            solve_unique_color_object,
            solve_object_touching_border,
            solve_object_not_touching_border,
        ]
        static_solvers.extend(static_part)
        report_lines.append(f"✅ Object-centric: {len(static_part)} static")
    except ImportError as e:
        report_lines.append(f"⚠️  Object-centric unavailable: {e}")

    # ============================================================
    # FRAME RULES
    # ============================================================
    try:
        from src.solvers.frame_rules import (
            solve_extract_largest_frame,
            solve_extract_frame_interior,
            solve_fill_frame_interior_with_border_color_task,
            solve_extract_frame_interior_task,
        )

        static_part = [
            solve_extract_largest_frame,
            solve_extract_frame_interior,
        ]
        dynamic_part = [
            solve_fill_frame_interior_with_border_color_task,
            solve_extract_frame_interior_task,
        ]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Frame rules: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Frame rules unavailable: {e}")

    # ============================================================
    # INSIDE / OUTSIDE
    # ============================================================
    try:
        from src.solvers.inside_outside import (
            solve_inside_fill_static,
            solve_inside_outside_recolor,
        )

        static_part = [solve_inside_fill_static]
        dynamic_part = [solve_inside_outside_recolor]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Inside/Outside: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Inside/Outside unavailable: {e}")

    # ============================================================
    # CONNECT POINTS
    # ============================================================
    try:
        from src.solvers.connect_points import (
            solve_connect_same_color_pairs,
            solve_connect_aligned_points,
        )

        static_part = [solve_connect_same_color_pairs]
        dynamic_part = [solve_connect_aligned_points]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Connect points: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Connect points unavailable: {e}")

    # ============================================================
    # DENOISE
    # ============================================================
    try:
        from src.solvers.denoise import (
            solve_remove_single_pixel_noise,
            solve_denoise_singleton_task,
        )

        static_part = [solve_remove_single_pixel_noise]
        dynamic_part = [solve_denoise_singleton_task]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Denoise: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Denoise unavailable: {e}")

    # ============================================================
    # LINE PROJECTION
    # ============================================================
    try:
        from src.solvers.line_projection import (
            solve_line_projection_static,
            solve_line_projection_task,
        )

        static_part = [solve_line_projection_static]
        dynamic_part = [solve_line_projection_task]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Line projection: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Line projection unavailable: {e}")

    # ============================================================
    # OBJECT+
    # ============================================================
    try:
        from src.solvers.object_select_plus import (
            solve_smallest_object as solve_smallest_object_plus,
            solve_unique_color_object as solve_unique_color_object_plus,
            solve_topmost_object as solve_topmost_object_plus,
            solve_object_select_plus_task,
        )

        static_part = [
            solve_smallest_object_plus,
            solve_unique_color_object_plus,
            solve_topmost_object_plus,
        ]
        dynamic_part = [solve_object_select_plus_task]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Object+: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Object+ unavailable: {e}")

    # ============================================================
    # MINIMAL TILE
    # ============================================================
    try:
        from src.solvers.minimal_tile import (
            solve_extract_minimal_tile,
            solve_minimal_tile_task,
        )

        static_part = [solve_extract_minimal_tile]
        dynamic_part = [solve_minimal_tile_task]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Minimal tile: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Minimal tile unavailable: {e}")

    # ============================================================
    # DSL
    # ============================================================
    try:
        from src.solvers.dsl_solver import solve_dsl_task

        dynamic_part = [solve_dsl_task]
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ DSL solver: {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  DSL solver unavailable: {e}")

    # ============================================================
    # MASK OPS
    # ============================================================
    try:
        from src.solvers.mask_ops import (
            solve_crop_nonzero_mask,
            solve_extract_dominant_color_mask,
            solve_union_two_colors_mask,
            solve_mask_rule_task,
        )

        static_part = [
            solve_crop_nonzero_mask,
            solve_extract_dominant_color_mask,
            solve_union_two_colors_mask,
        ]
        dynamic_part = [solve_mask_rule_task]
        static_solvers.extend(static_part)
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Mask ops: {len(static_part)} static + {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Mask ops unavailable: {e}")

    # ============================================================
    # OBJECT CORRESPONDENCE
    # ============================================================
    try:
        from src.object_correspondence import (
            solve_object_translation_task,
            solve_object_recolor_correspondence_task,
            solve_object_move_recolor_correspondence_task,
            solve_object_delete_correspondence_task,
            solve_single_object_selection_task,
        )

        dynamic_part = [
            solve_object_translation_task,
            solve_object_recolor_correspondence_task,
            solve_object_move_recolor_correspondence_task,
            solve_object_delete_correspondence_task,
            solve_single_object_selection_task,
        ]
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Object correspondence: {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Object correspondence unavailable: {e}")

    # ============================================================
    # OBJECT ENGINE
    # ============================================================
    try:
        from src.solvers.object_engine import solve_object_mapping_by_color_task

        dynamic_part = [solve_object_mapping_by_color_task]
        dynamic_solvers.extend(dynamic_part)
        report_lines.append(f"✅ Object Engine: {len(dynamic_part)} dynamic")
    except ImportError as e:
        report_lines.append(f"⚠️  Object Engine unavailable: {e}")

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
        "dynamic_solvers": dynamic_solvers
    }