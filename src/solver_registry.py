# src/solver_registry.py
"""
Registro central de metadata de solvers.

Objetivo:
describir familias, subfamilias, tipo, costo y compatibilidad
de cada solver para routing, scheduling y ranking.
"""

from typing import Dict, Any, List


SOLVER_REGISTRY: Dict[str, Dict[str, Any]] = {
    # =========================================================
    # BASE / GEOMETRY
    # =========================================================
    "identity_solver": {
        "families": ["shape_preserving"],
        "subfamilies": [],
        "mode": "static",
        "kind": "identity",
        "cost": 0,
        "preserves_shape": True,
        "priority_base": 0.30,
        "composable": True,
    },
    "solve_crop": {
        "families": ["extraction", "compression"],
        "subfamilies": ["crop_or_compress"],
        "mode": "static",
        "kind": "crop",
        "cost": 1,
        "preserves_shape": False,
        "priority_base": 0.72,
        "composable": True,
    },
    "solve_mirror_h": {
        "families": ["shape_preserving", "pattern"],
        "subfamilies": [],
        "mode": "static",
        "kind": "geometry",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.55,
        "composable": True,
    },
    "solve_mirror_v": {
        "families": ["shape_preserving", "pattern"],
        "subfamilies": [],
        "mode": "static",
        "kind": "geometry",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.55,
        "composable": True,
    },
    "solve_rotate_90": {
        "families": ["shape_preserving", "pattern"],
        "subfamilies": [],
        "mode": "static",
        "kind": "geometry",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.50,
        "composable": True,
    },
    "solve_rotate_180": {
        "families": ["shape_preserving", "pattern"],
        "subfamilies": [],
        "mode": "static",
        "kind": "geometry",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.52,
        "composable": True,
    },
    "solve_rotate_270": {
        "families": ["shape_preserving", "pattern"],
        "subfamilies": [],
        "mode": "static",
        "kind": "geometry",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.50,
        "composable": True,
    },
    "solve_scale_2x": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "static",
        "kind": "scale",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.60,
        "composable": True,
    },
    "solve_transpose": {
        "families": ["shape_preserving", "pattern"],
        "subfamilies": [],
        "mode": "static",
        "kind": "geometry",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.50,
        "composable": True,
    },

    # =========================================================
    # TILING / PATTERN STATIC
    # =========================================================
    "solve_tile_2x2": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "static",
        "kind": "tile",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.62,
        "composable": True,
    },
    "solve_tile_3x3": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "static",
        "kind": "tile",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.58,
        "composable": True,
    },
    "solve_alternating_tile": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "static",
        "kind": "pattern",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.50,
        "composable": True,
    },
    "solve_self_tiling": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "static",
        "kind": "pattern",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.46,
        "composable": True,
    },
    "solve_border": {
        "families": ["frame", "pattern"],
        "subfamilies": ["frame_interior_fill"],
        "mode": "static",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.60,
        "composable": True,
    },
    "solve_inner": {
        "families": ["frame", "extraction"],
        "subfamilies": ["frame_interior_fill"],
        "mode": "static",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.64,
        "composable": True,
    },
    "solve_denoise": {
        "families": ["outlier", "shape_preserving"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "static",
        "kind": "denoise",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.62,
        "composable": True,
    },
    "solve_remove_empty_rows_cols": {
        "families": ["compression", "extraction"],
        "subfamilies": ["crop_or_compress"],
        "mode": "static",
        "kind": "crop",
        "cost": 1,
        "preserves_shape": False,
        "priority_base": 0.66,
        "composable": True,
    },
    "solve_replace_minority": {
        "families": ["color_contextual", "outlier"],
        "subfamilies": ["single_pixel_outlier", "recolor_by_object_or_context"],
        "mode": "static",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.68,
        "composable": True,
    },
    "solve_gravity_left": {
        "families": ["object_relation", "shape_preserving"],
        "subfamilies": [],
        "mode": "static",
        "kind": "gravity",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.40,
        "composable": True,
    },
    "solve_gravity_right": {
        "families": ["object_relation", "shape_preserving"],
        "subfamilies": [],
        "mode": "static",
        "kind": "gravity",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.40,
        "composable": True,
    },

    # =========================================================
    # OBJECT STATIC
    # =========================================================
    "solve_largest_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.74,
        "composable": True,
    },
    "solve_smallest_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.70,
        "composable": True,
    },
    "solve_topmost_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.66,
        "composable": True,
    },
    "solve_bottommost_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.62,
        "composable": True,
    },
    "solve_leftmost_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.62,
        "composable": True,
    },
    "solve_rightmost_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.62,
        "composable": True,
    },
    "solve_unique_color_object": {
        "families": ["extraction", "object_relation", "color_contextual"],
        "subfamilies": ["recolor_by_object_or_context", "object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.76,
        "composable": True,
    },
    "solve_object_touching_border": {
        "families": ["frame", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.60,
        "composable": True,
    },
    "solve_object_not_touching_border": {
        "families": ["frame", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.60,
        "composable": True,
    },

    # =========================================================
    # CONSTRUCTION STATIC
    # =========================================================
    "solve_fill_enclosed": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["frame_interior_fill", "color_inside_outside"],
        "mode": "static",
        "kind": "fill",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.78,
        "composable": True,
    },
    "solve_gravity_down": {
        "families": ["object_relation", "shape_preserving"],
        "subfamilies": [],
        "mode": "static",
        "kind": "gravity",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.42,
        "composable": True,
    },
    "solve_gravity_up": {
        "families": ["object_relation", "shape_preserving"],
        "subfamilies": [],
        "mode": "static",
        "kind": "gravity",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.40,
        "composable": True,
    },

    # =========================================================
    # FRAME STATIC
    # =========================================================
    "solve_extract_largest_frame": {
        "families": ["frame", "extraction"],
        "subfamilies": ["frame_interior_fill"],
        "mode": "static",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.76,
        "composable": True,
    },
    "solve_extract_frame_interior": {
        "families": ["frame", "extraction"],
        "subfamilies": ["frame_interior_fill"],
        "mode": "static",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.78,
        "composable": True,
    },
    "solve_inside_fill_static": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["frame_interior_fill", "color_inside_outside"],
        "mode": "static",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.80,
        "composable": True,
    },

    # =========================================================
    # MASK STATIC (FASE 12)
    # =========================================================
    "solve_crop_nonzero_mask": {
        "families": ["extraction", "compression", "mask"],
        "subfamilies": ["crop_or_compress"],
        "mode": "static",
        "kind": "mask_op",
        "cost": 1,
        "preserves_shape": False,
        "priority_base": 0.74,
        "composable": True,
    },
    "solve_extract_dominant_color_mask": {
        "families": ["extraction", "mask", "color_contextual"],
        "subfamilies": ["recolor_by_object_or_context"],
        "mode": "static",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.72,
        "composable": True,
    },
    "solve_union_two_colors_mask": {
        "families": ["mask", "extraction", "pattern"],
        "subfamilies": ["crop_or_compress"],
        "mode": "static",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.68,
        "composable": True,
    },

    # =========================================================
    # CONNECT / DENOISE / PROJECTION STATIC
    # =========================================================
    "solve_connect_same_color_pairs": {
        "families": ["pattern", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "connect",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.74,
        "composable": True,
    },
    "solve_remove_single_pixel_noise": {
        "families": ["outlier", "color_contextual"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "static",
        "kind": "denoise",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.82,
        "composable": True,
    },
    "solve_line_projection_static": {
        "families": ["pattern", "object_relation", "projection"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "static",
        "kind": "projection",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.72,
        "composable": True,
    },
    "solve_extract_minimal_tile": {
        "families": ["pattern", "compression", "expansion"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "static",
        "kind": "pattern",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.66,
        "composable": True,
    },

    # =========================================================
    # DYNAMIC COLOR
    # =========================================================
    "solve_by_color_mapping": {
        "families": ["color_contextual"],
        "subfamilies": ["color_swap_global"],
        "mode": "dynamic",
        "kind": "color_mapping",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.94,
        "composable": False,
    },
    "solve_color_permutation_task": {
        "families": ["color_contextual"],
        "subfamilies": ["color_swap_global"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.82,
        "composable": False,
    },
    "solve_recolor_by_indicator": {
        "families": ["color_contextual", "object_relation"],
        "subfamilies": ["recolor_by_object_or_context"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.78,
        "composable": False,
    },
    "solve_recolor_inside_bbox_task": {
        "families": ["color_contextual", "frame"],
        "subfamilies": ["recolor_by_object_or_context", "color_inside_outside"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.80,
        "composable": False,
    },
    "solve_recolor_by_neighbor_majority_task": {
        "families": ["color_contextual", "outlier"],
        "subfamilies": ["single_pixel_outlier", "recolor_by_object_or_context"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.82,
        "composable": False,
    },
    "solve_fill_zero_with_border_color_task": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["frame_interior_fill", "color_inside_outside"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.84,
        "composable": False,
    },
    "solve_inside_outside_recolor": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["color_inside_outside", "frame_interior_fill"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.88,
        "composable": False,
    },

    # =========================================================
    # PATTERN / OUTLIER / OVERLAY DYNAMIC
    # =========================================================
    "solve_pixel_outlier_task": {
        "families": ["outlier", "color_contextual"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "dynamic",
        "kind": "outlier",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.86,
        "composable": False,
    },
    "solve_diagonal_fill_task": {
        "families": ["pattern", "shape_preserving"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "diagonal",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.58,
        "composable": False,
    },
    "solve_overlay_and_task": {
        "families": ["pattern", "mask"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.66,
        "composable": False,
    },
    "solve_overlay_or_task": {
        "families": ["pattern", "mask"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.66,
        "composable": False,
    },
    "solve_overlay_xor_task": {
        "families": ["pattern", "mask"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.66,
        "composable": False,
    },
    "solve_majority_panels_task": {
        "families": ["pattern", "object_relation"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "pattern",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.54,
        "composable": False,
    },
    "solve_connect_horizontal_task": {
        "families": ["pattern", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "dynamic",
        "kind": "connect",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.74,
        "composable": False,
    },
    "solve_connect_vertical_task": {
        "families": ["pattern", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "dynamic",
        "kind": "connect",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.74,
        "composable": False,
    },
    "solve_connect_aligned_points": {
        "families": ["pattern", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "dynamic",
        "kind": "connect",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.80,
        "composable": False,
    },
    "solve_swap_two_colors_task": {
        "families": ["color_contextual", "pattern"],
        "subfamilies": ["color_swap_global"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.78,
        "composable": False,
    },
    "solve_repeat_input_pattern_task": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "dynamic",
        "kind": "pattern",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.56,
        "composable": False,
    },

    # =========================================================
    # GEOMETRY DYNAMIC
    # =========================================================
    "solve_scale_dynamic_task": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "dynamic",
        "kind": "scale",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.68,
        "composable": False,
    },
    "solve_downscale_task": {
        "families": ["compression", "pattern"],
        "subfamilies": ["crop_or_compress"],
        "mode": "dynamic",
        "kind": "scale",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.66,
        "composable": False,
    },
    "solve_extract_subgrid_task": {
        "families": ["extraction", "compression"],
        "subfamilies": ["crop_or_compress"],
        "mode": "dynamic",
        "kind": "crop",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.74,
        "composable": False,
    },

    # =========================================================
    # FRAME DYNAMIC
    # =========================================================
    "solve_fill_frame_interior_with_border_color_task": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["frame_interior_fill", "color_inside_outside"],
        "mode": "dynamic",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.86,
        "composable": False,
    },
    "solve_extract_frame_interior_task": {
        "families": ["frame", "extraction"],
        "subfamilies": ["frame_interior_fill"],
        "mode": "dynamic",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.78,
        "composable": False,
    },

    # =========================================================
    # OBJECT+ DYNAMIC
    # =========================================================
    "solve_object_select_plus_task": {
        "families": ["extraction", "object_relation", "color_contextual"],
        "subfamilies": ["object_rearrangement", "recolor_by_object_or_context"],
        "mode": "dynamic",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.82,
        "composable": False,
    },

    # =========================================================
    # MINIMAL TILE DYNAMIC
    # =========================================================
    "solve_minimal_tile_task": {
        "families": ["pattern", "compression", "expansion"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "dynamic",
        "kind": "pattern",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.70,
        "composable": False,
    },

    # =========================================================
    # DENOISE DYNAMIC
    # =========================================================
    "solve_denoise_singleton_task": {
        "families": ["outlier", "color_contextual"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "dynamic",
        "kind": "denoise",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.84,
        "composable": False,
    },

    # =========================================================
    # PROJECTION DYNAMIC
    # =========================================================
    "solve_line_projection_task": {
        "families": ["pattern", "projection", "object_relation"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "projection",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.76,
        "composable": False,
    },

    # =========================================================
    # MASK DYNAMIC (FASE 12)
    # =========================================================
    "solve_mask_rule_task": {
        "families": ["mask", "extraction", "pattern"],
        "subfamilies": ["crop_or_compress"],
        "mode": "dynamic",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.78,
        "composable": False,
    },

    # =========================================================
    # DSL DYNAMIC (FASE 12)
    # =========================================================
    "solve_dsl_task": {
        "families": ["dsl", "object_relation", "mask", "extraction"],
        "subfamilies": ["object_rearrangement", "crop_or_compress"],
        "mode": "dynamic",
        "kind": "dsl",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.80,
        "composable": False,
    },

    # =========================================================
    # OBJECT CORRESPONDENCE DYNAMIC (FASE 12)
    # =========================================================
    "solve_object_translation_task": {
        "families": ["object_relation", "correspondence"],
        "subfamilies": ["object_rearrangement"],
        "mode": "dynamic",
        "kind": "object_correspondence",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.82,
        "composable": False,
    },
    "solve_object_recolor_correspondence_task": {
        "families": ["object_relation", "correspondence", "color_contextual"],
        "subfamilies": ["recolor_by_object_or_context", "object_rearrangement"],
        "mode": "dynamic",
        "kind": "object_correspondence",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.82,
        "composable": False,
    },
}


def get_solver_name(solver_fn) -> str:
    """
    Devuelve nombre estable de solver a partir de la función.
    """
    return getattr(solver_fn, "__name__", str(solver_fn))


def get_solver_meta(solver_name: str) -> Dict[str, Any]:
    """
    Metadata del solver. Si no existe, devuelve metadata neutral.
    """
    return SOLVER_REGISTRY.get(
        solver_name,
        {
            "families": [],
            "subfamilies": [],
            "mode": "static",
            "kind": "unknown",
            "cost": 3,
            "preserves_shape": False,
            "priority_base": 0.10,
            "composable": True,
        },
    )


def list_known_families() -> List[str]:
    fams = set()
    for meta in SOLVER_REGISTRY.values():
        fams.update(meta.get("families", []))
    return sorted(fams)


def list_known_subfamilies() -> List[str]:
    subs = set()
    for meta in SOLVER_REGISTRY.values():
        subs.update(meta.get("subfamilies", []))
    return sorted(subs)