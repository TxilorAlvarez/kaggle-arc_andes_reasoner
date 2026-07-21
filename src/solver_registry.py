"""
src/solver_registry.py

Registro central de metadata de solvers.

Objetivo:
describir familias, subfamilias, tipo, costo y compatibilidad
de cada solver para routing, scheduling y ranking.
"""

from __future__ import annotations

import importlib
from typing import Dict, Any, List, Optional, Callable, Tuple


DEFAULT_SOLVER_META: Dict[str, Any] = {
    "families": [],
    "subfamilies": [],
    "mode": "static",
    "kind": "unknown",
    "cost": 3,
    "preserves_shape": False,
    "priority_base": 0.10,
    "composable": True,
}


VALID_MODES = {"static", "dynamic"}
VALID_KINDS = {
    "identity",
    "crop",
    "geometry",
    "scale",
    "tile",
    "pattern",
    "frame",
    "denoise",
    "contextual_color",
    "gravity",
    "object_select",
    "fill",
    "mask_op",
    "color_mapping",
    "outlier",
    "diagonal",
    "connect",
    "projection",
    "extraction",
    "construction",
    "dsl",
    "dsl_soft",
    "dsl_profiled",
    "object_correspondence",
    "graph_translation",
    "synthesis",
    "unknown",
}


SOLVER_REGISTRY: Dict[str, Dict[str, Any]] = {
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
        "priority_base": 0.76,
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
        "priority_base": 0.66,
        "composable": True,
    },
    "solve_denoise": {
        "families": ["outlier", "shape_preserving"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "static",
        "kind": "denoise",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.64,
        "composable": True,
    },
    "solve_remove_empty_rows_cols": {
        "families": ["compression", "extraction"],
        "subfamilies": ["crop_or_compress"],
        "mode": "static",
        "kind": "crop",
        "cost": 1,
        "preserves_shape": False,
        "priority_base": 0.70,
        "composable": True,
    },
    "solve_replace_minority": {
        "families": ["color_contextual", "outlier"],
        "subfamilies": ["single_pixel_outlier", "recolor_by_object_or_context"],
        "mode": "static",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.70,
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
    "solve_largest_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.78,
        "composable": True,
    },
    "solve_smallest_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.74,
        "composable": True,
    },
    "solve_topmost_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.68,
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
        "priority_base": 0.64,
        "composable": True,
    },
    "solve_rightmost_object": {
        "families": ["extraction", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.64,
        "composable": True,
    },
    "solve_unique_color_object": {
        "families": ["extraction", "object_relation", "color_contextual"],
        "subfamilies": ["recolor_by_object_or_context", "object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.82,
        "composable": True,
    },
    "solve_object_touching_border": {
        "families": ["frame", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.62,
        "composable": True,
    },
    "solve_object_not_touching_border": {
        "families": ["frame", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.62,
        "composable": True,
    },
    "solve_fill_enclosed": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["frame_interior_fill", "color_inside_outside"],
        "mode": "static",
        "kind": "fill",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.80,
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
    "solve_extract_largest_frame": {
        "families": ["frame", "extraction"],
        "subfamilies": ["frame_interior_fill"],
        "mode": "static",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.80,
        "composable": True,
    },
    "solve_extract_frame_interior": {
        "families": ["frame", "extraction"],
        "subfamilies": ["frame_interior_fill"],
        "mode": "static",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.82,
        "composable": True,
    },
    "solve_inside_fill_static": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["frame_interior_fill", "color_inside_outside"],
        "mode": "static",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.84,
        "composable": True,
    },
    "solve_crop_nonzero_mask": {
        "families": ["extraction", "compression", "mask"],
        "subfamilies": ["crop_or_compress"],
        "mode": "static",
        "kind": "mask_op",
        "cost": 1,
        "preserves_shape": False,
        "priority_base": 0.82,
        "composable": True,
    },
    "solve_extract_dominant_color_mask": {
        "families": ["extraction", "mask", "color_contextual"],
        "subfamilies": ["recolor_by_object_or_context"],
        "mode": "static",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.76,
        "composable": True,
    },
    "solve_union_two_colors_mask": {
        "families": ["mask", "extraction", "pattern"],
        "subfamilies": ["crop_or_compress"],
        "mode": "static",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.70,
        "composable": True,
    },
    "solve_connect_same_color_pairs": {
        "families": ["pattern", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "static",
        "kind": "connect",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.76,
        "composable": True,
    },
    "solve_remove_single_pixel_noise": {
        "families": ["outlier", "color_contextual"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "static",
        "kind": "denoise",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.86,
        "composable": True,
    },
    "solve_line_projection_static": {
        "families": ["pattern", "object_relation", "projection"],
        "subfamilies": ["projection_lines"],
        "mode": "static",
        "kind": "projection",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.78,
        "composable": True,
    },
    "solve_extract_minimal_tile": {
        "families": ["pattern", "compression", "expansion"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "static",
        "kind": "pattern",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.70,
        "composable": True,
    },
    "solve_by_color_mapping": {
        "families": ["color_contextual"],
        "subfamilies": ["color_swap_global"],
        "mode": "dynamic",
        "kind": "color_mapping",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 1.10,
        "composable": False,
    },
    "solve_color_permutation_task": {
        "families": ["color_contextual"],
        "subfamilies": ["color_swap_global"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.88,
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
        "priority_base": 0.90,
        "composable": False,
    },
    "solve_recolor_by_neighbor_majority_task": {
        "families": ["color_contextual", "outlier"],
        "subfamilies": ["single_pixel_outlier", "recolor_by_object_or_context"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.84,
        "composable": False,
    },
    "solve_fill_zero_with_border_color_task": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["frame_interior_fill", "color_inside_outside"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.92,
        "composable": False,
    },
    "solve_inside_outside_recolor": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["color_inside_outside", "frame_interior_fill"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.94,
        "composable": False,
    },
    "solve_pixel_outlier_task": {
        "families": ["outlier", "color_contextual"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "dynamic",
        "kind": "outlier",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.92,
        "composable": False,
    },
    "solve_diagonal_fill_task": {
        "families": ["pattern", "shape_preserving"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "diagonal",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.62,
        "composable": False,
    },
    "solve_overlay_and_task": {
        "families": ["pattern", "mask"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.72,
        "composable": False,
    },
    "solve_overlay_or_task": {
        "families": ["pattern", "mask"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.72,
        "composable": False,
    },
    "solve_overlay_xor_task": {
        "families": ["pattern", "mask"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.72,
        "composable": False,
    },
    "solve_majority_panels_task": {
        "families": ["pattern", "object_relation"],
        "subfamilies": [],
        "mode": "dynamic",
        "kind": "pattern",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.58,
        "composable": False,
    },
    "solve_connect_horizontal_task": {
        "families": ["pattern", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "dynamic",
        "kind": "connect",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.78,
        "composable": False,
    },
    "solve_connect_vertical_task": {
        "families": ["pattern", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "dynamic",
        "kind": "connect",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.78,
        "composable": False,
    },
    "solve_connect_aligned_points": {
        "families": ["pattern", "object_relation"],
        "subfamilies": ["object_rearrangement"],
        "mode": "dynamic",
        "kind": "connect",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.84,
        "composable": False,
    },
    "solve_swap_two_colors_task": {
        "families": ["color_contextual", "pattern"],
        "subfamilies": ["color_swap_global"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.84,
        "composable": False,
    },
    "solve_repeat_input_pattern_task": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "dynamic",
        "kind": "pattern",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.60,
        "composable": False,
    },
    "solve_scale_dynamic_task": {
        "families": ["expansion", "pattern"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "dynamic",
        "kind": "scale",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.70,
        "composable": False,
    },
    "solve_downscale_task": {
        "families": ["compression", "pattern"],
        "subfamilies": ["crop_or_compress"],
        "mode": "dynamic",
        "kind": "scale",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.70,
        "composable": False,
    },
    "solve_extract_subgrid_task": {
        "families": ["extraction", "compression"],
        "subfamilies": ["crop_or_compress"],
        "mode": "dynamic",
        "kind": "crop",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.82,
        "composable": False,
    },
    "solve_fill_frame_interior_with_border_color_task": {
        "families": ["frame", "color_contextual"],
        "subfamilies": ["frame_interior_fill", "color_inside_outside"],
        "mode": "dynamic",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.94,
        "composable": False,
    },
    "solve_extract_frame_interior_task": {
        "families": ["frame", "extraction"],
        "subfamilies": ["frame_interior_fill"],
        "mode": "dynamic",
        "kind": "frame",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.84,
        "composable": False,
    },
    "solve_object_select_plus_task": {
        "families": ["extraction", "object_relation", "color_contextual"],
        "subfamilies": ["object_rearrangement", "recolor_by_object_or_context"],
        "mode": "dynamic",
        "kind": "object_select",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.86,
        "composable": False,
    },
    "solve_minimal_tile_task": {
        "families": ["pattern", "compression", "expansion"],
        "subfamilies": ["tile_or_repeat"],
        "mode": "dynamic",
        "kind": "pattern",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.74,
        "composable": False,
    },
    "solve_denoise_singleton_task": {
        "families": ["outlier", "color_contextual"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "dynamic",
        "kind": "denoise",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.90,
        "composable": False,
    },
    "solve_line_projection_task": {
        "families": ["pattern", "projection", "object_relation"],
        "subfamilies": ["projection_lines"],
        "mode": "dynamic",
        "kind": "projection",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.84,
        "composable": False,
    },
    "solve_mask_rule_task": {
        "families": ["mask", "extraction", "pattern"],
        "subfamilies": ["crop_or_compress"],
        "mode": "dynamic",
        "kind": "mask_op",
        "cost": 2,
        "preserves_shape": False,
        "priority_base": 0.86,
        "composable": False,
    },
    "solve_dsl_task": {
        "families": ["dsl", "object_relation", "mask", "extraction"],
        "subfamilies": ["object_rearrangement", "crop_or_compress"],
        "mode": "dynamic",
        "kind": "dsl",
        "cost": 4,
        "preserves_shape": False,
        "priority_base": 0.88,
        "composable": False,
    },
    "solve_object_translation_task": {
        "families": ["object_relation", "correspondence"],
        "subfamilies": ["object_translation"],
        "mode": "dynamic",
        "kind": "object_correspondence",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.90,
        "composable": False,
    },
    "solve_object_recolor_correspondence_task": {
        "families": ["object_relation", "correspondence", "color_contextual"],
        "subfamilies": ["recolor_by_object_or_context", "object_recolor_correspondence"],
        "mode": "dynamic",
        "kind": "object_correspondence",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.90,
        "composable": False,
    },
    "solve_object_mapping_by_color_task": {
        "families": ["object_relation", "correspondence", "color_contextual"],
        "subfamilies": ["object_rearrangement", "object_recolor_correspondence"],
        "mode": "dynamic",
        "kind": "object_correspondence",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.92,
        "composable": False,
    },
    "solve_dsl_task_soft": {
        "families": ["dsl", "object_relation", "mask", "extraction"],
        "subfamilies": ["object_rearrangement", "crop_or_compress"],
        "mode": "dynamic",
        "kind": "dsl_soft",
        "cost": 4,
        "preserves_shape": False,
        "priority_base": 0.92,
        "composable": False,
    },
    "solve_dsl_aggressive_profiled": {
        "families": ["dsl", "object_relation", "mask", "extraction"],
        "subfamilies": ["object_rearrangement", "crop_or_compress"],
        "mode": "dynamic",
        "kind": "dsl_profiled",
        "cost": 4,
        "preserves_shape": False,
        "priority_base": 1.15,
        "composable": False,
    },
    "solve_object_translation_graph": {
        "families": ["object_relation", "correspondence"],
        "subfamilies": ["object_translation"],
        "mode": "dynamic",
        "kind": "graph_translation",
        "cost": 3,
        "preserves_shape": True,
        "priority_base": 1.05,
        "composable": False,
    },
    "solve_program_synthesis": {
        "families": ["dsl", "object_relation", "mask"],
        "subfamilies": ["program_synthesis"],
        "mode": "dynamic",
        "kind": "synthesis",
        "cost": 5,
        "preserves_shape": False,
        "priority_base": 1.20,
        "composable": False,
    },
    "solve_pixel_diff_rule": {
        "families": ["color_contextual", "pattern", "outlier", "compression", "mask", "frame"],
        "subfamilies": ["color_inside_outside", "recolor_by_object_or_context", "single_pixel_outlier"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.75,
        "composable": False,
    },

    "solve_structured_color_remap": {
        "families": ["color_contextual", "pattern", "shape_preserving"],
        "subfamilies": ["color_permutation", "recolor_partial", "color_swap"],
        "mode": "dynamic",
        "kind": "color_mapping",
        "cost": 1,
        "preserves_shape": True,
        "priority_base": 0.92,
        "composable": False,
    },
    "solve_object_color_rule_task": {
        "families": ["color_contextual", "outlier", "shape_preserving"],
        "subfamilies": ["recolor_by_object_or_context"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 3,
        "preserves_shape": True,
        "priority_base": 0.84,
        "composable": False,
    },
    "rule_learner_v2_solve": {
        "families": ["dsl", "pattern", "object_relation"],
        "subfamilies": ["induction"],
        "mode": "dynamic",
        "kind": "synthesis",
        "cost": 4,
        "preserves_shape": False,
        "priority_base": 0.88,
        "composable": False,
    },
    "solve_constraint_program_synthesis_task": {
        "families": ["dsl", "object_relation", "shape_preserving"],
        "subfamilies": ["constraint_program_synthesis"],
        "mode": "dynamic",
        "kind": "synthesis",
        "cost": 5,
        "preserves_shape": False,
        "priority_base": 0.94,
        "composable": False,
    },
        "solve_move_toward": {
        "tags": ["movement", "directional", "pixel"],
        "families": ["outlier", "directional", "pattern", "shape_preserving", "object_relation"],
        "subfamilies": ["move_toward"],
        "mode": "dynamic",
        "kind": "projection",
        "cost": 2,
        "uses_color": True,
        "uses_shape": False,
        "preserves_shape": True,
        "priority_base": 0.95,
        "composable": False
    },
    "solve_arrow_opposite_first_non7": {
        "tags": ["directional", "marker", "opposite", "pixel_fix"],
        "families": ["outlier", "directional", "marker", "mask", "shape_preserving", "pattern"],
        "subfamilies": ["arrow_opposite_first_non7"],
        "mode": "dynamic",
        "kind": "projection",
        "cost": 2,
        "uses_color": True,
        "uses_shape": False,
        "preserves_shape": True,
        "priority_base": 0.99,
        "composable": False
    },
    "solve_key_color_remove": {
        "families": ["outlier", "color_contextual", "pattern"],
        "subfamilies": ["single_pixel_outlier"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.85,
        "composable": False,
    },
    "solve_diagonal_extrapolate": {
        "families": ["pattern", "projection", "color_contextual"],
        "subfamilies": ["projection_lines"],
        "mode": "dynamic",
        "kind": "construction",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.85,
        "composable": False,
    },
    "solve_diamond_center": {
        "families": ["color_contextual", "pattern", "outlier"],
        "subfamilies": ["recolor_by_object_or_context"],
        "mode": "dynamic",
        "kind": "contextual_color",
        "cost": 2,
        "preserves_shape": True,
        "priority_base": 0.85,
        "composable": False,
    },
    "solve_marker_extract": {
        "families": ["extraction", "compression", "object_relation", "outlier"],
        "subfamilies": ["crop_or_compress", "single_pixel_outlier"],
        "mode": "dynamic",
        "kind": "extraction",
        "cost": 3,
        "preserves_shape": False,
        "priority_base": 0.8,
        "composable": False,
    },
    "solve_object_relocator": {
        "families": ["compression", "object_relation", "projection"],
        "subfamilies": ["object_rearrangement"],
        "mode": "dynamic",
        "kind": "construction",
        "cost": 3,
        "preserves_shape": True,
        "priority_base": 0.95,
        "composable": False,
    },
}


def get_solver_name(solver_fn: Callable) -> str:
    return getattr(solver_fn, "__name__", str(solver_fn))


def get_solver_meta(solver_name: str) -> Dict[str, Any]:
    meta = dict(DEFAULT_SOLVER_META)
    meta.update(SOLVER_REGISTRY.get(solver_name, {}))
    return meta


def has_solver(solver_name: str) -> bool:
    return solver_name in SOLVER_REGISTRY


def list_solver_names() -> List[str]:
    return sorted(SOLVER_REGISTRY.keys())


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


def list_solver_names_by_family(family_name: str) -> List[str]:
    return sorted(
        [
            solver_name
            for solver_name, meta in SOLVER_REGISTRY.items()
            if family_name in meta.get("families", [])
        ]
    )


def list_solver_names_by_subfamily(subfamily_name: str) -> List[str]:
    return sorted(
        [
            solver_name
            for solver_name, meta in SOLVER_REGISTRY.items()
            if subfamily_name in meta.get("subfamilies", [])
        ]
    )


def list_solver_names_by_mode(mode: str) -> List[str]:
    return sorted(
        [
            solver_name
            for solver_name, meta in SOLVER_REGISTRY.items()
            if meta.get("mode") == mode
        ]
    )


def get_primary_family(solver_name: str) -> Optional[str]:
    families = get_solver_meta(solver_name).get("families", [])
    return families[0] if families else None


def get_primary_subfamily(solver_name: str) -> Optional[str]:
    subfamilies = get_solver_meta(solver_name).get("subfamilies", [])
    return subfamilies[0] if subfamilies else None


def get_solver_mode(solver_name: str) -> str:
    return str(get_solver_meta(solver_name).get("mode", "static"))


def get_solver_priority_base(solver_name: str) -> float:
    return float(get_solver_meta(solver_name).get("priority_base", 0.10))


def get_solver_cost(solver_name: str) -> int:
    return int(get_solver_meta(solver_name).get("cost", 3))


def solver_preserves_shape(solver_name: str) -> bool:
    return bool(get_solver_meta(solver_name).get("preserves_shape", False))


def solver_is_composable(solver_name: str) -> bool:
    return bool(get_solver_meta(solver_name).get("composable", True))


def build_family_solver_pairs(
    solver_functions: List[Callable],
    allow_multi_family: bool = False,
) -> List[Tuple[str, Callable]]:
    """
    Construye pares (family, solver_fn) desde una lista de callables.
    """
    pairs: List[Tuple[str, Callable]] = []

    for solver_fn in solver_functions:
        solver_name = get_solver_name(solver_fn)
        meta = get_solver_meta(solver_name)
        families = meta.get("families", [])

        if not families:
            continue

        if allow_multi_family:
            for family in families:
                pairs.append((family, solver_fn))
        else:
            pairs.append((families[0], solver_fn))

    return pairs


def build_solver_subfamily_map(
    solver_functions: Optional[List[Callable]] = None
) -> Dict[str, str]:
    """
    Devuelve mapping solver_name -> primary_subfamily.
    Si solver_functions es None, usa todo el registry.
    """
    mapping: Dict[str, str] = {}

    if solver_functions is None:
        solver_names = list_solver_names()
    else:
        solver_names = [get_solver_name(fn) for fn in solver_functions]

    for solver_name in solver_names:
        subfamily = get_primary_subfamily(solver_name)
        if subfamily:
            mapping[solver_name] = subfamily

    return mapping


def build_solver_type_map(
    solver_functions: Optional[List[Callable]] = None
) -> Dict[str, str]:
    """
    Devuelve mapping solver_name -> mode.
    """
    mapping: Dict[str, str] = {}

    if solver_functions is None:
        solver_names = list_solver_names()
    else:
        solver_names = [get_solver_name(fn) for fn in solver_functions]

    for solver_name in solver_names:
        mapping[solver_name] = get_solver_mode(solver_name)

    return mapping


def build_solver_priority_base_map(
    solver_functions: Optional[List[Callable]] = None
) -> Dict[str, float]:
    mapping: Dict[str, float] = {}

    if solver_functions is None:
        solver_names = list_solver_names()
    else:
        solver_names = [get_solver_name(fn) for fn in solver_functions]

    for solver_name in solver_names:
        mapping[solver_name] = get_solver_priority_base(solver_name)

    return mapping


def validate_solver_registry() -> List[str]:
    """
    Devuelve lista de problemas encontrados.
    """
    issues: List[str] = []

    for solver_name, meta in SOLVER_REGISTRY.items():
        families = meta.get("families", [])
        subfamilies = meta.get("subfamilies", [])
        mode = meta.get("mode")
        kind = meta.get("kind")
        cost = meta.get("cost")
        priority_base = meta.get("priority_base")

        if not isinstance(families, list):
            issues.append(f"{solver_name}: 'families' must be a list")
        if not isinstance(subfamilies, list):
            issues.append(f"{solver_name}: 'subfamilies' must be a list")
        if mode not in VALID_MODES:
            issues.append(f"{solver_name}: invalid mode '{mode}'")
        if kind not in VALID_KINDS:
            issues.append(f"{solver_name}: invalid kind '{kind}'")
        if not isinstance(cost, int) or cost < 0:
            issues.append(f"{solver_name}: invalid cost '{cost}'")
        if not isinstance(priority_base, (int, float)) or priority_base < 0:
            issues.append(f"{solver_name}: invalid priority_base '{priority_base}'")
        if not families:
            issues.append(f"{solver_name}: no families assigned")

    return issues


def resolve_solver_callable(
    solver_name: str,
    module_candidates: Optional[List[str]] = None,
) -> Optional[Callable]:
    """
    Intenta resolver el callable real de un solver por nombre.
    Útil si el registry guarda metadata pero no el objeto función.
    """
    module_candidates = module_candidates or [
        "src.solvers",
        "solvers",
    ]

    for module_name in module_candidates:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, solver_name):
                solver_fn = getattr(module, solver_name)
                if callable(solver_fn):
                    return solver_fn
        except Exception:
            continue

    return None


def build_registry_items(
    solver_functions: Optional[List[Callable]] = None
) -> List[Dict[str, Any]]:
    """
    Devuelve items uniformes:
    {
        "name": ...,
        "family": ...,
        "families": ...,
        "subfamily": ...,
        "subfamilies": ...,
        "mode": ...,
        "kind": ...,
        "cost": ...,
        "priority_base": ...,
        "solver": callable|None,
    }
    """
    items: List[Dict[str, Any]] = []

    if solver_functions is None:
        solver_names = list_solver_names()
        solver_fn_map: Dict[str, Optional[Callable]] = {
            name: None for name in solver_names
        }
    else:
        solver_names = [get_solver_name(fn) for fn in solver_functions]
        solver_fn_map = {get_solver_name(fn): fn for fn in solver_functions}

    for solver_name in solver_names:
        meta = get_solver_meta(solver_name)
        families = meta.get("families", [])
        subfamilies = meta.get("subfamilies", [])

        items.append({
            "name": solver_name,
            "family": families[0] if families else None,
            "families": families,
            "subfamily": subfamilies[0] if subfamilies else None,
            "subfamilies": subfamilies,
            "mode": meta.get("mode"),
            "kind": meta.get("kind"),
            "cost": meta.get("cost"),
            "preserves_shape": meta.get("preserves_shape"),
            "priority_base": meta.get("priority_base"),
            "composable": meta.get("composable"),
            "solver": solver_fn_map.get(solver_name),
        })

    return items
