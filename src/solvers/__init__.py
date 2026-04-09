"""
src/solvers/__init__.py

Exporta todos los solvers disponibles organizados por módulo.
Mappings corregidos según la estructura REAL de solver_setup.py.
"""

from __future__ import annotations

import importlib
from typing import List, Callable, Dict

# ============================================================
# Registry de módulos → funciones (CORREGIDO según solver_setup.py)
# ============================================================

_SOLVER_MODULES = {
    # ── BASE ─────────────────────────────────────────────
    "src.solvers.identity": [
        "identity_solver",
    ],
    "src.solvers.crop": [
        "solve_crop",
    ],
    "src.solvers.symmetry": [
        "solve_mirror_h",
        "solve_mirror_v",
    ],
    "src.solvers.object_transform": [
        "solve_largest_object",
        "solve_program_synthesis",
    ],
    "src.solvers.tiling": [
        "solve_tile_2x2",
        "solve_tile_3x3",
    ],
    "src.solvers.geometry": [
        "solve_rotate_90",
        "solve_rotate_180",
        "solve_rotate_270",
        "solve_scale_2x",
        "solve_transpose",
        "solve_scale_dynamic_task",
        "solve_downscale_task",
        "solve_extract_subgrid_task",
    ],

    # ── LLM GENERATED ───────────────────────────────────
    "src.solvers.llm_generated": [
        "solve_alternating_tile",
        "solve_self_tiling",
    ],

    # ── CONSTRUCTION ─────────────────────────────────────
    "src.solvers.construction": [
        "solve_fill_enclosed",
        "solve_gravity_down",
        "solve_gravity_up",
        "solve_pixel_outlier_task",
        "solve_diagonal_fill_task",
    ],

    # ── PATTERNS (megamódulo) ────────────────────────────
    "src.solvers.patterns": [
        "solve_border",
        "solve_inner",
        "solve_denoise",
        "solve_remove_empty_rows_cols",
        "solve_replace_minority",
        "solve_gravity_left",
        "solve_gravity_right",
        "solve_overlay_and_task",
        "solve_overlay_or_task",
        "solve_overlay_xor_task",
        "solve_majority_panels_task",
        "solve_connect_horizontal_task",
        "solve_connect_vertical_task",
        "solve_swap_two_colors_task",
        "solve_repeat_input_pattern_task",
    ],

    # ── COLOR ────────────────────────────────────────────
    "src.solvers.color_rules": [
        "solve_by_color_mapping",
        "solve_color_permutation_task",
    ],
    "src.solvers.contextual_color": [
        "solve_recolor_inside_bbox_task",
        "solve_recolor_by_neighbor_majority_task",
        "solve_fill_zero_with_border_color_task",
        "solve_recolor_by_indicator",
    ],

    # ── OBJECT SELECTION ─────────────────────────────────
    "src.solvers.object_select": [
        "solve_smallest_object",
        "solve_topmost_object",
        "solve_bottommost_object",
        "solve_leftmost_object",
        "solve_rightmost_object",
        "solve_unique_color_object",
        "solve_object_touching_border",
        "solve_object_not_touching_border",
    ],
    "src.solvers.object_select_plus": [
        "solve_object_select_plus_task",
    ],

    # ── FRAME RULES ──────────────────────────────────────
    "src.solvers.frame_rules": [
        "solve_extract_largest_frame",
        "solve_extract_frame_interior",
        "solve_fill_frame_interior_with_border_color_task",
        "solve_extract_frame_interior_task",
    ],

    # ── INSIDE / OUTSIDE ─────────────────────────────────
    "src.solvers.inside_outside": [
        "solve_inside_fill_static",
        "solve_inside_outside_recolor",
    ],

    # ── CONNECT POINTS ───────────────────────────────────
    "src.solvers.connect_points": [
        "solve_connect_same_color_pairs",
        "solve_connect_aligned_points",
    ],

    # ── DENOISE ──────────────────────────────────────────
    "src.solvers.denoise": [
        "solve_remove_single_pixel_noise",
        "solve_denoise_singleton_task",
    ],

    # ── LINE PROJECTION ──────────────────────────────────
    "src.solvers.line_projection": [
        "solve_line_projection_static",
        "solve_line_projection_task",
    ],

    # ── MINIMAL TILE ─────────────────────────────────────
    "src.solvers.minimal_tile": [
        "solve_extract_minimal_tile",
        "solve_minimal_tile_task",
    ],

    # ── MASK OPS ─────────────────────────────────────────
    "src.solvers.mask_ops": [
        "solve_crop_nonzero_mask",
        "solve_extract_dominant_color_mask",
        "solve_union_two_colors_mask",
        "solve_mask_rule_task",
    ],

    # ── DSL ──────────────────────────────────────────────
    "src.solvers.dsl_solver": [
        "solve_dsl_task",
        "solve_dsl_task_soft",
        "solve_dsl_aggressive_profiled",
    ],

    # ── OBJECT CORRESPONDENCE (fuera de solvers/) ────────
    "src.object_correspondence": [
        "solve_object_translation_task",
        "solve_object_recolor_correspondence_task",
        "solve_object_move_recolor_correspondence_task",
        "solve_object_delete_correspondence_task",
        "solve_single_object_selection_task",
    ],

    # ── OBJECT ENGINE ────────────────────────────────────
    "src.solvers.object_engine": [
        "solve_object_mapping_by_color_task",
    ],

    # ── GRAPH TRANSLATION ────────────────────────────────
    "src.solvers.graph_translation_solver": [
        "solve_object_translation_graph",
    ],
}

# ============================================================
# Importación segura
# ============================================================

_LOADED_SOLVERS: Dict[str, Callable] = {}
_IMPORT_ERRORS: Dict[str, str] = {}


def _safe_import_all():
    """Importa todos los solvers de forma segura, sin romper si uno falla."""
    for module_path, func_names in _SOLVER_MODULES.items():
        for func_name in func_names:
            try:
                mod = importlib.import_module(module_path)
                fn = getattr(mod, func_name, None)
                if fn is not None and callable(fn):
                    _LOADED_SOLVERS[func_name] = fn
                else:
                    _IMPORT_ERRORS[func_name] = f"Not found in {module_path}"
            except Exception as e:
                _IMPORT_ERRORS[func_name] = f"{module_path}: {e}"


_safe_import_all()

for _name, _fn in _LOADED_SOLVERS.items():
    globals()[_name] = _fn


# ============================================================
# API pública
# ============================================================

def get_all_solvers() -> Dict[str, Callable]:
    """Retorna dict {nombre: callable} de todos los solvers cargados."""
    return dict(_LOADED_SOLVERS)


def get_static_solvers() -> List[Callable]:
    """Retorna lista de solvers estáticos según el registry."""
    from src.solver_registry import get_solver_meta
    result = []
    for name, fn in _LOADED_SOLVERS.items():
        meta = get_solver_meta(name)
        if meta.get("mode") == "static":
            result.append(fn)
    return result


def get_dynamic_solvers() -> List[Callable]:
    """Retorna lista de solvers dinámicos según el registry."""
    from src.solver_registry import get_solver_meta
    result = []
    for name, fn in _LOADED_SOLVERS.items():
        meta = get_solver_meta(name)
        if meta.get("mode") == "dynamic":
            result.append(fn)
    return result


def get_import_errors() -> Dict[str, str]:
    """Retorna dict de errores de importación para diagnóstico."""
    return dict(_IMPORT_ERRORS)


def get_loaded_count() -> int:
    return len(_LOADED_SOLVERS)


def get_failed_count() -> int:
    return len(_IMPORT_ERRORS)


def print_solver_status():
    """Imprime estado de carga de solvers."""
    loaded = len(_LOADED_SOLVERS)
    failed = len(_IMPORT_ERRORS)
    total_funcs = sum(len(v) for v in _SOLVER_MODULES.values())

    print(f"Solvers: {loaded}/{total_funcs} loaded, {failed} failed")

    if _IMPORT_ERRORS:
        print("  Import errors:")
        for name, err in sorted(_IMPORT_ERRORS.items()):
            print(f"    ✗ {name}: {err}")


__all__ = list(_LOADED_SOLVERS.keys()) + [
    "get_all_solvers",
    "get_static_solvers",
    "get_dynamic_solvers",
    "get_import_errors",
    "get_loaded_count",
    "get_failed_count",
    "print_solver_status",
]