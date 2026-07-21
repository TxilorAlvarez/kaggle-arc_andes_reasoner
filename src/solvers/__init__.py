"""
src/solvers/__init__.py

Registry central de solvers.

Objetivos:
- Cargar automáticamente todos los solvers reales en src/solvers.
- Separar correctamente:
    static  : Grid -> Grid
    dynamic : task -> predictions
- Registrar listas explícitas tipo:
    GEOMETRY_TASK_SOLVERS
    MASK_TASK_SOLVERS
    MASK_STATIC_SOLVERS
- Evitar aliases ambiguos como solve, solve_task, predict.
- No romper si un módulo falla.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Callable, Dict, List, Any, Optional, Tuple


# ============================================================
# CONFIG
# ============================================================

PACKAGE_NAME = __name__  # normalmente "src.solvers"

ENABLE_AUTO_DISCOVERY = True

# Evita registrar nombres genéricos ambiguos exportados por varios módulos.
SKIP_GENERIC_ALIASES = True

GENERIC_ALIAS_NAMES = {
    "solve",
    "solve_task",
    "predict",
}

# Si True, imprime/guarda errores cuando una función explícita no existe.
STRICT_EXPLICIT_FUNCTION_ERRORS = False


# ============================================================
# MÓDULOS REALES DETECTADOS EN TU PROYECTO
# ============================================================

_EXPLICIT_MODULES: Dict[str, List[str]] = {
    # BASE
    "src.solvers.identity": [
        "identity_solver",
        "solve_grid_overlay_dynamic",
    ],

    # CROP
    "src.solvers.crop": [
        "solve_crop",
        "solve_crop_auto_bg",
        "solve_crop_largest_object",
        "solve_crop_solver",
        "solve_crop_task",
        "solve_crop_content_task",
        "solve_crop_object_task",
        "solve_crop_objects_task",
        "solve_crop_by_object_task",
        "solve_extraction_crop_task",
    ],

    # SYMMETRY
    "src.solvers.symmetry": [
        "solve_mirror_h",
        "solve_mirror_v",
        "solve_flip_h",
        "solve_flip_v",
        "solve_reflect_lr",
        "solve_reflect_tb",
        "solve_rot90",
        "solve_rot180",
        "solve_rot270",
        "solve_symmetry",
        "solve_symmetry_task",
    ],

    # GEOMETRY
    "src.solvers.geometry": [
        # static
        "solve_rotate_90",
        "solve_rotate_180",
        "solve_rotate_270",
        "solve_flip_horizontal",
        "solve_flip_vertical",
        "solve_mirror_horizontal",
        "solve_mirror_vertical",
        "solve_transpose",
        "solve_anti_transpose",
        "solve_scale_2x",
        "solve_scale_3x",

        # dynamic
        "solve_geometric_transform_task",
        "solve_scale_dynamic_task",
        "solve_downscale_task",
        "solve_extract_subgrid_task",
        "solve_extract_block_task",
        "solve_crop_non_background_task",
        "solve_tile_task",
        "solve_transform_then_crop_task",
        "solve_crop_then_transform_task",
        "solve_subgrid_transform_task",
        "solve_geometry_task",
    ],

    # TILING
    "src.solvers.tiling": [
        "solve_tile_1x2",
        "solve_tile_1x3",
        "solve_tile_2x1",
        "solve_tile_2x2",
        "solve_tile_3x1",
        "solve_tile_3x3",
        "solve_repeat_2x2",
        "solve_repeat_3x3",
        "solve_repeat_h2",
        "solve_repeat_h3",
        "solve_repeat_v2",
        "solve_repeat_v3",
        "solve_tiling",
        "solve_tiling_task",
    ],

    # MINIMAL TILE
    "src.solvers.minimal_tile": [
        "solve_extract_minimal_tile",
        "solve_minimal_tile_task",
    ],

    # COLOR
    "src.solvers.color_rules": [
        "solve_recolor",
        "solve_color_rulers",
        "solve_color_rulers_task",
        "solve_color_rules_task",
        "solve_color_rule_task",
        "solve_by_color_mapping",
        "solve_color_permutation_task",
    ],

    "src.solvers.color_remap": [
        "solve_color_mapping",
        "solve_color_mapping_task",
        "solve_color_remap",
        "solve_color_remap_soft",
        "solve_color_remap_task",
        "solve_recolor_task",
    ],

    # CONSTRUCTION
    "src.solvers.construction": [
        "solve_constructive",
        "solve_constructive_task",
        "solve_fill_enclosed",
        "solve_fill_enclosed_task",
        "solve_gravity_down",
        "solve_gravity_up",
        "solve_gravity_task",
        "solve_dilation_task",
        "solve_periodic_completion_task",
        "solve_row_col_pattern_task",
        "solve_pixel_outlier",
        "solve_pixel_outlier_task",
        "solve_diagonal_fill_task",
    ],

    # FILL PATTERNS
    "src.solvers.fill_patterns": [
        "solve_fill_patterns",
        "solve_fill_patterns_task",
    ],

    # FRAME RULES
    "src.solvers.frame_rules": [
        "solve_extract_largest_frame",
        "solve_extract_frame_interior",
        "solve_extract_frame_interior_task",
        "solve_fill_frame_interior_with_border_color_task",
        "solve_fill_frame_interior_with_constant_color_task",
    ],

    # PATTERNS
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

    # PATTERN ENGINE
    "src.solvers.pattern_engine": [
        "solve_pattern_engine",
        "solve_pattern_engine_task",
    ],

    # GRID PANEL
    "src.solvers.grid_panel": [
        "solve_grid_panel_task",
    ],

    # MASK OPS
    "src.solvers.mask_ops": [
        # static
        "solve_crop_nonzero_mask",
        "solve_extract_dominant_color_mask",
        "solve_extract_minority_color_mask",
        "solve_union_two_colors_mask",
        "solve_keep_dominant_color_only",
        "solve_keep_minority_color_only",
        "solve_binary_nonzero_mask",
        "solve_crop_binary_nonzero_mask",

        # dynamic
        "solve_legacy_mask_rule_task",
        "solve_crop_by_learned_background_task",
        "solve_crop_selected_color_task",
        "solve_keep_selected_color_task",
        "solve_binary_mask_task",
        "solve_bbox_fill_task",
        "solve_mask_boolean_ops_task",
        "solve_mask_rule_task",
        "solve_mask_ops_task",
    ],

    # DENOISE
    "src.solvers.denoise": [
        "solve_remove_single_pixel_noise",
        "solve_remove_noise_task",
        "solve_noise_removal_task",
        "solve_denoise_task",
        "solve_denoise_singleton_task",
        "solve_denoise_singleton_with_metadata",
        "solve_denoise_components_task",
        "solve_denoise_holes_task",
        "solve_denoise_majority_task",
        "solve_denoise_rare_colors_task",
        "solve_denoise_with_metadata",
    ],

    # COMPRESSION
    "src.solvers.compression_shape": [
        "solve_compression",
        "solve_compression_task",
        "solve_compression_shape_task",
        "solve_compression_by_shape_task",
        "solve_compression_by_shape_with_metadata",
    ],

    # OBJECT TRANSFORM / SELECT
    "src.solvers.object_transform": [
        "solve_largest_object",
        "solve_smallest_object",
        "solve_second_largest_object",
        "solve_second_smallest_object",
        "solve_topmost_object",
        "solve_bottommost_object",
        "solve_leftmost_object",
        "solve_rightmost_object",
        "solve_unique_color_object",
        "solve_largest_object_normalized",
        "solve_smallest_object_normalized",
        "solve_largest_object_same_canvas",
        "solve_smallest_object_same_canvas",
        "solve_unique_color_object_same_canvas",
        "solve_largest_object_recolor_1",
        "solve_largest_object_recolor_2",
        "solve_unique_color_object_recolor_1",
        "solve_unique_color_object_recolor_2",
        "solve_program_synthesis",
    ],

    # OBJECT ENGINE
    "src.solvers.object_engine": [
        "solve_object_mapping_by_color_task",
    ],

    # OBJECT CORRESPONDENCE
    "src.solvers.object_correspondence": [
        "solve_object_translation_task",
        "solve_object_recolor_correspondence_task",
        "solve_object_move_recolor_correspondence_task",
        "solve_object_delete_correspondence_task",
        "solve_single_object_selection_task",
    ],

    # OBJECT RELATION
    "src.solvers.object_relation_solver": [
        "solve_object_relation_task",
        "solve_object_relations",
    ],

    # OUTLIER
    "src.solvers.outlier_solver": [
        # auto-discovery
    ],

    # PIXEL DIFF
    "src.solvers.pixel_diff_rule": [
        "solve_pixel_diff_rule",
    ],

    # DSL
    "src.solvers.dsl_solver": [
        "solve_dsl",
        "solve_dsl_task",
        "solve_dsl_task_soft",
        "solve_dsl_aggressive_profiled",
        "solve_aggressive_dsl",
    ],

    # LLM GENERATED
    "src.solvers.llm_generated": [
        "solve_llm_generated_static",
    ],

    "src.solvers.llm_generated_flat": [
        "solve_alternating_tile",
        "solve_self_tiling",
        "solve_recolor_by_indicator",
    ],
}


# ============================================================
# STORAGE
# ============================================================

_LOADED_SOLVERS: Dict[str, Callable] = {}
_LOADED_STATIC_SOLVERS: Dict[str, Callable] = {}
_LOADED_DYNAMIC_SOLVERS: Dict[str, Callable] = {}

_IMPORT_ERRORS: Dict[str, str] = {}
_SOLVER_SOURCES: Dict[str, str] = {}
_SOLVER_MODES: Dict[str, str] = {}

_LOADED_SOLVER_LISTS: Dict[str, List[Callable]] = {}


# ============================================================
# CLASIFICACIÓN
# ============================================================

DYNAMIC_NAME_EXACT = {
    "solve_grid_overlay_dynamic",
    "solve_geometry_task",
    "solve_mask_ops_task",
}

STATIC_NAME_EXACT = {
    "identity_solver",
}

DYNAMIC_KEYWORDS = (
    "_task",
    "task_",
    "_dynamic",
)

STATIC_LIST_NAMES = {
    "STATIC_SOLVERS",
    "MASK_STATIC_SOLVERS",
    "GEOMETRY_STATIC_SOLVERS",
}

DYNAMIC_LIST_NAMES = {
    "TASK_SOLVERS",
    "DYNAMIC_SOLVERS",
    "MASK_TASK_SOLVERS",
    "GEOMETRY_TASK_SOLVERS",
}


def _is_generic_alias(name: str) -> bool:
    return name in GENERIC_ALIAS_NAMES


def _is_solver_name(name: str) -> bool:
    if not name:
        return False

    if name.startswith("_"):
        return False

    if SKIP_GENERIC_ALIASES and _is_generic_alias(name):
        return False

    if name.startswith("solve_"):
        return True

    if name in STATIC_NAME_EXACT:
        return True

    return False


def _signature_says_dynamic(fn: Callable) -> bool:
    """
    Si el primer parámetro se llama task, arc_task, problem, etc.,
    lo tratamos como dinámico.
    """
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())

        if not params:
            return False

        first = params[0].name.lower()

        if first in {
            "task",
            "arc_task",
            "problem",
            "sample",
            "examples",
        }:
            return True

    except Exception:
        pass

    return False


def _classify_solver(name: str, fn: Callable, forced_mode: Optional[str] = None) -> str:
    """
    Retorna:
        "static" o "dynamic"

    Prioridad:
    1. forced_mode desde listas explícitas.
    2. nombres exactos dinámicos.
    3. sufijos/patrones *_task.
    4. firma con primer parámetro task.
    5. solver_registry solo si no contradice lo anterior.
    6. static por defecto.
    """
    if forced_mode in {"static", "dynamic"}:
        return forced_mode

    lname = name.lower()

    if name in DYNAMIC_NAME_EXACT:
        return "dynamic"

    if name in STATIC_NAME_EXACT:
        return "static"

    # Regla fuerte: todo lo que termine en _task es dinámico.
    if lname.endswith("_task"):
        return "dynamic"

    # También capturamos nombres tipo solve_x_task_soft / task_profiled.
    if "_task_" in lname:
        return "dynamic"

    if lname.endswith("_dynamic"):
        return "dynamic"

    if _signature_says_dynamic(fn):
        return "dynamic"

    # Consultar solver_registry si existe, pero solo al final.
    try:
        from src.solver_registry import get_solver_meta
        meta = get_solver_meta(name)
        mode = meta.get("mode")
        if mode in {"static", "dynamic"}:
            return mode
    except Exception:
        pass

    return "static"


# ============================================================
# REGISTRO
# ============================================================

def _register_solver(
    name: str,
    fn: Callable,
    module_path: str,
    forced_mode: Optional[str] = None,
) -> None:
    """
    Registra un solver.

    Si ya existe el mismo nombre, conserva el primero.
    Esto evita colisiones entre aliases.
    """
    if not callable(fn):
        return

    if not _is_solver_name(name):
        return

    if name in _LOADED_SOLVERS:
        return

    mode = _classify_solver(name, fn, forced_mode=forced_mode)

    _LOADED_SOLVERS[name] = fn
    _SOLVER_SOURCES[name] = module_path
    _SOLVER_MODES[name] = mode

    if mode == "dynamic":
        _LOADED_DYNAMIC_SOLVERS[name] = fn
        _LOADED_STATIC_SOLVERS.pop(name, None)
    else:
        _LOADED_STATIC_SOLVERS[name] = fn
        _LOADED_DYNAMIC_SOLVERS.pop(name, None)


def _force_reclassify(name: str, mode: str) -> None:
    """
    Reclasifica un solver ya registrado.
    """
    if name not in _LOADED_SOLVERS:
        return

    fn = _LOADED_SOLVERS[name]
    _SOLVER_MODES[name] = mode

    if mode == "dynamic":
        _LOADED_STATIC_SOLVERS.pop(name, None)
        _LOADED_DYNAMIC_SOLVERS[name] = fn
    else:
        _LOADED_DYNAMIC_SOLVERS.pop(name, None)
        _LOADED_STATIC_SOLVERS[name] = fn


def _safe_import_module(module_path: str):
    try:
        return importlib.import_module(module_path)
    except Exception as e:
        _IMPORT_ERRORS[module_path] = str(e)
        return None


def _register_solver_list(list_name: str, value: Any, module_path: str) -> None:
    """
    Registra listas exportadas por módulos:
        GEOMETRY_TASK_SOLVERS
        MASK_TASK_SOLVERS
        MASK_STATIC_SOLVERS
    """
    if not isinstance(value, list):
        return

    fns = [x for x in value if callable(x)]

    if not fns:
        return

    _LOADED_SOLVER_LISTS[list_name] = fns

    lname = list_name.upper()

    forced_mode = None

    if lname in DYNAMIC_LIST_NAMES or "TASK_SOLVERS" in lname or "DYNAMIC" in lname:
        forced_mode = "dynamic"

    elif lname in STATIC_LIST_NAMES or "STATIC" in lname:
        forced_mode = "static"

    for fn in fns:
        fn_name = getattr(fn, "__name__", None)

        if not fn_name:
            continue

        _register_solver(fn_name, fn, module_path, forced_mode=forced_mode)

        if forced_mode:
            _force_reclassify(fn_name, forced_mode)


def _register_special_lists(mod: Any, module_path: str) -> None:
    """
    Busca listas conocidas dentro de cada módulo.
    """
    for list_name in [
        "GEOMETRY_TASK_SOLVERS",
        "GEOMETRY_STATIC_SOLVERS",
        "MASK_TASK_SOLVERS",
        "MASK_STATIC_SOLVERS",
        "TASK_SOLVERS",
        "STATIC_SOLVERS",
        "DYNAMIC_SOLVERS",
    ]:
        if hasattr(mod, list_name):
            try:
                _register_solver_list(list_name, getattr(mod, list_name), module_path)
            except Exception as e:
                _IMPORT_ERRORS[f"{module_path}.{list_name}"] = str(e)


def _safe_import_explicit_functions(module_path: str, func_names: List[str]) -> None:
    mod = _safe_import_module(module_path)

    if mod is None:
        return

    _register_special_lists(mod, module_path)

    for func_name in func_names:
        if SKIP_GENERIC_ALIASES and _is_generic_alias(func_name):
            continue

        try:
            fn = getattr(mod, func_name, None)

            if fn is None:
                if STRICT_EXPLICIT_FUNCTION_ERRORS:
                    _IMPORT_ERRORS[f"{module_path}.{func_name}"] = "Function not found"
                continue

            if callable(fn):
                _register_solver(func_name, fn, module_path)
            else:
                if STRICT_EXPLICIT_FUNCTION_ERRORS:
                    _IMPORT_ERRORS[f"{module_path}.{func_name}"] = "Object is not callable"

        except Exception as e:
            _IMPORT_ERRORS[f"{module_path}.{func_name}"] = str(e)


def _auto_discover_module(module_path: str) -> None:
    mod = _safe_import_module(module_path)

    if mod is None:
        return

    _register_special_lists(mod, module_path)

    for name in dir(mod):
        if not _is_solver_name(name):
            continue

        try:
            obj = getattr(mod, name)
        except Exception:
            continue

        if callable(obj):
            _register_solver(name, obj, module_path)


def _iter_solver_modules_from_package() -> List[str]:
    module_paths = []

    try:
        pkg = importlib.import_module(PACKAGE_NAME)
    except Exception as e:
        _IMPORT_ERRORS[PACKAGE_NAME] = str(e)
        return module_paths

    if not hasattr(pkg, "__path__"):
        return module_paths

    for info in pkgutil.iter_modules(pkg.__path__):
        name = info.name

        if name.startswith("_"):
            continue

        if name in {"__pycache__"}:
            continue

        if name.endswith(".bak") or name.endswith(".backup"):
            continue

        module_paths.append(f"{PACKAGE_NAME}.{name}")

    return sorted(set(module_paths))


def _post_classification_cleanup() -> None:
    """
    Limpieza final para corregir cualquier mala clasificación.
    """
    for name, fn in list(_LOADED_SOLVERS.items()):
        mode = _classify_solver(name, fn)

        # Regla dura: *_task siempre dynamic.
        lname = name.lower()
        if lname.endswith("_task") or "_task_" in lname:
            mode = "dynamic"

        if name in DYNAMIC_NAME_EXACT:
            mode = "dynamic"

        if name in STATIC_NAME_EXACT:
            mode = "static"

        _force_reclassify(name, mode)


def _safe_import_all() -> None:
    # 1. Registry explícito.
    for module_path, func_names in _EXPLICIT_MODULES.items():
        _safe_import_explicit_functions(module_path, func_names)

    # 2. Auto-discovery real.
    if ENABLE_AUTO_DISCOVERY:
        for module_path in _iter_solver_modules_from_package():
            _auto_discover_module(module_path)

    # 3. Limpieza fuerte de clasificación.
    _post_classification_cleanup()


# ============================================================
# LOAD
# ============================================================

_safe_import_all()

for _name, _fn in _LOADED_SOLVERS.items():
    globals()[_name] = _fn


# ============================================================
# API PÚBLICA
# ============================================================

def get_all_solvers() -> Dict[str, Callable]:
    return dict(_LOADED_SOLVERS)


def get_static_solvers() -> List[Callable]:
    return list(_LOADED_STATIC_SOLVERS.values())


def get_dynamic_solvers() -> List[Callable]:
    return list(_LOADED_DYNAMIC_SOLVERS.values())


def get_static_solver_names() -> List[str]:
    return sorted(_LOADED_STATIC_SOLVERS.keys())


def get_dynamic_solver_names() -> List[str]:
    return sorted(_LOADED_DYNAMIC_SOLVERS.keys())


def get_solver_sources() -> Dict[str, str]:
    return dict(_SOLVER_SOURCES)


def get_solver_modes() -> Dict[str, str]:
    return dict(_SOLVER_MODES)


def get_solver_lists() -> Dict[str, List[Callable]]:
    return dict(_LOADED_SOLVER_LISTS)


def get_import_errors() -> Dict[str, str]:
    return dict(_IMPORT_ERRORS)


def get_loaded_count() -> int:
    return len(_LOADED_SOLVERS)


def get_static_count() -> int:
    return len(_LOADED_STATIC_SOLVERS)


def get_dynamic_count() -> int:
    return len(_LOADED_DYNAMIC_SOLVERS)


def get_failed_count() -> int:
    return len(_IMPORT_ERRORS)


def print_solver_status(
    show_errors: bool = True,
    show_solvers: bool = False,
    show_sources: bool = True,
) -> None:
    loaded = len(_LOADED_SOLVERS)
    static = len(_LOADED_STATIC_SOLVERS)
    dynamic = len(_LOADED_DYNAMIC_SOLVERS)
    failed = len(_IMPORT_ERRORS)

    print(f"Solvers loaded: {loaded}")
    print(f"  Static : {static}")
    print(f"  Dynamic: {dynamic}")
    print(f"  Failed : {failed}")

    if show_solvers:
        print("\nStatic solvers:")
        for name in sorted(_LOADED_STATIC_SOLVERS):
            if show_sources:
                src = _SOLVER_SOURCES.get(name, "?")
                print(f"  ✓ {name}  [{src}]")
            else:
                print(f"  ✓ {name}")

        print("\nDynamic solvers:")
        for name in sorted(_LOADED_DYNAMIC_SOLVERS):
            if show_sources:
                src = _SOLVER_SOURCES.get(name, "?")
                print(f"  ✓ {name}  [{src}]")
            else:
                print(f"  ✓ {name}")

    if show_errors and _IMPORT_ERRORS:
        print("\nImport errors:")
        for name, err in sorted(_IMPORT_ERRORS.items()):
            print(f"  ✗ {name}: {err}")


def assert_registry_health(strict: bool = False) -> bool:
    """
    Diagnóstico rápido.

    strict=False:
        devuelve False si hay errores de importación.

    strict=True:
        además falla si encuentra *_task en static.
    """
    ok = True

    if _IMPORT_ERRORS:
        ok = False

    bad_static = [
        name
        for name in _LOADED_STATIC_SOLVERS
        if name.lower().endswith("_task") or "_task_" in name.lower()
    ]

    if bad_static:
        ok = False

    if strict and bad_static:
        print("Bad static solvers that look dynamic:")
        for name in bad_static:
            src = _SOLVER_SOURCES.get(name, "?")
            print(f"  ✗ {name} [{src}]")

    if strict and _IMPORT_ERRORS:
        print("Import errors:")
        for name, err in sorted(_IMPORT_ERRORS.items()):
            print(f"  ✗ {name}: {err}")

    return ok


def reload_solvers() -> None:
    """
    Recarga el registry sin reiniciar Python.
    """
    _LOADED_SOLVERS.clear()
    _LOADED_STATIC_SOLVERS.clear()
    _LOADED_DYNAMIC_SOLVERS.clear()
    _IMPORT_ERRORS.clear()
    _SOLVER_SOURCES.clear()
    _SOLVER_MODES.clear()
    _LOADED_SOLVER_LISTS.clear()

    _safe_import_all()

    for name, fn in _LOADED_SOLVERS.items():
        globals()[name] = fn


# ============================================================
# EXPORTS
# ============================================================

__all__ = sorted(list(_LOADED_SOLVERS.keys())) + [
    "get_all_solvers",
    "get_static_solvers",
    "get_dynamic_solvers",
    "get_static_solver_names",
    "get_dynamic_solver_names",
    "get_solver_sources",
    "get_solver_modes",
    "get_solver_lists",
    "get_import_errors",
    "get_loaded_count",
    "get_static_count",
    "get_dynamic_count",
    "get_failed_count",
    "print_solver_status",
    "assert_registry_health",
    "reload_solvers",
]