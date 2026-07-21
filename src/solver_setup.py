"""
src/solver_setup.py

Centralized solver loading for ANDES REASONER.

Objetivo:
- Cargar solvers reales de forma explícita y segura.
- Separar correctamente static solvers Grid -> Grid
  de dynamic solvers task -> predictions.
- Mantener imports granulares: 1 función = 1 try/except.
- Evitar que un import fallido rompa todo el sistema.
- Registrar los solvers nuevos de geometry.py y mask_ops.py.
"""

from typing import Dict, List, Callable, Optional
from src.run_config import RunConfig


# ============================================================
# UTILS
# ============================================================

def _dedupe_preserve_order(funcs: List[Callable]) -> List[Callable]:
    seen = set()
    out = []

    for fn in funcs:
        key = (
            getattr(fn, "__module__", ""),
            getattr(fn, "__name__", str(fn)),
        )

        if key in seen:
            continue

        seen.add(key)
        out.append(fn)

    return out


def _try_import(module_path: str, func_name: str, report: List[str]) -> Optional[Callable]:
    """
    Importa UNA función de forma segura.
    Retorna callable o None.
    """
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


def _set_solver_attrs(
    fn: Callable,
    mode: str,
    family: Optional[str] = None,
    subfamily: Optional[str] = None,
    cost: Optional[int] = None,
) -> Callable:
    """
    Añade metadata ligera al callable.
    No reemplaza solver_registry.py, pero ayuda a routing/ranking.
    """
    try:
        fn.mode = mode
    except Exception:
        pass

    if family:
        try:
            fn.family = family
        except Exception:
            pass

    if subfamily:
        try:
            fn.subfamily = subfamily
        except Exception:
            pass

    if cost is not None:
        try:
            fn.cost = cost
        except Exception:
            pass

    return fn


# ============================================================
# BUILD BUNDLE
# ============================================================

def build_solver_bundle(config: RunConfig) -> Dict[str, List]:
    static_solvers: List[Callable] = []
    dynamic_solvers: List[Callable] = []
    report_lines: List[str] = []

    def _add_static(
        module: str,
        name: str,
        family: Optional[str] = None,
        subfamily: Optional[str] = None,
        cost: Optional[int] = None,
    ):
        fn = _try_import(module, name, report_lines)
        if fn:
            static_solvers.append(
                _set_solver_attrs(
                    fn,
                    mode="static",
                    family=family,
                    subfamily=subfamily,
                    cost=cost,
                )
            )

    def _add_dynamic(
        module: str,
        name: str,
        family: Optional[str] = None,
        subfamily: Optional[str] = None,
        cost: Optional[int] = None,
    ):
        fn = _try_import(module, name, report_lines)
        if fn:
            dynamic_solvers.append(
                _set_solver_attrs(
                    fn,
                    mode="dynamic",
                    family=family,
                    subfamily=subfamily,
                    cost=cost,
                )
            )

    # ========================================================
    # BASE / IDENTITY / SIMPLE STATIC
    # ========================================================
    #
    # IMPORTANTE:
    # solve_grid_overlay_dynamic NO es static.
    # Recibe task, valida train y predice test.
    # Se registra más abajo como dynamic.
    # ========================================================

    _add_static(
        "src.solvers.crop",
        "solve_crop",
        family="extraction",
        subfamily="crop",
        cost=1,
    )

    _add_static(
        "src.solvers.symmetry",
        "solve_mirror_h",
        family="shape_preserving",
        subfamily="symmetry",
        cost=1,
    )

    _add_static(
        "src.solvers.symmetry",
        "solve_mirror_v",
        family="shape_preserving",
        subfamily="symmetry",
        cost=1,
    )

    _add_static(
        "src.solvers.object_transform",
        "solve_largest_object",
        family="object_relation",
        subfamily="object_select",
        cost=2,
    )

    _add_static(
        "src.solvers.tiling",
        "solve_tile_2x2",
        family="pattern",
        subfamily="tile_or_repeat",
        cost=1,
    )

    _add_static(
        "src.solvers.tiling",
        "solve_tile_3x3",
        family="pattern",
        subfamily="tile_or_repeat",
        cost=1,
    )

    # Geometry static
    _add_static(
        "src.solvers.geometry",
        "solve_rotate_90",
        family="shape_preserving",
        subfamily="geometry",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_rotate_180",
        family="shape_preserving",
        subfamily="geometry",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_rotate_270",
        family="shape_preserving",
        subfamily="geometry",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_flip_horizontal",
        family="shape_preserving",
        subfamily="symmetry",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_flip_vertical",
        family="shape_preserving",
        subfamily="symmetry",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_mirror_horizontal",
        family="shape_preserving",
        subfamily="symmetry",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_mirror_vertical",
        family="shape_preserving",
        subfamily="symmetry",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_scale_2x",
        family="expansion",
        subfamily="scale",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_scale_3x",
        family="expansion",
        subfamily="scale",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_transpose",
        family="shape_preserving",
        subfamily="geometry",
        cost=1,
    )

    _add_static(
        "src.solvers.geometry",
        "solve_anti_transpose",
        family="shape_preserving",
        subfamily="geometry",
        cost=1,
    )

    report_lines.append(f"✅ Base/static loaded so far: {len(static_solvers)}")

    # ========================================================
    # LLM-GENERATED STATIC
    # ========================================================

    if getattr(config, "allow_llm_generated_static", False):
        _add_static(
            "src.solvers.llm_generated_flat",
            "solve_alternating_tile",
            family="pattern",
            subfamily="tile_or_repeat",
            cost=2,
        )

        _add_static(
            "src.solvers.llm_generated_flat",
            "solve_self_tiling",
            family="pattern",
            subfamily="tile_or_repeat",
            cost=2,
        )

    # ========================================================
    # IDENTITY / PANEL OVERLAY DYNAMIC
    # ========================================================

    _add_dynamic(
        "src.solvers.identity",
        "solve_grid_overlay_dynamic",
        family="pattern",
        subfamily="panel_overlay",
        cost=2,
    )

    # ========================================================
    # CONSTRUCTION
    # ========================================================

    _add_static(
        "src.solvers.construction",
        "solve_fill_enclosed",
        family="construction",
        subfamily="fill_enclosed",
        cost=2,
    )

    _add_static(
        "src.solvers.construction",
        "solve_gravity_down",
        family="construction",
        subfamily="gravity",
        cost=2,
    )

    _add_static(
        "src.solvers.construction",
        "solve_gravity_up",
        family="construction",
        subfamily="gravity",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.construction",
        "solve_pixel_outlier_task",
        family="outlier",
        subfamily="single_pixel_outlier",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.construction",
        "solve_diagonal_fill_task",
        family="construction",
        subfamily="diagonal_fill",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.outlier_solver",
        "solve",
        family="outlier",
        subfamily="outlier",
        cost=3,
    )

    # ========================================================
    # GEOMETRY DYNAMIC
    # ========================================================

    _add_dynamic(
        "src.solvers.geometry",
        "solve_geometric_transform_task",
        family="shape_preserving",
        subfamily="geometry",
        cost=1,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_scale_dynamic_task",
        family="expansion",
        subfamily="scale",
        cost=1,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_downscale_task",
        family="compression",
        subfamily="downscale",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_extract_subgrid_task",
        family="extraction",
        subfamily="subgrid",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_extract_block_task",
        family="extraction",
        subfamily="block_extract",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_crop_non_background_task",
        family="extraction",
        subfamily="crop",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_tile_task",
        family="expansion",
        subfamily="tile_or_repeat",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_transform_then_crop_task",
        family="extraction",
        subfamily="crop_transform",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_crop_then_transform_task",
        family="extraction",
        subfamily="crop_transform",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.geometry",
        "solve_subgrid_transform_task",
        family="extraction",
        subfamily="subgrid_transform",
        cost=4,
    )

    # ========================================================
    # COLOR
    # ========================================================

    _add_dynamic(
        "src.solvers.color_rules",
        "solve_by_color_mapping",
        family="color_contextual",
        subfamily="color_mapping",
        cost=2,
    )

    # Estaba desactivado. Lo dejamos activo porque el scheduler/ranking
    # puede controlar cuándo usarlo.
    _add_dynamic(
        "src.solvers.color_rules",
        "solve_color_permutation_task",
        family="color_contextual",
        subfamily="color_permutation",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.color_remap",
        "solve_color_remap",
        family="color_contextual",
        subfamily="color_remap",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.color_remap",
        "solve_color_remap_task",
        family="color_contextual",
        subfamily="color_remap",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.color_remap",
        "solve_recolor_task",
        family="color_contextual",
        subfamily="recolor",
        cost=2,
    )

    # solve_recolor_by_indicator: estaba en el registry pero NUNCA cargado.
    # Maneja tareas donde un objeto indicador determina el color de reemplazo
    # y luego es eliminado del output (ej: task 009d5c81).
    _add_dynamic(
        "src.solvers.llm_generated_flat",
        "solve_recolor_by_indicator",
        family="color_contextual",
        subfamily="recolor_by_object_or_context",
        cost=2,
    )

    # ========================================================
    # GRID PANEL / OVERLAY
    # ========================================================

    _add_dynamic(
        "src.solvers.grid_panel",
        "solve_grid_panel_task",
        family="pattern",
        subfamily="panel",
        cost=3,
    )

    # ========================================================
    # PATTERNS
    # ========================================================

    _add_static(
        "src.solvers.patterns",
        "solve_border",
        family="pattern",
        subfamily="border",
        cost=1,
    )

    _add_static(
        "src.solvers.patterns",
        "solve_denoise",
        family="outlier",
        subfamily="denoise",
        cost=1,
    )

    _add_static(
        "src.solvers.patterns",
        "solve_replace_minority",
        family="outlier",
        subfamily="replace_minority",
        cost=2,
    )

    _add_static(
        "src.solvers.patterns",
        "solve_gravity_left",
        family="construction",
        subfamily="gravity",
        cost=2,
    )

    _add_static(
        "src.solvers.patterns",
        "solve_gravity_right",
        family="construction",
        subfamily="gravity",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.patterns",
        "solve_overlay_and_task",
        family="pattern",
        subfamily="overlay",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.patterns",
        "solve_overlay_or_task",
        family="pattern",
        subfamily="overlay",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.patterns",
        "solve_overlay_xor_task",
        family="pattern",
        subfamily="overlay",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.patterns",
        "solve_majority_panels_task",
        family="pattern",
        subfamily="panel",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.patterns",
        "solve_connect_horizontal_task",
        family="projection",
        subfamily="connect",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.patterns",
        "solve_connect_vertical_task",
        family="projection",
        subfamily="connect",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.patterns",
        "solve_swap_two_colors_task",
        family="color_contextual",
        subfamily="color_swap_2",
        cost=1,
    )

    _add_dynamic(
        "src.solvers.patterns",
        "solve_repeat_input_pattern_task",
        family="expansion",
        subfamily="tile_or_repeat",
        cost=2,
    )

    # ========================================================
    # FRAME RULES / COMPRESSION
    # ========================================================

    _add_static(
        "src.solvers.frame_rules",
        "solve_extract_largest_frame",
        family="frame",
        subfamily="frame_extract",
        cost=2,
    )

    _add_static(
        "src.solvers.frame_rules",
        "solve_extract_frame_interior",
        family="frame",
        subfamily="frame_interior",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.frame_rules",
        "solve_fill_frame_interior_with_border_color_task",
        family="frame",
        subfamily="frame_interior_fill",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.frame_rules",
        "solve_extract_frame_interior_task",
        family="frame",
        subfamily="frame_interior",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.compression_shape",
        "solve_compression_by_shape_task",
        family="compression",
        subfamily="crop_or_compress",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.compression_shape",
        "solve_compression_shape_task",
        family="compression",
        subfamily="crop_or_compress",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.frame_rules",
        "solve_fill_frame_interior_with_constant_color_task",
        family="frame",
        subfamily="frame_interior_fill",
        cost=3,
    )

    # ========================================================
    # DENOISE
    # ========================================================

    _add_static(
        "src.solvers.denoise",
        "solve_remove_single_pixel_noise",
        family="outlier",
        subfamily="denoise",
        cost=1,
    )

    _add_dynamic(
        "src.solvers.denoise",
        "solve_denoise_singleton_task",
        family="outlier",
        subfamily="single_pixel_outlier",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.denoise",
        "solve_denoise_task",
        family="outlier",
        subfamily="denoise",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.denoise",
        "solve_noise_removal_task",
        family="outlier",
        subfamily="denoise",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.denoise",
        "solve_remove_noise_task",
        family="outlier",
        subfamily="denoise",
        cost=3,
    )

    # ========================================================
    # MINIMAL TILE
    # ========================================================

    _add_static(
        "src.solvers.minimal_tile",
        "solve_extract_minimal_tile",
        family="pattern",
        subfamily="minimal_tile",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.minimal_tile",
        "solve_minimal_tile_task",
        family="pattern",
        subfamily="minimal_tile",
        cost=2,
    )

    # ========================================================
    # MASK OPS
    # ========================================================

    # Static mask solvers
    _add_static(
        "src.solvers.mask_ops",
        "solve_crop_nonzero_mask",
        family="mask",
        subfamily="crop_mask",
        cost=1,
    )

    _add_static(
        "src.solvers.mask_ops",
        "solve_extract_dominant_color_mask",
        family="mask",
        subfamily="color_mask",
        cost=1,
    )

    _add_static(
        "src.solvers.mask_ops",
        "solve_extract_minority_color_mask",
        family="mask",
        subfamily="color_mask",
        cost=1,
    )

    _add_static(
        "src.solvers.mask_ops",
        "solve_union_two_colors_mask",
        family="mask",
        subfamily="mask_union",
        cost=1,
    )

    _add_static(
        "src.solvers.mask_ops",
        "solve_keep_dominant_color_only",
        family="mask",
        subfamily="keep_color",
        cost=1,
    )

    _add_static(
        "src.solvers.mask_ops",
        "solve_keep_minority_color_only",
        family="mask",
        subfamily="keep_color",
        cost=1,
    )

    _add_static(
        "src.solvers.mask_ops",
        "solve_binary_nonzero_mask",
        family="mask",
        subfamily="binary_mask",
        cost=1,
    )

    _add_static(
        "src.solvers.mask_ops",
        "solve_crop_binary_nonzero_mask",
        family="mask",
        subfamily="binary_mask",
        cost=1,
    )

    # Dynamic mask solvers
    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_legacy_mask_rule_task",
        family="mask",
        subfamily="mask_rule",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_crop_by_learned_background_task",
        family="mask",
        subfamily="crop_mask",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_crop_selected_color_task",
        family="mask",
        subfamily="color_mask",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_keep_selected_color_task",
        family="mask",
        subfamily="keep_color",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_binary_mask_task",
        family="mask",
        subfamily="binary_mask",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_bbox_fill_task",
        family="mask",
        subfamily="bbox_fill",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_mask_boolean_ops_task",
        family="mask",
        subfamily="mask_boolean",
        cost=2,
    )

    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_mask_rule_task",
        family="mask",
        subfamily="mask_rule",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.mask_ops",
        "solve_mask_ops_task",
        family="mask",
        subfamily="mask_rule",
        cost=3,
    )

    # ========================================================
    # RULE LEARNER / INDUCTIVE LEARNING
    # ========================================================

    _add_dynamic(
        "src.rule_learner",
        "rule_learner_solve",
        family="dsl",
        subfamily="induction",
        cost=5,
    )

    # Exact train-validated rule learners.  These were present but disconnected
    # from the production bundle.
    _add_dynamic(
        "src.rule_learner_v2",
        "rule_learner_v2_solve",
        family="dsl",
        subfamily="induction_extended",
        cost=4,
    )

    _add_dynamic(
        "src.reasoning.program_synthesizer",
        "solve_constraint_program_synthesis_task",
        family="dsl",
        subfamily="constraint_program_synthesis",
        cost=5,
    )

    _add_dynamic(
        "src.solvers.structured_color_remap",
        "solve_structured_color_remap",
        family="color_contextual",
        subfamily="color_permutation",
        cost=1,
    )

    _add_dynamic(
        "src.solvers.object_color_rule",
        "solve_object_color_rule_task",
        family="color_contextual",
        subfamily="contextual_color",
        cost=3,
    )

    # ========================================================
    # FILL PATTERNS / PATTERN ENGINE / PIXEL DIFF
    # ========================================================

    _add_dynamic(
        "src.solvers.fill_patterns",
        "solve_fill_patterns_task",
        family="construction",
        subfamily="fill_patterns",
        cost=4,
    )

    _add_dynamic(
        "src.solvers.pattern_engine",
        "solve_pattern_engine_task",
        family="pattern",
        subfamily="pattern_engine",
        cost=4,
    )

    _add_dynamic(
        "src.solvers.pixel_diff_rule",
        "solve_pixel_diff_rule",
        family="shape_preserving",
        subfamily="pixel_diff",
        cost=4,
    )

    # ========================================================
    # OBJECT / CORRESPONDENCE
    # ========================================================
    #
    # Nota:
    # Solo registramos funciones confirmadas como existentes.
    # Si luego agregas las otras funciones al módulo, puedes reactivarlas.
    # ========================================================

    _add_dynamic(
        "src.solvers.object_correspondence",
        "solve_object_translation_task",
        family="correspondence",
        subfamily="object_translation",
        cost=3,
    )

    _add_dynamic(
        "src.solvers.object_correspondence",
        "solve_object_recolor_correspondence_task",
        family="correspondence",
        subfamily="object_recolor_correspondence",
        cost=3,
    )

    # Estas funciones NO existen actualmente según build_solver_bundle:
    #
    # _add_dynamic(
    #     "src.solvers.object_correspondence",
    #     "solve_object_move_recolor_correspondence_task",
    #     family="correspondence",
    #     subfamily="object_move_recolor",
    #     cost=4,
    # )
    #
    # _add_dynamic(
    #     "src.solvers.object_correspondence",
    #     "solve_object_delete_correspondence_task",
    #     family="correspondence",
    #     subfamily="object_delete",
    #     cost=4,
    # )
    #
    # _add_dynamic(
    #     "src.solvers.object_correspondence",
    #     "solve_single_object_selection_task",
    #     family="correspondence",
    #     subfamily="object_select",
    #     cost=3,
    # )

    # object_engine actual puede no tener solve_object_mapping_by_color_task.
    # Dejamos object_relation_solver y program_synthesis como motores objeto.
    #
    # _add_dynamic(
    #     "src.solvers.object_engine",
    #     "solve_object_mapping_by_color_task",
    #     family="object_relation",
    #     subfamily="object_mapping",
    #     cost=4,
    # )

    _add_dynamic(
        "src.solvers.object_relation_solver",
        "solve",
        family="object_relation",
        subfamily="object_relation",
        cost=4,
    )

    _add_dynamic(
        "src.solvers.object_transform",
        "solve_program_synthesis",
        family="object_relation",
        subfamily="program_synthesis",
        cost=5,
    )

    # ========================================================
    # DSL WRAPPERS
    # ========================================================
    #
    # El nuevo ensemble ejecuta DSL explícitamente después de solvers
    # especializados, por lo que NO agregamos wrapper agresivo aquí.
    #
    # Si en algún experimento quieres forzarlo como dynamic adicional,
    # puedes hacerlo bajo flag de config.
    # ========================================================

    if getattr(config, "enable_dsl_dynamic_wrapper", False):
        try:
            from src.dsl.search import solve_dsl_aggressive

            def _dsl_aggressive_wrapper(task):
                import time

                start = time.time()

                try:
                    result = solve_dsl_aggressive(task)

                    if result and time.time() - start < 3.0:
                        return result

                    return None

                except Exception:
                    return None

            _dsl_aggressive_wrapper.__name__ = "solve_dsl_aggressive_wrapped"
            _dsl_aggressive_wrapper.family = "dsl"
            _dsl_aggressive_wrapper.subfamily = "dsl_aggressive"
            _dsl_aggressive_wrapper.mode = "dynamic"
            _dsl_aggressive_wrapper.cost = 6

            dynamic_solvers.append(_dsl_aggressive_wrapper)
            report_lines.append("✅ DSL aggressive wrapper enabled by config")

        except Exception as e:
            report_lines.append(f"⚠️  DSL aggressive wrapper failed: {e}")

    # ========================================================
    # HIDDEN / UNDERCONNECTED ENGINES
    # ========================================================
    # Conectamos herramientas existentes que no estaban participando
    # en el bundle principal. No creamos archivos nuevos.

    # Extra object selectors: static, safe, train-validated by ensemble.
    for _name in [
        "solve_smallest_object",
        "solve_topmost_object",
        "solve_leftmost_object",
        "solve_rightmost_object",
        "solve_bottommost_object",
        "solve_unique_color_object",
        "solve_largest_object_same_canvas",
        "solve_smallest_object_same_canvas",
        "solve_unique_color_object_same_canvas",
        "solve_largest_object_normalized",
        "solve_smallest_object_normalized",
        "solve_second_largest_object",
        "solve_second_smallest_object",
        "solve_largest_object_recolor_1",
        "solve_largest_object_recolor_2",
        "solve_unique_color_object_recolor_1",
        "solve_unique_color_object_recolor_2",
    ]:
        _add_static(
            "src.solvers.object_transform",
            _name,
            family="object_relation",
            subfamily="object_select_extra",
            cost=2,
        )

    # Root object correspondence has additional task-level solvers.
    for _name, _sub in [
        ("solve_object_move_recolor_correspondence_task", "object_move_recolor"),
        ("solve_object_delete_correspondence_task", "object_delete"),
        ("solve_single_object_selection_task", "object_select"),
    ]:
        _add_dynamic(
            "src.object_correspondence",
            _name,
            family="correspondence",
            subfamily=_sub,
            cost=4,
        )

    # DSL solver wrappers already present in repo.
    for _name in [
        "solve_dsl_task",
        "solve_dsl_task_soft",
        "solve_dsl_aggressive_profiled",
    ]:
        _add_dynamic(
            "src.solvers.dsl_solver",
            _name,
            family="dsl",
            subfamily="dsl_solver",
            cost=6,
        )

    # Induction engine already present in repo.
    _add_dynamic(
        "src.induction_engine",
        "induce_and_solve",
        family="dsl",
        subfamily="induction_engine",
        cost=7,
    )


    # ========================================================
    # FINAL CLEANUP
    # ========================================================

    for s in static_solvers:
        try:
            s.mode = "static"
        except Exception:
            pass

    for s in dynamic_solvers:
        try:
            s.mode = "dynamic"
        except Exception:
            pass

        # Backfill family for object modules.
        try:
            if "object" in getattr(s, "__module__", "") and not hasattr(s, "family"):
                s.family = "object_relation"
        except Exception:
            pass

    static_solvers = _dedupe_preserve_order(static_solvers)
    dynamic_solvers = _dedupe_preserve_order(dynamic_solvers)

    report_lines.append(f"📌 Final static unique: {len(static_solvers)}")
    report_lines.append(f"📌 Final dynamic unique: {len(dynamic_solvers)}")

    return {
        "static_solvers": static_solvers,
        "dynamic_solvers": dynamic_solvers,
        "report_lines": report_lines,
    }
