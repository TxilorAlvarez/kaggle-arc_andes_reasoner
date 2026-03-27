#!/usr/bin/env python3
"""
ANDES REASONER - Fase 9: Object-Centric Selection + Patterns + Overlay + Connect
Filosofía: NUNCA quitar, solo AGREGAR.
"""
import sys
import json
import time
sys.path.insert(0, 'src')

from src.io import load_challenges
from src.ensemble import solve_task
from src.scorers import score_submission

# ============== SOLVERS BASE (11 originales) ==============
from src.solvers.identity import identity_solver
from src.solvers.crop import solve_crop
from src.solvers.symmetry import solve_mirror_h, solve_mirror_v
from src.solvers.object_transform import solve_largest_object
from src.solvers.tiling import solve_tile_2x2, solve_tile_3x3
from src.solvers.geometry import (
    solve_rotate_90, solve_rotate_180, solve_rotate_270,
    solve_scale_2x, solve_transpose,
)

# ============== SOLVERS LLM (Fase 5) ==============
try:
    from src.solvers.llm_generated import solve_alternating_tile, solve_self_tiling
    LLM_SOLVERS = [solve_alternating_tile, solve_self_tiling]
    print("✅ LLM solvers: 2")
except ImportError as e:
    LLM_SOLVERS = []
    print(f"⚠️  LLM: {e}")

# ============== SOLVERS CONSTRUCTIVOS (Fase 6) ==============
try:
    from src.solvers.construction import (
        solve_fill_enclosed, solve_gravity_down, solve_gravity_up,
        solve_pixel_outlier_task, solve_diagonal_fill_task,
    )
    CONSTRUCTIVE_STATIC = [solve_fill_enclosed, solve_gravity_down, solve_gravity_up]
    CONSTRUCTIVE_DYNAMIC = [solve_pixel_outlier_task, solve_diagonal_fill_task]
    print(f"✅ Constructivos: {len(CONSTRUCTIVE_STATIC)} estáticos + {len(CONSTRUCTIVE_DYNAMIC)} dinámicos")
except ImportError as e:
    CONSTRUCTIVE_STATIC = []
    CONSTRUCTIVE_DYNAMIC = []
    print(f"⚠️  Constructivos: {e}")

# ============== DINÁMICOS GEOMETRY (Fase 7) ==============
try:
    from src.solvers.geometry import (
        solve_scale_dynamic_task, solve_downscale_task, solve_extract_subgrid_task,
    )
    GEOMETRY_DYNAMIC = [solve_scale_dynamic_task, solve_downscale_task, solve_extract_subgrid_task]
    print(f"✅ Geometry dinámicos: {len(GEOMETRY_DYNAMIC)}")
except ImportError as e:
    GEOMETRY_DYNAMIC = []
    print(f"⚠️  Geometry dinámicos: {e}")

# ============== DINÁMICOS COLOR (Fase 7) ==============
try:
    from src.solvers.color_rules import solve_color_permutation_task
    COLOR_DYNAMIC = [solve_color_permutation_task]
    print(f"✅ Color dinámicos: {len(COLOR_DYNAMIC)}")
except (ImportError, AttributeError) as e:
    COLOR_DYNAMIC = []
    print(f"⚠️  Color dinámicos: {e}")

# ============== PATTERNS (Fase 8) ==============
try:
    from src.solvers.patterns import (
        # Estáticos
        solve_border, solve_inner, solve_denoise,
        solve_remove_empty_rows_cols, solve_replace_minority,
        solve_gravity_left, solve_gravity_right,
        # Dinámicos
        solve_overlay_and_task, solve_overlay_or_task, solve_overlay_xor_task,
        solve_majority_panels_task,
        solve_connect_horizontal_task, solve_connect_vertical_task,
        solve_swap_two_colors_task,
        solve_repeat_input_pattern_task,
    )
    PATTERN_STATIC = [
        solve_border, solve_inner, solve_denoise,
        solve_remove_empty_rows_cols, solve_replace_minority,
        solve_gravity_left, solve_gravity_right,
    ]
    PATTERN_DYNAMIC = [
        solve_overlay_and_task, solve_overlay_or_task, solve_overlay_xor_task,
        solve_majority_panels_task,
        solve_connect_horizontal_task, solve_connect_vertical_task,
        solve_swap_two_colors_task,
        solve_repeat_input_pattern_task,
    ]
    print(f"✅ Patterns: {len(PATTERN_STATIC)} estáticos + {len(PATTERN_DYNAMIC)} dinámicos")
except ImportError as e:
    PATTERN_STATIC = []
    PATTERN_DYNAMIC = []
    print(f"⚠️  Patterns: {e}")

# ============== OBJECT SELECTION (Fase 9) ==============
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
    OBJECT_STATIC = [
        solve_smallest_object,
        solve_topmost_object,
        solve_bottommost_object,
        solve_leftmost_object,
        solve_rightmost_object,
        solve_unique_color_object,
        solve_object_touching_border,
        solve_object_not_touching_border,
    ]
    print(f"✅ Object-centric: {len(OBJECT_STATIC)} estáticos")
except ImportError as e:
    OBJECT_STATIC = []
    print(f"⚠️  Object-centric: {e}")

# ============== TODOS LOS DINÁMICOS ==============
ALL_DYNAMIC = CONSTRUCTIVE_DYNAMIC + GEOMETRY_DYNAMIC + COLOR_DYNAMIC + PATTERN_DYNAMIC

# ============== ENSAMBLAJE ADITIVO ==============
my_solvers = [
    # Base original (NUNCA tocar)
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
    # LLM (Fase 5)
    *LLM_SOLVERS,
    # Constructivos estáticos (Fase 6)
    *CONSTRUCTIVE_STATIC,
    # Geometry estáticos (Fase 7)
    solve_transpose,
    # Patterns estáticos (Fase 8)
    *PATTERN_STATIC,
    # Object-centric estáticos (Fase 9)
    *OBJECT_STATIC,
]


# ============== HELPERS PARA DINÁMICOS ==============

def _get_test_input_raw(task, idx):
    """Extrae input como list-of-lists del test[idx]."""
    entry = task['test'][idx]
    if isinstance(entry, dict):
        inp = entry['input']
    else:
        inp = entry
    return inp.grid if hasattr(inp, 'grid') else inp


def _is_fallback(pred, test_input_raw):
    """Detecta si predicción es fallback (identity o zeros)."""
    if pred is None:
        return True
    if pred == test_input_raw:
        return True
    try:
        if all(all(v == 0 for v in row) for row in pred):
            return True
    except (TypeError, AttributeError):
        pass
    return False


# ============== MAIN ==============

def main():
    n_static = len(my_solvers)
    n_compositions = n_static * (n_static - 1)
    n_dynamic = len(ALL_DYNAMIC)

    print(f"\n🚀 ANDES REASONER - FASE 9 (Object-Centric + Patterns)")
    print("=" * 60)
    print(f"📦 Solvers estáticos: {n_static}")
    print(f"🔀 Composiciones depth-2: {n_compositions}")
    print(f"🧩 Dinámicos (task-level): {n_dynamic} + color_mapping")
    print(f"📊 Total hipótesis: ~{n_static + n_compositions + n_dynamic + 1}")

    print("\n🔄 Cargando TRAIN...")
    train_dataset = load_challenges('data/train')
    total = len(train_dataset)
    print(f"✅ {total} tasks")

    print("\n🧠 Procesando...")
    t0 = time.time()
    submission = {}

    for i, (task_id, task) in enumerate(train_dataset.items()):
        # 1. Motor principal: estáticos + composiciones + color_mapping
        preds = solve_task(task, my_solvers)

        # 2. Dinámicos: mejorar predicciones que son fallback
        n_test = len(task['test'])
        for dynamic_solver in ALL_DYNAMIC:
            try:
                result = dynamic_solver(task)
                if result is None or len(result) < n_test:
                    continue

                for j in range(n_test):
                    if result[j] is None:
                        continue

                    test_raw = _get_test_input_raw(task, j)
                    a1 = preds[j].get('attempt_1')
                    a2 = preds[j].get('attempt_2')

                    if _is_fallback(a1, test_raw):
                        preds[j]['attempt_1'] = result[j]
                    elif _is_fallback(a2, test_raw):
                        preds[j]['attempt_2'] = result[j]
            except Exception:
                pass

        submission[task_id] = preds

        if (i + 1) % 200 == 0 or i == total - 1:
            elapsed = time.time() - t0
            avg = elapsed / (i + 1)
            eta = avg * (total - i - 1)
            print(f"  {i+1}/{total} | {avg*1000:.1f}ms/task | ETA: {eta:.1f}s")

    total_time = time.time() - t0

    sub_path = "submission_fase9.json"
    with open(sub_path, 'w') as f:
        json.dump(submission, f)
    print(f"\n💾 {sub_path}")

    sol_path = "data/train/arc-agi_training_solutions.json"
    score_submission(sub_path, sol_path)
    print(f"⏱️  Total: {total_time:.1f}s ({total_time/total:.3f}s/task)")


if __name__ == "__main__":
    main()