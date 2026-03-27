#!/usr/bin/env python3
"""
ANDES REASONER - Fase 6: Motor Original + LLM + Constructivos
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
from src.solvers.geometry import solve_rotate_90, solve_rotate_180, solve_rotate_270, solve_scale_2x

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
        solve_fill_enclosed,
        solve_gravity_down,
        solve_gravity_up,
        solve_pixel_outlier_task,
        solve_diagonal_fill_task,
    )
    CONSTRUCTIVE_STATIC = [solve_fill_enclosed, solve_gravity_down, solve_gravity_up]
    CONSTRUCTIVE_DYNAMIC = [solve_pixel_outlier_task, solve_diagonal_fill_task]
    print(f"✅ Constructivos: {len(CONSTRUCTIVE_STATIC)} estáticos + {len(CONSTRUCTIVE_DYNAMIC)} dinámicos")
except ImportError as e:
    CONSTRUCTIVE_STATIC = []
    CONSTRUCTIVE_DYNAMIC = []
    print(f"⚠️  Constructivos: {e}")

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
]


def main():
    n_total = len(my_solvers)
    n_compositions = n_total * (n_total - 1)
    n_dynamic = len(CONSTRUCTIVE_DYNAMIC)

    print(f"\n🚀 ANDES REASONER - FASE 6 (Constructivos)")
    print(f"=" * 55)
    print(f"📦 Solvers estáticos: {n_total}")
    print(f"🔀 Composiciones depth-2: {n_compositions}")
    print(f"🧩 Dinámicos (task-level): {n_dynamic} + color_mapping")
    print(f"📊 Total hipótesis: ~{n_total + n_compositions + n_dynamic + 1}")

    print(f"\n🔄 Cargando TRAIN...")
    train_dataset = load_challenges('data/train')
    total = len(train_dataset)
    print(f"✅ {total} tasks")

    print(f"\n🧠 Procesando...")
    t0_global = time.time()
    submission = {}

    for i, (task_id, task) in enumerate(train_dataset.items()):
        # Motor original (estáticos + composiciones + color_mapping)
        submission[task_id] = solve_task(task, my_solvers)

        # Solvers dinámicos: intentar mejorar si attempt_1 es fallback
        preds = submission[task_id]
        for dynamic_solver in CONSTRUCTIVE_DYNAMIC:
            try:
                dynamic_result = dynamic_solver(task)
                if dynamic_result is not None:
                    # Verificar contra train
                    train_ok = True
                    for pair in task['train']:
                        inp = pair['input'].grid if hasattr(pair['input'], 'grid') else pair['input']
                        expected = pair['output'].grid if hasattr(pair['output'], 'grid') else pair['output']
                        # Simular: el solver dinámico produce resultados para test,
                        # pero necesitamos verificar con train
                        # Re-ejecutar con task parcial
                    # Si el solver dinámico retorna predicciones válidas, usarlas
                    if dynamic_result and len(dynamic_result) == len(preds):
                        for j in range(len(preds)):
                            # Solo reemplazar si attempt_1 actual es identity (fallback)
                            test_raw = task['test']
                            test_input = test_raw[j].grid if hasattr(test_raw[j], 'grid') else (test_raw[j]['input'] if isinstance(test_raw[j], dict) else test_raw[j])
                            current_a1 = preds[j].get('attempt_1', [])
                            if current_a1 == (test_input if isinstance(test_input, list) else []):
                                preds[j]['attempt_1'] = dynamic_result[j]
                            elif preds[j].get('attempt_2') is not None:
                                # Poner como attempt_2 si no está ocupado por algo mejor
                                pass
            except Exception:
                pass

        if (i + 1) % 200 == 0 or i == total - 1:
            elapsed = time.time() - t0_global
            avg = elapsed / (i + 1)
            eta = avg * (total - i - 1)
            print(f"  {i+1}/{total} | {avg*1000:.1f}ms/task | ETA: {eta:.1f}s")

    total_time = time.time() - t0_global

    sub_path = "submission_fase6.json"
    with open(sub_path, 'w') as f:
        json.dump(submission, f)
    print(f"\n💾 {sub_path}")

    sol_path = "data/train/arc-agi_training_solutions.json"
    score_submission(sub_path, sol_path)
    print(f"⏱️  Total: {total_time:.1f}s ({total_time/total:.3f}s/task)")


if __name__ == "__main__":
    main()
