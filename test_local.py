#!/usr/bin/env python3
"""
ANDES REASONER - Fase 5.3: Motor Original + Nuevos Solvers
Filosofía: NUNCA quitar, solo AGREGAR.

Motor base: ensemble.py (composición depth-2 + color mapping) → 18/1076
Nuevos: LLM solvers + constructivos → ??/1076
"""
import sys
import json
import time
sys.path.insert(0, 'src')

from src.io import load_challenges
from src.ensemble import solve_task
from src.scorers import score_submission

# ============== SOLVERS ORIGINALES (11 que daban 18/1076) ==============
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
    print("✅ LLM solvers cargados: alternating_tile, self_tiling")
except ImportError as e:
    LLM_SOLVERS = []
    print(f"⚠️  LLM solvers no disponibles: {e}")

# ============== SOLVERS CONSTRUCTIVOS (Fase 6) ==============
try:
    from src.solvers.construction import solve_fill_enclosed, solve_largest_as_frame
    CONSTRUCTIVE_SOLVERS = [solve_fill_enclosed, solve_largest_as_frame]
    print("✅ Constructivos cargados: fill_enclosed, largest_as_frame")
except ImportError:
    CONSTRUCTIVE_SOLVERS = []
    print("⚠️  Constructivos no disponibles (construction.py no existe aún)")

# ============== ENSAMBLAJE ADITIVO ==============
# Regla de oro: los originales SIEMPRE van primero
my_solvers = [
    # --- Base original (NUNCA tocar) ---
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
    # --- LLM (Fase 5 - agregar sin quitar) ---
    *LLM_SOLVERS,
    # --- Constructivos (Fase 6 - agregar sin quitar) ---
    *CONSTRUCTIVE_SOLVERS,
    # --- Futuros solvers van aquí ---
    # *FASE_7_SOLVERS,
]

# ============== EJECUCIÓN ==============
def main():
    n_base = 11
    n_llm = len(LLM_SOLVERS)
    n_const = len(CONSTRUCTIVE_SOLVERS)
    n_total = len(my_solvers)
    n_compositions = n_total * (n_total - 1)  # depth-2

    print(f"\n🚀 ANDES REASONER - FASE 5.3 (Aditivo)")
    print(f"=" * 55)
    print(f"📦 Solvers: {n_base} base + {n_llm} LLM + {n_const} constructivos = {n_total}")
    print(f"🔀 Hipótesis: {n_total} depth-1 + {n_compositions} depth-2 + color_mapping")
    print(f"📊 Total hipótesis por tarea: ~{n_total + n_compositions + 1}")

    print(f"\n🔄 Cargando TRAIN...")
    train_dataset = load_challenges('data/train')
    total = len(train_dataset)
    print(f"✅ {total} tasks cargados")

    print(f"\n🧠 Procesando...")
    t0 = time.time()
    submission = {}

    for i, (task_id, task) in enumerate(train_dataset.items()):
        submission[task_id] = solve_task(task, my_solvers)

        if (i + 1) % 200 == 0 or i == total - 1:
            elapsed = time.time() - t0
            avg_ms = (elapsed / (i + 1)) * 1000
            eta = (elapsed / (i + 1)) * (total - i - 1)
            print(f"  {i+1}/{total} | {avg_ms:.1f}ms/task | ETA: {eta:.1f}s")

    total_time = time.time() - t0

    # Guardar
    sub_path = "submission_fase53.json"
    with open(sub_path, 'w') as f:
        json.dump(submission, f)
    print(f"\n💾 {sub_path}")

    # Evaluar
    sol_path = "data/train/arc-agi_training_solutions.json"
    score_submission(sub_path, sol_path)
    print(f"⏱️  Total: {total_time:.1f}s ({total_time/total:.3f}s/task)")


if __name__ == "__main__":
    main()
