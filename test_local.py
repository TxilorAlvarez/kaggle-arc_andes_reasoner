import sys
import json
sys.path.insert(0, 'src')

from src.io import load_challenges
from src.ensemble import solve_task
from src.solvers.identity import identity_solver
from src.solvers.crop import solve_crop
from src.solvers.symmetry import solve_mirror_h, solve_mirror_v

# --- NUEVOS IMPORTS ---
from src.solvers.object_transform import solve_largest_object
from src.solvers.tiling import solve_tile_2x2, solve_tile_3x3
from src.scorers import score_submission

print("🚀 INICIANDO ANDES REASONER - FASE 2.5 (Nuevas Primitivas)")

print("🔄 Cargando TRAIN...")
train_dataset = load_challenges('data/train')

# --- BATERÍA DE HIPÓTESIS AMPLIADA ---
my_solvers = [
    identity_solver,
    solve_crop,
    solve_mirror_h,
    solve_mirror_v,
    solve_largest_object, # Nuevo
    solve_tile_2x2,       # Nuevo
    solve_tile_3x3        # Nuevo
]

print("🧠 Pensando y resolviendo tareas (probando 7 hipótesis por tarea)...")
submission = {}
for task_id, task in train_dataset.items():
    preds = solve_task(task, my_solvers)
    
    task_preds = []
    for p in preds:
        task_preds.append({
            "attempt_1": p,
            "attempt_2": [[0]*len(row) for row in p]
        })
    submission[task_id] = task_preds

sub_path = "local_submission.json"
with open(sub_path, 'w') as f:
    json.dump(submission, f)

sol_path = "data/train/arc-agi_training_solutions.json"
score_submission(sub_path, sol_path)