import sys
import json
sys.path.insert(0, 'src')

from src.io import load_challenges
from src.ensemble import solve_task
from src.solvers.identity import identity_solver
from src.solvers.crop import solve_crop
from src.solvers.symmetry import solve_mirror_h, solve_mirror_v
from src.scorers import score_submission

print("🚀 INICIANDO ANDES REASONER - FASE 2")

# 1. Cargamos el Set de Entrenamiento
print("🔄 Cargando TRAIN...")
train_dataset = load_challenges('data/train')

# 2. Definimos nuestra "Batería" de solvers (Hipótesis)
my_solvers = [
    identity_solver,
    solve_crop,
    solve_mirror_h,
    solve_mirror_v
]

# 3. Resolvemos todas las tareas de TRAIN
print("🧠 Pensando y resolviendo tareas...")
submission = {}
for task_id, task in train_dataset.items():
    preds = solve_task(task, my_solvers)
    
    task_preds = []
    for p in preds:
        # attempt_1 es la predicción de nuestro ensemble
        # attempt_2 es todo negro por si acaso (fallback)
        task_preds.append({
            "attempt_1": p,
            "attempt_2": [[0]*len(row) for row in p]
        })
    submission[task_id] = task_preds

# 4. Guardamos y Evaluamos localmente!
sub_path = "local_submission.json"
with open(sub_path, 'w') as f:
    json.dump(submission, f)

sol_path = "data/train/arc-agi_training_solutions.json"
score_submission(sub_path, sol_path)