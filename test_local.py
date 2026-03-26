import sys
import json
sys.path.insert(0, 'src')

from src.io import load_challenges
from src.ensemble import solve_task
from src.solvers.identity import identity_solver
from src.solvers.crop import solve_crop
from src.solvers.symmetry import solve_mirror_h, solve_mirror_v
from src.solvers.object_transform import solve_largest_object
from src.solvers.tiling import solve_tile_2x2, solve_tile_3x3

# --- NUEVOS IMPORTS GEOMÉTRICOS ---
from src.solvers.geometry import solve_rotate_90, solve_rotate_180, solve_rotate_270, solve_scale_2x
from src.scorers import score_submission

print("🚀 INICIANDO ANDES REASONER - FASE 4 (Expansión Espacial)")

print("🔄 Cargando TRAIN...")
train_dataset = load_challenges('data/train')

# Batería de Hipótesis Base (Ahora con 11 hipótesis)
my_solvers = [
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
    solve_scale_2x
]

print("🧠 Formulando y rankeando hipótesis (probando 11 primitivas + reglas de color)...")
submission = {}
for task_id, task in train_dataset.items():
    submission[task_id] = solve_task(task, my_solvers)

sub_path = "local_submission.json"
with open(sub_path, 'w') as f:
    json.dump(submission, f)

sol_path = "data/train/arc-agi_training_solutions.json"
score_submission(sub_path, sol_path)