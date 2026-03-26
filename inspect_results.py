import json
import sys
sys.path.insert(0, 'src')
from src.viz import plot_task
from src.io import load_challenges

def load_json(path):
    with open(path, 'r') as f: return json.load(f)

print("🔍 BUSCANDO LOS TRIUNFOS DEL ANDES REASONER...")
sub = load_json("local_submission.json")
sol = load_json("data/train/arc-agi_training_solutions.json")

aciertos = []

for task_id, truths in sol.items():
    if task_id not in sub: continue
    preds = sub[task_id]
    
    # Comprobamos si attempt_1 o attempt_2 acertaron
    for i, truth in enumerate(truths):
        if preds[i].get('attempt_1') == truth or preds[i].get('attempt_2') == truth:
            if task_id not in aciertos:
                aciertos.append(task_id)

print(f"\n✅ La IA resolvió perfectamente estas {len(aciertos)} tareas:")
print(", ".join(aciertos))

# Visualizar la primera tarea que logró resolver
if aciertos:
    task_id_to_show = aciertos[0]
    print(f"\n📊 Abriendo visualización de la tarea resuelta: {task_id_to_show}")
    train_dataset = load_challenges('data/train')
    plot_task(train_dataset[task_id_to_show], f"¡RESUELTA POR LA IA! - {task_id_to_show}")