import sys
import matplotlib.pyplot as plt  # Para viz
sys.path.insert(0, 'src')

from src.io import load_challenges
from src.viz import plot_task
from src.submission import generate_submission

print("🔄 Cargando TRAIN (para viz/dev)...")
train_dataset = load_challenges('data/train')

if not train_dataset:
    print("❌ Fix data/train/arc-agi_training_challenges.json")
    sys.exit(1)

# Viz primer task TRAIN
task_id = next(iter(train_dataset))
print(f"📊 Visualizando TRAIN task: {task_id}")
plot_task(train_dataset[task_id], task_id)

print("\n🔄 Cargando PUBLIC_TEST (para submission)...")
test_dataset = load_challenges('data/public_test')
generate_submission(test_dataset, "submission.json")
print("✅ submission.json listo! (100 tasks típicos)")