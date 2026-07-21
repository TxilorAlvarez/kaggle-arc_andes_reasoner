import json
import os
import sys
from typing import Dict, Any, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.ensemble import solve_task


def load_task_ids(path: str) -> List[str]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict):
        return [str(k) for k in data.keys()]
    return []


def main() -> None:
    task_ids = load_task_ids("artifacts/fallback_tasks.json")
    if not task_ids:
        print("No se encontraron tareas de fallback en artifacts/fallback_tasks.json")
        return

    print(f"Auditoría de reasoning sobre {len(task_ids)} tareas")

    from src.io import load_json

    dataset = load_json("data/arc-prize-2026/evaluation/public_test/challenges.json")
    if not isinstance(dataset, dict):
        print("No se pudo cargar el dataset")
        return

    improved = 0
    for task_id in task_ids:
        if task_id not in dataset:
            continue
        task = dataset[task_id]
        result, meta = solve_task(task, [], [], {}, use_routing=False, return_meta=True)
        if not isinstance(result, list):
            continue
        if meta.get("best_type") != "fallback_identity":
            improved += 1

    print(f"Tareas que dejaron de caer en fallback_identity: {improved}")


if __name__ == "__main__":
    main()
