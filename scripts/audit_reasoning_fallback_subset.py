import json
import os
import sys
from typing import List, Dict, Any

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.ensemble import solve_task


def load_dataset(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    dataset_path = "data/arc-prize-2026/arc-agi_test_challenges.json"
    if not os.path.exists(dataset_path):
        print("Dataset no encontrado:", dataset_path)
        return

    dataset = load_dataset(dataset_path)
    if not isinstance(dataset, dict):
        print("Formato de dataset no soportado")
        return

    changed = 0
    attempted = 0
    for task_id, task in list(dataset.items())[:50]:
        attempted += 1
        result = solve_task(task, [], [], {}, use_routing=False, return_meta=True)
        if isinstance(result, tuple):
            _, meta = result
            if meta.get("reasoning_engine_used"):
                changed += 1

    print("attempted:", attempted)
    print("reasoning_invocations:", changed)


if __name__ == "__main__":
    main()
