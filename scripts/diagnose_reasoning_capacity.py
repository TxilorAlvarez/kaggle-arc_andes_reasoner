import json
import os
import sys
from typing import Dict, Any

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.ensemble import solve_task


def main() -> None:
    dataset_path = "data/arc-prize-2026/arc-agi_test_challenges.json"
    if not os.path.exists(dataset_path):
        print("Dataset no encontrado")
        return

    with open(dataset_path, "r", encoding="utf-8") as fh:
        dataset = json.load(fh)

    counters = {"invoked": 0, "hypotheses": 0, "reasoning_selected": 0}
    for task_id, task in list(dataset.items())[:20]:
        result = solve_task(task, [], [], {}, use_routing=False, return_meta=True)
        if isinstance(result, tuple):
            _, meta = result
            if meta.get("reasoning_engine_used"):
                counters["invoked"] += 1
                counters["hypotheses"] += int(meta.get("reasoning_engine_hypothesis_count", 0))
                if meta.get("best_type") == "reasoning":
                    counters["reasoning_selected"] += 1

    print(json.dumps(counters, indent=2))


if __name__ == "__main__":
    main()
