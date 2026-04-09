import json
from typing import Dict, List, Any

from src.grid_ops import grid_to_list


def _extract_test_input(test_item: Any):
    """
    Soporta:
    - {"input": Grid}
    - Grid directo
    """
    if isinstance(test_item, dict):
        return test_item.get("input")
    return test_item


def _black_grid_like(grid_list: List[List[int]]) -> List[List[int]]:
    if not grid_list:
        return [[0]]
    h = len(grid_list)
    w = len(grid_list[0]) if grid_list[0] else 0
    if h == 0 or w == 0:
        return [[0]]
    return [[0] * w for _ in range(h)]


def predict_task(task: dict, task_id: str) -> List[Dict[str, List[List[int]]]]:
    """
    Baseline simple:
    - attempt_1 = identidad
    - attempt_2 = grilla negra del mismo tamaño
    """
    predictions = []

    for test_item in task.get("test", []):
        test_input = _extract_test_input(test_item)
        grid_list = grid_to_list(test_input)

        if not grid_list:
            pred1 = [[0]]
            pred2 = [[0]]
        else:
            pred1 = [row[:] for row in grid_list]
            pred2 = _black_grid_like(grid_list)

        predictions.append({
            "attempt_1": pred1,
            "attempt_2": pred2,
        })

    return predictions


def generate_submission(dataset: Dict[str, dict], output_path: str = "submission.json"):
    submission = {}

    for task_id, task in dataset.items():
        submission[task_id] = predict_task(task, task_id)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2, ensure_ascii=False)

    print(f"✅ submission generado: {len(submission)} tasks -> {output_path}")