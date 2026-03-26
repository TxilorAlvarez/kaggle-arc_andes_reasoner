import json
from typing import Dict, List
from src.io import Grid
from src.grid_ops import grid_to_list

def predict_task(task: dict, task_id: str) -> List[Dict[str, List[List[int]]]]:
    predictions = []
    for test_input in task['test']:
        grid_list = grid_to_list(test_input)
        pred1 = [row[:] for row in grid_list]  # identity
        pred2 = [[0] * len(row) for row in grid_list]  # black
        predictions.append({"attempt_1": pred1, "attempt_2": pred2})
    return predictions

def generate_submission(dataset: Dict[str, dict], output_path: str = "submission.json"):
    submission = {}
    for task_id, task in dataset.items():
        submission[task_id] = predict_task(task, task_id)
    
    with open(output_path, 'w') as f:
        json.dump(submission, f, indent=2)
    print(f"✅ submission.json generado: {len(submission)} tasks")