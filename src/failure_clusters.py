# src/failure_clusters.py
"""
Fase 9: Failure clustering para diagnóstico de errores.

Objetivo:
- agrupar tareas fallidas por patrón
- detectar dónde conviene invertir esfuerzo
- pasar de desarrollo "ciego" a desarrollo guiado por evidencia

Uso:
    python -m src.failure_clusters
o
    python src/failure_clusters.py
"""

import json
from collections import Counter, defaultdict


def _grid_size(grid):
    return len(grid), len(grid[0]) if grid else (0, 0)


def _pixel_diff(a, b):
    """Cuenta píxeles distintos entre grids del mismo tamaño."""
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        return None
    diff = 0
    total = len(a) * len(a[0])
    for r in range(len(a)):
        for c in range(len(a[0])):
            if a[r][c] != b[r][c]:
                diff += 1
    return diff, total


def _classify_pair(pred, true_out, test_inp=None):
    """
    Clasifica una predicción fallida en una familia básica.
    """
    ph, pw = len(pred), len(pred[0])
    th, tw = len(true_out), len(true_out[0])

    if (ph, pw) != (th, tw):
        if ph * pw < th * tw:
            return "size_too_small"
        elif ph * pw > th * tw:
            return "size_too_large"
        return "size_mismatch"

    diff_info = _pixel_diff(pred, true_out)
    if diff_info is None:
        return "shape_mismatch"

    diff, total = diff_info
    ratio = diff / total if total else 1.0

    if diff == 1:
        return "one_pixel_off"
    if ratio <= 0.05:
        return "near_miss_0_5"
    if ratio <= 0.10:
        return "near_miss_5_10"

    if test_inp is not None and len(test_inp) == len(pred) and len(test_inp[0]) == len(pred[0]):
        same_as_input = pred == test_inp
        if same_as_input:
            return "identity_fallback"

    return "same_size_wrong_content"


def analyze_failures(submission_path: str, solutions_path: str, challenges_path: str = None):
    """
    Analiza submission vs solutions y agrupa fallos.
    """
    with open(submission_path, "r") as f:
        submission = json.load(f)

    with open(solutions_path, "r") as f:
        solutions = json.load(f)

    challenges = None
    if challenges_path:
        with open(challenges_path, "r") as f:
            challenges = json.load(f)

    clusters = Counter()
    task_examples = defaultdict(list)

    total = 0
    correct = 0

    for task_id, true_outputs in solutions.items():
        if task_id not in submission:
            continue

        preds = submission[task_id]
        total += len(true_outputs)

        for i, true_out in enumerate(true_outputs):
            pred_a1 = preds[i].get("attempt_1")
            pred_a2 = preds[i].get("attempt_2")

            if pred_a1 == true_out or pred_a2 == true_out:
                correct += 1
                continue

            pred = pred_a1 if pred_a1 is not None else pred_a2
            if pred is None:
                cluster = "missing_prediction"
            else:
                test_inp = None
                if challenges is not None:
                    test_inp = challenges[task_id]["test"][i]["input"]
                cluster = _classify_pair(pred, true_out, test_inp=test_inp)

            clusters[cluster] += 1
            task_examples[cluster].append(task_id)

    print("\n📊 FAILURE CLUSTERS")
    print("=" * 50)
    print(f"Total outputs:   {total}")
    print(f"Correct:         {correct}")
    print(f"Failed:          {total - correct}")
    print("")

    for cluster, count in clusters.most_common():
        sample_tasks = list(dict.fromkeys(task_examples[cluster]))[:10]
        print(f"{cluster:24s} {count:4d} | examples: {', '.join(sample_tasks)}")

    return clusters, task_examples


if __name__ == "__main__":
    submission_path = "submission_fase9.json"
    solutions_path = "data/train/arc-agi_training_solutions.json"
    challenges_path = "data/train/arc-agi_training_challenges.json"

    analyze_failures(submission_path, solutions_path, challenges_path)