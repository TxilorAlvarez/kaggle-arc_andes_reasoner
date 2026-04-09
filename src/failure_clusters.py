"""
src/failure_clusters.py

Failure clustering para diagnóstico guiado por evidencia.

Objetivos:
- agrupar tareas fallidas por patrón de error
- detectar familias/subfamilias con bajo rendimiento
- leer task_traces.jsonl y alimentar MetaClassifier
- producir reportes útiles para family_router.py / solver_priority.py

Uso:
    python -m src.failure_clusters
o
    python src/failure_clusters.py
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

try:
    from src.meta_classifier import MetaClassifier
except ImportError:
    from meta_classifier import MetaClassifier


def _grid_size(grid: List[List[int]]) -> Tuple[int, int]:
    if not grid or not grid[0]:
        return (0, 0)
    return (len(grid), len(grid[0]))


def _pixel_diff(a: List[List[int]], b: List[List[int]]) -> Optional[Tuple[int, int]]:
    """
    Cuenta píxeles distintos entre grids del mismo tamaño.
    """
    if not a or not b:
        return None

    if len(a) != len(b):
        return None

    if not a[0] or not b[0]:
        return None

    if len(a[0]) != len(b[0]):
        return None

    diff = 0
    total = len(a) * len(a[0])

    for r in range(len(a)):
        for c in range(len(a[0])):
            if a[r][c] != b[r][c]:
                diff += 1

    return diff, total


def _color_set(grid: List[List[int]]) -> set:
    colors = set()
    for row in grid:
        for value in row:
            colors.add(value)
    return colors


def _classify_pair(
    pred: List[List[int]],
    true_out: List[List[int]],
    test_inp: Optional[List[List[int]]] = None,
) -> str:
    """
    Clasifica una predicción fallida en una familia básica de error.
    """
    ph, pw = _grid_size(pred)
    th, tw = _grid_size(true_out)

    if (ph, pw) != (th, tw):
        pred_area = ph * pw
        true_area = th * tw

        if pred_area < true_area:
            return "size_too_small"
        if pred_area > true_area:
            return "size_too_large"
        return "shape_mismatch"

    diff_info = _pixel_diff(pred, true_out)
    if diff_info is None:
        return "shape_mismatch"

    diff, total = diff_info
    ratio = diff / total if total else 1.0

    if diff == 0:
        return "exact_match_unexpected"
    if diff == 1:
        return "one_pixel_off"
    if ratio <= 0.05:
        return "near_miss_0_5"
    if ratio <= 0.10:
        return "near_miss_5_10"
    if ratio <= 0.25:
        return "near_miss_10_25"

    if test_inp is not None:
        if _grid_size(test_inp) == _grid_size(pred) and pred == test_inp:
            return "identity_fallback"

    pred_colors = _color_set(pred)
    true_colors = _color_set(true_out)

    if pred_colors != true_colors:
        if pred_colors.issubset(true_colors) or true_colors.issubset(pred_colors):
            return "palette_partial_mismatch"
        return "palette_mismatch"

    return "same_size_wrong_content"


def _safe_load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return records

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return records


def _trace_implied_success(record: Dict[str, Any]) -> bool:
    """
    En tus traces actuales 'success' significa ejecución sin error,
    no éxito real de resolución.

    Mejor heurística actual:
    - hay best_solver_name
    - best_type no es fallback
    """
    notes = record.get("notes", {}) or {}
    best_solver_name = notes.get("best_solver_name")
    best_type = notes.get("best_type")
    return bool(best_solver_name and best_type != "fallback")


def analyze_failures(
    submission_path: str,
    solutions_path: str,
    challenges_path: Optional[str] = None,
) -> Tuple[Counter, Dict[str, List[str]], Dict[str, Any]]:
    """
    Analiza submission vs solutions y agrupa fallos.
    Además devuelve un resumen estructurado.
    """
    submission = _safe_load_json(submission_path)
    solutions = _safe_load_json(solutions_path)
    challenges = _safe_load_json(challenges_path) if challenges_path else None

    clusters: Counter = Counter()
    task_examples: Dict[str, List[str]] = defaultdict(list)
    family_cluster_counts: Dict[str, Counter] = defaultdict(Counter)

    total = 0
    correct = 0
    missing_tasks = 0

    for task_id, true_outputs in solutions.items():
        if task_id not in submission:
            missing_tasks += 1
            total += len(true_outputs)
            for _ in true_outputs:
                clusters["missing_task_submission"] += 1
                task_examples["missing_task_submission"].append(task_id)
            continue

        preds = submission[task_id]
        total += len(true_outputs)

        for i, true_out in enumerate(true_outputs):
            if i >= len(preds):
                cluster = "missing_prediction"
                clusters[cluster] += 1
                task_examples[cluster].append(task_id)
                continue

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
                    try:
                        test_inp = challenges[task_id]["test"][i]["input"]
                    except Exception:
                        test_inp = None
                cluster = _classify_pair(pred, true_out, test_inp=test_inp)

            clusters[cluster] += 1
            task_examples[cluster].append(task_id)

    summary = {
        "total_outputs": total,
        "correct": correct,
        "failed": total - correct,
        "accuracy": (correct / total) if total else 0.0,
        "missing_tasks": missing_tasks,
        "clusters": dict(clusters),
    }

    print("\n📊 FAILURE CLUSTERS")
    print("=" * 60)
    print(f"Total outputs:   {total}")
    print(f"Correct:         {correct}")
    print(f"Failed:          {total - correct}")
    print(f"Accuracy:        {summary['accuracy']:.4%}")
    print(f"Missing tasks:   {missing_tasks}")
    print("")

    for cluster, count in clusters.most_common():
        sample_tasks = list(dict.fromkeys(task_examples[cluster]))[:10]
        print(f"{cluster:28s} {count:4d} | examples: {', '.join(sample_tasks)}")

    return clusters, task_examples, summary


def analyze_traces(
    traces_path: str,
    meta_classifier: Optional[MetaClassifier] = None,
) -> Dict[str, Any]:
    """
    Analiza task_traces.jsonl:
    - cuenta familias / subfamilias
    - identifica familias que viven en fallback
    - actualiza MetaClassifier con señales observadas
    """
    records = _load_jsonl(traces_path)

    family_counts: Counter = Counter()
    subfamily_counts: Counter = Counter()
    tier_counts: Counter = Counter()
    fallback_family_counts: Counter = Counter()
    nonfallback_family_counts: Counter = Counter()
    best_solver_counts: Counter = Counter()
    family_best_solvers: Dict[str, Counter] = defaultdict(Counter)
    elapsed_by_family: Dict[str, List[float]] = defaultdict(list)

    for record in records:
        family = record.get("selected_family") or "unknown"
        subfamily = record.get("selected_subfamily") or "unknown"
        tier = record.get("tier_used") or "unknown"
        elapsed_ms = float(record.get("elapsed_ms", 0.0) or 0.0)

        notes = record.get("notes", {}) or {}
        best_solver_name = notes.get("best_solver_name")
        best_type = notes.get("best_type")

        family_counts[family] += 1
        subfamily_counts[subfamily] += 1
        tier_counts[tier] += 1
        elapsed_by_family[family].append(elapsed_ms)

        if best_solver_name:
            best_solver_counts[best_solver_name] += 1
            family_best_solvers[family][best_solver_name] += 1

        if best_type == "fallback" or tier == "tier_1_fallback":
            fallback_family_counts[family] += 1
        else:
            nonfallback_family_counts[family] += 1

        if meta_classifier is not None:
            meta_classifier.update_from_trace_record(record)

    family_report: Dict[str, Dict[str, Any]] = {}
    for family, count in family_counts.items():
        fallback_count = fallback_family_counts.get(family, 0)
        success_like_count = nonfallback_family_counts.get(family, 0)
        elapsed_values = elapsed_by_family.get(family, [])
        avg_elapsed = sum(elapsed_values) / len(elapsed_values) if elapsed_values else 0.0

        family_report[family] = {
            "count": count,
            "fallback_count": fallback_count,
            "nonfallback_count": success_like_count,
            "fallback_ratio": (fallback_count / count) if count else 0.0,
            "avg_elapsed_ms": avg_elapsed,
            "top_solvers": family_best_solvers[family].most_common(5),
        }

    report = {
        "n_records": len(records),
        "family_counts": dict(family_counts),
        "subfamily_counts": dict(subfamily_counts),
        "tier_counts": dict(tier_counts),
        "fallback_family_counts": dict(fallback_family_counts),
        "nonfallback_family_counts": dict(nonfallback_family_counts),
        "best_solver_counts": dict(best_solver_counts),
        "family_report": family_report,
    }

    print("\n🧠 TRACE / ROUTING ANALYSIS")
    print("=" * 60)
    print(f"Records: {len(records)}")
    print(f"Tiers:   {dict(tier_counts)}")
    print("")

    print("Top families by volume:")
    for family, count in family_counts.most_common(10):
        fallback_ratio = family_report[family]["fallback_ratio"]
        avg_elapsed = family_report[family]["avg_elapsed_ms"]
        print(
            f"  - {family:24s} count={count:4d} "
            f"fallback_ratio={fallback_ratio:6.2%} avg_ms={avg_elapsed:8.1f}"
        )

    print("\nTop subfamilies by volume:")
    for subfamily, count in subfamily_counts.most_common(10):
        print(f"  - {subfamily:28s} {count:4d}")

    print("\nTop best_solvers observed:")
    for solver_name, count in best_solver_counts.most_common(10):
        print(f"  - {solver_name:40s} {count:4d}")

    print("\nFamilies most dependent on fallback:")
    fallback_sorted = sorted(
        family_report.items(),
        key=lambda kv: (kv[1]["fallback_ratio"], kv[1]["count"]),
        reverse=True,
    )
    for family, info in fallback_sorted[:10]:
        print(
            f"  - {family:24s} "
            f"fallback_ratio={info['fallback_ratio']:.2%} "
            f"count={info['count']}"
        )

    return report


def build_router_signals(trace_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Genera señales simplificadas para family_router.py / solver_priority.py.

    Idea:
    - penalizar familias con fallback_ratio alto
    - premiar familias con solvers reales observados
    """
    router_signals: Dict[str, Any] = {}

    family_report = trace_report.get("family_report", {})
    for family, info in family_report.items():
        fallback_ratio = info.get("fallback_ratio", 1.0)
        count = info.get("count", 0)
        top_solvers = info.get("top_solvers", [])

        confidence = max(0.0, 1.0 - fallback_ratio)

        if count < 5:
            confidence *= 0.75

        if not top_solvers:
            confidence *= 0.7

        router_signals[family] = {
            "priority_weight": round(confidence, 4),
            "fallback_ratio": round(fallback_ratio, 4),
            "count": count,
            "top_solvers": top_solvers,
        }

    return router_signals


def save_report(report: Dict[str, Any], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def main() -> None:
    submission_path = "submission_fase12.json"
    solutions_path = "data/train/arc-agi_training_solutions.json"
    challenges_path = "data/train/arc-agi_training_challenges.json"
    traces_path = "src/artifacts/task_traces.jsonl"

    meta = MetaClassifier()

    print("\n[1/3] Analizando submission vs ground truth...")
    clusters, task_examples, summary = analyze_failures(
        submission_path=submission_path,
        solutions_path=solutions_path,
        challenges_path=challenges_path,
    )

    print("\n[2/3] Analizando traces y alimentando meta-classifier...")
    trace_report = analyze_traces(
        traces_path=traces_path,
        meta_classifier=meta,
    )

    print("\n[3/3] Construyendo señales para router/prioridad...")
    router_signals = build_router_signals(trace_report)

    final_report = {
        "failure_summary": summary,
        "failure_clusters": dict(clusters),
        "failure_examples": {
            k: list(dict.fromkeys(v))[:20]
            for k, v in task_examples.items()
        },
        "trace_report": trace_report,
        "meta_classifier_summary": meta.summarize_family_performance(),
        "router_signals": router_signals,
    }

    output_path = "artifacts/failure_cluster_report.json"
    save_report(final_report, output_path)

    router_signals_path = "artifacts/router_signals.json"
    save_report(router_signals, router_signals_path)

    print("\n✅ Report saved:")
    print(f"  - {output_path}")
    print(f"  - {router_signals_path}")


if __name__ == "__main__":
    main()