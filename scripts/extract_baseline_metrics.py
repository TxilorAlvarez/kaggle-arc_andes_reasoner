#!/usr/bin/env python3
"""
Extract baseline metrics from test_local.py output.

Parsea el output de test_local.py y extrae:
- Score
- Fallback count
- Solved count (non-fallback)
- Runtime
- Type distribution
"""

import re
import sys
from pathlib import Path


def extract_metrics_from_file(filepath: str) -> dict:
    """Extract metrics from test_local.py output file."""
    
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    
    metrics = {
        "runtime": None,
        "per_task_time": None,
        "success_count": None,
        "error_count": None,
        "routing_used_count": None,
        "fallback_count": None,
        "real_solutions": None,
        "total_tasks": None,
        "type_distribution": {},
    }
    
    # Parse Runtime
    match = re.search(r"Runtime: ([\d.]+)s", content)
    if match:
        metrics["runtime"] = float(match.group(1))
    
    # Parse Per task
    match = re.search(r"Per task: ([\d.]+)s", content)
    if match:
        metrics["per_task_time"] = float(match.group(1))
    
    # Parse Success
    match = re.search(r"Success: (\d+)/(\d+)", content)
    if match:
        metrics["success_count"] = int(match.group(1))
        metrics["total_tasks"] = int(match.group(2))
    
    # Parse Errors
    match = re.search(r"Errors: (\d+)", content)
    if match:
        metrics["error_count"] = int(match.group(1))
    
    # Parse Routing used
    match = re.search(r"Routing used: (\d+)/", content)
    if match:
        metrics["routing_used_count"] = int(match.group(1))
    
    # Parse Total fallback
    match = re.search(r"Total fallback: (\d+)/(\d+) \(([\d.]+)%\)", content)
    if match:
        metrics["fallback_count"] = int(match.group(1))
    
    # Parse Real solutions
    match = re.search(r"Real solutions: (\d+)/(\d+)", content)
    if match:
        metrics["real_solutions"] = int(match.group(1))
    
    # Parse type distribution - look for lines with format:
    # "  solve_type                             count (pct%)"
    type_pattern = r"  (\w+(?:_\w+)*)\s+(\d+)\s+\(([\d.]+)%\)"
    for match in re.finditer(type_pattern, content):
        solve_type = match.group(1)
        count = int(match.group(2))
        pct = float(match.group(3))
        metrics["type_distribution"][solve_type] = {
            "count": count,
            "pct": pct,
        }
    
    return metrics


def format_metrics(metrics: dict) -> str:
    """Format metrics for display."""
    lines = []
    lines.append("="*80)
    lines.append("BASELINE METRICS")
    lines.append("="*80)
    
    if metrics["total_tasks"]:
        lines.append(f"Total tasks: {metrics['total_tasks']}")
    if metrics["success_count"]:
        lines.append(f"Successful: {metrics['success_count']}")
    if metrics["error_count"]:
        lines.append(f"Errors: {metrics['error_count']}")
    if metrics["fallback_count"]:
        lines.append(f"Fallbacks: {metrics['fallback_count']}")
    if metrics["real_solutions"]:
        lines.append(f"Real solutions: {metrics['real_solutions']}")
    if metrics["routing_used_count"]:
        lines.append(f"Routing used: {metrics['routing_used_count']}")
    
    lines.append("")
    
    if metrics["runtime"]:
        lines.append(f"Runtime: {metrics['runtime']:.1f}s")
    if metrics["per_task_time"]:
        lines.append(f"Per task: {metrics['per_task_time']:.3f}s")
    
    lines.append("")
    lines.append("TYPE DISTRIBUTION:")
    for solve_type in sorted(metrics["type_distribution"].keys(), 
                            key=lambda x: metrics["type_distribution"][x]["count"], 
                            reverse=True):
        info = metrics["type_distribution"][solve_type]
        lines.append(f"  {solve_type:35s} {info['count']:4d} ({info['pct']:5.1f}%)")
    
    lines.append("="*80)
    
    return "\n".join(lines)


if __name__ == "__main__":
    filepath = "baseline_run.txt" if len(sys.argv) < 2 else sys.argv[1]
    
    if not Path(filepath).exists():
        print(f"❌ File not found: {filepath}")
        sys.exit(1)
    
    metrics = extract_metrics_from_file(filepath)
    print(format_metrics(metrics))
    
    # Save as JSON
    import json
    output_path = filepath.replace(".txt", "_metrics.json")
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n✅ Metrics saved to {output_path}")
