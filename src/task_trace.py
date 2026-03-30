"""
Per-task trace logging for ANDES REASONER.

Purpose:
- inspect solver behavior per task
- compare phases
- debug missed opportunities
- support writeup evidence
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional


DEFAULT_TRACE_PATH = "src/artifacts/task_traces.jsonl"


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def reset_trace_file(path: str = DEFAULT_TRACE_PATH) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write("")


def append_task_trace(record: Dict[str, Any], path: str = DEFAULT_TRACE_PATH) -> None:
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def make_task_trace(
    task_id: str,
    mode: str,
    elapsed_ms: float,
    tier_used: str,
    success: bool = True,
    error: Optional[str] = None,
    n_test_outputs: Optional[int] = None,
    attempt_1_shapes: Optional[list] = None,
    attempt_2_shapes: Optional[list] = None,
    used_fallback_attempt_1: Optional[bool] = None,
    used_fallback_attempt_2: Optional[bool] = None,
    selected_family: Optional[str] = None,
    selected_subfamily: Optional[str] = None,
    notes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "ts": round(time.time(), 3),
        "task_id": task_id,
        "mode": mode,
        "elapsed_ms": round(float(elapsed_ms), 3),
        "tier_used": tier_used,
        "success": bool(success),
        "error": error,
        "n_test_outputs": n_test_outputs,
        "attempt_1_shapes": attempt_1_shapes or [],
        "attempt_2_shapes": attempt_2_shapes or [],
        "used_fallback_attempt_1": used_fallback_attempt_1,
        "used_fallback_attempt_2": used_fallback_attempt_2,
        "selected_family": selected_family,
        "selected_subfamily": selected_subfamily,
        "notes": notes or {},
    }


def extract_prediction_shapes(preds):
    """
    Returns:
      attempt_1_shapes, attempt_2_shapes
    """
    a1_shapes = []
    a2_shapes = []

    if not isinstance(preds, list):
        return a1_shapes, a2_shapes

    for item in preds:
        a1 = item.get("attempt_1")
        a2 = item.get("attempt_2")

        a1_shapes.append(_grid_shape(a1))
        a2_shapes.append(_grid_shape(a2))

    return a1_shapes, a2_shapes


def _grid_shape(grid):
    if not isinstance(grid, list) or not grid:
        return None
    if not isinstance(grid[0], list) or not grid[0]:
        return None
    return [len(grid), len(grid[0])]


def detect_trivial_fallbacks(task: dict, preds) -> Dict[str, Optional[bool]]:
    """
    Heuristic approximation:
    - attempt_1 fallback if equals test input
    - attempt_2 fallback if all zeros with train[0].output shape
    """
    result = {
        "used_fallback_attempt_1": False,
        "used_fallback_attempt_2": False,
    }

    if not isinstance(preds, list):
        return result

    try:
        train_out = task["train"][0]["output"]
        expected_h = len(train_out)
        expected_w = len(train_out[0])
    except Exception:
        expected_h = None
        expected_w = None

    for i, test_case in enumerate(task.get("test", [])):
        if i >= len(preds):
            continue

        item = preds[i]
        a1 = item.get("attempt_1")
        a2 = item.get("attempt_2")

        if a1 == test_case:
            result["used_fallback_attempt_1"] = True

        if (
            isinstance(a2, list)
            and expected_h is not None
            and len(a2) == expected_h
            and len(a2[0]) == expected_w
            and all(v == 0 for row in a2 for v in row)
        ):
            result["used_fallback_attempt_2"] = True

    return result


def summarize_trace_file(path: str = DEFAULT_TRACE_PATH) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {
            "exists": False,
            "n_records": 0,
            "n_success": 0,
            "n_fail": 0,
            "tier_counts": {},
            "fallback_a1": 0,
            "fallback_a2": 0,
        }

    n_records = 0
    n_success = 0
    n_fail = 0
    tier_counts = {}
    fallback_a1 = 0
    fallback_a2 = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue

            n_records += 1
            if rec.get("success"):
                n_success += 1
            else:
                n_fail += 1

            tier = rec.get("tier_used", "unknown")
            tier_counts[tier] = tier_counts.get(tier, 0) + 1

            if rec.get("used_fallback_attempt_1"):
                fallback_a1 += 1
            if rec.get("used_fallback_attempt_2"):
                fallback_a2 += 1

    return {
        "exists": True,
        "n_records": n_records,
        "n_success": n_success,
        "n_fail": n_fail,
        "tier_counts": tier_counts,
        "fallback_a1": fallback_a1,
        "fallback_a2": fallback_a2,
    }