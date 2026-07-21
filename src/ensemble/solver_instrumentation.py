"""
INSTRUMENTATION LAYER - Trace solver exit reasons without modifying original code.

Wraps dynamic solvers to capture:
- Why they returned None
- How far they progressed
- What data patterns they encountered
"""

import sys
from typing import Dict, Any, Optional, List, Tuple
from collections import defaultdict


class SolverTracer:
    """Capture solver execution flow and exit reasons."""

    def __init__(self):
        self.traces: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.current_task_id = None

    def trace_task(self, task_id: str) -> None:
        self.current_task_id = task_id

    def log_exit(self, solver_name: str, reason: str, details: Optional[Dict] = None) -> None:
        if self.current_task_id is None:
            return
        entry = {
            "task_id": self.current_task_id,
            "solver_name": solver_name,
            "reason": reason,
            "details": details or {},
        }
        self.traces[solver_name].append(entry)

    def summarize(self) -> Dict[str, Any]:
        """Generate exit reason frequency summary."""
        summary = {}
        for solver_name, entries in self.traces.items():
            reasons = defaultdict(int)
            for entry in entries:
                reasons[entry["reason"]] += 1
            summary[solver_name] = {
                "total_traces": len(entries),
                "exit_reasons": dict(reasons),
                "entries": entries,
            }
        return summary


_global_tracer = SolverTracer()


def get_tracer() -> SolverTracer:
    return _global_tracer


# ================================================================
# ANALYSIS HELPERS
# ================================================================


def _analyze_train_structure(task: dict) -> Dict[str, Any]:
    """Inspect task structure for quick diagnostics."""
    train = task.get("train", [])
    if not train:
        return {"status": "empty_train"}

    shapes = set()
    for pair in train:
        inp = pair.get("input")
        out = pair.get("output")
        if inp is None or out is None:
            continue
        if hasattr(inp, "grid"):
            inp = inp.grid
        if hasattr(out, "grid"):
            out = out.grid
        try:
            inp_shape = (len(inp), len(inp[0]) if inp else 0)
            out_shape = (len(out), len(out[0]) if out else 0)
            shapes.add((inp_shape, out_shape))
        except Exception:
            pass

    if len(shapes) > 1:
        return {"status": "shape_mismatch", "shapes": len(shapes)}
    elif len(shapes) == 1:
        inp_shape, out_shape = list(shapes)[0]
        if inp_shape == out_shape:
            return {"status": "same_shape", "shape": inp_shape}
        else:
            return {"status": "shape_transform", "from": inp_shape, "to": out_shape}
    else:
        return {"status": "unknown_shape"}


def _count_objects_detected(task: dict) -> int:
    """Quick estimate of unique object counts in train."""
    try:
        from src.objects import find_objects
        from src.io import Grid
    except ImportError:
        return 0

    count = 0
    for pair in task.get("train", []):
        inp = pair.get("input")
        if inp is None:
            continue
        if hasattr(inp, "grid"):
            inp = inp.grid
        elif isinstance(inp, list):
            inp = Grid(grid=inp)
        try:
            objs = find_objects(inp)
            if objs:
                count += len(objs)
        except Exception:
            pass
    return count


# ================================================================
# SOLVER-SPECIFIC ANALYSIS
# ================================================================


def infer_program_synthesis_failure_reason(task: dict) -> str:
    """Infer why program_synthesis failed."""
    import numpy as np

    train = task.get("train", [])
    if not train:
        return "empty_train"

    # Check if shapes are even compatible
    struct = _analyze_train_structure(task)
    if "shape_mismatch" in struct.get("status", ""):
        return "inconsistent_train_shapes"

    # Check for trivial transformations
    def _to_np(grid):
        if grid is None:
            return None
        if hasattr(grid, "grid"):
            grid = grid.grid
        try:
            return np.array(grid, dtype=int)
        except Exception:
            return None

    # Count how many train examples are trivial (input == output)
    trivial_count = 0
    for pair in train:
        inp = _to_np(pair.get("input"))
        out = _to_np(pair.get("output"))
        if inp is not None and out is not None:
            if np.array_equal(inp, out):
                trivial_count += 1

    if trivial_count == len(train):
        return "all_trivial_identity"

    # If some are non-trivial, program synthesis couldn't find a program
    return "no_program_found"


def infer_pixel_diff_rule_failure_reason(task: dict) -> str:
    """Infer why pixel_diff_rule failed."""
    train = task.get("train", [])
    if not train:
        return "empty_train"

    struct = _analyze_train_structure(task)
    if struct.get("status") != "same_shape":
        return "shape_not_identical"

    # Check how much pixels differ
    diff_counts = []
    for pair in train:
        inp = pair.get("input")
        out = pair.get("output")
        if inp is None or out is None:
            continue
        if hasattr(inp, "grid"):
            inp = inp.grid
        if hasattr(out, "grid"):
            out = out.grid
        try:
            diffs = 0
            for r in range(len(inp)):
                for c in range(len(inp[0])):
                    if inp[r][c] != out[r][c]:
                        diffs += 1
            diff_counts.append(diffs)
        except Exception:
            pass

    if not diff_counts:
        return "diff_extraction_failed"

    max_diffs = max(diff_counts)
    total_pixels = len(inp) * len(inp[0])
    diff_frac = max_diffs / total_pixels

    if diff_frac > 0.20:
        return "too_many_diffs"

    if all(d == 0 for d in diff_counts):
        return "no_diffs_identity"

    # Differences exist but no rule matched
    return "no_rule_matched"


def infer_mask_rule_task_failure_reason(task: dict) -> str:
    """Infer why mask_rule_task failed."""
    struct = _analyze_train_structure(task)
    if struct.get("status") != "same_shape":
        return "shape_not_identical"
    return "no_mask_pattern"


def infer_minimal_tile_task_failure_reason(task: dict) -> str:
    """Infer why minimal_tile_task failed."""
    objs = _count_objects_detected(task)
    if objs == 0:
        return "no_objects_detected"
    elif objs == 1:
        return "single_object_only"
    else:
        return "no_tiling_pattern"


def infer_scale_dynamic_task_failure_reason(task: dict) -> str:
    """Infer why scale_dynamic_task failed."""
    inp_shape = None
    out_shape = None
    for pair in task.get("train", []):
        inp = pair.get("input")
        out = pair.get("output")
        if inp is None or out is None:
            continue
        if hasattr(inp, "grid"):
            inp = inp.grid
        if hasattr(out, "grid"):
            out = out.grid
        try:
            inp_shape = (len(inp), len(inp[0]))
            out_shape = (len(out), len(out[0]))
            break
        except Exception:
            pass

    if inp_shape is None or out_shape is None:
        return "shape_extraction_failed"

    inp_h, inp_w = inp_shape
    out_h, out_w = out_shape

    # Check if it's a clean scale
    if inp_h > 0 and inp_w > 0 and out_h % inp_h == 0 and out_w % inp_w == 0:
        return "valid_scale_found_but_content_mismatch"
    elif inp_h > 0 and inp_w > 0 and out_h % inp_h != 0 and out_w % inp_w != 0:
        return "not_integer_scale"
    else:
        return "invalid_scale_factors"


FAILURE_INFERENCE_MAP = {
    "solve_program_synthesis": infer_program_synthesis_failure_reason,
    "solve_pixel_diff_rule": infer_pixel_diff_rule_failure_reason,
    "solve_mask_rule_task": infer_mask_rule_task_failure_reason,
    "solve_minimal_tile_task": infer_minimal_tile_task_failure_reason,
    "solve_scale_dynamic_task": infer_scale_dynamic_task_failure_reason,
}


def infer_failure_reason(solver_name: str, task: dict) -> str:
    """Infer likely failure reason for a solver."""
    fn = FAILURE_INFERENCE_MAP.get(solver_name)
    if fn is None:
        return "unknown_solver"
    try:
        return fn(task)
    except Exception:
        return "inference_failed"
