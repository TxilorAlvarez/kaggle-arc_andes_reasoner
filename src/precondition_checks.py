"""
src/precondition_checks.py

Precondition validation for solvers.

Objetivo: Mantener un registro de precondiciones simples para cada solver
y permitir filtrado rápido sin modificar la lógica del solver.

Estructura:
- check_precondition(solver_name: str, task: dict) -> (bool, str)
  Devuelve (passes: bool, reason: str)
- get_precondition_info(solver_name: str) -> dict
  Devuelve metadata sobre precondiciones del solver
"""

from __future__ import annotations

from typing import Dict, Tuple, Any, Optional, List


def _has_tiling_pattern(task: Dict[str, Any]) -> bool:
    """Detect if task has tiling/repetition pattern."""
    pairs = task.get("train", [])
    if not pairs:
        return False
    
    # Simple heuristic: check if multiple input examples have
    # similar size relationships and possible tile structure
    for pair in pairs:
        inp = pair.get("input")
        if inp is None:
            continue
        
        # Normalize to list
        if hasattr(inp, "grid"):
            inp = inp.grid
        if hasattr(inp, "tolist"):
            inp = inp.tolist()
        
        if not isinstance(inp, list) or len(inp) == 0:
            continue
        
        # Very simple check: if input is reasonably sized and
        # has any kind of obvious repetition
        h, w = len(inp), len(inp[0]) if inp else 0
        
        # Small grids are often tiles
        if h > 2 and w > 2 and h <= 30 and w <= 30:
            # Check for horizontal or vertical repetition
            # by looking at identical rows or columns
            identical_rows = sum(1 for i in range(1, h) if inp[i] == inp[i-1])
            identical_cols = 0
            if w > 0:
                identical_cols = sum(1 for j in range(1, w) 
                    if all(inp[i][j] == inp[i][j-1] for i in range(h) if j-1 < len(inp[i])))
            
            if identical_rows > 0 or identical_cols > 0:
                return True
    
    return False


def _all_same_shape(task: Dict[str, Any]) -> bool:
    """Check if all train examples have same input/output shape."""
    pairs = task.get("train", [])
    if not pairs:
        return True
    
    first_inp_shape = None
    first_out_shape = None
    
    for pair in pairs:
        inp = pair.get("input")
        out = pair.get("output")
        
        # Normalize
        for g in [inp, out]:
            if g is None:
                continue
            if hasattr(g, "grid"):
                g = g.grid
            if hasattr(g, "tolist"):
                g = g.tolist()
        
        if inp is not None:
            if hasattr(inp, "grid"):
                inp = inp.grid
            if hasattr(inp, "tolist"):
                inp = inp.tolist()
            inp_shape = (len(inp), len(inp[0]) if inp else 0) if isinstance(inp, list) else None
        else:
            inp_shape = None
        
        if out is not None:
            if hasattr(out, "grid"):
                out = out.grid
            if hasattr(out, "tolist"):
                out = out.tolist()
            out_shape = (len(out), len(out[0]) if out else 0) if isinstance(out, list) else None
        else:
            out_shape = None
        
        if first_inp_shape is None and inp_shape is not None:
            first_inp_shape = inp_shape
        elif inp_shape is not None and inp_shape != first_inp_shape:
            return False
        
        if first_out_shape is None and out_shape is not None:
            first_out_shape = out_shape
        elif out_shape is not None and out_shape != first_out_shape:
            return False
    
    return True


def _all_output_smaller(task: Dict[str, Any]) -> bool:
    """Check if all outputs are smaller than inputs."""
    pairs = task.get("train", [])
    if not pairs:
        return False
    
    for pair in pairs:
        inp = pair.get("input")
        out = pair.get("output")
        
        if inp is None or out is None:
            return False
        
        if hasattr(inp, "grid"):
            inp = inp.grid
        if hasattr(inp, "tolist"):
            inp = inp.tolist()
        
        if hasattr(out, "grid"):
            out = out.grid
        if hasattr(out, "tolist"):
            out = out.tolist()
        
        if not isinstance(inp, list) or not isinstance(out, list):
            return False
        
        inp_size = len(inp) * (len(inp[0]) if inp else 0)
        out_size = len(out) * (len(out[0]) if out else 0)
        
        if out_size >= inp_size:
            return False
    
    return True


def _input_output_same_shape(task: Dict[str, Any]) -> bool:
    """
    Check if every train example has input.shape == output.shape.
    Required for: flip, mirror, rotate, recolor-in-place solvers.
    """
    pairs = task.get("train", [])
    if not pairs:
        return True

    for pair in pairs:
        inp = pair.get("input")
        out = pair.get("output")
        if inp is None or out is None:
            return False

        if hasattr(inp, "grid"):  inp = inp.grid
        if hasattr(inp, "tolist"): inp = inp.tolist()
        if hasattr(out, "grid"):  out = out.grid
        if hasattr(out, "tolist"): out = out.tolist()

        if not isinstance(inp, list) or not isinstance(out, list):
            return False

        ih = len(inp); iw = len(inp[0]) if inp else 0
        oh = len(out); ow = len(out[0]) if out else 0

        if ih != oh or iw != ow:
            return False

    return True


def _output_larger_than_input(task: Dict[str, Any]) -> bool:
    """
    Check if every train example has output.size >= input.size.
    Required for: scale, tile, expand solvers.
    """
    pairs = task.get("train", [])
    if not pairs:
        return False

    for pair in pairs:
        inp = pair.get("input")
        out = pair.get("output")
        if inp is None or out is None:
            return False

        if hasattr(inp, "grid"):  inp = inp.grid
        if hasattr(inp, "tolist"): inp = inp.tolist()
        if hasattr(out, "grid"):  out = out.grid
        if hasattr(out, "tolist"): out = out.tolist()

        if not isinstance(inp, list) or not isinstance(out, list):
            return False

        inp_size = len(inp) * (len(inp[0]) if inp else 0)
        out_size = len(out) * (len(out[0]) if out else 0)

        if out_size < inp_size:
            return False

    return True


def _consistent_shapes(task: Dict[str, Any]) -> bool:
    """
    Check if all train examples have consistent input/output shapes.
    For program synthesis: all inputs must have same shape, all outputs must have same shape.
    But they can differ from each other (e.g., 5x5 → 3x3).
    """
    pairs = task.get("train", [])
    if len(pairs) <= 1:
        return True
    
    input_shapes = []
    output_shapes = []
    
    for pair in pairs:
        inp = pair.get("input")
        out = pair.get("output")
        
        for g in [inp, out]:
            if g is None:
                continue
            if hasattr(g, "grid"):
                g = g.grid
            if hasattr(g, "tolist"):
                g = g.tolist()
        
        if inp is not None:
            if hasattr(inp, "grid"):
                inp = inp.grid
            if hasattr(inp, "tolist"):
                inp = inp.tolist()
            if isinstance(inp, list):
                input_shapes.append((len(inp), len(inp[0]) if inp else 0))
        
        if out is not None:
            if hasattr(out, "grid"):
                out = out.grid
            if hasattr(out, "tolist"):
                out = out.tolist()
            if isinstance(out, list):
                output_shapes.append((len(out), len(out[0]) if out else 0))
    
    # Check consistency
    if input_shapes and len(set(input_shapes)) > 1:
        return False
    if output_shapes and len(set(output_shapes)) > 1:
        return False
    
    return True


def check_precondition(solver_name: str, task: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Check if task satisfies solver's preconditions.
    
    Returns:
      (passes: bool, reason: str)
      
    Reason will be:
      - "" if precondition passes
      - "shape_not_identical" if solver expects shape_identical but doesn't
      - "no_tiling_pattern" if solver expects tiling but doesn't
      - "inconsistent_shapes" if solver expects consistent shapes but doesn't
      - "output_not_smaller" if solver expects cropping but output isn't smaller
      - "unknown" if solver not in precondition map
    """
    
    preconditions = {
        # ── Shape-identical solvers (input.shape MUST == output.shape) ──
        "solve_pixel_diff_rule": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_mask_rule_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        # Flip / mirror / rotate — preserve exact grid dimensions
        "solve_flip_horizontal": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_flip_vertical": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_mirror_horizontal": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_mirror_vertical": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_anti_transpose": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        # Recolor-in-place solvers — shape must be preserved
        "solve_recolor_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_recolor_by_indicator": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_color_remap": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_color_remap_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_keep_dominant_color_only": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_keep_minority_color_only": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_binary_mask_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_binary_nonzero_mask": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_fill_patterns_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_denoise_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_noise_removal_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_mask_boolean_ops_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        "solve_mask_ops_task": {
            "name": "io_same_shape",
            "check": _input_output_same_shape,
            "reason": "shape_not_identical",
        },
        # ── Tiling solvers ──
        "solve_minimal_tile_task": {
            "name": "has_tiling_pattern",
            "check": _has_tiling_pattern,
            "reason": "no_tiling_pattern",
        },
        "solve_self_tiling": {
            "name": "has_tiling_pattern",
            "check": _has_tiling_pattern,
            "reason": "no_tiling_pattern",
        },
        "solve_alternating_tile": {
            "name": "has_tiling_pattern",
            "check": _has_tiling_pattern,
            "reason": "no_tiling_pattern",
        },
        # ── Scale / expand solvers (output MUST be >= input) ──
        "solve_scale_3x": {
            "name": "output_larger",
            "check": _output_larger_than_input,
            "reason": "output_not_larger",
        },
        "solve_tile_task": {
            "name": "output_larger",
            "check": _output_larger_than_input,
            "reason": "output_not_larger",
        },
        # ── Program synthesis ──
        "solve_program_synthesis": {
            "name": "consistent_shapes",
            "check": _consistent_shapes,
            "reason": "inconsistent_shapes",
        },
        "solve_dsl_task": {
            "name": "consistent_shapes",
            "check": _consistent_shapes,
            "reason": "inconsistent_shapes",
        },
        "solve_dsl_aggressive_profiled": {
            "name": "consistent_shapes",
            "check": _consistent_shapes,
            "reason": "inconsistent_shapes",
        },
        # ── Cropping solvers (output MUST be smaller) ──
        "solve_crop": {
            "name": "output_smaller",
            "check": _all_output_smaller,
            "reason": "output_not_smaller",
        },
        "solve_extract_minimal_tile": {
            "name": "output_smaller",
            "check": _all_output_smaller,
            "reason": "output_not_smaller",
        },
        "solve_crop_non_background_task": {
            "name": "output_smaller",
            "check": _all_output_smaller,
            "reason": "output_not_smaller",
        },
        "solve_crop_by_learned_background_task": {
            "name": "output_smaller",
            "check": _all_output_smaller,
            "reason": "output_not_smaller",
        },
        "solve_crop_selected_color_task": {
            "name": "output_smaller",
            "check": _all_output_smaller,
            "reason": "output_not_smaller",
        },
        "solve_crop_binary_nonzero_mask": {
            "name": "output_smaller",
            "check": _all_output_smaller,
            "reason": "output_not_smaller",
        },
    }
    
    if solver_name not in preconditions:
        return (True, "")
    
    info = preconditions[solver_name]
    try:
        passes = info["check"](task)
        if passes:
            return (True, "")
        else:
            return (False, info["reason"])
    except Exception as e:
        return (True, "")  # If check fails, allow solver to run


def get_precondition_info(solver_name: str) -> Optional[Dict[str, Any]]:
    """Get metadata about a solver's preconditions."""
    preconditions = {
        "solve_pixel_diff_rule": {"name": "shape_identical", "description": "input.shape == output.shape"},
        "solve_mask_rule_task": {"name": "shape_identical", "description": "input.shape == output.shape"},
        "solve_minimal_tile_task": {"name": "has_tiling_pattern", "description": "has repetition/tiling structure"},
        "solve_self_tiling": {"name": "has_tiling_pattern", "description": "has repetition/tiling structure"},
        "solve_alternating_tile": {"name": "has_tiling_pattern", "description": "has repetition/tiling structure"},
        "solve_program_synthesis": {"name": "consistent_shapes", "description": "all inputs same shape, all outputs same shape"},
        "solve_dsl_task": {"name": "consistent_shapes", "description": "all inputs same shape, all outputs same shape"},
        "solve_dsl_aggressive_profiled": {"name": "consistent_shapes", "description": "all inputs same shape, all outputs same shape"},
        "solve_crop": {"name": "output_smaller", "description": "output.size < input.size"},
        "solve_extract_minimal_tile": {"name": "output_smaller", "description": "output.size < input.size"},
    }
    
    return preconditions.get(solver_name)


# Registry of all known precondition names
PRECONDITION_NAMES = {
    "io_same_shape",
    "shape_identical",   # legacy alias
    "has_tiling_pattern",
    "consistent_shapes",
    "output_smaller",
    "output_larger",
}
