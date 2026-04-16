"""
color_remap.py — Solver for tasks where colors are systematically remapped.
Detects consistent color-to-color mapping from train examples and applies to test.
"""
import numpy as np
from itertools import permutations


def _learn_color_map(input_grid, output_grid):
    """Learn a color mapping from input to output. Returns dict or None."""
    if input_grid.shape != output_grid.shape:
        return None
    
    mapping = {}
    for r in range(input_grid.shape[0]):
        for c in range(input_grid.shape[1]):
            in_val = int(input_grid[r, c])
            out_val = int(output_grid[r, c])
            
            if in_val in mapping:
                if mapping[in_val] != out_val:
                    return None  # Inconsistent mapping
            else:
                mapping[in_val] = out_val
    
    return mapping


def _apply_color_map(grid, mapping):
    """Apply color mapping to grid."""
    result = np.copy(grid)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            val = int(grid[r, c])
            if val in mapping:
                result[r, c] = mapping[val]
    return result


def _is_identity(mapping):
    """Check if mapping is trivially identity (every color maps to itself)."""
    return all(k == v for k, v in mapping.items())


def _is_trivial(mapping):
    """Check if mapping is trivially useless."""
    if not mapping:
        return True
    if _is_identity(mapping):
        return True
    # If only 0->0 mapping, trivial
    if len(mapping) == 1 and 0 in mapping and mapping[0] == 0:
        return True
    return False


def solve_color_remap(task):
    """
    Solves tasks where every pixel's color is remapped via a consistent function.
    The mapping must be the same across all train examples.
    """
    train = task['train']
    test = task['test']
    
    if len(train) < 1:
        return None
    
    # Learn mapping from first example
    first_in = np.array(train[0]['input'])
    first_out = np.array(train[0]['output'])
    
    if first_in.shape != first_out.shape:
        return None
    
    base_mapping = _learn_color_map(first_in, first_out)
    if base_mapping is None or _is_trivial(base_mapping):
        return None
    
    # Verify consistency across all train examples
    train_predictions = []
    for ex in train:
        in_grid = np.array(ex['input'])
        out_grid = np.array(ex['output'])
        
        if in_grid.shape != out_grid.shape:
            return None
        
        # Learn this example's mapping
        ex_mapping = _learn_color_map(in_grid, out_grid)
        if ex_mapping is None:
            return None
        
        # Check consistency with base mapping
        for k, v in ex_mapping.items():
            if k in base_mapping:
                if base_mapping[k] != v:
                    return None
            else:
                base_mapping[k] = v
        
        # Apply and verify
        pred = _apply_color_map(in_grid, base_mapping)
        if not np.array_equal(pred, out_grid):
            return None
        
        train_predictions.append(pred.tolist())
    
    # Apply to test
    test_predictions = []
    for tex in test:
        in_grid = np.array(tex['input'])
        pred = _apply_color_map(in_grid, base_mapping)
        test_predictions.append(pred.tolist())
    
    return {
        'train_predictions': train_predictions,
        'test_predictions': test_predictions,
        'engine_mode': 'color_remap',
    }
