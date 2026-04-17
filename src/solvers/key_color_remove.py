"""
key_color_remove.py — Solver for tasks where a color indicated by a key pixel
(e.g. at position (1,1) inside a bordered region) identifies which isolated
pixels of that color to remove from the grid.
"""
import numpy as np


def _has_same_color_neighbor(grid, r, c):
    """Check if pixel at (r,c) has at least one 4-connected neighbor of same color."""
    color = grid[r, c]
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]:
            if grid[nr, nc] == color:
                return True
    return False


def _detect_key_position(grid):
    """
    Detect a key region: a small bordered box in a corner with a single
    color pixel inside. Returns (key_row, key_col, key_color) or None.
    
    Looks for pattern like:
      0 0 0 B
      0 K 0 B
      0 0 0 B
      B B B B
    Where B is border color and K is key color.
    """
    rows, cols = grid.shape
    
    # Try top-left corner: check if (1,1) is surrounded by 0s and bordered by non-zero
    for key_r, key_c in [(1, 1)]:
        if key_r >= rows or key_c >= cols:
            continue
        
        key_color = int(grid[key_r, key_c])
        if key_color == 0:
            continue
        
        # Check surrounding ring is 0
        ring_ok = True
        for dr, dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
            nr, nc = key_r + dr, key_c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if int(grid[nr, nc]) != 0 and (nr, nc) != (key_r, key_c):
                    # Could be border
                    pass
        
        # Simpler check: (0,0), (0,1), (0,2), (1,0), (1,2), (2,0), (2,1), (2,2) around key
        zero_positions = [(0,0), (0,1), (0,2), (1,0), (1,2), (2,0), (2,1), (2,2)]
        all_zero = all(
            0 <= r < rows and 0 <= c < cols and int(grid[r, c]) == 0
            for r, c in zero_positions
        )
        
        if not all_zero:
            continue
        
        # Check border: row 3 and col 3 should have a border color
        border_color = None
        if 3 < rows and int(grid[3, 0]) != 0:
            border_color = int(grid[3, 0])
        elif 0 < cols and 3 < cols and int(grid[0, 3]) != 0:
            border_color = int(grid[0, 3])
        
        if border_color is None:
            continue
        
        return key_r, key_c, key_color, border_color
    
    return None


def solve_key_color_remove(task):
    """
    Solves tasks where:
    1. A key pixel at (1,1) indicates a target color
    2. All isolated instances of that color (except the key) are removed
    """
    train = task['train']
    test = task['test']

    if len(train) < 1:
        return None

    train_predictions = []

    for ex in train:
        in_grid = np.array(ex['input'])
        out_grid = np.array(ex['output'])

        if in_grid.shape != out_grid.shape:
            return None

        result = _detect_key_position(in_grid)
        if result is None:
            return None

        key_r, key_c, key_color, border_color = result

        # Build prediction: copy input, remove isolated pixels of key_color
        # except the key itself
        pred = np.copy(in_grid)
        for r in range(in_grid.shape[0]):
            for c in range(in_grid.shape[1]):
                if int(in_grid[r, c]) == key_color and (r, c) != (key_r, key_c):
                    if not _has_same_color_neighbor(in_grid, r, c):
                        pred[r, c] = 0

        if not np.array_equal(pred, out_grid):
            return None

        train_predictions.append(pred.tolist())

    # Apply to test
    test_predictions = []
    for tex in test:
        in_grid = np.array(tex['input'])
        result = _detect_key_position(in_grid)
        if result is None:
            return None

        key_r, key_c, key_color, border_color = result

        pred = np.copy(in_grid)
        for r in range(in_grid.shape[0]):
            for c in range(in_grid.shape[1]):
                if int(in_grid[r, c]) == key_color and (r, c) != (key_r, key_c):
                    if not _has_same_color_neighbor(in_grid, r, c):
                        pred[r, c] = 0

        test_predictions.append(pred.tolist())

    return {
        'train_predictions': train_predictions,
        'test_predictions': test_predictions,
        'engine_mode': 'key_color_remove',
    }
