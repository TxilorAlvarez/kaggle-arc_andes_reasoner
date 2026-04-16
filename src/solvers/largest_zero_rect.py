"""
largest_zero_rect.py — Finds the largest all-zero rectangle in grid and fills with a color.
Uses the classic maximal rectangle histogram algorithm.
"""
import numpy as np


def _largest_zero_rect(grid):
    """
    Find the largest rectangle containing only 0s.
    Returns (min_r, min_c, max_r, max_c) or None.
    Uses histogram approach O(rows*cols).
    """
    rows, cols = grid.shape
    if rows == 0 or cols == 0:
        return None

    heights = np.zeros(cols, dtype=int)
    best_area = 0
    best_rect = None

    for r in range(rows):
        for c in range(cols):
            if grid[r, c] == 0:
                heights[c] += 1
            else:
                heights[c] = 0

        # Largest rectangle in histogram
        stack = []
        for c in range(cols + 1):
            h = int(heights[c]) if c < cols else 0
            while stack and heights[stack[-1]] > h:
                height = int(heights[stack.pop()])
                width = c if not stack else c - stack[-1] - 1
                area = height * width
                if area > best_area:
                    best_area = area
                    left = stack[-1] + 1 if stack else 0
                    best_rect = (r - height + 1, left, r, left + width - 1)
            stack.append(c)

    return best_rect


def solve_largest_zero_rect_fill(task):
    """
    For tasks where the transformation is:
    find the largest all-zero rectangle and fill it with a specific color.
    """
    train = task['train']
    test = task['test']

    if len(train) < 1:
        return None

    fill_color = None
    train_predictions = []

    for ex in train:
        in_grid = np.array(ex['input'])
        out_grid = np.array(ex['output'])

        if in_grid.shape != out_grid.shape:
            return None

        # Find what changed
        diff_mask = in_grid != out_grid
        if not np.any(diff_mask):
            return None

        # All changes should be 0 -> some_color
        changed_positions = np.argwhere(diff_mask)
        colors_added = set()
        for r, c in changed_positions:
            if in_grid[r, c] != 0:
                return None  # Changed pixel was not zero
            colors_added.add(int(out_grid[r, c]))

        if len(colors_added) != 1:
            return None
        
        this_fill_color = colors_added.pop()
        if fill_color is None:
            fill_color = this_fill_color
        elif fill_color != this_fill_color:
            return None

        # Verify the changed region is a rectangle
        min_r = int(changed_positions[:, 0].min())
        max_r = int(changed_positions[:, 0].max())
        min_c = int(changed_positions[:, 1].min())
        max_c = int(changed_positions[:, 1].max())

        expected_count = (max_r - min_r + 1) * (max_c - min_c + 1)
        if len(changed_positions) != expected_count:
            return None  # Not a perfect rectangle

        # Verify all pixels in that rectangle were 0 in input
        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                if in_grid[r, c] != 0:
                    return None

        # Now verify this matches the largest zero rectangle
        rect = _largest_zero_rect(in_grid)
        if rect is None:
            return None

        lr, lc, rr, rc = rect
        if (lr, lc, rr, rc) != (min_r, min_c, max_r, max_c):
            return None  # The filled rect is not the largest zero rect

        # Build prediction
        pred = np.copy(in_grid)
        pred[min_r:max_r+1, min_c:max_c+1] = fill_color
        
        if not np.array_equal(pred, out_grid):
            return None

        train_predictions.append(pred.tolist())

    # Apply to test
    test_predictions = []
    for tex in test:
        in_grid = np.array(tex['input'])
        rect = _largest_zero_rect(in_grid)
        if rect is None:
            return None

        lr, lc, rr, rc = rect
        pred = np.copy(in_grid)
        pred[lr:rr+1, lc:rc+1] = fill_color
        test_predictions.append(pred.tolist())

    return {
        'train_predictions': train_predictions,
        'test_predictions': test_predictions,
        'engine_mode': 'largest_zero_rect_fill',
    }
