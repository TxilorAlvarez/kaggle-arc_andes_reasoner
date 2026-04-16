"""
diamond_center.py — Solver for tasks where pixels at the center of a 
diamond/cross pattern of a specific color get recolored.
Pattern: marker_color at distances 2 AND 3 in all 4 cardinal directions.
"""
import numpy as np


def _check_direction(grid, r, c, dr, dc, bg_color, marker_color):
    """Check that position has bg at distance 1 and marker at distances 2 and 3."""
    rows, cols = grid.shape
    # Distance 1: must be bg
    r1, c1 = r + dr, c + dc
    if not (0 <= r1 < rows and 0 <= c1 < cols):
        return False
    if grid[r1, c1] != bg_color:
        return False
    # Distance 2: must be marker
    r2, c2 = r + 2*dr, c + 2*dc
    if not (0 <= r2 < rows and 0 <= c2 < cols):
        return False
    if grid[r2, c2] != marker_color:
        return False
    # Distance 3: must be marker
    r3, c3 = r + 3*dr, c + 3*dc
    if not (0 <= r3 < rows and 0 <= c3 < cols):
        return False
    if grid[r3, c3] != marker_color:
        return False
    return True


def _find_diamond_centers(grid, bg_color, marker_color):
    rows, cols = grid.shape
    centers = []
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] != bg_color:
                continue
            if (_check_direction(grid, r, c, -1, 0, bg_color, marker_color) and
                _check_direction(grid, r, c, 1, 0, bg_color, marker_color) and
                _check_direction(grid, r, c, 0, -1, bg_color, marker_color) and
                _check_direction(grid, r, c, 0, 1, bg_color, marker_color)):
                centers.append((r, c))
    return centers


def solve_diamond_center(task):
    train = task['train']
    test = task['test']

    if len(train) < 1:
        return None

    fill_color = None
    bg_color = None
    marker_color = None
    train_predictions = []

    for ex in train:
        in_grid = np.array(ex['input'])
        out_grid = np.array(ex['output'])

        if in_grid.shape != out_grid.shape:
            return None

        diff_positions = []
        for r in range(in_grid.shape[0]):
            for c in range(in_grid.shape[1]):
                if in_grid[r, c] != out_grid[r, c]:
                    diff_positions.append((r, c, int(in_grid[r, c]), int(out_grid[r, c])))

        if not diff_positions:
            return None

        bgs = set(d[2] for d in diff_positions)
        fills = set(d[3] for d in diff_positions)
        if len(bgs) != 1 or len(fills) != 1:
            return None

        this_bg = bgs.pop()
        this_fill = fills.pop()

        if fill_color is None:
            fill_color = this_fill
            bg_color = this_bg
        elif fill_color != this_fill or bg_color != this_bg:
            return None

        unique_colors = set(int(v) for v in in_grid.flatten())
        unique_colors.discard(bg_color)

        if marker_color is None:
            candidates = list(unique_colors)
            if len(candidates) != 1:
                return None
            marker_color = candidates[0]
        else:
            candidates = list(unique_colors)
            if len(candidates) != 1 or candidates[0] != marker_color:
                return None

        centers = _find_diamond_centers(in_grid, bg_color, marker_color)
        diff_set = set((r, c) for r, c, _, _ in diff_positions)
        center_set = set(centers)

        if diff_set != center_set:
            return None

        pred = np.copy(in_grid)
        for r, c in centers:
            pred[r, c] = fill_color

        if not np.array_equal(pred, out_grid):
            return None

        train_predictions.append(pred.tolist())

    test_predictions = []
    for tex in test:
        in_grid = np.array(tex['input'])
        centers = _find_diamond_centers(in_grid, bg_color, marker_color)
        pred = np.copy(in_grid)
        for r, c in centers:
            pred[r, c] = fill_color
        test_predictions.append(pred.tolist())

    return {
        'train_predictions': train_predictions,
        'test_predictions': test_predictions,
        'engine_mode': 'diamond_center',
    }
