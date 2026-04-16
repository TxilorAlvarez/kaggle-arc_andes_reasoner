"""
diagonal_extrapolate.py — Solver for tasks where a diagonal sequence of pixels
is extrapolated to fill the grid with a different color.
"""
import numpy as np


def solve_diagonal_extrapolate(task):
    train = task['train']
    test = task['test']

    if len(train) < 1:
        return None

    src_color = None
    fill_color = None
    train_predictions = []

    for ex in train:
        in_grid = np.array(ex['input'])
        out_grid = np.array(ex['output'])

        if in_grid.shape != out_grid.shape:
            return None

        # Find non-zero pixels in input
        src_pixels = []
        for r in range(in_grid.shape[0]):
            for c in range(in_grid.shape[1]):
                if in_grid[r, c] != 0:
                    src_pixels.append((r, c, int(in_grid[r, c])))

        if len(src_pixels) < 2:
            return None

        # All source pixels should be same color
        colors = set(v for _, _, v in src_pixels)
        if len(colors) != 1:
            return None

        this_src_color = colors.pop()
        if src_color is None:
            src_color = this_src_color
        elif src_color != this_src_color:
            return None

        # Check they form a diagonal with constant step
        src_pixels.sort()
        positions = [(r, c) for r, c, _ in src_pixels]

        dr = positions[1][0] - positions[0][0]
        dc = positions[1][1] - positions[0][1]

        if dr == 0 and dc == 0:
            return None

        # Verify constant step
        for i in range(2, len(positions)):
            if (positions[i][0] - positions[i-1][0] != dr or
                positions[i][1] - positions[i-1][1] != dc):
                return None

        # Find diffs (should be new pixels with fill_color)
        diff_pixels = []
        for r in range(in_grid.shape[0]):
            for c in range(in_grid.shape[1]):
                if in_grid[r, c] != out_grid[r, c]:
                    diff_pixels.append((r, c, int(in_grid[r, c]), int(out_grid[r, c])))

        if not diff_pixels:
            return None

        # All diffs should be 0 -> fill_color
        fill_colors = set(d[3] for d in diff_pixels)
        old_colors = set(d[2] for d in diff_pixels)
        if len(fill_colors) != 1 or old_colors != {0}:
            return None

        this_fill = fill_colors.pop()
        if fill_color is None:
            fill_color = this_fill
        elif fill_color != this_fill:
            return None

        # Extrapolate: continue the sequence from last source pixel
        last_r, last_c = positions[-1]
        expected_new = []
        nr, nc = last_r + dr, last_c + dc
        rows, cols = in_grid.shape
        while 0 <= nr < rows and 0 <= nc < cols:
            expected_new.append((nr, nc))
            nr += dr
            nc += dc

        # Verify diffs match extrapolation
        diff_set = set((r, c) for r, c, _, _ in diff_pixels)
        expected_set = set(expected_new)

        if diff_set != expected_set:
            return None

        # Build prediction
        pred = np.copy(in_grid)
        for r, c in expected_new:
            pred[r, c] = fill_color

        if not np.array_equal(pred, out_grid):
            return None

        train_predictions.append(pred.tolist())

    # Apply to test
    test_predictions = []
    for tex in test:
        in_grid = np.array(tex['input'])

        src_pixels = []
        for r in range(in_grid.shape[0]):
            for c in range(in_grid.shape[1]):
                if in_grid[r, c] != 0:
                    src_pixels.append((r, c))

        if len(src_pixels) < 2:
            return None

        src_pixels.sort()
        dr = src_pixels[1][0] - src_pixels[0][0]
        dc = src_pixels[1][1] - src_pixels[0][1]

        last_r, last_c = src_pixels[-1]
        pred = np.copy(in_grid)
        nr, nc = last_r + dr, last_c + dc
        rows, cols = in_grid.shape
        while 0 <= nr < rows and 0 <= nc < cols:
            pred[nr, nc] = fill_color
            nr += dr
            nc += dc

        test_predictions.append(pred.tolist())

    return {
        'train_predictions': train_predictions,
        'test_predictions': test_predictions,
        'engine_mode': 'diagonal_extrapolate',
    }
