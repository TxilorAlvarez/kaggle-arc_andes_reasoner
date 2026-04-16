"""
object_relocator.py — Solver for tasks where one object slides toward another until adjacent.
Detects anchor (static) and mobile object, finds direction, slides mobile to touch anchor.
"""
import numpy as np
from collections import defaultdict


def _flood_fill(grid, start_r, start_c, visited):
    color = grid[start_r, start_c]
    component = []
    stack = [(start_r, start_c)]
    visited[start_r, start_c] = True
    while stack:
        r, c = stack.pop()
        component.append((r, c))
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]:
                if not visited[nr, nc] and grid[nr, nc] == color:
                    visited[nr, nc] = True
                    stack.append((nr, nc))
    return color, component


def _get_objects(grid):
    arr = np.array(grid) if not isinstance(grid, np.ndarray) else grid
    visited = np.zeros(arr.shape, dtype=bool)
    objects = defaultdict(list)
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            if arr[r, c] != 0 and not visited[r, c]:
                color, comp = _flood_fill(arr, r, c, visited)
                objects[int(color)].append(comp)
    return objects


def _bbox(component):
    rows = [r for r, c in component]
    cols = [c for r, c in component]
    return min(rows), min(cols), max(rows), max(cols)


def _normalized_shape(component):
    min_r, min_c, _, _ = _bbox(component)
    return tuple(sorted((r - min_r, c - min_c) for r, c in component))


def _find_slide_direction(mobile_bbox, anchor_bbox):
    """Determine primary direction from mobile center toward anchor center."""
    mob_cr = (mobile_bbox[0] + mobile_bbox[2]) / 2.0
    mob_cc = (mobile_bbox[1] + mobile_bbox[3]) / 2.0
    anc_cr = (anchor_bbox[0] + anchor_bbox[2]) / 2.0
    anc_cc = (anchor_bbox[1] + anchor_bbox[3]) / 2.0

    dr = anc_cr - mob_cr
    dc = anc_cc - mob_cc

    if abs(dr) >= abs(dc):
        return (1, 0) if dr > 0 else (-1, 0)
    else:
        return (0, 1) if dc > 0 else (0, -1)


def _slide_until_adjacent(mobile_comp, anchor_set, slide_dir, grid_shape):
    """
    Slide mobile component one step at a time in slide_dir
    until it becomes adjacent to anchor (but not overlapping).
    Returns new component positions or None if can't slide.
    """
    dr, dc = slide_dir
    current = list(mobile_comp)

    for step in range(1, max(grid_shape)):
        moved = [(r + dr * step, c + dc * step) for r, c in mobile_comp]

        # Check bounds
        if any(r < 0 or r >= grid_shape[0] or c < 0 or c >= grid_shape[1] for r, c in moved):
            return None

        # Check overlap with anchor
        moved_set = set(moved)
        if moved_set & anchor_set:
            # Went too far, use previous step
            if step == 1:
                return None
            return [(r + dr * (step - 1), c + dc * (step - 1)) for r, c in mobile_comp]

        # Check adjacency
        for r, c in moved:
            for ar, ac in [(-1,0),(1,0),(0,-1),(0,1)]:
                if (r + ar, c + ac) in anchor_set:
                    return moved

    return None


def solve_object_relocator(task):
    """
    Solves tasks where one colored object slides toward a static anchor object
    until they become adjacent.
    """
    train = task['train']
    test = task['test']

    if len(train) < 1:
        return None

    # Step 1: Identify anchor and mobile colors from first example
    anchor_color = None
    mobile_color = None

    for ex in train:
        in_grid = np.array(ex['input'])
        out_grid = np.array(ex['output'])
        in_objs = _get_objects(in_grid)
        out_objs = _get_objects(out_grid)

        in_colors = set(in_objs.keys())
        out_colors = set(out_objs.keys())
        if in_colors != out_colors or len(in_colors) != 2:
            return None

        for c in in_colors:
            if len(in_objs[c]) != 1 or len(out_objs[c]) != 1:
                return None
            if _normalized_shape(in_objs[c][0]) != _normalized_shape(out_objs[c][0]):
                return None

        found_anchor = None
        found_mobile = None
        for c in in_colors:
            in_bb = _bbox(in_objs[c][0])
            out_bb = _bbox(out_objs[c][0])
            if in_bb == out_bb:
                found_anchor = c
            else:
                found_mobile = c

        if found_anchor is None or found_mobile is None:
            return None

        if anchor_color is None:
            anchor_color = found_anchor
            mobile_color = found_mobile
        else:
            if anchor_color != found_anchor or mobile_color != found_mobile:
                return None

    # Step 2: Validate slide logic on all training examples
    train_predictions = []
    for ex in train:
        in_grid = np.array(ex['input'])
        in_objs = _get_objects(in_grid)

        anchor_comp = in_objs[anchor_color][0]
        mobile_comp = in_objs[mobile_color][0]
        anchor_set = set((r, c) for r, c in anchor_comp)

        anchor_bb = _bbox(anchor_comp)
        mobile_bb = _bbox(mobile_comp)
        slide_dir = _find_slide_direction(mobile_bb, anchor_bb)

        new_mobile = _slide_until_adjacent(mobile_comp, anchor_set, slide_dir, in_grid.shape)
        if new_mobile is None:
            return None

        pred = np.zeros_like(in_grid)
        for r, c in anchor_comp:
            pred[r, c] = anchor_color
        for r, c in new_mobile:
            pred[r, c] = mobile_color

        train_predictions.append(pred.tolist())

    # Step 3: Verify train predictions
    for i, ex in enumerate(train):
        expected = np.array(ex['output'])
        predicted = np.array(train_predictions[i])
        if not np.array_equal(expected, predicted):
            return None

    # Step 4: Apply to test
    test_predictions = []
    for tex in test:
        in_grid = np.array(tex['input'])
        in_objs = _get_objects(in_grid)

        if anchor_color not in in_objs or mobile_color not in in_objs:
            return None
        if len(in_objs[anchor_color]) != 1 or len(in_objs[mobile_color]) != 1:
            return None

        anchor_comp = in_objs[anchor_color][0]
        mobile_comp = in_objs[mobile_color][0]
        anchor_set = set((r, c) for r, c in anchor_comp)

        anchor_bb = _bbox(anchor_comp)
        mobile_bb = _bbox(mobile_comp)
        slide_dir = _find_slide_direction(mobile_bb, anchor_bb)

        new_mobile = _slide_until_adjacent(mobile_comp, anchor_set, slide_dir, in_grid.shape)
        if new_mobile is None:
            return None

        pred = np.zeros_like(in_grid)
        for r, c in anchor_comp:
            pred[r, c] = anchor_color
        for r, c in new_mobile:
            pred[r, c] = mobile_color

        test_predictions.append(pred.tolist())

    return {
        'train_predictions': train_predictions,
        'test_predictions': test_predictions,
        'engine_mode': 'object_relocator',
    }
