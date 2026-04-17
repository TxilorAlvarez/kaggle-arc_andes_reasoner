"""
Rule Learner: Brute-force cell transformation rules
=====================================================
For same-size tasks, learns: output[r][c] = f(features(input, r, c))

Features tried:
1. Cell value
2. Cell value + position features (border, corner, row/col parity)
3. Cell value + neighbor values (4-connected, 8-connected)
4. Cell value + neighbor summary (count of each color)
5. Cell value + distance to nearest other color
6. Cell value + connected component properties
"""

from typing import Optional, List, Dict, Tuple, Callable
from collections import Counter, defaultdict

Grid = List[List[int]]


def _grid_equal(a: Grid, b: Grid) -> bool:
    if len(a) != len(b): return False
    return all(list(ra) == list(rb) for ra, rb in zip(a, b))


def _detect_bg(grid: Grid) -> int:
    return Counter(c for row in grid for c in row).most_common(1)[0][0]


def _try_rule(train, feature_fn) -> Optional[Callable]:
    """
    Try to learn a rule: output = f(features(input))
    Returns solver function if consistent across all train pairs.
    """
    rule = {}
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        rows, cols = len(inp), len(inp[0])
        
        if len(out) != rows or len(out[0]) != cols:
            return None
        
        for r in range(rows):
            for c in range(cols):
                key = feature_fn(inp, r, c)
                val = out[r][c]
                
                if key in rule:
                    if rule[key] != val:
                        return None
                else:
                    rule[key] = val
    
    # Check non-trivial (something changes)
    has_change = False
    for pair in train:
        inp, out = pair['input'], pair['output']
        if inp != out:
            has_change = True
            break
    
    if not has_change:
        return None
    
    frozen_rule = dict(rule)
    
    def solver(test_input):
        rows, cols = len(test_input), len(test_input[0])
        result = [row[:] for row in test_input]
        for r in range(rows):
            for c in range(cols):
                key = feature_fn(test_input, r, c)
                if key in frozen_rule:
                    result[r][c] = frozen_rule[key]
        return result
    
    # Validate on train
    for pair in train:
        pred = solver(pair['input'])
        if not _grid_equal(pred, pair['output']):
            return None
    
    return solver


# ================================================================
# FEATURE FUNCTIONS
# ================================================================

def _f_value(grid, r, c):
    """Just the cell value."""
    return (grid[r][c],)


def _f_value_pos(grid, r, c):
    """Cell value + position class."""
    rows, cols = len(grid), len(grid[0])
    is_top = r == 0
    is_bot = r == rows - 1
    is_left = c == 0
    is_right = c == cols - 1
    is_border = is_top or is_bot or is_left or is_right
    return (grid[r][c], is_border, r % 2, c % 2)


def _f_value_n4_sorted(grid, r, c):
    """Cell value + sorted 4-neighbor values."""
    rows, cols = len(grid), len(grid[0])
    n = []
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols:
            n.append(grid[nr][nc])
        else:
            n.append(-1)
    return (grid[r][c], tuple(sorted(n)))


def _f_value_n4_raw(grid, r, c):
    """Cell value + raw 4-neighbor values (preserving direction)."""
    rows, cols = len(grid), len(grid[0])
    n = []
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols:
            n.append(grid[nr][nc])
        else:
            n.append(-1)
    return (grid[r][c],) + tuple(n)


def _f_value_n8_sorted(grid, r, c):
    """Cell value + sorted 8-neighbor values."""
    rows, cols = len(grid), len(grid[0])
    n = []
    for dr in [-1,0,1]:
        for dc in [-1,0,1]:
            if dr == 0 and dc == 0:
                continue
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols:
                n.append(grid[nr][nc])
            else:
                n.append(-1)
    return (grid[r][c], tuple(sorted(n)))


def _f_value_n4_counts(grid, r, c):
    """Cell value + count of each neighbor color."""
    rows, cols = len(grid), len(grid[0])
    counts = Counter()
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols:
            counts[grid[nr][nc]] += 1
        else:
            counts[-1] += 1
    return (grid[r][c], tuple(sorted(counts.items())))


def _f_value_n8_counts(grid, r, c):
    """Cell value + count of each 8-neighbor color."""
    rows, cols = len(grid), len(grid[0])
    counts = Counter()
    for dr in [-1,0,1]:
        for dc in [-1,0,1]:
            if dr == 0 and dc == 0:
                continue
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols:
                counts[grid[nr][nc]] += 1
            else:
                counts[-1] += 1
    return (grid[r][c], tuple(sorted(counts.items())))


def _f_value_n4_set(grid, r, c):
    """Cell value + set of neighbor colors present."""
    rows, cols = len(grid), len(grid[0])
    n_set = set()
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols:
            n_set.add(grid[nr][nc])
    return (grid[r][c], frozenset(n_set))


def _f_value_n8_set(grid, r, c):
    """Cell value + set of 8-neighbor colors."""
    rows, cols = len(grid), len(grid[0])
    n_set = set()
    for dr in [-1,0,1]:
        for dc in [-1,0,1]:
            if dr == 0 and dc == 0:
                continue
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols:
                n_set.add(grid[nr][nc])
    return (grid[r][c], frozenset(n_set))


def _f_value_sameneighbor_count(grid, r, c):
    """Cell value + how many 4-neighbors have same color."""
    rows, cols = len(grid), len(grid[0])
    val = grid[r][c]
    same = 0
    total = 0
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols:
            total += 1
            if grid[nr][nc] == val:
                same += 1
    return (val, same, total)


def _f_value_border_n4sorted(grid, r, c):
    """Cell value + border flag + sorted neighbors."""
    rows, cols = len(grid), len(grid[0])
    is_border = r == 0 or r == rows-1 or c == 0 or c == cols-1
    n = []
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols:
            n.append(grid[nr][nc])
        else:
            n.append(-1)
    return (grid[r][c], is_border, tuple(sorted(n)))


def _f_3x3_full(grid, r, c):
    """Full 3x3 neighborhood (9 values)."""
    rows, cols = len(grid), len(grid[0])
    vals = []
    for dr in [-1,0,1]:
        for dc in [-1,0,1]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols:
                vals.append(grid[nr][nc])
            else:
                vals.append(-1)
    return tuple(vals)


def _f_value_row_col_color_counts(grid, r, c):
    """Cell value + dominant color in same row + dominant color in same col."""
    val = grid[r][c]
    row_counts = Counter(grid[r])
    col_counts = Counter(grid[rr][c] for rr in range(len(grid)))
    row_dom = row_counts.most_common(1)[0][0]
    col_dom = col_counts.most_common(1)[0][0]
    return (val, row_dom, col_dom)


# ================================================================
# MAIN SOLVER
# ================================================================

ALL_FEATURES = [
    _f_value,
    _f_value_n4_sorted,
    _f_value_n4_set,
    _f_value_n8_set,
    _f_value_n4_counts,
    _f_value_n8_counts,
    _f_value_sameneighbor_count,
    _f_value_n4_raw,
    _f_value_n8_sorted,
    _f_3x3_full,
    _f_value_pos,
    _f_value_border_n4sorted,
    _f_value_row_col_color_counts,
]


def solve_rule_learner(task: dict) -> Optional[Grid]:
    """Try all feature functions to find a consistent rule."""
    train = task['train']
    
    # Check same size
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    for feat_fn in ALL_FEATURES:
        solver = _try_rule(train, feat_fn)
        if solver is not None:
            result = solver(task['test'][0]['input'])
            if result:
                return result
    
    return None


def solve_rule_learner_task(task: dict):
    """Ensemble-compatible wrapper."""
    try:
        train = task['train']
        
        for pair in train:
            if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
                return None
        
        for feat_fn in ALL_FEATURES:
            solver = _try_rule(train, feat_fn)
            if solver is not None:
                train_preds = []
                for pair in train:
                    pred = solver(pair['input'])
                    if pred is None:
                        break
                    train_preds.append(pred)
                else:
                    test_preds = []
                    for t in task.get('test', []):
                        pred = solver(t['input'])
                        if pred is None:
                            break
                        test_preds.append(pred)
                    else:
                        return {
                            "train_predictions": train_preds,
                            "test_predictions": test_preds,
                        }
        return None
    except:
        return None
