"""
Fill Pattern Solver
====================
For same-size tasks where only BG cells change (get filled).
Handles:
1. Flood fill enclosed regions
2. Line extension (horizontal/vertical)
3. Pattern propagation (repeat pattern in bg areas)
4. Fill between objects
5. Spread/grow from non-bg cells
6. Fill rectangles/bounding boxes
7. Connect same-colored objects with lines
"""

from typing import Optional, List, Dict, Tuple, Callable
from collections import Counter, defaultdict, deque

Grid = List[List[int]]


def _grid_equal(a: Grid, b: Grid) -> bool:
    if len(a) != len(b): return False
    return all(list(ra) == list(rb) for ra, rb in zip(a, b))


def _detect_bg(grid: Grid) -> int:
    return Counter(c for row in grid for c in row).most_common(1)[0][0]


def _copy(g: Grid) -> Grid:
    return [row[:] for row in g]


# ================================================================
# STRATEGY 1: Flood fill all enclosed bg regions
# ================================================================

def _find_enclosed_regions(grid: Grid, bg: int) -> List[Tuple[List[Tuple[int,int]], set]]:
    """Find bg regions not connected to border."""
    rows, cols = len(grid), len(grid[0])
    visited = [[False]*cols for _ in range(rows)]
    
    # Mark all bg cells reachable from border
    border_reachable = [[False]*cols for _ in range(rows)]
    queue = deque()
    for r in range(rows):
        for c in range(cols):
            if (r == 0 or r == rows-1 or c == 0 or c == cols-1) and grid[r][c] == bg:
                border_reachable[r][c] = True
                queue.append((r, c))
    
    while queue:
        r, c = queue.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and not border_reachable[nr][nc] and grid[nr][nc] == bg:
                border_reachable[nr][nc] = True
                queue.append((nr, nc))
    
    # Find enclosed regions (bg cells NOT reachable from border)
    regions = []
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == bg and not border_reachable[r][c] and not visited[r][c]:
                # BFS to find this region
                region = []
                queue2 = deque([(r, c)])
                visited[r][c] = True
                while queue2:
                    cr, cc = queue2.popleft()
                    region.append((cr, cc))
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = cr+dr, cc+dc
                        if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and grid[nr][nc] == bg:
                            visited[nr][nc] = True
                            queue2.append((nr, nc))
                
                # Find surrounding colors
                surround = set()
                for pr, pc in region:
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = pr+dr, pc+dc
                        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != bg:
                            surround.add(grid[nr][nc])
                
                regions.append((region, surround))
    
    return regions


def _strategy_flood_fill_advanced(task: dict) -> Optional[Callable]:
    """Fill enclosed regions with appropriate color."""
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Check: only bg cells change
    for pair in train:
        inp, out = pair['input'], pair['output']
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] != out[r][c] and inp[r][c] != bg:
                    return None
    
    # For each enclosed region, what color does it get?
    # Try: fill with most common surrounding color
    fill_rules = []
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        regions = _find_enclosed_regions(inp, bg)
        
        for region_cells, surround_colors in regions:
            if not region_cells:
                continue
            # What color in output?
            out_colors = Counter(out[r][c] for r, c in region_cells)
            if len(out_colors) == 1:
                fill_color = out_colors.most_common(1)[0][0]
                if fill_color != bg:
                    fill_rules.append({
                        'surround': surround_colors,
                        'fill': fill_color,
                        'n_surround': len(surround_colors),
                    })
    
    if not fill_rules:
        return None
    
    # Determine fill rule
    # Rule A: always fill with same color
    fill_colors = set(fr['fill'] for fr in fill_rules)
    if len(fill_colors) == 1:
        fc = fill_colors.pop()
        def solver(test_input):
            result = _copy(test_input)
            regions = _find_enclosed_regions(test_input, bg)
            for region_cells, _ in regions:
                for r, c in region_cells:
                    result[r][c] = fc
            return result
        
        for pair in train:
            if not _grid_equal(solver(pair['input']), pair['output']):
                return None
        return solver
    
    # Rule B: fill with the unique surrounding color (if only 1 non-bg around)
    all_single = all(fr['n_surround'] == 1 for fr in fill_rules)
    if all_single:
        def solver(test_input):
            result = _copy(test_input)
            regions = _find_enclosed_regions(test_input, bg)
            for region_cells, surround in regions:
                if len(surround) == 1:
                    fc = surround.pop()
                    for r, c in region_cells:
                        result[r][c] = fc
            return result
        
        for pair in train:
            if not _grid_equal(solver(pair['input']), pair['output']):
                return None
        return solver
    
    # Rule C: fill with most common surrounding color
    def solver_most_common(test_input):
        result = _copy(test_input)
        rows, cols = len(test_input), len(test_input[0])
        regions = _find_enclosed_regions(test_input, bg)
        for region_cells, surround in regions:
            if surround:
                # Count surrounding pixels (not just colors)
                surround_counts = Counter()
                for r, c in region_cells:
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = r+dr, c+dc
                        if 0 <= nr < rows and 0 <= nc < cols and test_input[nr][nc] != bg:
                            surround_counts[test_input[nr][nc]] += 1
                if surround_counts:
                    fc = surround_counts.most_common(1)[0][0]
                    for r, c in region_cells:
                        result[r][c] = fc
        return result
    
    for pair in train:
        if not _grid_equal(solver_most_common(pair['input']), pair['output']):
            break
    else:
        return solver_most_common
    
    return None


# ================================================================
# STRATEGY 2: Connect same-colored pixels with lines
# ================================================================

def _strategy_connect_lines(task: dict) -> Optional[Callable]:
    """Draw lines between same-colored pixels."""
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Check only bg cells change
    for pair in train:
        inp, out = pair['input'], pair['output']
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] != out[r][c] and inp[r][c] != bg:
                    return None
    
    # For each pair, check if filled cells form lines between same-colored pixels
    for line_type in ['hv', 'h', 'v']:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            
            result = _copy(inp)
            
            # Find non-bg pixels by color
            color_pixels = defaultdict(list)
            for r in range(rows):
                for c in range(cols):
                    if inp[r][c] != bg:
                        color_pixels[inp[r][c]].append((r, c))
            
            # For each color, connect pixels
            for color, pixels in color_pixels.items():
                if len(pixels) < 2:
                    continue
                
                for i in range(len(pixels)):
                    for j in range(i+1, len(pixels)):
                        r1, c1 = pixels[i]
                        r2, c2 = pixels[j]
                        
                        # Horizontal line
                        if (line_type in ['h', 'hv']) and r1 == r2:
                            for c in range(min(c1, c2), max(c1, c2)+1):
                                if result[r1][c] == bg:
                                    result[r1][c] = color
                        
                        # Vertical line
                        if (line_type in ['v', 'hv']) and c1 == c2:
                            for r in range(min(r1, r2), max(r1, r2)+1):
                                if result[r][c1] == bg:
                                    result[r][c1] = color
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            lt = line_type
            def make_solver(ltype, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = _copy(test_input)
                    color_pixels = defaultdict(list)
                    for r in range(rows):
                        for c in range(cols):
                            if test_input[r][c] != bg_val:
                                color_pixels[test_input[r][c]].append((r, c))
                    
                    for color, pixels in color_pixels.items():
                        for i in range(len(pixels)):
                            for j in range(i+1, len(pixels)):
                                r1, c1 = pixels[i]
                                r2, c2 = pixels[j]
                                if (ltype in ['h', 'hv']) and r1 == r2:
                                    for c in range(min(c1, c2), max(c1, c2)+1):
                                        if result[r1][c] == bg_val:
                                            result[r1][c] = color
                                if (ltype in ['v', 'hv']) and c1 == c2:
                                    for r in range(min(r1, r2), max(r1, r2)+1):
                                        if result[r][c1] == bg_val:
                                            result[r][c1] = color
                    return result
                return solver
            return make_solver(lt, bg)
    
    return None


# ================================================================
# STRATEGY 3: Fill bounding box of each object
# ================================================================

def _strategy_fill_bbox(task: dict) -> Optional[Callable]:
    """Fill the bounding box of each connected component."""
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    for connectivity in [4, 8]:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            result = _copy(inp)
            
            # Extract CCs
            visited = [[False]*cols for _ in range(rows)]
            deltas = [(-1,0),(1,0),(0,-1),(0,1)] if connectivity == 4 else [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
            
            for r in range(rows):
                for c in range(cols):
                    if visited[r][c] or inp[r][c] == bg:
                        continue
                    queue = deque([(r, c)])
                    visited[r][c] = True
                    pixels = [(r, c)]
                    color = inp[r][c]
                    while queue:
                        cr, cc = queue.popleft()
                        for dr, dc in deltas:
                            nr, nc = cr+dr, cc+dc
                            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and inp[nr][nc] == color:
                                visited[nr][nc] = True
                                queue.append((nr, nc))
                                pixels.append((nr, nc))
                    
                    # Fill bbox
                    min_r = min(p[0] for p in pixels)
                    max_r = max(p[0] for p in pixels)
                    min_c = min(p[1] for p in pixels)
                    max_c = max(p[1] for p in pixels)
                    
                    for fr in range(min_r, max_r+1):
                        for fc in range(min_c, max_c+1):
                            if result[fr][fc] == bg:
                                result[fr][fc] = color
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            conn = connectivity
            def make_solver(c, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = _copy(test_input)
                    visited = [[False]*cols for _ in range(rows)]
                    deltas = [(-1,0),(1,0),(0,-1),(0,1)] if c == 4 else [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
                    
                    for r in range(rows):
                        for cc in range(cols):
                            if visited[r][cc] or test_input[r][cc] == bg_val:
                                continue
                            queue = deque([(r, cc)])
                            visited[r][cc] = True
                            pixels = [(r, cc)]
                            color = test_input[r][cc]
                            while queue:
                                cr, ccc = queue.popleft()
                                for dr, dc in deltas:
                                    nr, nc = cr+dr, ccc+dc
                                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and test_input[nr][nc] == color:
                                        visited[nr][nc] = True
                                        queue.append((nr, nc))
                                        pixels.append((nr, nc))
                            
                            min_r = min(p[0] for p in pixels)
                            max_r = max(p[0] for p in pixels)
                            min_c = min(p[1] for p in pixels)
                            max_c = max(p[1] for p in pixels)
                            
                            for fr in range(min_r, max_r+1):
                                for fc in range(min_c, max_c+1):
                                    if result[fr][fc] == bg_val:
                                        result[fr][fc] = color
                    return result
                return solver
            return make_solver(conn, bg)
    
    return None


# ================================================================
# STRATEGY 4: Extend lines from non-bg pixels to edges
# ================================================================

def _strategy_extend_lines(task: dict) -> Optional[Callable]:
    """Extend non-bg pixels in all 4 directions until hitting another non-bg."""
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Try: extend in each direction
    for directions in [
        [(0,1),(0,-1)],           # horizontal only
        [(1,0),(-1,0)],           # vertical only
        [(0,1),(0,-1),(1,0),(-1,0)],  # all 4
        [(0,1)],                  # right only
        [(0,-1)],                 # left only
        [(1,0)],                  # down only
        [(-1,0)],                 # up only
    ]:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            result = _copy(inp)
            
            for r in range(rows):
                for c in range(cols):
                    if inp[r][c] != bg:
                        color = inp[r][c]
                        for dr, dc in directions:
                            nr, nc = r+dr, c+dc
                            while 0 <= nr < rows and 0 <= nc < cols and result[nr][nc] == bg:
                                result[nr][nc] = color
                                nr += dr
                                nc += dc
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            dirs = directions
            def make_solver(d, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = _copy(test_input)
                    for r in range(rows):
                        for c in range(cols):
                            if test_input[r][c] != bg_val:
                                color = test_input[r][c]
                                for dr, dc in d:
                                    nr, nc = r+dr, c+dc
                                    while 0 <= nr < rows and 0 <= nc < cols and result[nr][nc] == bg_val:
                                        result[nr][nc] = color
                                        nr += dr
                                        nc += dc
                    return result
                return solver
            return make_solver(dirs, bg)
    
    # Try: extend until hitting edge (not another non-bg)
    for directions in [
        [(0,1),(0,-1),(1,0),(-1,0)],
        [(0,1),(0,-1)],
        [(1,0),(-1,0)],
    ]:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            result = _copy(inp)
            
            for r in range(rows):
                for c in range(cols):
                    if inp[r][c] != bg:
                        color = inp[r][c]
                        for dr, dc in directions:
                            nr, nc = r+dr, c+dc
                            while 0 <= nr < rows and 0 <= nc < cols:
                                if result[nr][nc] == bg:
                                    result[nr][nc] = color
                                nr += dr
                                nc += dc
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            dirs = directions
            def make_solver(d, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = _copy(test_input)
                    for r in range(rows):
                        for c in range(cols):
                            if test_input[r][c] != bg_val:
                                color = test_input[r][c]
                                for dr, dc in d:
                                    nr, nc = r+dr, c+dc
                                    while 0 <= nr < rows and 0 <= nc < cols:
                                        if result[nr][nc] == bg_val:
                                            result[nr][nc] = color
                                        nr += dr
                                        nc += dc
                    return result
                return solver
            return make_solver(dirs, bg)
    
    return None


# ================================================================
# STRATEGY 5: Grow/spread pattern (cellular automata style)
# ================================================================

def _strategy_grow(task: dict) -> Optional[Callable]:
    """
    Non-bg cells spread to adjacent bg cells.
    May need multiple iterations.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Try 1 to 30 iterations of spreading
    for max_iter in range(1, 31):
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            grid = _copy(inp)
            
            for iteration in range(max_iter):
                new_grid = _copy(grid)
                changed = False
                for r in range(rows):
                    for c in range(cols):
                        if grid[r][c] == bg:
                            # Check neighbors
                            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                                nr, nc = r+dr, c+dc
                                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != bg:
                                    new_grid[r][c] = grid[nr][nc]
                                    changed = True
                                    break
                grid = new_grid
                if not changed:
                    break
            
            if not _grid_equal(grid, out):
                all_match = False
                break
        
        if all_match:
            mi = max_iter
            def make_solver(iters, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    grid = _copy(test_input)
                    for _ in range(iters):
                        new_grid = _copy(grid)
                        changed = False
                        for r in range(rows):
                            for c in range(cols):
                                if grid[r][c] == bg_val:
                                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                                        nr, nc = r+dr, c+dc
                                        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != bg_val:
                                            new_grid[r][c] = grid[nr][nc]
                                            changed = True
                                            break
                        grid = new_grid
                        if not changed:
                            break
                    return grid
                return solver
            return make_solver(mi, bg)
    
    return None


# ================================================================
# STRATEGY 6: Pattern stamp/template fill
# ================================================================

def _strategy_template_fill(task: dict) -> Optional[Callable]:
    """
    A small pattern/template is stamped at specific locations.
    Detect template from train, find stamp locations, apply.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Find changed cells
    pair0 = train[0]
    inp0, out0 = pair0['input'], pair0['output']
    rows, cols = len(inp0), len(inp0[0])
    
    diff_cells = []
    for r in range(rows):
        for c in range(cols):
            if inp0[r][c] != out0[r][c]:
                diff_cells.append((r, c, out0[r][c]))
    
    if not diff_cells or len(diff_cells) > rows * cols * 0.3:
        return None
    
    # Find non-bg pixels in input (potential anchor points)
    anchors = []
    for r in range(rows):
        for c in range(cols):
            if inp0[r][c] != bg:
                anchors.append((r, c, inp0[r][c]))
    
    if not anchors:
        return None
    
    # Try: for each anchor, compute offset pattern of diffs
    for ar, ac, acolor in anchors:
        pattern = [(r - ar, c - ac, v) for r, c, v in diff_cells]
        
        # Check: does this pattern work for ALL train pairs?
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            r2, c2 = len(inp), len(inp[0])
            result = _copy(inp)
            
            # Find anchors of same color
            for r in range(r2):
                for c in range(c2):
                    if inp[r][c] == acolor:
                        # Apply pattern
                        for dr, dc, v in pattern:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < r2 and 0 <= nc < c2:
                                result[nr][nc] = v
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            ac_color = acolor
            pat = pattern
            def make_solver(color, p, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = _copy(test_input)
                    for r in range(rows):
                        for c in range(cols):
                            if test_input[r][c] == color:
                                for dr, dc, v in p:
                                    nr, nc = r + dr, c + dc
                                    if 0 <= nr < rows and 0 <= nc < cols:
                                        result[nr][nc] = v
                    return result
                return solver
            return make_solver(ac_color, pat, bg)
    
    return None


# ================================================================
# MAIN SOLVER
# ================================================================

def solve_fill_patterns(task: dict) -> Optional[Grid]:
    """Fill Pattern solver - main entry."""
    strategies = [
        ('flood_fill_adv', _strategy_flood_fill_advanced),
        ('connect_lines', _strategy_connect_lines),
        ('fill_bbox', _strategy_fill_bbox),
        ('extend_lines', _strategy_extend_lines),
        ('grow', _strategy_grow),
        ('template_fill', _strategy_template_fill),
    ]
    
    for name, sfn in strategies:
        try:
            solver_fn = sfn(task)
            if solver_fn is not None:
                result = solver_fn(task['test'][0]['input'])
                if result is not None and len(result) > 0 and len(result[0]) > 0:
                    return result
        except Exception:
            continue
    
    return None




def solve_fill_patterns_task(task: dict):
    """
    Ensemble-compatible wrapper.
    Learns rule from train, applies to all train+test inputs.
    Returns dict with train_predictions and test_predictions.
    """
    try:
        strategies = [_strategy_flood_fill_advanced, _strategy_connect_lines, _strategy_fill_bbox, _strategy_extend_lines, _strategy_grow, _strategy_template_fill]
        
        # Find a strategy that works
        solver_fn = None
        for sfn in strategies:
            try:
                fn = sfn(task)
                if fn is not None:
                    solver_fn = fn
                    break
            except Exception:
                continue
        
        if solver_fn is None:
            return None
        
        # Apply to train inputs
        train_preds = []
        for pair in task.get("train", []):
            try:
                pred = solver_fn(pair["input"])
                if pred is None:
                    return None
                train_preds.append(pred)
            except Exception:
                return None
        
        # Apply to test inputs
        test_preds = []
        for t in task.get("test", []):
            try:
                pred = solver_fn(t["input"])
                if pred is None:
                    return None
                test_preds.append(pred)
            except Exception:
                return None
        
        return {
            "train_predictions": train_preds,
            "test_predictions": test_preds,
        }
    except Exception:
        return None
