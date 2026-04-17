"""
Stamp/Template Pattern Solver
===============================
Tasks where each non-bg pixel generates a pattern around it.
The pattern depends on the pixel's color.

Also handles:
- Enclosed region fill with color based on region properties
- Pattern expansion (grow a small pattern into a larger one)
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
# STRATEGY 1: Color-dependent stamp patterns
# ================================================================

def _strategy_color_stamp(task: dict) -> Optional[Callable]:
    """
    Each non-bg pixel of color C stamps a pattern around it.
    Learn the pattern per color from train examples.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Find non-bg pixels in input (these are the "stamps")
    # For each color, learn what pattern appears around it
    # Pattern = list of (dr, dc, fill_color) relative to the stamp pixel
    
    color_patterns = {}
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        rows, cols = len(inp), len(inp[0])
        
        # Find stamp pixels (non-bg in input)
        stamps = []
        for r in range(rows):
            for c in range(cols):
                if inp[r][c] != bg:
                    stamps.append((r, c, inp[r][c]))
        
        # For each stamp, find what changed around it
        for sr, sc, scolor in stamps:
            pattern = []
            # Check a radius around the stamp
            radius = max(rows, cols)
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = sr + dr, sc + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if inp[nr][nc] == bg and out[nr][nc] != bg:
                            pattern.append((dr, dc, out[nr][nc]))
            
            if pattern:
                pattern_key = tuple(sorted(pattern))
                if scolor in color_patterns:
                    if color_patterns[scolor] != pattern_key:
                        # Inconsistent - try relative pattern
                        # Could be boundary effects
                        pass
                else:
                    color_patterns[scolor] = pattern_key
    
    if not color_patterns:
        return None
    
    # Validate: apply patterns to all train pairs
    def apply_stamps(grid, patterns, bg_val):
        rows, cols = len(grid), len(grid[0])
        result = _copy(grid)
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] != bg_val and grid[r][c] in patterns:
                    for dr, dc, fill_color in patterns[grid[r][c]]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if result[nr][nc] == bg_val:
                                result[nr][nc] = fill_color
        return result
    
    # Convert back from tuple to list format
    patterns_dict = {}
    for color, pat_tuple in color_patterns.items():
        patterns_dict[color] = list(pat_tuple)
    
    all_match = True
    for pair in train:
        result = apply_stamps(pair['input'], patterns_dict, bg)
        if not _grid_equal(result, pair['output']):
            all_match = False
            break
    
    if all_match:
        pd = patterns_dict
        def solver(test_input):
            return apply_stamps(test_input, pd, bg)
        return solver
    
    # Try with overwrite (stamps can overwrite each other)
    all_match = True
    for pair in train:
        result = apply_stamps(pair['input'], patterns_dict, bg)
        if not _grid_equal(result, pair['output']):
            all_match = False
            break
    
    if not all_match:
        return None
    
    return None


# ================================================================
# STRATEGY 2: Enclosed region fill by property
# ================================================================

def _find_enclosed_regions(grid: Grid, border_color: int, bg: int) -> List[Dict]:
    """Find regions enclosed by a specific border color."""
    rows, cols = len(grid), len(grid[0])
    visited = [[False]*cols for _ in range(rows)]
    regions = []
    
    for r in range(rows):
        for c in range(cols):
            if visited[r][c] or grid[r][c] != bg:
                continue
            
            # BFS to find connected bg region
            queue = deque([(r, c)])
            visited[r][c] = True
            cells = [(r, c)]
            border_cells = set()
            touches_grid_edge = False
            
            while queue:
                cr, cc = queue.popleft()
                
                if cr == 0 or cr == rows-1 or cc == 0 or cc == cols-1:
                    touches_grid_edge = True
                
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = cr+dr, cc+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if not visited[nr][nc] and grid[nr][nc] == bg:
                            visited[nr][nc] = True
                            queue.append((nr, nc))
                            cells.append((nr, nc))
                        elif grid[nr][nc] != bg:
                            border_cells.add((nr, nc))
                    else:
                        touches_grid_edge = True
            
            # Classify this region
            border_colors = set(grid[br][bc] for br, bc in border_cells)
            
            # Count internal non-bg pixels
            min_r = min(cr for cr, _ in cells)
            max_r = max(cr for cr, _ in cells)
            min_c = min(cc for _, cc in cells)
            max_c = max(cc for _, cc in cells)
            
            internal_nonbg = []
            cell_set = set(cells)
            for br, bc in border_cells:
                if min_r <= br <= max_r and min_c <= bc <= max_c:
                    internal_nonbg.append((br, bc, grid[br][bc]))
            
            regions.append({
                'cells': cells,
                'border_cells': border_cells,
                'border_colors': border_colors,
                'touches_edge': touches_grid_edge,
                'area': len(cells),
                'bbox': (min_r, min_c, max_r, max_c),
                'bbox_area': (max_r - min_r + 1) * (max_c - min_c + 1),
                'internal_nonbg': internal_nonbg,
                'has_internal': len(internal_nonbg) > 0,
            })
    
    return regions


def _strategy_region_fill_by_property(task: dict) -> Optional[Callable]:
    """
    Fill enclosed bg regions with a color that depends on region properties.
    E.g., large regions get color A, small regions get color B.
    Or: regions with internal pixels get color X, without get color Y.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Only bg cells should change
    for pair in train:
        inp, out = pair['input'], pair['output']
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] != out[r][c] and inp[r][c] != bg:
                    return None
    
    # For each border color, try to find fill rules
    all_colors = set()
    for pair in train:
        for row in pair['input']:
            for c in row:
                if c != bg:
                    all_colors.add(c)
    
    for border_color in all_colors:
        region_fills = []
        valid = True
        
        for pair in train:
            inp, out = pair['input'], pair['output']
            regions = _find_enclosed_regions(inp, border_color, bg)
            
            for region in regions:
                if region['touches_edge']:
                    continue
                
                # What color are these cells in output?
                fill_colors = Counter()
                for r, c in region['cells']:
                    if out[r][c] != bg:
                        fill_colors[out[r][c]] += 1
                
                if not fill_colors:
                    continue
                
                if len(fill_colors) > 1:
                    valid = False
                    break
                
                fc = fill_colors.most_common(1)[0][0]
                region_fills.append({
                    'area': region['area'],
                    'has_internal': region['has_internal'],
                    'n_internal': len(region['internal_nonbg']),
                    'fill_color': fc,
                })
            
            if not valid:
                break
        
        if not valid or not region_fills:
            continue
        
        # Try rules: fill color based on area
        # Rule: has_internal -> color A, no internal -> color B
        fills_with = [rf for rf in region_fills if rf['has_internal']]
        fills_without = [rf for rf in region_fills if not rf['has_internal']]
        
        if fills_with and fills_without:
            colors_with = set(rf['fill_color'] for rf in fills_with)
            colors_without = set(rf['fill_color'] for rf in fills_without)
            
            if len(colors_with) == 1 and len(colors_without) == 1:
                cw = colors_with.pop()
                cwout = colors_without.pop()
                
                bc = border_color
                def make_solver(b_color, c_with, c_without, bg_val):
                    def solver(test_input):
                        result = _copy(test_input)
                        regions = _find_enclosed_regions(test_input, b_color, bg_val)
                        for region in regions:
                            if region['touches_edge']:
                                continue
                            fc = c_with if region['has_internal'] else c_without
                            for r, c in region['cells']:
                                result[r][c] = fc
                        return result
                    return solver
                
                s = make_solver(bc, cw, cwout, bg)
                if all(_grid_equal(s(p['input']), p['output']) for p in train):
                    return s
        
        # Rule: fill color based on area (size of enclosed region)
        area_to_color = {}
        area_consistent = True
        for rf in region_fills:
            a = rf['area']
            fc = rf['fill_color']
            if a in area_to_color:
                if area_to_color[a] != fc:
                    area_consistent = False
                    break
            else:
                area_to_color[a] = fc
        
        if area_consistent and area_to_color:
            bc = border_color
            a2c = dict(area_to_color)
            def make_solver(b_color, area_map, bg_val):
                def solver(test_input):
                    result = _copy(test_input)
                    regions = _find_enclosed_regions(test_input, b_color, bg_val)
                    for region in regions:
                        if region['touches_edge']:
                            continue
                        if region['area'] in area_map:
                            fc = area_map[region['area']]
                            for r, c in region['cells']:
                                result[r][c] = fc
                    return result
                return solver
            
            s = make_solver(bc, a2c, bg)
            if all(_grid_equal(s(p['input']), p['output']) for p in train):
                return s
        
        # Rule: fill all enclosed regions same color
        fill_colors = set(rf['fill_color'] for rf in region_fills)
        if len(fill_colors) == 1:
            fc = fill_colors.pop()
            bc = border_color
            def make_solver(b_color, fill_c, bg_val):
                def solver(test_input):
                    result = _copy(test_input)
                    regions = _find_enclosed_regions(test_input, b_color, bg_val)
                    for region in regions:
                        if region['touches_edge']:
                            continue
                        for r, c in region['cells']:
                            result[r][c] = fill_c
                    return result
                return solver
            
            s = make_solver(bc, fc, bg)
            if all(_grid_equal(s(p['input']), p['output']) for p in train):
                return s
    
    # Try without specific border color (any non-bg border)
    region_fills = []
    valid = True
    for pair in train:
        inp, out = pair['input'], pair['output']
        rows, cols = len(inp), len(inp[0])
        
        # Find all enclosed bg regions
        visited = [[False]*cols for _ in range(rows)]
        border_reachable = [[False]*cols for _ in range(rows)]
        queue = deque()
        
        for r in range(rows):
            for c in range(cols):
                if (r == 0 or r == rows-1 or c == 0 or c == cols-1) and inp[r][c] == bg:
                    border_reachable[r][c] = True
                    queue.append((r, c))
        
        while queue:
            r, c = queue.popleft()
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < rows and 0 <= nc < cols and not border_reachable[nr][nc] and inp[nr][nc] == bg:
                    border_reachable[nr][nc] = True
                    queue.append((nr, nc))
        
        for r in range(rows):
            for c in range(cols):
                if inp[r][c] == bg and not border_reachable[r][c] and not visited[r][c]:
                    # BFS for this enclosed region
                    region_cells = []
                    q = deque([(r, c)])
                    visited[r][c] = True
                    border_pixels = []
                    
                    while q:
                        cr, cc = q.popleft()
                        region_cells.append((cr, cc))
                        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                            nr, nc = cr+dr, cc+dc
                            if 0 <= nr < rows and 0 <= nc < cols:
                                if not visited[nr][nc] and inp[nr][nc] == bg and not border_reachable[nr][nc]:
                                    visited[nr][nc] = True
                                    q.append((nr, nc))
                                elif inp[nr][nc] != bg:
                                    border_pixels.append((nr, nc))
                    
                    # What fill color?
                    fill_colors = Counter(out[cr][cc] for cr, cc in region_cells if out[cr][cc] != bg)
                    if not fill_colors:
                        continue
                    if len(fill_colors) > 1:
                        valid = False
                        break
                    
                    fc = fill_colors.most_common(1)[0][0]
                    # Count internal non-bg
                    n_internal = sum(1 for cr, cc in region_cells 
                                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
                                    if 0 <= cr+dr < rows and 0 <= cc+dc < cols 
                                    and inp[cr+dr][cc+dc] != bg 
                                    and not border_reachable[cr+dr][cc+dc])
                    
                    region_fills.append({
                        'area': len(region_cells),
                        'fill_color': fc,
                        'n_internal': n_internal,
                    })
            if not valid:
                break
        if not valid:
            break
    
    if valid and region_fills:
        # Try: area -> color
        a2c = {}
        ok = True
        for rf in region_fills:
            if rf['area'] in a2c:
                if a2c[rf['area']] != rf['fill_color']:
                    ok = False
                    break
            else:
                a2c[rf['area']] = rf['fill_color']
        
        if ok and a2c:
            def make_solver(area_map, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = _copy(test_input)
                    
                    border_reachable = [[False]*cols for _ in range(rows)]
                    queue = deque()
                    for r in range(rows):
                        for c in range(cols):
                            if (r == 0 or r == rows-1 or c == 0 or c == cols-1) and test_input[r][c] == bg_val:
                                border_reachable[r][c] = True
                                queue.append((r, c))
                    while queue:
                        r, c = queue.popleft()
                        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                            nr, nc = r+dr, c+dc
                            if 0 <= nr < rows and 0 <= nc < cols and not border_reachable[nr][nc] and test_input[nr][nc] == bg_val:
                                border_reachable[nr][nc] = True
                                queue.append((nr, nc))
                    
                    visited = [[False]*cols for _ in range(rows)]
                    for r in range(rows):
                        for c in range(cols):
                            if test_input[r][c] == bg_val and not border_reachable[r][c] and not visited[r][c]:
                                region = []
                                q = deque([(r, c)])
                                visited[r][c] = True
                                while q:
                                    cr, cc = q.popleft()
                                    region.append((cr, cc))
                                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                                        nr, nc = cr+dr, cc+dc
                                        if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and test_input[nr][nc] == bg_val and not border_reachable[nr][nc]:
                                            visited[nr][nc] = True
                                            q.append((nr, nc))
                                
                                area = len(region)
                                if area in area_map:
                                    for cr, cc in region:
                                        result[cr][cc] = area_map[area]
                    return result
                return solver
            
            s = make_solver(a2c, bg)
            if all(_grid_equal(s(p['input']), p['output']) for p in train):
                return s
    
    return None


# ================================================================
# MAIN
# ================================================================

def solve_stamp_patterns(task: dict) -> Optional[Grid]:
    strategies = [
        ('color_stamp', _strategy_color_stamp),
        ('region_fill_property', _strategy_region_fill_by_property),
    ]
    
    for name, sfn in strategies:
        try:
            fn = sfn(task)
            if fn:
                result = fn(task['test'][0]['input'])
                if result and len(result) > 0 and len(result[0]) > 0:
                    return result
        except:
            continue
    return None


def solve_stamp_patterns_task(task: dict):
    """Ensemble-compatible wrapper."""
    try:
        strategies = [_strategy_color_stamp, _strategy_region_fill_by_property]
        
        solver_fn = None
        for sfn in strategies:
            try:
                fn = sfn(task)
                if fn is not None:
                    solver_fn = fn
                    break
            except:
                continue
        
        if solver_fn is None:
            return None
        
        train_preds = []
        for pair in task.get("train", []):
            try:
                pred = solver_fn(pair["input"])
                if pred is None:
                    return None
                train_preds.append(pred)
            except:
                return None
        
        test_preds = []
        for t in task.get("test", []):
            try:
                pred = solver_fn(t["input"])
                if pred is None:
                    return None
                test_preds.append(pred)
            except:
                return None
        
        return {
            "train_predictions": train_preds,
            "test_predictions": test_preds,
        }
    except:
        return None
