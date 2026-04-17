"""
Pattern Induction Engine
=========================
For same-size tasks (input.shape == output.shape).
Learns transformation rules by analyzing cell-level changes.

Strategies:
1. Color mapping (global, per-position, conditional)
2. Neighborhood rules (output depends on surrounding cells)
3. Majority/minority replacement
4. Border/interior rules
5. Connected component recoloring
6. Symmetry enforcement
7. Gravity/compaction
8. Line/row/column operations
"""

from typing import Optional, List, Dict, Tuple, Callable, Set
from collections import Counter, defaultdict

Grid = List[List[int]]


def _grid_equal(a: Grid, b: Grid) -> bool:
    if len(a) != len(b):
        return False
    return all(list(ra) == list(rb) for ra, rb in zip(a, b))


def _detect_bg(grid: Grid) -> int:
    flat = [c for row in grid for c in row]
    return Counter(flat).most_common(1)[0][0]


# ================================================================
# STRATEGY 1: Conditional color mapping
# ================================================================

def _strategy_conditional_color(task: dict) -> Optional[Callable]:
    """
    For each cell: output_color = f(input_color, some_condition)
    Conditions: neighbor count, is_border, is_enclosed, row/col parity
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    # Check same size
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Collect all (input_color, condition_features) -> output_color
    # Try: condition = number of same-colored neighbors
    
    rules_by_condition = {}
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        rows, cols = len(inp), len(inp[0])
        
        for r in range(rows):
            for c in range(cols):
                ic = inp[r][c]
                oc = out[r][c]
                
                # Count same-color 4-neighbors
                same_n = 0
                total_n = 0
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        total_n += 1
                        if inp[nr][nc] == ic:
                            same_n += 1
                
                # Is border of grid?
                is_border = (r == 0 or r == rows-1 or c == 0 or c == cols-1)
                
                # Count non-bg neighbors
                nonbg_n = 0
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if inp[nr][nc] != bg:
                            nonbg_n += 1
                
                key = (ic, same_n, is_border, nonbg_n)
                
                if key in rules_by_condition:
                    if rules_by_condition[key] != oc:
                        rules_by_condition[key] = None  # Inconsistent
                else:
                    rules_by_condition[key] = oc
    
    # Remove inconsistent rules
    rules_by_condition = {k: v for k, v in rules_by_condition.items() if v is not None}
    
    if not rules_by_condition:
        return None
    
    def solver(test_input):
        rows, cols = len(test_input), len(test_input[0])
        result = [row[:] for row in test_input]
        
        for r in range(rows):
            for c in range(cols):
                ic = test_input[r][c]
                same_n = 0
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if test_input[nr][nc] == ic:
                            same_n += 1
                is_border = (r == 0 or r == rows-1 or c == 0 or c == cols-1)
                nonbg_n = 0
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if test_input[nr][nc] != bg:
                            nonbg_n += 1
                
                key = (ic, same_n, is_border, nonbg_n)
                if key in rules_by_condition:
                    result[r][c] = rules_by_condition[key]
        
        return result
    
    # Validate
    for pair in train:
        pred = solver(pair['input'])
        if not _grid_equal(pred, pair['output']):
            return None
    
    return solver


# ================================================================
# STRATEGY 2: Row/Column operations
# ================================================================

def _strategy_row_col_ops(task: dict) -> Optional[Callable]:
    """
    Operations that work on entire rows or columns:
    - Sort colors in each row/col
    - Shift/rotate rows/cols
    - Fill row/col based on majority color
    """
    train = task['train']
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    bg = _detect_bg(train[0]['input'])
    
    # Try: sort each row (non-bg values gravity to one side)
    for direction in ['left', 'right']:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            
            result = []
            for r in range(rows):
                row = inp[r][:]
                nonbg = [c for c in row if c != bg]
                bg_count = cols - len(nonbg)
                
                if direction == 'left':
                    new_row = nonbg + [bg] * bg_count
                else:
                    new_row = [bg] * bg_count + nonbg
                result.append(new_row)
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            d = direction
            def make_solver(dir_val, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = []
                    for r in range(rows):
                        row = test_input[r][:]
                        nonbg = [c for c in row if c != bg_val]
                        bg_count = cols - len(nonbg)
                        if dir_val == 'left':
                            result.append(nonbg + [bg_val] * bg_count)
                        else:
                            result.append([bg_val] * bg_count + nonbg)
                    return result
                return solver
            return make_solver(d, bg)
    
    # Try: sort each column
    for direction in ['up', 'down']:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            
            result = [[bg]*cols for _ in range(rows)]
            for c in range(cols):
                col = [inp[r][c] for r in range(rows)]
                nonbg = [v for v in col if v != bg]
                bg_count = rows - len(nonbg)
                
                if direction == 'up':
                    new_col = nonbg + [bg] * bg_count
                else:
                    new_col = [bg] * bg_count + nonbg
                
                for r in range(rows):
                    result[r][c] = new_col[r]
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            d = direction
            def make_solver(dir_val, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = [[bg_val]*cols for _ in range(rows)]
                    for c in range(cols):
                        col = [test_input[r][c] for r in range(rows)]
                        nonbg = [v for v in col if v != bg_val]
                        bg_count = rows - len(nonbg)
                        if dir_val == 'up':
                            new_col = nonbg + [bg_val] * bg_count
                        else:
                            new_col = [bg_val] * bg_count + nonbg
                        for r in range(rows):
                            result[r][c] = new_col[r]
                    return result
                return solver
            return make_solver(d, bg)
    
    # Try: sort each row preserving relative order (stable gravity)
    for direction in ['left', 'right']:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            
            result = []
            for r in range(rows):
                row = inp[r][:]
                nonbg = [(c, val) for c, val in enumerate(row) if val != bg]
                bg_count = cols - len(nonbg)
                
                vals = [v for _, v in nonbg]
                if direction == 'left':
                    new_row = vals + [bg] * bg_count
                else:
                    new_row = [bg] * bg_count + vals
                result.append(new_row)
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            d = direction
            def make_solver(dir_val, bg_val):
                def solver(test_input):
                    result = []
                    rows, cols = len(test_input), len(test_input[0])
                    for r in range(rows):
                        vals = [v for v in test_input[r] if v != bg_val]
                        bg_count = cols - len(vals)
                        if dir_val == 'left':
                            result.append(vals + [bg_val] * bg_count)
                        else:
                            result.append([bg_val] * bg_count + vals)
                    return result
                return solver
            return make_solver(d, bg)
    
    return None


# ================================================================
# STRATEGY 3: Connected component recoloring
# ================================================================

def _extract_cc(grid: Grid, bg: int, connectivity: int = 4) -> List[Dict]:
    """Extract connected components."""
    rows, cols = len(grid), len(grid[0])
    visited = [[False]*cols for _ in range(rows)]
    components = []
    
    deltas = [(-1,0),(1,0),(0,-1),(0,1)] if connectivity == 4 else [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    
    for r in range(rows):
        for c in range(cols):
            if visited[r][c] or grid[r][c] == bg:
                continue
            queue = [(r,c)]
            visited[r][c] = True
            pixels = []
            while queue:
                cr, cc = queue.pop(0)
                pixels.append((cr, cc))
                for dr, dc in deltas:
                    nr, nc = cr+dr, cc+dc
                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and grid[nr][nc] != bg:
                        visited[nr][nc] = True
                        queue.append((nr, nc))
            
            color = grid[pixels[0][0]][pixels[0][1]]
            colors = set(grid[pr][pc] for pr, pc in pixels)
            min_r = min(p[0] for p in pixels)
            min_c = min(p[1] for p in pixels)
            max_r = max(p[0] for p in pixels)
            max_c = max(p[1] for p in pixels)
            
            components.append({
                'pixels': pixels,
                'color': color,
                'colors': colors,
                'area': len(pixels),
                'bbox': (min_r, min_c, max_r, max_c),
                'bbox_area': (max_r - min_r + 1) * (max_c - min_c + 1),
                'is_mono': len(colors) == 1,
                'center': ((min_r + max_r) / 2, (min_c + max_c) / 2),
            })
    
    return components


def _strategy_cc_recolor(task: dict) -> Optional[Callable]:
    """
    Each connected component gets recolored based on a property.
    Property: size, shape, position, neighbor count, enclosed, etc.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    for connectivity in [4, 8]:
        # For each train pair, get CC and determine what color each becomes
        all_mappings = []
        valid = True
        
        for pair in train:
            inp, out = pair['input'], pair['output']
            ccs = _extract_cc(inp, bg, connectivity)
            
            mappings = []
            for cc in ccs:
                # What color does this CC become in output?
                out_colors = Counter()
                for pr, pc in cc['pixels']:
                    out_colors[out[pr][pc]] += 1
                
                if len(out_colors) != 1:
                    valid = False
                    break
                
                out_color = out_colors.most_common(1)[0][0]
                mappings.append({
                    'area': cc['area'],
                    'bbox_area': cc['bbox_area'],
                    'in_color': cc['color'],
                    'out_color': out_color,
                    'is_mono': cc['is_mono'],
                    'center': cc['center'],
                    'num_colors': len(cc['colors']),
                })
            
            if not valid:
                break
            all_mappings.append(mappings)
        
        if not valid or not all_mappings:
            continue
        
        # Try: recolor based on area (size)
        # Collect (area -> out_color) across all pairs
        area_to_color = {}
        area_consistent = True
        for mappings in all_mappings:
            for m in mappings:
                a = m['area']
                oc = m['out_color']
                if a in area_to_color:
                    if area_to_color[a] != oc:
                        area_consistent = False
                        break
                else:
                    area_to_color[a] = oc
            if not area_consistent:
                break
        
        if area_consistent and area_to_color:
            # Check if this is non-trivial (something actually changes)
            has_change = any(m['in_color'] != m['out_color'] for maps in all_mappings for m in maps)
            if has_change:
                def make_solver(conn, a2c, bg_val):
                    def solver(test_input):
                        ccs = _extract_cc(test_input, bg_val, conn)
                        result = [row[:] for row in test_input]
                        for cc in ccs:
                            if cc['area'] in a2c:
                                new_color = a2c[cc['area']]
                                for pr, pc in cc['pixels']:
                                    result[pr][pc] = new_color
                        return result
                    return solver
                
                s = make_solver(connectivity, area_to_color, bg)
                all_valid = True
                for pair in train:
                    if not _grid_equal(s(pair['input']), pair['output']):
                        all_valid = False
                        break
                if all_valid:
                    return s
        
        # Try: recolor based on area ranking
        for pair_mappings in all_mappings:
            sorted_by_area = sorted(pair_mappings, key=lambda m: m['area'])
        
        rank_to_color = {}
        rank_consistent = True
        for mappings in all_mappings:
            sorted_maps = sorted(mappings, key=lambda m: m['area'])
            for rank, m in enumerate(sorted_maps):
                if rank in rank_to_color:
                    if rank_to_color[rank] != m['out_color']:
                        rank_consistent = False
                        break
                else:
                    rank_to_color[rank] = m['out_color']
            if not rank_consistent:
                break
        
        if rank_consistent and rank_to_color:
            has_change = any(m['in_color'] != m['out_color'] for maps in all_mappings for m in maps)
            if has_change:
                def make_solver(conn, r2c, bg_val):
                    def solver(test_input):
                        ccs = _extract_cc(test_input, bg_val, conn)
                        result = [row[:] for row in test_input]
                        sorted_ccs = sorted(ccs, key=lambda cc: cc['area'])
                        for rank, cc in enumerate(sorted_ccs):
                            if rank in r2c:
                                for pr, pc in cc['pixels']:
                                    result[pr][pc] = r2c[rank]
                        return result
                    return solver
                
                s = make_solver(connectivity, rank_to_color, bg)
                all_valid = True
                for pair in train:
                    if not _grid_equal(s(pair['input']), pair['output']):
                        all_valid = False
                        break
                if all_valid:
                    return s
        
        # Try: recolor based on input color
        color_to_color = {}
        color_consistent = True
        for mappings in all_mappings:
            for m in mappings:
                ic = m['in_color']
                oc = m['out_color']
                if ic in color_to_color:
                    if color_to_color[ic] != oc:
                        color_consistent = False
                        break
                else:
                    color_to_color[ic] = oc
            if not color_consistent:
                break
        
        if color_consistent and color_to_color:
            has_change = any(k != v for k, v in color_to_color.items())
            if has_change:
                def make_solver(c2c, bg_val):
                    def solver(test_input):
                        return [[c2c.get(c, c) for c in row] for row in test_input]
                    return solver
                
                s = make_solver(color_to_color, bg)
                all_valid = True
                for pair in train:
                    if not _grid_equal(s(pair['input']), pair['output']):
                        all_valid = False
                        break
                if all_valid:
                    return s
    
    return None


# ================================================================
# STRATEGY 4: Pixel diff pattern (learn what changes)
# ================================================================

def _strategy_pixel_diff(task: dict) -> Optional[Callable]:
    """
    Analyze exactly which pixels change and why.
    Build rules: if cell has value X and condition Y, change to Z.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Collect changes with rich context
    changes = []
    unchanged = []
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        rows, cols = len(inp), len(inp[0])
        
        for r in range(rows):
            for c in range(cols):
                ic = inp[r][c]
                oc = out[r][c]
                
                # Context features
                neighbors_4 = []
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        neighbors_4.append(inp[nr][nc])
                    else:
                        neighbors_4.append(-1)
                
                neighbors_8 = []
                for dr in [-1,0,1]:
                    for dc in [-1,0,1]:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r+dr, c+dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            neighbors_8.append(inp[nr][nc])
                        else:
                            neighbors_8.append(-1)
                
                ctx = {
                    'val': ic,
                    'out': oc,
                    'n4': tuple(sorted(neighbors_4)),
                    'n8': tuple(sorted(neighbors_8)),
                    'n4_raw': tuple(neighbors_4),
                    'is_bg': ic == bg,
                    'bg_neighbors': sum(1 for n in neighbors_4 if n == bg or n == -1),
                    'nonbg_neighbors': sum(1 for n in neighbors_4 if n != bg and n != -1),
                    'unique_neighbors': len(set(n for n in neighbors_4 if n != -1)),
                    'same_neighbors': sum(1 for n in neighbors_4 if n == ic),
                    'is_border': r == 0 or r == rows-1 or c == 0 or c == cols-1,
                }
                
                if ic != oc:
                    changes.append(ctx)
                else:
                    unchanged.append(ctx)
    
    if not changes:
        return None
    
    # If no cells change, nothing to do
    # If ALL cells change, it's probably a full recolor
    
    # Try to find simple rules
    # Rule 1: Only bg cells change, and they change to a specific color based on neighbor colors
    all_bg_change = all(ch['is_bg'] for ch in changes)
    if all_bg_change:
        # bg cells become X when they have non-bg neighbors
        # Group by (non-bg neighbor colors) -> output color
        neighbor_color_rule = {}
        consistent = True
        for ch in changes:
            # What non-bg neighbors does this cell have?
            key = ch['n4']
            if key in neighbor_color_rule:
                if neighbor_color_rule[key] != ch['out']:
                    consistent = False
                    break
            else:
                neighbor_color_rule[key] = ch['out']
        
        if consistent:
            def solver(test_input):
                rows, cols = len(test_input), len(test_input[0])
                result = [row[:] for row in test_input]
                for r in range(rows):
                    for c in range(cols):
                        if test_input[r][c] == bg:
                            n4 = []
                            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                                nr, nc = r+dr, c+dc
                                if 0 <= nr < rows and 0 <= nc < cols:
                                    n4.append(test_input[nr][nc])
                                else:
                                    n4.append(-1)
                            key = tuple(sorted(n4))
                            if key in neighbor_color_rule:
                                result[r][c] = neighbor_color_rule[key]
                return result
            
            all_valid = True
            for pair in train:
                if not _grid_equal(solver(pair['input']), pair['output']):
                    all_valid = False
                    break
            if all_valid:
                return solver
    
    # Rule 2: Non-bg cells change color based on their current color + neighbor context
    all_nonbg_change = all(not ch['is_bg'] for ch in changes)
    if all_nonbg_change:
        # (current_color, some_feature) -> new_color
        for feature_name in ['same_neighbors', 'nonbg_neighbors', 'bg_neighbors', 'unique_neighbors']:
            rule = {}
            consistent = True
            for ch in changes:
                key = (ch['val'], ch[feature_name])
                if key in rule:
                    if rule[key] != ch['out']:
                        consistent = False
                        break
                else:
                    rule[key] = ch['out']
            
            # Also check unchanged cells don't conflict
            if consistent:
                for unch in unchanged:
                    key = (unch['val'], unch[feature_name])
                    if key in rule and rule[key] != unch['val']:
                        consistent = False
                        break
            
            if consistent and rule:
                fn = feature_name
                def make_solver(r, feat, bg_val):
                    def solver(test_input):
                        rows, cols = len(test_input), len(test_input[0])
                        result = [row[:] for row in test_input]
                        for rr in range(rows):
                            for cc in range(cols):
                                val = test_input[rr][cc]
                                if val == bg_val:
                                    continue
                                
                                n4 = []
                                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                                    nr, nc = rr+dr, cc+dc
                                    if 0 <= nr < rows and 0 <= nc < cols:
                                        n4.append(test_input[nr][nc])
                                    else:
                                        n4.append(-1)
                                
                                if feat == 'same_neighbors':
                                    fval = sum(1 for n in n4 if n == val)
                                elif feat == 'nonbg_neighbors':
                                    fval = sum(1 for n in n4 if n != bg_val and n != -1)
                                elif feat == 'bg_neighbors':
                                    fval = sum(1 for n in n4 if n == bg_val or n == -1)
                                elif feat == 'unique_neighbors':
                                    fval = len(set(n for n in n4 if n != -1))
                                else:
                                    fval = 0
                                
                                key = (val, fval)
                                if key in r:
                                    result[rr][cc] = r[key]
                        
                        return result
                    return solver
                
                s = make_solver(rule, fn, bg)
                all_valid = True
                for pair in train:
                    if not _grid_equal(s(pair['input']), pair['output']):
                        all_valid = False
                        break
                if all_valid:
                    return s
    
    return None


# ================================================================
# STRATEGY 5: Downscale/compression
# ================================================================

def _strategy_downscale(task: dict) -> Optional[Callable]:
    """
    Output is a downscaled version of input.
    Each NxN block maps to one cell.
    """
    train = task['train']
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        ih, iw = len(inp), len(inp[0])
        oh, ow = len(out), len(out[0])
        
        if ih == 0 or iw == 0 or oh == 0 or ow == 0:
            return None
        if ih % oh != 0 or iw % ow != 0:
            return None
    
    # Determine scale factor
    pair0 = train[0]
    sh = len(pair0['input']) // len(pair0['output'])
    sw = len(pair0['input'][0]) // len(pair0['output'][0])
    
    if sh != sw:
        # Try non-square scaling anyway
        pass
    
    # Try different aggregation methods
    bg = _detect_bg(train[0]['input'])
    
    aggregations = {
        'majority': lambda cells: Counter(cells).most_common(1)[0][0],
        'nonbg_majority': lambda cells: Counter(c for c in cells if c != bg).most_common(1)[0][0] if any(c != bg for c in cells) else bg,
        'max': lambda cells: max(cells),
        'min_nonbg': lambda cells: min((c for c in cells if c != bg), default=bg),
        'any_nonbg': lambda cells: next((c for c in cells if c != bg), bg),
        'center': lambda cells: cells[len(cells)//2],
    }
    
    for agg_name, agg_fn in aggregations.items():
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            ih, iw = len(inp), len(inp[0])
            oh, ow = len(out), len(out[0])
            
            result = []
            for r in range(oh):
                row = []
                for c in range(ow):
                    # Collect cells in this block
                    cells = []
                    for dr in range(sh):
                        for dc in range(sw):
                            cells.append(inp[r*sh + dr][c*sw + dc])
                    try:
                        row.append(agg_fn(cells))
                    except:
                        all_match = False
                        break
                if not all_match:
                    break
                result.append(row)
            
            if not all_match:
                break
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            def make_solver(scale_h, scale_w, agg):
                def solver(test_input):
                    ih, iw = len(test_input), len(test_input[0])
                    oh = ih // scale_h
                    ow = iw // scale_w
                    if oh == 0 or ow == 0:
                        return None
                    result = []
                    for r in range(oh):
                        row = []
                        for c in range(ow):
                            cells = []
                            for dr in range(scale_h):
                                for dc in range(scale_w):
                                    rr, cc = r*scale_h + dr, c*scale_w + dc
                                    if rr < ih and cc < iw:
                                        cells.append(test_input[rr][cc])
                            try:
                                row.append(agg(cells))
                            except:
                                row.append(0)
                        result.append(row)
                    return result
                return solver
            return make_solver(sh, sw, agg_fn)
    
    return None


# ================================================================
# STRATEGY 6: Upscale/expansion
# ================================================================

def _strategy_upscale(task: dict) -> Optional[Callable]:
    """Output is an upscaled version of input (each cell becomes NxN block)."""
    train = task['train']
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        oh, ow = len(out), len(out[0])
        ih, iw = len(inp), len(inp[0])
        
        if oh == 0 or ow == 0 or ih == 0 or iw == 0:
            return None
        if oh % ih != 0 or ow % iw != 0:
            return None
    
    pair0 = train[0]
    sh = len(pair0['output']) // len(pair0['input'])
    sw = len(pair0['output'][0]) // len(pair0['input'][0])
    
    # Simple block fill
    all_match = True
    for pair in train:
        inp, out = pair['input'], pair['output']
        ih, iw = len(inp), len(inp[0])
        
        result = []
        for r in range(ih):
            for dr in range(sh):
                row = []
                for c in range(iw):
                    for dc in range(sw):
                        row.append(inp[r][c])
                result.append(row)
        
        if not _grid_equal(result, out):
            all_match = False
            break
    
    if all_match:
        def make_solver(scale_h, scale_w):
            def solver(test_input):
                ih, iw = len(test_input), len(test_input[0])
                result = []
                for r in range(ih):
                    for dr in range(scale_h):
                        row = []
                        for c in range(iw):
                            for dc in range(scale_w):
                                row.append(test_input[r][c])
                        result.append(row)
                return result
            return solver
        return make_solver(sh, sw)
    
    return None


# ================================================================
# STRATEGY 7: Tiling (output = input repeated NxM times)
# ================================================================

def _strategy_tiling(task: dict) -> Optional[Callable]:
    """Output is input tiled NxM times."""
    train = task['train']
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        ih, iw = len(inp), len(inp[0])
        oh, ow = len(out), len(out[0])
        
        if oh % ih != 0 or ow % iw != 0:
            return None
        
        th = oh // ih
        tw = ow // iw
        
        # Check tiling
        match = True
        for r in range(oh):
            for c in range(ow):
                if out[r][c] != inp[r % ih][c % iw]:
                    match = False
                    break
            if not match:
                break
        
        if not match:
            return None
    
    def solver(test_input):
        ih, iw = len(test_input), len(test_input[0])
        # Use same tile factors as first train
        p0 = train[0]
        th = len(p0['output']) // len(p0['input'])
        tw = len(p0['output'][0]) // len(p0['input'][0])
        
        result = []
        for r in range(ih * th):
            row = []
            for c in range(iw * tw):
                row.append(test_input[r % ih][c % iw])
            result.append(row)
        return result
    
    # Validate
    for pair in train:
        if not _grid_equal(solver(pair['input']), pair['output']):
            return None
    return solver


# ================================================================
# STRATEGY 8: Mirror completion (half-mirror)
# ================================================================

def _strategy_mirror_complete(task: dict) -> Optional[Callable]:
    """
    Output is input but with one half mirrored to complete symmetry.
    """
    train = task['train']
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    bg = _detect_bg(train[0]['input'])
    
    # Try: mirror left->right
    for mirror_type in ['lr', 'rl', 'tb', 'bt']:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            result = [row[:] for row in inp]
            
            if mirror_type == 'lr':
                for r in range(rows):
                    for c in range(cols // 2):
                        result[r][cols - 1 - c] = inp[r][c]
            elif mirror_type == 'rl':
                for r in range(rows):
                    for c in range(cols // 2):
                        result[r][c] = inp[r][cols - 1 - c]
            elif mirror_type == 'tb':
                for r in range(rows // 2):
                    result[rows - 1 - r] = inp[r][:]
            elif mirror_type == 'bt':
                for r in range(rows // 2):
                    result[r] = inp[rows - 1 - r][:]
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            mt = mirror_type
            def make_solver(mtype):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = [row[:] for row in test_input]
                    if mtype == 'lr':
                        for r in range(rows):
                            for c in range(cols // 2):
                                result[r][cols-1-c] = test_input[r][c]
                    elif mtype == 'rl':
                        for r in range(rows):
                            for c in range(cols // 2):
                                result[r][c] = test_input[r][cols-1-c]
                    elif mtype == 'tb':
                        for r in range(rows // 2):
                            result[rows-1-r] = test_input[r][:]
                    elif mtype == 'bt':
                        for r in range(rows // 2):
                            result[r] = test_input[rows-1-r][:]
                    return result
                return solver
            return make_solver(mt)
    
    # Try: fill bg cells to make symmetric
    for axis in ['h', 'v', 'both']:
        all_match = True
        for pair in train:
            inp, out = pair['input'], pair['output']
            rows, cols = len(inp), len(inp[0])
            result = [row[:] for row in inp]
            
            if axis in ['h', 'both']:
                for r in range(rows):
                    for c in range(cols):
                        mc = cols - 1 - c
                        if result[r][c] == bg and result[r][mc] != bg:
                            result[r][c] = result[r][mc]
                        elif result[r][mc] == bg and result[r][c] != bg:
                            result[r][mc] = result[r][c]
            
            if axis in ['v', 'both']:
                for r in range(rows):
                    mr = rows - 1 - r
                    for c in range(cols):
                        if result[r][c] == bg and result[mr][c] != bg:
                            result[r][c] = result[mr][c]
                        elif result[mr][c] == bg and result[r][c] != bg:
                            result[mr][c] = result[r][c]
            
            if not _grid_equal(result, out):
                all_match = False
                break
        
        if all_match:
            ax = axis
            def make_solver(a, bg_val):
                def solver(test_input):
                    rows, cols = len(test_input), len(test_input[0])
                    result = [row[:] for row in test_input]
                    if a in ['h', 'both']:
                        for r in range(rows):
                            for c in range(cols):
                                mc = cols - 1 - c
                                if result[r][c] == bg_val and result[r][mc] != bg_val:
                                    result[r][c] = result[r][mc]
                                elif result[r][mc] == bg_val and result[r][c] != bg_val:
                                    result[r][mc] = result[r][c]
                    if a in ['v', 'both']:
                        for r in range(rows):
                            mr = rows - 1 - r
                            for c in range(cols):
                                if result[r][c] == bg_val and result[mr][c] != bg_val:
                                    result[r][c] = result[mr][c]
                                elif result[mr][c] == bg_val and result[r][c] != bg_val:
                                    result[mr][c] = result[r][c]
                    return result
                return solver
            return make_solver(ax, bg)
    
    return None


# ================================================================
# MAIN SOLVER
# ================================================================

def solve_pattern_engine(task: dict) -> Optional[Grid]:
    """Pattern Induction Engine - main entry point."""
    strategies = [
        ('conditional_color', _strategy_conditional_color),
        ('row_col_ops', _strategy_row_col_ops),
        ('cc_recolor', _strategy_cc_recolor),
        ('pixel_diff', _strategy_pixel_diff),
        ('downscale', _strategy_downscale),
        ('upscale', _strategy_upscale),
        ('tiling', _strategy_tiling),
        ('mirror_complete', _strategy_mirror_complete),
    ]
    
    for name, strategy_fn in strategies:
        try:
            solver_fn = strategy_fn(task)
            if solver_fn is not None:
                test_input = task['test'][0]['input']
                result = solver_fn(test_input)
                if result is not None and len(result) > 0 and len(result[0]) > 0:
                    return result
        except Exception:
            continue
    
    return None




def solve_pattern_engine_task(task: dict):
    """
    Ensemble-compatible wrapper.
    Learns rule from train, applies to all train+test inputs.
    Returns dict with train_predictions and test_predictions.
    """
    try:
        strategies = [_strategy_conditional_color, _strategy_row_col_ops, _strategy_cc_recolor, _strategy_pixel_diff, _strategy_downscale, _strategy_upscale, _strategy_tiling, _strategy_mirror_complete]
        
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
