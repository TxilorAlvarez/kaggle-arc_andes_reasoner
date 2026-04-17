"""
Object DTR v2: Extended strategies
====================================
Builds on object_dtr.py with additional strategies for:
- Subregion extraction (output = rectangular subregion of input)
- Object filter fix (proper pixel-level validation)
- Grid panel operations (split by separator lines)
- Recolor by property (color depends on object size/shape/position)
- Multi-object composition (overlay multiple objects)
"""

from typing import Optional, List, Dict, Tuple, Callable
from collections import Counter, defaultdict
from src.solvers.object_dtr import (
    _extract_connected_components, _extract_by_color,
    _extract_rectangular_regions, _detect_bg, _grid_equal,
    _crop_content, _obj_properties, _recolor, _place_object,
    _rot90, _rot180, _rot270, _flip_h, _flip_v, _transpose,
    GEOMETRIC_TRANSFORMS, Grid
)


# ================================================================
# STRATEGY A: Subregion extraction
# ================================================================

def _strategy_subregion(task: dict) -> Optional[Callable]:
    """
    Output is a rectangular subregion of input.
    Find the rule for WHICH subregion (e.g., around a marker, specific position).
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    # For each train pair, find where output appears in input
    positions = []
    for pair in train:
        inp, out = pair['input'], pair['output']
        ih, iw = len(inp), len(inp[0])
        oh, ow = len(out), len(out[0])
        
        if oh > ih or ow > iw:
            return None
        
        found = None
        for r in range(ih - oh + 1):
            for c in range(iw - ow + 1):
                region = [inp[r+dr][c:c+ow] for dr in range(oh)]
                if _grid_equal(region, out):
                    found = (r, c)
                    break
            if found:
                break
        
        if found is None:
            return None
        positions.append(found)
    
    if not positions:
        return None
    
    oh, ow = len(train[0]['output']), len(train[0]['output'][0])
    
    # Try to infer position rule
    # Rule 1: Fixed position
    if len(set(positions)) == 1:
        r0, c0 = positions[0]
        def solver(test_input):
            return [test_input[r0+dr][c0:c0+ow] for dr in range(oh)]
        for pair in train:
            if not _grid_equal(solver(pair['input']), pair['output']):
                return None
        return solver
    
    # Rule 2: Position relative to a unique marker
    for marker_color in range(1, 10):
        rule_offsets = []
        valid = True
        for idx, pair in enumerate(train):
            inp = pair['input']
            ih, iw = len(inp), len(inp[0])
            # Find marker positions
            markers = [(r, c) for r in range(ih) for c in range(iw) if inp[r][c] == marker_color]
            if not markers:
                valid = False
                break
            # Use centroid of markers
            mr = sum(m[0] for m in markers) // len(markers)
            mc = sum(m[1] for m in markers) // len(markers)
            pr, pc = positions[idx]
            rule_offsets.append((pr - mr, pc - mc))
        
        if not valid:
            continue
        
        if len(set(rule_offsets)) == 1:
            dr_off, dc_off = rule_offsets[0]
            def make_solver(mc, dro, dco, h, w):
                def solver(test_input):
                    ih, iw = len(test_input), len(test_input[0])
                    markers = [(r, c) for r in range(ih) for c in range(iw) if test_input[r][c] == mc]
                    if not markers:
                        return None
                    mr = sum(m[0] for m in markers) // len(markers)
                    mc_pos = sum(m[1] for m in markers) // len(markers)
                    r0 = mr + dro
                    c0 = mc_pos + dco
                    if r0 < 0 or c0 < 0 or r0 + h > ih or c0 + w > iw:
                        return None
                    return [test_input[r0+dr][c0:c0+w] for dr in range(h)]
                return solver
            
            s = make_solver(marker_color, dr_off, dc_off, oh, ow)
            all_valid = True
            for pair in train:
                pred = s(pair['input'])
                if pred is None or not _grid_equal(pred, pair['output']):
                    all_valid = False
                    break
            if all_valid:
                return s
    
    # Rule 3: Crop around non-bg content with padding
    for pair in train:
        inp = pair['input']
        ih, iw = len(inp), len(inp[0])
        # Find bounding box of non-bg
        r1, r2, c1, c2 = ih, 0, iw, 0
        for r in range(ih):
            for c in range(iw):
                if inp[r][c] != bg:
                    r1 = min(r1, r)
                    r2 = max(r2, r)
                    c1 = min(c1, c)
                    c2 = max(c2, c)
    
    return None


# ================================================================
# STRATEGY B: Improved object filter
# ================================================================

def _strategy_object_filter_v2(task: dict) -> Optional[Callable]:
    """
    Improved object filter that handles partial overlap and bg.
    Output = same size grid with some objects removed.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    # Check same size
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    for connectivity in [4, 8]:
        extractor = lambda g, bg=bg, conn=connectivity: _extract_connected_components(g, bg, conn)
        
        all_kept_props = []
        all_removed_props = []
        valid = True
        
        for pair in train:
            inp, out = pair['input'], pair['output']
            objs = extractor(inp)
            
            if not objs:
                valid = False
                break
            
            kept = []
            removed = []
            
            for obj in objs:
                # Count how many of this object's pixels match output
                match_count = 0
                total = len(obj['pixels'])
                for pr, pc, pv in obj['pixels']:
                    if 0 <= pr < len(out) and 0 <= pc < len(out[0]):
                        if out[pr][pc] == pv:
                            match_count += 1
                
                if match_count == total:
                    kept.append(obj)
                elif match_count == 0 or (match_count < total * 0.3):
                    removed.append(obj)
                else:
                    valid = False
                    break
            
            if not valid or (not kept and not removed):
                valid = False
                break
            
            if not removed:
                valid = False
                break
            
            # Verify reconstruction
            h, w = len(out), len(out[0])
            canvas = [[bg]*w for _ in range(h)]
            for obj in kept:
                for pr, pc, pv in obj['pixels']:
                    if 0 <= pr < h and 0 <= pc < w:
                        canvas[pr][pc] = pv
            
            if not _grid_equal(canvas, out):
                valid = False
                break
            
            all_kept_props.extend([_obj_properties(o) for o in kept])
            all_removed_props.extend([_obj_properties(o) for o in removed])
        
        if not valid or not all_kept_props or not all_removed_props:
            continue
        
        # Infer filter rule
        rule = _infer_filter_rule_v2(all_kept_props, all_removed_props)
        if rule is None:
            continue
        
        def make_solver(ext, rule_fn, bg_val):
            def solver(test_input):
                objs = ext(test_input)
                if not objs:
                    return None
                kept = [o for o in objs if rule_fn(_obj_properties(o))]
                h, w = len(test_input), len(test_input[0])
                canvas = [[bg_val]*w for _ in range(h)]
                for obj in kept:
                    for pr, pc, pv in obj['pixels']:
                        if 0 <= pr < h and 0 <= pc < w:
                            canvas[pr][pc] = pv
                return canvas
            return solver
        
        solver_fn = make_solver(extractor, rule, bg)
        
        all_valid = True
        for pair in train:
            pred = solver_fn(pair['input'])
            if pred is None or not _grid_equal(pred, pair['output']):
                all_valid = False
                break
        
        if all_valid:
            return solver_fn
    
    return None


def _infer_filter_rule_v2(kept_props: List[Dict], removed_props: List[Dict]) -> Optional[Callable]:
    """Improved rule inference with more criteria."""
    
    # Try each property
    for prop in ['main_color', 'area', 'height', 'width', 'is_mono', 'is_square', 'num_colors', 'density']:
        kept_vals = set(p[prop] for p in kept_props)
        removed_vals = set(p[prop] for p in removed_props)
        
        if kept_vals and not kept_vals.intersection(removed_vals):
            target = kept_vals
            return lambda props, p=prop, tv=target: props[p] in tv
        
        if removed_vals and not removed_vals.intersection(kept_vals):
            exclude = removed_vals
            return lambda props, p=prop, ev=exclude: props[p] not in ev
    
    # Try: keep if area > threshold
    min_kept = min(p['area'] for p in kept_props)
    max_removed = max(p['area'] for p in removed_props)
    if min_kept > max_removed:
        threshold = (min_kept + max_removed) / 2
        return lambda props, t=threshold: props['area'] > t
    
    # Try: keep if area < threshold
    max_kept = max(p['area'] for p in kept_props)
    min_removed = min(p['area'] for p in removed_props)
    if max_kept < min_removed:
        threshold = (max_kept + min_removed) / 2
        return lambda props, t=threshold: props['area'] < t
    
    # Try: keep largest N
    # Try: keep by relative position
    
    return None


# ================================================================
# STRATEGY C: Grid panels with separator detection
# ================================================================

def _find_separator_color(grid: Grid) -> Optional[int]:
    """Find a color that forms complete row or column separators."""
    rows, cols = len(grid), len(grid[0])
    
    for color in range(10):
        # Check if this color forms full rows
        full_rows = [r for r in range(rows) if all(grid[r][c] == color for c in range(cols))]
        full_cols = [c for c in range(cols) if all(grid[r][c] == color for r in range(rows))]
        
        if full_rows or full_cols:
            return color
    
    return None


def _split_by_separators(grid: Grid, sep_color: int) -> List[Grid]:
    """Split grid into panels by separator lines."""
    rows, cols = len(grid), len(grid[0])
    
    # Find separator rows and columns
    sep_rows = [r for r in range(rows) if all(grid[r][c] == sep_color for c in range(cols))]
    sep_cols = [c for c in range(cols) if all(grid[r][c] == sep_color for r in range(rows))]
    
    # Build row ranges
    row_ranges = []
    prev = 0
    for sr in sep_rows:
        if sr > prev:
            row_ranges.append((prev, sr))
        prev = sr + 1
    if prev < rows:
        row_ranges.append((prev, rows))
    
    # Build col ranges
    col_ranges = []
    prev = 0
    for sc in sep_cols:
        if sc > prev:
            col_ranges.append((prev, sc))
        prev = sc + 1
    if prev < cols:
        col_ranges.append((prev, cols))
    
    if not row_ranges:
        row_ranges = [(0, rows)]
    if not col_ranges:
        col_ranges = [(0, cols)]
    
    panels = []
    for r1, r2 in row_ranges:
        for c1, c2 in col_ranges:
            panel = [grid[r][c1:c2] for r in range(r1, r2)]
            if panel and panel[0]:
                panels.append(panel)
    
    return panels


def _strategy_grid_panels_v2(task: dict) -> Optional[Callable]:
    """
    Improved panel strategy:
    - Better separator detection
    - More operations (overlay_or, overlay_and, xor, diff, max, min)
    - Handle 2+ panels
    """
    train = task['train']
    
    # Detect separator color
    sep_color = _find_separator_color(train[0]['input'])
    if sep_color is None:
        return None
    
    # Split all inputs
    panels_per_pair = []
    for pair in train:
        panels = _split_by_separators(pair['input'], sep_color)
        if len(panels) < 2:
            return None
        panels_per_pair.append(panels)
    
    # Check consistent panel count
    counts = [len(p) for p in panels_per_pair]
    if len(set(counts)) != 1:
        return None
    
    n = counts[0]
    
    # All panels must be same size within each input
    for panels in panels_per_pair:
        sizes = [(len(p), len(p[0])) for p in panels]
        if len(set(sizes)) != 1:
            return None
    
    # Try binary operations on pairs of panels
    bg = 0
    
    def overlay_or(a, b):
        return [[b[r][c] if a[r][c] == bg else a[r][c] for c in range(len(a[0]))] for r in range(len(a))]
    
    def overlay_and(a, b):
        return [[a[r][c] if a[r][c] != bg and b[r][c] != bg else bg for c in range(len(a[0]))] for r in range(len(a))]
    
    def overlay_xor(a, b):
        return [[a[r][c] if b[r][c] == bg else (b[r][c] if a[r][c] == bg else bg) for c in range(len(a[0]))] for r in range(len(a))]
    
    def overlay_diff(a, b):
        return [[a[r][c] if b[r][c] == bg else bg for c in range(len(a[0]))] for r in range(len(a))]
    
    def overlay_max(a, b):
        return [[max(a[r][c], b[r][c]) for c in range(len(a[0]))] for r in range(len(a))]
    
    def overlay_replace_bg(a, b):
        """Where a is bg, use b; else use a."""
        return [[b[r][c] if a[r][c] == bg else a[r][c] for c in range(len(a[0]))] for r in range(len(a))]
    
    def overlay_nonzero(a, b):
        """Use b where b is non-bg, else a."""
        return [[b[r][c] if b[r][c] != bg else a[r][c] for c in range(len(a[0]))] for r in range(len(a))]
    
    operations = [
        ('or', overlay_or), ('and', overlay_and), ('xor', overlay_xor),
        ('diff_ab', overlay_diff), ('max', overlay_max),
        ('replace_bg', overlay_replace_bg), ('nonzero', overlay_nonzero),
    ]
    
    # Try all pairs and operations
    if n == 2:
        indices = [(0, 1), (1, 0)]
    elif n == 3:
        indices = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    else:
        indices = [(i, j) for i in range(n) for j in range(n) if i != j]
    
    for op_name, op_fn in operations:
        for i, j in indices:
            all_match = True
            for k, pair in enumerate(train):
                panels = panels_per_pair[k]
                try:
                    result = op_fn(panels[i], panels[j])
                    if not _grid_equal(result, pair['output']):
                        all_match = False
                        break
                except:
                    all_match = False
                    break
            
            if all_match:
                def make_solver(op, idx_i, idx_j, sc):
                    def solver(test_input):
                        panels = _split_by_separators(test_input, sc)
                        if len(panels) <= max(idx_i, idx_j):
                            return None
                        try:
                            return op(panels[idx_i], panels[idx_j])
                        except:
                            return None
                    return solver
                return make_solver(op_fn, i, j, sep_color)
    
    # Try: reduce all panels with an operation (fold)
    for op_name, op_fn in operations:
        all_match = True
        for k, pair in enumerate(train):
            panels = panels_per_pair[k]
            try:
                result = panels[0]
                for p in panels[1:]:
                    result = op_fn(result, p)
                if not _grid_equal(result, pair['output']):
                    all_match = False
                    break
            except:
                all_match = False
                break
        
        if all_match:
            def make_solver(op, sc):
                def solver(test_input):
                    panels = _split_by_separators(test_input, sc)
                    if len(panels) < 2:
                        return None
                    try:
                        result = panels[0]
                        for p in panels[1:]:
                            result = op(result, p)
                        return result
                    except:
                        return None
                return solver
            return make_solver(op_fn, sep_color)
    
    return None


# ================================================================
# STRATEGY D: Recolor objects by property
# ================================================================

def _strategy_recolor_by_property(task: dict) -> Optional[Callable]:
    """
    Objects keep shape but change color based on some property.
    E.g., largest object gets color X, smallest gets color Y.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    for connectivity in [4, 8]:
        extractor = lambda g, bg=bg, conn=connectivity: _extract_connected_components(g, bg, conn)
        
        # Collect: for each object, what color does it become?
        property_to_color_maps = []
        valid = True
        
        for pair in train:
            inp, out = pair['input'], pair['output']
            objs = extractor(inp)
            
            if not objs:
                valid = False
                break
            
            obj_color_map = []
            for obj in objs:
                if not obj['is_mono']:
                    continue
                in_color = obj['main_color']
                # What color are these pixels in output?
                out_colors = set()
                for pr, pc, _ in obj['pixels']:
                    if 0 <= pr < len(out) and 0 <= pc < len(out[0]):
                        out_colors.add(out[pr][pc])
                
                if len(out_colors) != 1:
                    valid = False
                    break
                
                out_color = out_colors.pop()
                props = _obj_properties(obj)
                obj_color_map.append((props, in_color, out_color))
            
            if not valid:
                break
            
            property_to_color_maps.append(obj_color_map)
        
        if not valid or not property_to_color_maps:
            continue
        
        # Try to find: color = f(property)
        # Check: color based on area ranking
        for prop_name in ['area', 'height', 'width', 'pos_r', 'pos_c']:
            rule_valid = True
            # Sort objects by property, see if output color follows a pattern
            
            # Collect (property_rank -> out_color) mapping
            rank_to_color = {}
            for obj_map in property_to_color_maps:
                sorted_objs = sorted(obj_map, key=lambda x: x[0][prop_name])
                for rank, (props, in_c, out_c) in enumerate(sorted_objs):
                    if rank in rank_to_color:
                        if rank_to_color[rank] != out_c:
                            rule_valid = False
                            break
                    else:
                        rank_to_color[rank] = out_c
                if not rule_valid:
                    break
            
            if rule_valid and rank_to_color:
                # Check if any color actually changed
                has_change = any(
                    in_c != out_c 
                    for obj_map in property_to_color_maps 
                    for _, in_c, out_c in obj_map
                )
                if not has_change:
                    continue
                
                def make_solver(ext, pn, r2c, bg_val):
                    def solver(test_input):
                        objs = ext(test_input)
                        if not objs:
                            return None
                        mono_objs = [o for o in objs if o['is_mono']]
                        sorted_objs = sorted(mono_objs, key=lambda o: _obj_properties(o)[pn])
                        
                        h, w = len(test_input), len(test_input[0])
                        canvas = [row[:] for row in test_input]
                        
                        for rank, obj in enumerate(sorted_objs):
                            if rank in r2c:
                                new_color = r2c[rank]
                                for pr, pc, _ in obj['pixels']:
                                    if 0 <= pr < h and 0 <= pc < w:
                                        canvas[pr][pc] = new_color
                        
                        return canvas
                    return solver
                
                solver_fn = make_solver(extractor, prop_name, rank_to_color, bg)
                
                all_valid = True
                for pair in train:
                    pred = solver_fn(pair['input'])
                    if pred is None or not _grid_equal(pred, pair['output']):
                        all_valid = False
                        break
                
                if all_valid:
                    return solver_fn
    
    return None


# ================================================================
# STRATEGY E: Output is input with flood fill
# ================================================================

def _strategy_flood_fill(task: dict) -> Optional[Callable]:
    """
    Output = input but enclosed regions are filled with a specific color.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Find what changes between input and output
    fill_color = None
    consistent = True
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        rows, cols = len(inp), len(inp[0])
        
        for r in range(rows):
            for c in range(cols):
                if inp[r][c] != out[r][c]:
                    if inp[r][c] != bg:
                        consistent = False
                        break
                    if fill_color is None:
                        fill_color = out[r][c]
                    elif fill_color != out[r][c]:
                        consistent = False
                        break
            if not consistent:
                break
        if not consistent:
            break
    
    if not consistent or fill_color is None:
        return None
    
    # The changed cells should be "enclosed" by non-bg cells
    # Find enclosed regions: cells that can't reach the border via bg cells
    def find_enclosed(grid, bg_val):
        rows, cols = len(grid), len(grid[0])
        reachable = [[False]*cols for _ in range(rows)]
        
        # BFS from all border bg cells
        queue = []
        for r in range(rows):
            for c in range(cols):
                if (r == 0 or r == rows-1 or c == 0 or c == cols-1) and grid[r][c] == bg_val:
                    reachable[r][c] = True
                    queue.append((r, c))
        
        while queue:
            r, c = queue.pop(0)
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < rows and 0 <= nc < cols and not reachable[nr][nc] and grid[nr][nc] == bg_val:
                    reachable[nr][nc] = True
                    queue.append((nr, nc))
        
        enclosed = []
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] == bg_val and not reachable[r][c]:
                    enclosed.append((r, c))
        
        return enclosed
    
    # Validate
    for pair in train:
        inp, out = pair['input'], pair['output']
        enclosed = find_enclosed(inp, bg)
        
        # Check: all enclosed cells should be filled, no others
        expected = [row[:] for row in inp]
        for r, c in enclosed:
            expected[r][c] = fill_color
        
        if not _grid_equal(expected, out):
            return None
    
    fc = fill_color
    def solver(test_input):
        enclosed = find_enclosed(test_input, bg)
        result = [row[:] for row in test_input]
        for r, c in enclosed:
            result[r][c] = fc
        return result
    
    return solver


# ================================================================
# STRATEGY F: Half/portion of input
# ================================================================

def _strategy_half_grid(task: dict) -> Optional[Callable]:
    """Output is exactly half (or third, quarter) of input."""
    train = task['train']
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        ih, iw = len(inp), len(inp[0])
        oh, ow = len(out), len(out[0])
        
        # Top half
        if oh * 2 == ih and ow == iw:
            pass  # candidate
        elif oh == ih and ow * 2 == iw:
            pass  # candidate left half
        else:
            continue  # not a half task
    
    # Check: top half
    if all(len(p['output']) * 2 == len(p['input']) and len(p['output'][0]) == len(p['input'][0]) for p in train):
        # Top or bottom half?
        for which in ['top', 'bottom']:
            all_match = True
            for pair in train:
                inp, out = pair['input'], pair['output']
                oh = len(out)
                if which == 'top':
                    candidate = inp[:oh]
                else:
                    candidate = inp[oh:]
                if not _grid_equal(candidate, out):
                    all_match = False
                    break
            if all_match:
                def make_solver(w):
                    def solver(test_input):
                        h = len(test_input) // 2
                        if w == 'top':
                            return test_input[:h]
                        else:
                            return test_input[h:]
                    return solver
                return make_solver(which)
    
    # Check: left/right half
    if all(len(p['output']) == len(p['input']) and len(p['output'][0]) * 2 == len(p['input'][0]) for p in train):
        for which in ['left', 'right']:
            all_match = True
            for pair in train:
                inp, out = pair['input'], pair['output']
                ow = len(out[0])
                if which == 'left':
                    candidate = [row[:ow] for row in inp]
                else:
                    candidate = [row[ow:] for row in inp]
                if not _grid_equal(candidate, out):
                    all_match = False
                    break
            if all_match:
                def make_solver(w):
                    def solver(test_input):
                        hw = len(test_input[0]) // 2
                        if w == 'left':
                            return [row[:hw] for row in test_input]
                        else:
                            return [row[hw:] for row in test_input]
                    return solver
                return make_solver(which)
    
    return None


# ================================================================
# MAIN SOLVER v2
# ================================================================

def solve_object_dtr_v2(task: dict) -> Optional[Grid]:
    """Extended DTR solver with additional strategies."""
    strategies = [
        ('subregion', _strategy_subregion),
        ('half_grid', _strategy_half_grid),
        ('flood_fill', _strategy_flood_fill),
        ('object_filter_v2', _strategy_object_filter_v2),
        ('grid_panels_v2', _strategy_grid_panels_v2),
        ('recolor_by_property', _strategy_recolor_by_property),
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




def solve_object_dtr_v2_task(task: dict):
    """
    Ensemble-compatible wrapper.
    Learns rule from train, applies to all train+test inputs.
    Returns dict with train_predictions and test_predictions.
    """
    try:
        strategies = [_strategy_subregion, _strategy_half_grid, _strategy_flood_fill, _strategy_object_filter_v2, _strategy_grid_panels_v2, _strategy_recolor_by_property]
        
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
