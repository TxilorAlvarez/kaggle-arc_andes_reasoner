"""
Object DTR: Decompose-Transform-Recompose
==========================================
Mega-solver genérico para ARC tasks basadas en objetos.

Estrategia:
1. DECOMPOSE: Extraer objetos del grid (múltiples estrategias)
2. TRANSFORM: Inferir qué transformación se aplica comparando train in→out
3. RECOMPOSE: Aplicar transformación inferida a test objects, recomponer grid

Cubre ~40% de ARC tasks:
- Recolor objects based on property
- Move/translate objects
- Filter objects (keep/remove by criteria)
- Transform each object (rotate, flip, scale)
- Sort/reorder objects
- Fill/complete objects
- Copy/duplicate objects
"""

from typing import Optional, List, Dict, Tuple, Set, Any, Callable
from collections import Counter, defaultdict
import copy

Grid = List[List[int]]


# ================================================================
# OBJECT EXTRACTION (multiple strategies)
# ================================================================

def _extract_connected_components(grid: Grid, bg: int = 0, connectivity: int = 4) -> List[Dict]:
    """Extract connected components ignoring background color."""
    rows, cols = len(grid), len(grid[0])
    visited = [[False]*cols for _ in range(rows)]
    objects = []
    
    deltas_4 = [(-1,0),(1,0),(0,-1),(0,1)]
    deltas_8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    deltas = deltas_4 if connectivity == 4 else deltas_8
    
    for r in range(rows):
        for c in range(cols):
            if visited[r][c] or grid[r][c] == bg:
                continue
            # BFS
            queue = [(r, c)]
            visited[r][c] = True
            pixels = []
            while queue:
                cr, cc = queue.pop(0)
                pixels.append((cr, cc, grid[cr][cc]))
                for dr, dc in deltas:
                    nr, nc = cr+dr, cc+dc
                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and grid[nr][nc] != bg:
                        visited[nr][nc] = True
                        queue.append((nr, nc))
            
            if pixels:
                min_r = min(p[0] for p in pixels)
                min_c = min(p[1] for p in pixels)
                max_r = max(p[0] for p in pixels)
                max_c = max(p[1] for p in pixels)
                h = max_r - min_r + 1
                w = max_c - min_c + 1
                
                # Create local grid
                local = [[bg]*w for _ in range(h)]
                for pr, pc, pv in pixels:
                    local[pr - min_r][pc - min_c] = pv
                
                colors = set(pv for _, _, pv in pixels)
                
                objects.append({
                    'pixels': pixels,
                    'grid': local,
                    'bbox': (min_r, min_c, max_r, max_c),
                    'pos': (min_r, min_c),
                    'size': (h, w),
                    'area': len(pixels),
                    'colors': colors,
                    'main_color': Counter(pv for _, _, pv in pixels).most_common(1)[0][0],
                    'is_mono': len(colors) == 1,
                })
    
    return objects


def _extract_by_color(grid: Grid, bg: int = 0) -> List[Dict]:
    """Extract one object per non-bg color (all pixels of that color = one object)."""
    rows, cols = len(grid), len(grid[0])
    color_pixels = defaultdict(list)
    
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != bg:
                color_pixels[grid[r][c]].append((r, c))
    
    objects = []
    for color, pixels in color_pixels.items():
        min_r = min(p[0] for p in pixels)
        min_c = min(p[1] for p in pixels)
        max_r = max(p[0] for p in pixels)
        max_c = max(p[1] for p in pixels)
        h = max_r - min_r + 1
        w = max_c - min_c + 1
        
        local = [[bg]*w for _ in range(h)]
        for pr, pc in pixels:
            local[pr - min_r][pc - min_c] = color
        
        objects.append({
            'pixels': [(r, c, color) for r, c in pixels],
            'grid': local,
            'bbox': (min_r, min_c, max_r, max_c),
            'pos': (min_r, min_c),
            'size': (h, w),
            'area': len(pixels),
            'colors': {color},
            'main_color': color,
            'is_mono': True,
        })
    
    return objects


def _extract_rectangular_regions(grid: Grid, bg: int = 0) -> List[Dict]:
    """Extract rectangular regions separated by bg lines."""
    rows, cols = len(grid), len(grid[0])
    
    # Find horizontal separators (full bg rows)
    h_seps = [-1]
    for r in range(rows):
        if all(grid[r][c] == bg for c in range(cols)):
            h_seps.append(r)
    h_seps.append(rows)
    
    # Find vertical separators (full bg columns)
    v_seps = [-1]
    for c in range(cols):
        if all(grid[r][c] == bg for r in range(rows)):
            v_seps.append(c)
    v_seps.append(cols)
    
    objects = []
    for i in range(len(h_seps)-1):
        for j in range(len(v_seps)-1):
            r1, r2 = h_seps[i]+1, h_seps[i+1]
            c1, c2 = v_seps[j]+1, v_seps[j+1]
            if r1 >= r2 or c1 >= c2:
                continue
            
            region = [grid[r][c1:c2] for r in range(r1, r2)]
            # Check not all bg
            if any(cell != bg for row in region for cell in row):
                pixels = []
                for r in range(r1, r2):
                    for c in range(c1, c2):
                        if grid[r][c] != bg:
                            pixels.append((r, c, grid[r][c]))
                
                colors = set(grid[r][c] for r in range(r1, r2) for c in range(c1, c2) if grid[r][c] != bg)
                mc = Counter(grid[r][c] for r in range(r1, r2) for c in range(c1, c2) if grid[r][c] != bg).most_common(1)[0][0] if colors else bg
                
                objects.append({
                    'pixels': pixels,
                    'grid': region,
                    'bbox': (r1, c1, r2-1, c2-1),
                    'pos': (r1, c1),
                    'size': (r2-r1, c2-c1),
                    'area': len(pixels),
                    'colors': colors,
                    'main_color': mc,
                    'is_mono': len(colors) <= 1,
                })
    
    return objects


def _detect_bg(grid: Grid) -> int:
    flat = [c for row in grid for c in row]
    return Counter(flat).most_common(1)[0][0]


def _grid_equal(a: Grid, b: Grid) -> bool:
    if len(a) != len(b):
        return False
    return all(list(ra) == list(rb) for ra, rb in zip(a, b))


# ================================================================
# OBJECT PROPERTIES (for matching/classification)
# ================================================================

def _obj_properties(obj: Dict) -> Dict:
    """Compute rich property set for an object."""
    g = obj['grid']
    h, w = obj['size']
    return {
        'height': h,
        'width': w,
        'area': obj['area'],
        'bbox_area': h * w,
        'density': obj['area'] / (h * w) if h * w > 0 else 0,
        'main_color': obj['main_color'],
        'num_colors': len(obj['colors']),
        'is_mono': obj['is_mono'],
        'is_square': h == w,
        'aspect': h / w if w > 0 else 999,
        'pos_r': obj['pos'][0],
        'pos_c': obj['pos'][1],
        'center_r': obj['pos'][0] + h // 2,
        'center_c': obj['pos'][1] + w // 2,
    }


# ================================================================
# GEOMETRIC TRANSFORMS
# ================================================================

def _rot90(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[h-1-c][r] for c in range(h)] for r in range(w)]

def _rot180(g: Grid) -> Grid:
    return [row[::-1] for row in g[::-1]]

def _rot270(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[c][w-1-r] for c in range(h)] for r in range(w)]

def _flip_h(g: Grid) -> Grid:
    return [row[::-1] for row in g]

def _flip_v(g: Grid) -> Grid:
    return g[::-1]

def _transpose(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]

def _crop_content(g: Grid, bg: int = 0) -> Grid:
    rows, cols = len(g), len(g[0])
    r1, r2, c1, c2 = rows, 0, cols, 0
    for r in range(rows):
        for c in range(cols):
            if g[r][c] != bg:
                r1 = min(r1, r)
                r2 = max(r2, r)
                c1 = min(c1, c)
                c2 = max(c2, c)
    if r1 > r2:
        return g
    return [g[r][c1:c2+1] for r in range(r1, r2+1)]


GEOMETRIC_TRANSFORMS = {
    'identity': lambda g: [row[:] for row in g],
    'rot90': _rot90,
    'rot180': _rot180,
    'rot270': _rot270,
    'flip_h': _flip_h,
    'flip_v': _flip_v,
    'transpose': _transpose,
    'crop': _crop_content,
}


# ================================================================
# COLOR TRANSFORMS
# ================================================================

def _recolor(g: Grid, color_map: Dict[int, int]) -> Grid:
    return [[color_map.get(c, c) for c in row] for row in g]

def _fill_solid(g: Grid, color: int) -> Grid:
    """Replace all non-bg with color."""
    bg = _detect_bg(g)
    return [[color if c != bg else bg for c in row] for row in g]


# ================================================================
# MATCHING: find correspondence between input and output objects
# ================================================================

def _match_objects_by_position(in_objs: List[Dict], out_objs: List[Dict]) -> List[Tuple[Dict, Dict]]:
    """Match objects by closest position (greedy)."""
    if not in_objs or not out_objs:
        return []
    
    used = set()
    pairs = []
    
    for io in in_objs:
        best_dist = float('inf')
        best_j = -1
        ir, ic = io['pos']
        for j, oo in enumerate(out_objs):
            if j in used:
                continue
            orr, oc = oo['pos']
            dist = abs(ir - orr) + abs(ic - oc)
            if dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            pairs.append((io, out_objs[best_j]))
    
    return pairs


def _match_objects_by_shape(in_objs: List[Dict], out_objs: List[Dict]) -> List[Tuple[Dict, Dict]]:
    """Match objects by shape (size) similarity."""
    if not in_objs or not out_objs:
        return []
    
    used = set()
    pairs = []
    
    for io in in_objs:
        best_score = -1
        best_j = -1
        for j, oo in enumerate(out_objs):
            if j in used:
                continue
            # Score: same size = high, same area = medium
            score = 0
            if io['size'] == oo['size']:
                score += 10
            if io['area'] == oo['area']:
                score += 5
            if io['main_color'] == oo['main_color']:
                score += 3
            if score > best_score:
                best_score = score
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            pairs.append((io, out_objs[best_j]))
    
    return pairs


# ================================================================
# TRANSFORM INFERENCE
# ================================================================

def _infer_grid_transform(in_grid: Grid, out_grid: Grid, bg: int = 0) -> Optional[str]:
    """Try to find which geometric transform converts in_grid to out_grid."""
    for name, fn in GEOMETRIC_TRANSFORMS.items():
        try:
            result = fn(in_grid)
            if _grid_equal(result, out_grid):
                return name
        except:
            pass
    
    # Try crop then transform
    cropped_in = _crop_content(in_grid, bg)
    cropped_out = _crop_content(out_grid, bg)
    for name, fn in GEOMETRIC_TRANSFORMS.items():
        try:
            result = fn(cropped_in)
            if _grid_equal(result, cropped_out):
                return f"crop+{name}"
        except:
            pass
    
    return None


def _infer_color_map(in_grid: Grid, out_grid: Grid) -> Optional[Dict[int, int]]:
    """Infer a color mapping from in_grid to out_grid (same shape required)."""
    if len(in_grid) != len(out_grid) or len(in_grid[0]) != len(out_grid[0]):
        return None
    
    cmap = {}
    for r in range(len(in_grid)):
        for c in range(len(in_grid[0])):
            ic, oc = in_grid[r][c], out_grid[r][c]
            if ic in cmap:
                if cmap[ic] != oc:
                    return None  # Inconsistent
            else:
                cmap[ic] = oc
    
    # Only return if something actually changes
    if all(k == v for k, v in cmap.items()):
        return None
    return cmap


def _infer_object_transform(in_obj: Dict, out_obj: Dict, bg: int = 0) -> Optional[Dict]:
    """Infer what transform was applied to convert in_obj to out_obj."""
    in_g = in_obj['grid']
    out_g = out_obj['grid']
    
    # 1. Check geometric transform
    geo = _infer_grid_transform(in_g, out_g, bg)
    if geo:
        return {'type': 'geometric', 'transform': geo}
    
    # 2. Check color remap (same shape)
    cmap = _infer_color_map(in_g, out_g)
    if cmap is not None:
        return {'type': 'recolor', 'color_map': cmap}
    
    # 3. Check geometric + color remap
    for gname, gfn in GEOMETRIC_TRANSFORMS.items():
        try:
            transformed = gfn(in_g)
            cmap = _infer_color_map(transformed, out_g)
            if cmap is not None:
                return {'type': 'geo_recolor', 'transform': gname, 'color_map': cmap}
        except:
            pass
    
    # 4. Check if output is a filled version
    if in_obj['size'] == out_obj['size']:
        # Check if output has holes filled
        in_h, in_w = in_obj['size']
        out_colors = set()
        diff_count = 0
        fill_color = None
        for r in range(in_h):
            for c in range(in_w):
                if in_g[r][c] != out_g[r][c]:
                    diff_count += 1
                    if in_g[r][c] == bg:
                        if fill_color is None:
                            fill_color = out_g[r][c]
                        elif fill_color != out_g[r][c]:
                            fill_color = None
                            break
        if fill_color is not None and diff_count > 0:
            return {'type': 'fill_holes', 'fill_color': fill_color}
    
    # 5. Position change only
    if _grid_equal(in_g, out_g) and in_obj['pos'] != out_obj['pos']:
        dr = out_obj['pos'][0] - in_obj['pos'][0]
        dc = out_obj['pos'][1] - in_obj['pos'][1]
        return {'type': 'translate', 'dr': dr, 'dc': dc}
    
    # 6. Check cropped versions
    c_in = _crop_content(in_g, bg)
    c_out = _crop_content(out_g, bg)
    if _grid_equal(c_in, c_out):
        return {'type': 'crop_only'}
    
    cmap = _infer_color_map(c_in, c_out)
    if cmap is not None:
        return {'type': 'crop_recolor', 'color_map': cmap}
    
    return None


# ================================================================
# APPLY INFERRED TRANSFORM
# ================================================================

def _apply_object_transform(obj: Dict, transform: Dict, bg: int = 0) -> Optional[Grid]:
    """Apply an inferred transform to an object, return transformed grid."""
    g = obj['grid']
    ttype = transform['type']
    
    if ttype == 'geometric':
        tname = transform['transform']
        if '+' in tname:
            parts = tname.split('+')
            result = g
            for p in parts:
                if p in GEOMETRIC_TRANSFORMS:
                    result = GEOMETRIC_TRANSFORMS[p](result)
            return result
        elif tname in GEOMETRIC_TRANSFORMS:
            return GEOMETRIC_TRANSFORMS[tname](g)
    
    elif ttype == 'recolor':
        return _recolor(g, transform['color_map'])
    
    elif ttype == 'geo_recolor':
        tname = transform['transform']
        if tname in GEOMETRIC_TRANSFORMS:
            geo_result = GEOMETRIC_TRANSFORMS[tname](g)
            return _recolor(geo_result, transform['color_map'])
    
    elif ttype == 'fill_holes':
        fc = transform['fill_color']
        result = [row[:] for row in g]
        h, w = len(result), len(result[0])
        for r in range(h):
            for c in range(w):
                if result[r][c] == bg:
                    # Check if surrounded by non-bg
                    result[r][c] = fc  # Simple fill
        return result
    
    elif ttype == 'translate':
        return [row[:] for row in g]  # Grid unchanged, position changes
    
    elif ttype == 'crop_only':
        return _crop_content(g, bg)
    
    elif ttype == 'crop_recolor':
        cropped = _crop_content(g, bg)
        return _recolor(cropped, transform['color_map'])
    
    return None


# ================================================================
# RECOMPOSITION
# ================================================================

def _place_object(canvas: Grid, obj_grid: Grid, pos: Tuple[int, int], bg: int = 0):
    """Place object grid onto canvas at position, respecting bg transparency."""
    r0, c0 = pos
    rows, cols = len(canvas), len(canvas[0])
    oh, ow = len(obj_grid), len(obj_grid[0])
    
    for r in range(oh):
        for c in range(ow):
            tr, tc = r0 + r, c0 + c
            if 0 <= tr < rows and 0 <= tc < cols:
                if obj_grid[r][c] != bg:
                    canvas[tr][tc] = obj_grid[r][c]


def _recompose_same_size(grid_h: int, grid_w: int, transformed_objs: List[Tuple[Tuple[int,int], Grid]], bg: int = 0) -> Grid:
    """Recompose objects onto a canvas of the same size as input."""
    canvas = [[bg]*grid_w for _ in range(grid_h)]
    for pos, obj_grid in transformed_objs:
        _place_object(canvas, obj_grid, pos, bg)
    return canvas


def _recompose_tight(transformed_grids: List[Grid], bg: int = 0) -> Grid:
    """Stack transformed grids (for extraction tasks where output = one object)."""
    if len(transformed_grids) == 1:
        return transformed_grids[0]
    # Try horizontal stack
    heights = [len(g) for g in transformed_grids]
    if len(set(heights)) == 1:
        h = heights[0]
        result = []
        for r in range(h):
            row = []
            for g in transformed_grids:
                row.extend(g[r])
            result.append(row)
        return result
    # Default: return first
    return transformed_grids[0]


# ================================================================
# STRATEGY 1: Same-grid transform (objects stay in place, get transformed)
# ================================================================

def _strategy_same_grid_transform(task: dict) -> Optional[Callable]:
    """
    For each train pair:
    - Extract objects from input and output
    - Match them by position
    - Infer per-object transform
    - If consistent across all train pairs, return solver
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for connectivity in [4, 8]:
        for extractor in [
            lambda g, bg=bg, conn=connectivity: _extract_connected_components(g, bg, conn),
            lambda g, bg=bg: _extract_by_color(g, bg),
        ]:
            transforms_per_pair = []
            valid = True
            
            for pair in train:
                inp, out = pair['input'], pair['output']
                if len(inp) != len(out) or len(inp[0]) != len(out[0]):
                    valid = False
                    break
                
                in_objs = extractor(inp)
                out_objs = extractor(out)
                
                if not in_objs or len(in_objs) != len(out_objs):
                    valid = False
                    break
                
                matches = _match_objects_by_position(in_objs, out_objs)
                if len(matches) != len(in_objs):
                    valid = False
                    break
                
                pair_transforms = []
                for in_o, out_o in matches:
                    t = _infer_object_transform(in_o, out_o, bg)
                    if t is None:
                        valid = False
                        break
                    pair_transforms.append(t)
                
                if not valid:
                    break
                transforms_per_pair.append(pair_transforms)
            
            if not valid or not transforms_per_pair:
                continue
            
            # Check consistency: all pairs should have same transform types
            first_types = [t['type'] for t in transforms_per_pair[0]]
            consistent = all(
                [t['type'] for t in tp] == first_types
                for tp in transforms_per_pair
            )
            
            if not consistent:
                continue
            
            # Check if there's a SINGLE uniform transform for all objects
            uniform_transform = None
            if len(set(first_types)) == 1:
                # All objects get same type of transform
                t0 = transforms_per_pair[0][0]
                all_same = True
                for tp in transforms_per_pair:
                    for t in tp:
                        if t != t0:
                            all_same = False
                            break
                if all_same:
                    uniform_transform = t0
            
            # Validate by re-applying on train
            def make_solver(ext, uni_t, bg_val):
                def solver(test_input):
                    objs = ext(test_input)
                    if not objs:
                        return None
                    
                    h, w = len(test_input), len(test_input[0])
                    transformed = []
                    
                    for obj in objs:
                        new_grid = _apply_object_transform(obj, uni_t, bg_val)
                        if new_grid is None:
                            return None
                        
                        pos = obj['pos']
                        if uni_t.get('type') == 'translate':
                            pos = (pos[0] + uni_t['dr'], pos[1] + uni_t['dc'])
                        
                        transformed.append((pos, new_grid))
                    
                    return _recompose_same_size(h, w, transformed, bg_val)
                return solver
            
            if uniform_transform:
                solver_fn = make_solver(extractor, uniform_transform, bg)
                
                # Validate on ALL train pairs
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
# STRATEGY 2: Object filtering (keep/remove objects by criteria)
# ================================================================

def _strategy_object_filter(task: dict) -> Optional[Callable]:
    """
    Detect tasks where output = subset of input objects.
    Infer which objects to keep based on properties.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for connectivity in [4, 8]:
        for extractor in [
            lambda g, bg=bg, conn=connectivity: _extract_connected_components(g, bg, conn),
            lambda g, bg=bg: _extract_by_color(g, bg),
        ]:
            filter_rules = []
            valid = True
            
            for pair in train:
                inp, out = pair['input'], pair['output']
                in_objs = extractor(inp)
                
                if not in_objs:
                    valid = False
                    break
                
                # Which input objects appear in output?
                kept = []
                removed = []
                for obj in in_objs:
                    # Check if this object appears in output at same position
                    r0, c0 = obj['pos']
                    present = True
                    for pr, pc, pv in obj['pixels']:
                        if pr >= len(out) or pc >= len(out[0]):
                            present = False
                            break
                        if out[pr][pc] != pv:
                            present = False
                            break
                    
                    if present:
                        kept.append(obj)
                    else:
                        removed.append(obj)
                
                if not kept or not removed:
                    valid = False
                    break
                
                # Verify output is exactly the kept objects
                check_canvas = [[bg]*len(out[0]) for _ in range(len(out))]
                for obj in kept:
                    for pr, pc, pv in obj['pixels']:
                        if 0 <= pr < len(out) and 0 <= pc < len(out[0]):
                            check_canvas[pr][pc] = pv
                
                if not _grid_equal(check_canvas, out):
                    valid = False
                    break
                
                filter_rules.append({
                    'kept_props': [_obj_properties(o) for o in kept],
                    'removed_props': [_obj_properties(o) for o in removed],
                })
            
            if not valid or not filter_rules:
                continue
            
            # Infer filter rule
            rule = _infer_filter_rule(filter_rules)
            if rule is None:
                continue
            
            def make_solver(ext, rule_fn, bg_val):
                def solver(test_input):
                    objs = ext(test_input)
                    if not objs:
                        return None
                    kept = [o for o in objs if rule_fn(o)]
                    if not kept:
                        return None
                    h, w = len(test_input), len(test_input[0])
                    canvas = [[bg_val]*w for _ in range(h)]
                    for obj in kept:
                        for pr, pc, pv in obj['pixels']:
                            if 0 <= pr < h and 0 <= pc < w:
                                canvas[pr][pc] = pv
                    return canvas
                return solver
            
            solver_fn = make_solver(extractor, rule, bg)
            
            # Validate
            all_valid = True
            for pair in train:
                pred = solver_fn(pair['input'])
                if pred is None or not _grid_equal(pred, pair['output']):
                    all_valid = False
                    break
            
            if all_valid:
                return solver_fn
    
    return None


def _infer_filter_rule(filter_rules: List[Dict]) -> Optional[Callable]:
    """Infer what property distinguishes kept from removed objects."""
    
    # Try various property-based rules
    properties_to_check = ['main_color', 'area', 'is_mono', 'is_square', 'height', 'width', 'num_colors']
    
    for prop in properties_to_check:
        # Check if kept objects share a common value that removed don't
        kept_vals = []
        removed_vals = []
        for fr in filter_rules:
            for kp in fr['kept_props']:
                kept_vals.append(kp[prop])
            for rp in fr['removed_props']:
                removed_vals.append(rp[prop])
        
        kept_set = set(kept_vals)
        removed_set = set(removed_vals)
        
        # Rule: keep if prop in kept_set and not in removed_set
        if kept_set and not kept_set.intersection(removed_set):
            target_vals = kept_set
            def make_rule(p, tv):
                return lambda obj: _obj_properties(obj)[p] in tv
            return make_rule(prop, target_vals)
    
    # Try: keep largest
    all_keep_largest = True
    for fr in filter_rules:
        if fr['kept_props'] and fr['removed_props']:
            max_kept = max(kp['area'] for kp in fr['kept_props'])
            max_removed = max(rp['area'] for rp in fr['removed_props'])
            if max_kept <= max_removed:
                all_keep_largest = False
                break
    
    if all_keep_largest:
        # Keep objects larger than threshold
        def rule(obj):
            return True  # Will be refined
        # Actually: keep objects with area >= min of kept
        min_kept_areas = []
        for fr in filter_rules:
            min_kept_areas.append(min(kp['area'] for kp in fr['kept_props']))
        threshold = min(min_kept_areas)
        return lambda obj: obj['area'] >= threshold
    
    # Try: keep smallest
    all_keep_smallest = True
    for fr in filter_rules:
        if fr['kept_props'] and fr['removed_props']:
            min_kept = min(kp['area'] for kp in fr['kept_props'])
            min_removed = min(rp['area'] for rp in fr['removed_props'])
            if min_kept >= min_removed:
                all_keep_smallest = False
                break
    
    if all_keep_smallest:
        max_kept_areas = []
        for fr in filter_rules:
            max_kept_areas.append(max(kp['area'] for kp in fr['kept_props']))
        threshold = max(max_kept_areas)
        return lambda obj: obj['area'] <= threshold
    
    return None


# ================================================================
# STRATEGY 3: Extract single object (output = one object from input)
# ================================================================

def _strategy_extract_object(task: dict) -> Optional[Callable]:
    """
    Output is a cropped/transformed version of one specific object from input.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    for connectivity in [4, 8]:
        for extractor in [
            lambda g, bg=bg, conn=connectivity: _extract_connected_components(g, bg, conn),
            lambda g, bg=bg: _extract_by_color(g, bg),
            lambda g, bg=bg: _extract_rectangular_regions(g, bg),
        ]:
            # For each selection criterion
            selection_criteria = [
                ('largest', lambda objs: max(objs, key=lambda o: o['area']) if objs else None),
                ('smallest', lambda objs: min(objs, key=lambda o: o['area']) if objs else None),
                ('most_colors', lambda objs: max(objs, key=lambda o: len(o['colors'])) if objs else None),
                ('unique_color', lambda objs: _select_unique_color_obj(objs)),
                ('most_common_color', lambda objs: _select_most_common_color_obj(objs)),
            ]
            
            for crit_name, selector in selection_criteria:
                transforms_found = []
                valid = True
                
                for pair in train:
                    inp, out = pair['input'], pair['output']
                    objs = extractor(inp)
                    
                    if not objs:
                        valid = False
                        break
                    
                    selected = selector(objs)
                    if selected is None:
                        valid = False
                        break
                    
                    # What transform converts selected object's grid to output?
                    t = _infer_grid_transform(selected['grid'], out, bg)
                    if t is not None:
                        transforms_found.append(t)
                        continue
                    
                    # Try cropped
                    cropped = _crop_content(selected['grid'], bg)
                    t = _infer_grid_transform(cropped, out, bg)
                    if t is not None:
                        transforms_found.append(f"crop+{t}")
                        continue
                    
                    # Try color remap
                    cmap = _infer_color_map(selected['grid'], out)
                    if cmap is not None:
                        transforms_found.append(('recolor', cmap))
                        continue
                    
                    cropped = _crop_content(selected['grid'], bg)
                    cmap = _infer_color_map(cropped, out)
                    if cmap is not None:
                        transforms_found.append(('crop_recolor', cmap))
                        continue
                    
                    valid = False
                    break
                
                if not valid or not transforms_found:
                    continue
                
                # Check consistency
                if len(set(str(t) for t in transforms_found)) != 1:
                    continue
                
                transform_key = transforms_found[0]
                
                def make_solver(ext, sel, tk, bg_val):
                    def solver(test_input):
                        objs = ext(test_input)
                        if not objs:
                            return None
                        selected = sel(objs)
                        if selected is None:
                            return None
                        
                        g = selected['grid']
                        
                        if isinstance(tk, tuple):
                            op_name, param = tk
                            if op_name == 'recolor':
                                return _recolor(g, param)
                            elif op_name == 'crop_recolor':
                                return _recolor(_crop_content(g, bg_val), param)
                        elif isinstance(tk, str):
                            if 'crop+' in tk:
                                g = _crop_content(g, bg_val)
                                tk_inner = tk.replace('crop+', '')
                                if tk_inner in GEOMETRIC_TRANSFORMS:
                                    return GEOMETRIC_TRANSFORMS[tk_inner](g)
                                return g
                            elif tk in GEOMETRIC_TRANSFORMS:
                                return GEOMETRIC_TRANSFORMS[tk](g)
                        return None
                    return solver
                
                solver_fn = make_solver(extractor, selector, transform_key, bg)
                
                # Validate
                all_valid = True
                for pair in train:
                    pred = solver_fn(pair['input'])
                    if pred is None or not _grid_equal(pred, pair['output']):
                        all_valid = False
                        break
                
                if all_valid:
                    return solver_fn
    
    return None


def _select_unique_color_obj(objs: List[Dict]) -> Optional[Dict]:
    """Select the object whose main_color is unique among all objects."""
    color_counts = Counter(o['main_color'] for o in objs)
    for o in objs:
        if color_counts[o['main_color']] == 1:
            return o
    return None


def _select_most_common_color_obj(objs: List[Dict]) -> Optional[Dict]:
    """Select the object whose main_color is most common."""
    color_counts = Counter(o['main_color'] for o in objs)
    most_common = color_counts.most_common(1)[0][0]
    for o in objs:
        if o['main_color'] == most_common:
            return o
    return None


# ================================================================
# STRATEGY 4: Cell-wise pattern induction
# ================================================================

def _strategy_cellwise_pattern(task: dict) -> Optional[Callable]:
    """
    For tasks where output has same size as input.
    Learn a mapping: for each cell, output[r][c] = f(neighborhood of input[r][c])
    """
    train = task['train']
    
    # Check all same-size
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    bg = _detect_bg(train[0]['input'])
    
    # Collect (input_cell_value, neighborhood_signature) -> output_cell_value
    # Neighborhood: 3x3 around cell
    mapping = {}
    consistent = True
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        rows, cols = len(inp), len(inp[0])
        
        for r in range(rows):
            for c in range(cols):
                # Build neighborhood signature
                sig = []
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            sig.append(inp[nr][nc])
                        else:
                            sig.append(-1)  # boundary
                
                key = tuple(sig)
                val = out[r][c]
                
                if key in mapping:
                    if mapping[key] != val:
                        consistent = False
                        break
                else:
                    mapping[key] = val
            if not consistent:
                break
        if not consistent:
            break
    
    if not consistent or not mapping:
        return None
    
    def solver(test_input):
        rows, cols = len(test_input), len(test_input[0])
        result = [[0]*cols for _ in range(rows)]
        
        for r in range(rows):
            for c in range(cols):
                sig = []
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            sig.append(test_input[nr][nc])
                        else:
                            sig.append(-1)
                
                key = tuple(sig)
                if key in mapping:
                    result[r][c] = mapping[key]
                else:
                    result[r][c] = test_input[r][c]  # fallback: keep original
        
        return result
    
    # Validate
    for pair in train:
        pred = solver(pair['input'])
        if not _grid_equal(pred, pair['output']):
            return None
    
    return solver


# ================================================================
# STRATEGY 5: Grid relationship (panels/quadrants)
# ================================================================

def _strategy_grid_panels(task: dict) -> Optional[Callable]:
    """
    Detect tasks where input is divided into panels (by separator lines)
    and output is computed from relationships between panels.
    E.g., overlay, XOR, difference, etc.
    """
    train = task['train']
    bg = _detect_bg(train[0]['input'])
    
    # Try to split input into 2 panels
    for pair in train:
        inp = pair['input']
        rows, cols = len(inp), len(inp[0])
        
        # Try horizontal split
        for split_r in range(1, rows):
            is_sep = all(inp[split_r][c] == bg or inp[split_r][c] == max(set(inp[split_r]), key=inp[split_r].count) for c in range(cols))
            # Actually check if it's a separator line (single color different from surroundings)
        
        # Try vertical split
        pass
    
    # For now, use the rectangular region extractor
    panels_per_pair = []
    valid = True
    
    for pair in train:
        panels = _extract_rectangular_regions(pair['input'], bg)
        if len(panels) < 2:
            valid = False
            break
        panels_per_pair.append(panels)
    
    if not valid:
        return None
    
    # Check if all pairs have same number of panels
    panel_counts = [len(p) for p in panels_per_pair]
    if len(set(panel_counts)) != 1:
        return None
    
    n_panels = panel_counts[0]
    if n_panels < 2 or n_panels > 6:
        return None
    
    # Try: output = operation on two panels
    if n_panels == 2:
        operations = {
            'overlay_or': lambda a, b, bg: [[b[r][c] if a[r][c] == bg else a[r][c] for c in range(len(a[0]))] for r in range(len(a))],
            'overlay_and': lambda a, b, bg: [[a[r][c] if a[r][c] != bg and b[r][c] != bg else bg for c in range(len(a[0]))] for r in range(len(a))],
            'xor': lambda a, b, bg: [[a[r][c] if b[r][c] == bg else (b[r][c] if a[r][c] == bg else bg) for c in range(len(a[0]))] for r in range(len(a))],
            'diff': lambda a, b, bg: [[a[r][c] if b[r][c] == bg else bg for c in range(len(a[0]))] for r in range(len(a))],
        }
        
        for op_name, op_fn in operations.items():
            for i, j in [(0, 1), (1, 0)]:
                all_match = True
                for k, pair in enumerate(train):
                    panels = panels_per_pair[k]
                    p1, p2 = panels[i]['grid'], panels[j]['grid']
                    
                    # Panels must be same size
                    if len(p1) != len(p2) or len(p1[0]) != len(p2[0]):
                        all_match = False
                        break
                    
                    try:
                        result = op_fn(p1, p2, bg)
                        if not _grid_equal(result, pair['output']):
                            all_match = False
                            break
                    except:
                        all_match = False
                        break
                
                if all_match:
                    def make_solver(op, idx_i, idx_j, bg_val):
                        def solver(test_input):
                            panels = _extract_rectangular_regions(test_input, bg_val)
                            if len(panels) < 2:
                                return None
                            p1, p2 = panels[idx_i]['grid'], panels[idx_j]['grid']
                            if len(p1) != len(p2) or len(p1[0]) != len(p2[0]):
                                return None
                            return op(p1, p2, bg_val)
                        return solver
                    
                    return make_solver(op_fn, i, j, bg)
    
    return None


# ================================================================
# STRATEGY 6: Global color remap
# ================================================================

def _strategy_global_color_remap(task: dict) -> Optional[Callable]:
    """Simple global color remapping."""
    train = task['train']
    
    # Check all same size
    for pair in train:
        if len(pair['input']) != len(pair['output']) or len(pair['input'][0]) != len(pair['output'][0]):
            return None
    
    # Build color map
    cmap = {}
    for pair in train:
        inp, out = pair['input'], pair['output']
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                ic, oc = inp[r][c], out[r][c]
                if ic in cmap:
                    if cmap[ic] != oc:
                        return None
                else:
                    cmap[ic] = oc
    
    if all(k == v for k, v in cmap.items()):
        return None
    
    def solver(test_input):
        return [[cmap.get(c, c) for c in row] for row in test_input]
    
    # Validate
    for pair in train:
        pred = solver(pair['input'])
        if not _grid_equal(pred, pair['output']):
            return None
    
    return solver


# ================================================================
# MAIN SOLVER: Try all strategies
# ================================================================

def solve_object_dtr(task: dict) -> Optional[Grid]:
    """
    Main entry point. Tries all DTR strategies on the task.
    Returns predicted output for test[0], or None.
    """
    strategies = [
        ('global_color_remap', _strategy_global_color_remap),
        ('cellwise_pattern', _strategy_cellwise_pattern),
        ('same_grid_transform', _strategy_same_grid_transform),
        ('object_filter', _strategy_object_filter),
        ('extract_object', _strategy_extract_object),
        ('grid_panels', _strategy_grid_panels),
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




def solve_object_dtr_task(task: dict):
    """
    Ensemble-compatible wrapper.
    Learns rule from train, applies to all train+test inputs.
    Returns dict with train_predictions and test_predictions.
    """
    try:
        strategies = [_strategy_global_color_remap, _strategy_cellwise_pattern, _strategy_same_grid_transform, _strategy_object_filter, _strategy_extract_object, _strategy_grid_panels]
        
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
