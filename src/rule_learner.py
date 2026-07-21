"""
src/rule_learner.py - VERSIÓN HÍBRIDA OPTIMIZADA

Tier 1-2: Estrategias confiables (80-100% generalización)
Tier 3: Solo si < 5 reglas y task simple
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import Counter

Grid = List[List[int]]


# ============================================================
# CORE UTILITIES
# ============================================================

def _raw(g) -> Grid:
    if g is None: return [[0]]
    if hasattr(g, 'grid'): return g.grid
    if hasattr(g, 'tolist'): return g.tolist()
    return g

def _dims(g: Grid) -> Tuple[int, int]:
    return len(g), len(g[0]) if g and g[0] else (0, 0)

def _copy(g: Grid) -> Grid:
    return [row[:] for row in g]

def _bg(g: Grid) -> int:
    flat = [c for row in g for c in row]
    return Counter(flat).most_common(1)[0][0] if flat else 0

def _grids_equal(g1: Grid, g2: Grid) -> bool:
    if _dims(g1) != _dims(g2):
        return False
    h, w = _dims(g1)
    for r in range(h):
        for c in range(w):
            if g1[r][c] != g2[r][c]:
                return False
    return True

def _neighbors_4(grid, r, c):
    h, w = len(grid), len(grid[0])
    t = grid[r-1][c] if r > 0 else -1
    b = grid[r+1][c] if r < h-1 else -1
    l = grid[r][c-1] if c > 0 else -1
    ri = grid[r][c+1] if c < w-1 else -1
    return (t, b, l, ri)

def _count_same_neighbors(grid, r, c):
    h, w = len(grid), len(grid[0])
    val = grid[r][c]
    count = 0
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] == val:
            count += 1
    return count

def _extract_objects(grid: Grid, bg: int = 0) -> List[Dict]:
    h, w = _dims(grid)
    visited = [[False]*w for _ in range(h)]
    objects = []
    
    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] == bg:
                continue
            color = grid[r][c]
            cells = []
            queue = [(r, c)]
            visited[r][c] = True
            while queue:
                cr, cc = queue.pop(0)
                cells.append((cr, cc))
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = cr+dr, cc+dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and grid[nr][nc] == color:
                        visited[nr][nc] = True
                        queue.append((nr, nc))
            
            if cells:
                min_r = min(cr for cr, cc in cells)
                max_r = max(cr for cr, cc in cells)
                min_c = min(cc for cr, cc in cells)
                max_c = max(cc for cr, cc in cells)
                
                objects.append({
                    'color': color,
                    'cells': cells,
                    'size': len(cells),
                    'bbox': (min_r, min_c, max_r, max_c),
                    'width': max_c - min_c + 1,
                    'height': max_r - min_r + 1,
                })
    
    return objects

def _validate_on_all(apply_fn, rules, train_pairs) -> bool:
    for pair in train_pairs:
        try:
            predicted = apply_fn(pair['input'], rules)
            if not _grids_equal(predicted, pair['output']):
                return False
        except:
            return False
    return True

def _rule_complexity(rules) -> int:
    if isinstance(rules, dict):
        return len(rules)
    elif isinstance(rules, (list, tuple)):
        return len(rules) if rules else 1
    return 1


# ============================================================
# GEOMETRIC TRANSFORMS
# ============================================================

def _rotate_90(grid: Grid) -> Grid:
    h, w = _dims(grid)
    return [[grid[h-1-c][r] for c in range(h)] for r in range(w)]

def _rotate_180(grid: Grid) -> Grid:
    h, w = _dims(grid)
    return [[grid[h-1-r][w-1-c] for c in range(w)] for r in range(h)]

def _rotate_270(grid: Grid) -> Grid:
    h, w = _dims(grid)
    return [[grid[c][w-1-r] for c in range(h)] for r in range(w)]

def _flip_horizontal(grid: Grid) -> Grid:
    return [row[::-1] for row in grid]

def _flip_vertical(grid: Grid) -> Grid:
    return grid[::-1]

def _transpose(grid: Grid) -> Grid:
    h, w = _dims(grid)
    return [[grid[r][c] for r in range(h)] for c in range(w)]

def _scale_up(grid: Grid, factor: int) -> Grid:
    h, w = _dims(grid)
    result = []
    for r in range(h):
        for _ in range(factor):
            row = []
            for c in range(w):
                row.extend([grid[r][c]] * factor)
            result.append(row)
    return result

def _scale_down(grid: Grid, factor: int) -> Grid:
    h, w = _dims(grid)
    new_h, new_w = h // factor, w // factor
    if new_h == 0 or new_w == 0:
        return None
    result = []
    for r in range(new_h):
        row = []
        for c in range(new_w):
            colors = Counter()
            for dr in range(factor):
                for dc in range(factor):
                    colors[grid[r*factor+dr][c*factor+dc]] += 1
            row.append(colors.most_common(1)[0][0])
        result.append(row)
    return result

def _apply_gravity(grid: Grid, bg: int, direction: str) -> Grid:
    h, w = _dims(grid)
    result = [[bg]*w for _ in range(h)]
    
    if direction == 'down':
        for c in range(w):
            non_bg = [grid[r][c] for r in range(h) if grid[r][c] != bg]
            for i, val in enumerate(reversed(non_bg)):
                result[h-1-i][c] = val
    elif direction == 'up':
        for c in range(w):
            non_bg = [grid[r][c] for r in range(h) if grid[r][c] != bg]
            for i, val in enumerate(non_bg):
                result[i][c] = val
    elif direction == 'right':
        for r in range(h):
            non_bg = [grid[r][c] for c in range(w) if grid[r][c] != bg]
            for i, val in enumerate(reversed(non_bg)):
                result[r][w-1-i] = val
    elif direction == 'left':
        for r in range(h):
            non_bg = [grid[r][c] for c in range(w) if grid[r][c] != bg]
            for i, val in enumerate(non_bg):
                result[r][i] = val
    
    return result


# ============================================================
# TIER 1: ESTRATEGIAS 95-100% GENERALIZACIÓN
# ============================================================

def _learn_rotation_transform(train_pairs):
    transforms = [
        ('rotate_90', _rotate_90),
        ('rotate_180', _rotate_180),
        ('rotate_270', _rotate_270),
        ('flip_h', _flip_horizontal),
        ('flip_v', _flip_vertical),
        ('transpose', _transpose),
    ]
    
    for name, fn in transforms:
        matches = True
        for pair in train_pairs:
            try:
                if not _grids_equal(fn(pair['input']), pair['output']):
                    matches = False
                    break
            except:
                matches = False
                break
        if matches:
            return (name, fn)
    return None

def _apply_rotation_transform(grid, rules):
    return rules[1](grid)


def _learn_scale_transform(train_pairs):
    for factor in [2, 3, 4]:
        matches = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            hi, wi = _dims(inp)
            ho, wo = _dims(out)
            if ho != hi * factor or wo != wi * factor:
                matches = False
                break
            if not _grids_equal(_scale_up(inp, factor), out):
                matches = False
                break
        if matches:
            return ('up', factor)
        
        matches = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            hi, wi = _dims(inp)
            ho, wo = _dims(out)
            if hi != ho * factor or wi != wo * factor:
                matches = False
                break
            scaled = _scale_down(inp, factor)
            if scaled is None or not _grids_equal(scaled, out):
                matches = False
                break
        if matches:
            return ('down', factor)
    return None

def _apply_scale_transform(grid, rules):
    direction, factor = rules
    if direction == 'up':
        return _scale_up(grid, factor)
    return _scale_down(grid, factor)


def _learn_gravity(train_pairs):
    for direction in ['down', 'up', 'left', 'right']:
        matches = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            if _dims(inp) != _dims(out):
                matches = False
                break
            bg = _bg(inp)
            if not _grids_equal(_apply_gravity(inp, bg, direction), out):
                matches = False
                break
        if matches:
            return direction
    return None

def _apply_gravity_rules(grid, rules):
    return _apply_gravity(grid, _bg(grid), rules)


def _learn_mirror_and_merge(train_pairs):
    for mode in ['h_overlay', 'v_overlay']:
        matches = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            hi, wi = _dims(inp)
            ho, wo = _dims(out)
            
            if hi != ho or wi != wo:
                matches = False
                break
            
            if mode == 'h_overlay':
                mirrored = _flip_horizontal(inp)
                result = [[max(inp[r][c], mirrored[r][c]) for c in range(wi)] for r in range(hi)]
            else:
                mirrored = _flip_vertical(inp)
                result = [[max(inp[r][c], mirrored[r][c]) for c in range(wi)] for r in range(hi)]
            
            if not _grids_equal(result, out):
                matches = False
                break
        
        if matches:
            return mode
    return None

def _apply_mirror_and_merge(grid, rules):
    h, w = _dims(grid)
    if rules == 'h_overlay':
        mirrored = _flip_horizontal(grid)
        return [[max(grid[r][c], mirrored[r][c]) for c in range(w)] for r in range(h)]
    else:
        mirrored = _flip_vertical(grid)
        return [[max(grid[r][c], mirrored[r][c]) for c in range(w)] for r in range(h)]


def _learn_simple_color_map(train_pairs):
    color_map = {}
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        hi, wi = _dims(inp)
        ho, wo = _dims(out)
        if hi != ho or wi != wo:
            return None
        
        for r in range(hi):
            for c in range(wi):
                iv, ov = inp[r][c], out[r][c]
                if iv in color_map:
                    if color_map[iv] != ov:
                        return None
                else:
                    color_map[iv] = ov
    return color_map

def _apply_simple_color_map(grid, rules):
    h, w = _dims(grid)
    result = _copy(grid)
    for r in range(h):
        for c in range(w):
            if grid[r][c] in rules:
                result[r][c] = rules[grid[r][c]]
    return result


def _learn_crop_to_content(train_pairs):
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        hi, wi = _dims(inp)
        ho, wo = _dims(out)
        if ho >= hi and wo >= wi:
            return None
        bg = _bg(inp)
        
        min_r, max_r = hi, -1
        min_c, max_c = wi, -1
        for r in range(hi):
            for c in range(wi):
                if inp[r][c] != bg:
                    min_r = min(min_r, r)
                    max_r = max(max_r, r)
                    min_c = min(min_c, c)
                    max_c = max(max_c, c)
        
        if max_r < 0:
            return None
        
        cropped = [row[min_c:max_c+1] for row in inp[min_r:max_r+1]]
        if not _grids_equal(cropped, out):
            return None
    return True

def _apply_crop_to_content(grid, rules):
    h, w = _dims(grid)
    bg = _bg(grid)
    min_r, max_r = h, -1
    min_c, max_c = w, -1
    for r in range(h):
        for c in range(w):
            if grid[r][c] != bg:
                min_r = min(min_r, r)
                max_r = max(max_r, r)
                min_c = min(min_c, c)
                max_c = max(max_c, c)
    if max_r < 0:
        return _copy(grid)
    return [row[min_c:max_c+1] for row in grid[min_r:max_r+1]]


def _learn_remove_small(train_pairs):
    for threshold in [1, 2, 3]:
        matches = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            if _dims(inp) != _dims(out):
                matches = False
                break
            bg = _bg(inp)
            result = _copy(inp)
            for obj in _extract_objects(inp, bg):
                if obj['size'] <= threshold:
                    for r, c in obj['cells']:
                        result[r][c] = bg
            if not _grids_equal(result, out):
                matches = False
                break
        if matches:
            return threshold
    return None

def _apply_remove_small(grid, rules):
    bg = _bg(grid)
    result = _copy(grid)
    for obj in _extract_objects(grid, bg):
        if obj['size'] <= rules:
            for r, c in obj['cells']:
                result[r][c] = bg
    return result


def _learn_border_detection(train_pairs):
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out):
            return None
        h, w = _dims(inp)
        bg = _bg(inp)
        result = [[bg]*w for _ in range(h)]
        for r in range(h):
            for c in range(w):
                if inp[r][c] != bg:
                    is_border = False
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = r+dr, c+dc
                        if nr < 0 or nc < 0 or nr >= h or nc >= w or inp[nr][nc] == bg:
                            is_border = True
                            break
                    if is_border:
                        result[r][c] = inp[r][c]
        if not _grids_equal(result, out):
            return None
    return True

def _apply_border_detection(grid, rules):
    h, w = _dims(grid)
    bg = _bg(grid)
    result = [[bg]*w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if grid[r][c] != bg:
                is_border = False
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if nr < 0 or nc < 0 or nr >= h or nc >= w or grid[nr][nc] == bg:
                        is_border = True
                        break
                if is_border:
                    result[r][c] = grid[r][c]
    return result


def _learn_count_color(train_pairs):
    color_by_rank = {}
    valid = True
    
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out):
            valid = False
            break
        
        bg = _bg(inp)
        objects = _extract_objects(inp, bg)
        if not objects:
            valid = False
            break
        
        sorted_objs = sorted(objects, key=lambda o: -o['size'])
        
        for rank, obj in enumerate(sorted_objs):
            out_colors = set(out[r][c] for r, c in obj['cells'])
            if len(out_colors) != 1:
                valid = False
                break
            out_color = list(out_colors)[0]
            
            if rank in color_by_rank:
                if color_by_rank[rank] != out_color:
                    valid = False
                    break
            else:
                color_by_rank[rank] = out_color
        
        if not valid:
            break
    
    if valid and color_by_rank:
        return ('size_rank', color_by_rank)
    
    return None

def _apply_count_color(grid, rules):
    mode, color_by_rank = rules
    bg = _bg(grid)
    result = _copy(grid)
    objects = _extract_objects(grid, bg)
    sorted_objs = sorted(objects, key=lambda o: -o['size'])
    
    for rank, obj in enumerate(sorted_objs):
        if rank in color_by_rank:
            for r, c in obj['cells']:
                result[r][c] = color_by_rank[rank]
    
    return result


def _learn_fill_border(train_pairs):
    border_color = None
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out):
            return None
        h, w = _dims(out)
        
        border = []
        for c in range(w):
            border.extend([out[0][c], out[h-1][c]])
        for r in range(h):
            border.extend([out[r][0], out[r][w-1]])
        
        if len(set(border)) != 1:
            return None
        
        bc = border[0]
        if border_color is None:
            border_color = bc
        elif border_color != bc:
            return None
        
        for r in range(1, h-1):
            for c in range(1, w-1):
                if inp[r][c] != out[r][c]:
                    return None
    
    return border_color

def _apply_fill_border(grid, rules):
    h, w = _dims(grid)
    result = _copy(grid)
    for c in range(w):
        result[0][c] = rules
        result[h-1][c] = rules
    for r in range(h):
        result[r][0] = rules
        result[r][w-1] = rules
    return result


def _learn_connect_same_color(train_pairs):
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out):
            return None
        
        h, w = _dims(inp)
        bg = _bg(inp)
        
        color_positions = {}
        for r in range(h):
            for c in range(w):
                if inp[r][c] != bg:
                    color = inp[r][c]
                    if color not in color_positions:
                        color_positions[color] = []
                    color_positions[color].append((r, c))
        
        result = _copy(inp)
        for color, positions in color_positions.items():
            if len(positions) == 2:
                r1, c1 = positions[0]
                r2, c2 = positions[1]
                if r1 == r2:
                    for c in range(min(c1, c2), max(c1, c2) + 1):
                        result[r1][c] = color
                elif c1 == c2:
                    for r in range(min(r1, r2), max(r1, r2) + 1):
                        result[r][c1] = color
        
        if not _grids_equal(result, out):
            return None
    
    return True

def _apply_connect_same_color(grid, rules):
    h, w = _dims(grid)
    bg = _bg(grid)
    result = _copy(grid)
    
    color_positions = {}
    for r in range(h):
        for c in range(w):
            if grid[r][c] != bg:
                color = grid[r][c]
                if color not in color_positions:
                    color_positions[color] = []
                color_positions[color].append((r, c))
    
    for color, positions in color_positions.items():
        if len(positions) == 2:
            r1, c1 = positions[0]
            r2, c2 = positions[1]
            if r1 == r2:
                for c in range(min(c1, c2), max(c1, c2) + 1):
                    result[r1][c] = color
            elif c1 == c2:
                for r in range(min(r1, r2), max(r1, r2) + 1):
                    result[r][c1] = color
    
    return result


def _learn_repeat_pattern(train_pairs):
    for rep_r in range(1, 5):
        for rep_c in range(1, 5):
            if rep_r == 1 and rep_c == 1:
                continue
            matches = True
            for pair in train_pairs:
                inp, out = pair['input'], pair['output']
                hi, wi = _dims(inp)
                ho, wo = _dims(out)
                
                if ho != hi * rep_r or wo != wi * rep_c:
                    matches = False
                    break
                
                for r in range(ho):
                    for c in range(wo):
                        if out[r][c] != inp[r % hi][c % wi]:
                            matches = False
                            break
                    if not matches:
                        break
                if not matches:
                    break
            
            if matches:
                return (rep_r, rep_c)
    return None

def _apply_repeat_pattern(grid, rules):
    rep_r, rep_c = rules
    h, w = _dims(grid)
    result = []
    for _ in range(rep_r):
        for r in range(h):
            row = []
            for _ in range(rep_c):
                row.extend(grid[r])
            result.append(row)
    return result


def _learn_symmetry_completion(train_pairs):
    for sym_type in ['horizontal', 'vertical']:
        matches = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            if _dims(inp) != _dims(out):
                matches = False
                break
            
            h, w = _dims(inp)
            result = _copy(inp)
            bg = _bg(inp)
            
            if sym_type == 'horizontal':
                for r in range(h):
                    for c in range(w // 2):
                        mc = w - 1 - c
                        if result[r][c] != bg and result[r][mc] == bg:
                            result[r][mc] = result[r][c]
                        elif result[r][mc] != bg and result[r][c] == bg:
                            result[r][c] = result[r][mc]
            else:
                for r in range(h // 2):
                    mr = h - 1 - r
                    for c in range(w):
                        if result[r][c] != bg and result[mr][c] == bg:
                            result[mr][c] = result[r][c]
                        elif result[mr][c] != bg and result[r][c] == bg:
                            result[r][c] = result[mr][c]
            
            if not _grids_equal(result, out):
                matches = False
                break
        
        if matches:
            return sym_type
    return None

def _apply_symmetry_completion(grid, rules):
    h, w = _dims(grid)
    result = _copy(grid)
    bg = _bg(grid)
    
    if rules == 'horizontal':
        for r in range(h):
            for c in range(w // 2):
                mc = w - 1 - c
                if result[r][c] != bg and result[r][mc] == bg:
                    result[r][mc] = result[r][c]
                elif result[r][mc] != bg and result[r][c] == bg:
                    result[r][c] = result[r][mc]
    else:
        for r in range(h // 2):
            mr = h - 1 - r
            for c in range(w):
                if result[r][c] != bg and result[mr][c] == bg:
                    result[mr][c] = result[r][c]
                elif result[mr][c] != bg and result[r][c] == bg:
                    result[r][c] = result[mr][c]
    
    return result


# ============================================================
# TIER 3: CONDICIONALES - SOLO SI < 5 REGLAS
# ============================================================

def _learn_conditional_color(train_pairs):
    rules = {}
    contradictions = set()
    
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        hi, wi = _dims(inp)
        ho, wo = _dims(out)
        if hi != ho or wi != wo:
            return None
        bg = _bg(inp)
        
        for r in range(hi):
            for c in range(wi):
                iv, ov = inp[r][c], out[r][c]
                same_n = _count_same_neighbors(inp, r, c)
                n4 = _neighbors_4(inp, r, c)
                has_nonbg = any(v != bg and v != -1 and v != iv for v in n4)
                is_border = (r == 0 or c == 0 or r == hi-1 or c == wi-1)
                ctx = (iv, same_n, has_nonbg, is_border)
                
                if ctx in contradictions:
                    continue
                if ctx in rules and rules[ctx] != ov:
                    contradictions.add(ctx)
                    del rules[ctx]
                elif ctx not in rules:
                    rules[ctx] = ov
    
    return rules if rules else None

def _apply_conditional_color(grid, rules):
    h, w = _dims(grid)
    bg = _bg(grid)
    result = _copy(grid)
    for r in range(h):
        for c in range(w):
            iv = grid[r][c]
            same_n = _count_same_neighbors(grid, r, c)
            n4 = _neighbors_4(grid, r, c)
            has_nonbg = any(v != bg and v != -1 and v != iv for v in n4)
            is_border = (r == 0 or c == 0 or r == h-1 or c == w-1)
            ctx = (iv, same_n, has_nonbg, is_border)
            if ctx in rules:
                result[r][c] = rules[ctx]
    return result


def _learn_object_color_by_size(train_pairs):
    rules = {}
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out):
            return None
        bg = _bg(inp)
        for obj in _extract_objects(inp, bg):
            out_colors = set(out[r][c] for r, c in obj['cells'])
            if len(out_colors) != 1:
                return None
            out_color = list(out_colors)[0]
            if obj['size'] in rules and rules[obj['size']] != out_color:
                return None
            rules[obj['size']] = out_color
    return rules if rules else None

def _apply_object_color_by_size(grid, rules):
    bg = _bg(grid)
    result = _copy(grid)
    for obj in _extract_objects(grid, bg):
        if obj['size'] in rules:
            for r, c in obj['cells']:
                result[r][c] = rules[obj['size']]
    return result


# ============================================================
# CONFIDENCE MAP
# ============================================================

CONFIDENCE_MAP = {
    'rotation_transform': 0.98,
    'scale_transform': 0.98,
    'gravity': 0.98,
    'mirror_and_merge': 0.98,
    'repeat_pattern': 0.98,
    'symmetry_completion': 0.98,
    'simple_color_map': 0.92,
    'crop_to_content': 0.95,
    'remove_small': 0.95,
    'border_detection': 0.95,
    'count_color': 0.90,
    'fill_border': 0.95,
    'connect_same_color': 0.95,
    'conditional_color': 0.60,
    'object_color_by_size': 0.50,
}


# ============================================================
# STRATEGIES - ORDENADAS POR CONFIABILIDAD
# ============================================================

STRATEGIES = [
    # Tier 1: Geometric/Structural (95-100% observed)
    ("rotation_transform", _learn_rotation_transform, _apply_rotation_transform),
    ("scale_transform", _learn_scale_transform, _apply_scale_transform),
    ("gravity", _learn_gravity, _apply_gravity_rules),
    ("mirror_and_merge", _learn_mirror_and_merge, _apply_mirror_and_merge),
    ("repeat_pattern", _learn_repeat_pattern, _apply_repeat_pattern),
    ("symmetry_completion", _learn_symmetry_completion, _apply_symmetry_completion),
    ("simple_color_map", _learn_simple_color_map, _apply_simple_color_map),
    ("crop_to_content", _learn_crop_to_content, _apply_crop_to_content),
    ("remove_small", _learn_remove_small, _apply_remove_small),
    ("border_detection", _learn_border_detection, _apply_border_detection),
    ("count_color", _learn_count_color, _apply_count_color),
    ("fill_border", _learn_fill_border, _apply_fill_border),
    ("connect_same_color", _learn_connect_same_color, _apply_connect_same_color),
    
    # Tier 3: Solo si < 5 reglas
    ("conditional_color", _learn_conditional_color, _apply_conditional_color),
    ("object_color_by_size", _learn_object_color_by_size, _apply_object_color_by_size),
]


# ============================================================
# MAIN SOLVER
# ============================================================

def rule_learner_solve(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Hybrid solver: tier 1-2 primero, tier 3 solo si < 5 reglas.
    """
    train_pairs = task.get('train', [])
    test_pairs = task.get('test', [])
    
    if not train_pairs or not test_pairs:
        return None
    
    safe_train = []
    for pair in train_pairs:
        inp = _raw(pair.get('input'))
        out = _raw(pair.get('output'))
        if inp is None or out is None:
            return None
        safe_train.append({'input': inp, 'output': out})
    
    for strategy_name, learn_fn, apply_fn in STRATEGIES:
        try:
            rules = learn_fn(safe_train)
            if rules is None:
                continue
            
            n_rules = _rule_complexity(rules)
            
            # FILTRO TIER 3: solo si muy pocas reglas
            if strategy_name == 'conditional_color':
                if n_rules > 3:  # Muy estricto para conditional
                    continue
            elif strategy_name == 'object_color_by_size':
                if n_rules > 4:
                    continue
            
            if not _validate_on_all(apply_fn, rules, safe_train):
                continue
            
            test_predictions = []
            for pair in test_pairs:
                inp = _raw(pair.get('input'))
                if inp is None:
                    return None
                pred = apply_fn(inp, rules)
                test_predictions.append(pred)
            
            train_predictions = []
            for pair in safe_train:
                pred = apply_fn(pair['input'], rules)
                train_predictions.append(pred)
            
            base_conf = CONFIDENCE_MAP.get(strategy_name, 0.70)
            overfit_penalty = min(0.20, n_rules * 0.008)
            if strategy_name in ('conditional_color', 'object_color_by_size'):
                overfit_penalty *= 2.0
            confidence = max(0.30, base_conf - overfit_penalty)
            tier = 1 if base_conf >= 0.90 else (2 if base_conf >= 0.75 else 3)
            
            return {
                'test_predictions': test_predictions,
                'train_predictions': train_predictions,
                'strategy': strategy_name,
                'n_rules': n_rules,
                'train_score': 1.0,
                'confidence': confidence,
                'tier': tier,
                'is_safe': tier <= 2,
            }
            
        except Exception:
            continue
    
    return None


# ============================================================
# TIER 2 ADICIONALES: ESTRATEGIAS FALTANTES DE ALTO ROI
# ============================================================

def _learn_flood_fill(train_pairs):
    """Flood fill: objetos conectados cambian de color."""
    color_map = {}
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out):
            return None
        bg = _bg(inp)
        for obj in _extract_objects(inp, bg):
            out_colors = set(out[r][c] for r, c in obj['cells'])
            if len(out_colors) != 1:
                return None
            out_color = list(out_colors)[0]
            if obj['color'] in color_map and color_map[obj['color']] != out_color:
                return None
            color_map[obj['color']] = out_color
    return color_map if color_map else None

def _apply_flood_fill(grid, rules):
    bg = _bg(grid)
    result = _copy(grid)
    for obj in _extract_objects(grid, bg):
        if obj['color'] in rules:
            for r, c in obj['cells']:
                result[r][c] = rules[obj['color']]
    return result


def _learn_keep_largest(train_pairs):
    """Mantener solo el objeto más grande."""
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out):
            return None
        bg = _bg(inp)
        h, w = _dims(inp)
        objects = _extract_objects(inp, bg)
        if not objects:
            return None
        largest = max(objects, key=lambda o: o['size'])
        result = [[bg]*w for _ in range(h)]
        for r, c in largest['cells']:
            result[r][c] = largest['color']
        if not _grids_equal(result, out):
            return None
    return True

def _apply_keep_largest(grid, rules):
    bg = _bg(grid)
    h, w = _dims(grid)
    objects = _extract_objects(grid, bg)
    if not objects:
        return _copy(grid)
    largest = max(objects, key=lambda o: o['size'])
    result = [[bg]*w for _ in range(h)]
    for r, c in largest['cells']:
        result[r][c] = largest['color']
    return result


def _learn_replace_with_pattern(train_pairs):
    """Cada pixel no-bg se reemplaza por un patrón 2x2 o 3x3."""
    for scale in [2, 3]:
        pattern = None
        bg = None
        matches = True
        
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            hi, wi = _dims(inp)
            ho, wo = _dims(out)
            
            if ho != hi * scale or wo != wi * scale:
                matches = False
                break
            
            if bg is None:
                bg = _bg(inp)
            
            for r in range(hi):
                for c in range(wi):
                    if inp[r][c] != bg:
                        block = [[out[r*scale+dr][c*scale+dc] for dc in range(scale)] for dr in range(scale)]
                        if pattern is None:
                            pattern = block
                        elif block != pattern:
                            matches = False
                            break
                if not matches:
                    break
            if not matches:
                break
        
        if matches and pattern:
            return (scale, pattern, bg)
    
    return None

def _apply_replace_with_pattern(grid, rules):
    scale, pattern, bg = rules
    h, w = _dims(grid)
    result = [[bg]*(w*scale) for _ in range(h*scale)]
    
    for r in range(h):
        for c in range(w):
            if grid[r][c] != bg:
                for dr in range(scale):
                    for dc in range(scale):
                        result[r*scale+dr][c*scale+dc] = pattern[dr][dc]
    
    return result


def _learn_xor_overlay(train_pairs):
    """XOR entre mitades horizontales o verticales."""
    for split in ['horizontal', 'vertical']:
        matches = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            hi, wi = _dims(inp)
            ho, wo = _dims(out)
            bg = _bg(inp)
            
            if split == 'horizontal' and wi % 2 == 0:
                half_w = wi // 2
                if ho != hi or wo != half_w:
                    matches = False
                    break
                
                left = [row[:half_w] for row in inp]
                right = [row[half_w:] for row in inp]
                
                result = [[bg]*half_w for _ in range(hi)]
                for r in range(hi):
                    for c in range(half_w):
                        l, ri = left[r][c], right[r][c]
                        if (l == bg) != (ri == bg):
                            result[r][c] = l if l != bg else ri
                
                if not _grids_equal(result, out):
                    matches = False
                    break
            
            elif split == 'vertical' and hi % 2 == 0:
                half_h = hi // 2
                if ho != half_h or wo != wi:
                    matches = False
                    break
                
                top = inp[:half_h]
                bottom = inp[half_h:]
                
                result = [[bg]*wi for _ in range(half_h)]
                for r in range(half_h):
                    for c in range(wi):
                        t, b = top[r][c], bottom[r][c]
                        if (t == bg) != (b == bg):
                            result[r][c] = t if t != bg else b
                
                if not _grids_equal(result, out):
                    matches = False
                    break
            else:
                matches = False
                break
        
        if matches:
            return split
    
    return None

def _apply_xor_overlay(grid, rules):
    h, w = _dims(grid)
    bg = _bg(grid)
    
    if rules == 'horizontal':
        half_w = w // 2
        left = [row[:half_w] for row in grid]
        right = [row[half_w:] for row in grid]
        result = [[bg]*half_w for _ in range(h)]
        for r in range(h):
            for c in range(half_w):
                l, ri = left[r][c], right[r][c]
                if (l == bg) != (ri == bg):
                    result[r][c] = l if l != bg else ri
        return result
    
    elif rules == 'vertical':
        half_h = h // 2
        top = grid[:half_h]
        bottom = grid[half_h:]
        result = [[bg]*w for _ in range(half_h)]
        for r in range(half_h):
            for c in range(w):
                t, b = top[r][c], bottom[r][c]
                if (t == bg) != (b == bg):
                    result[r][c] = t if t != bg else b
        return result
    
    return grid


def _learn_extract_unique_object(train_pairs):
    """Extraer el objeto con tamaño único."""
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        bg = _bg(inp)
        objects = _extract_objects(inp, bg)
        
        if len(objects) < 2:
            return None
        
        sizes = [o['size'] for o in objects]
        for obj in objects:
            if sizes.count(obj['size']) == 1:
                min_r, min_c, max_r, max_c = obj['bbox']
                h_obj = max_r - min_r + 1
                w_obj = max_c - min_c + 1
                ho, wo = _dims(out)
                
                if h_obj == ho and w_obj == wo:
                    extracted = [[bg]*w_obj for _ in range(h_obj)]
                    for r, c in obj['cells']:
                        extracted[r-min_r][c-min_c] = obj['color']
                    if _grids_equal(extracted, out):
                        continue
                    else:
                        return None
                else:
                    return None
        
    return 'unique_size'

def _apply_extract_unique_object(grid, rules):
    bg = _bg(grid)
    objects = _extract_objects(grid, bg)
    sizes = [o['size'] for o in objects]
    
    for obj in objects:
        if sizes.count(obj['size']) == 1:
            min_r, min_c, max_r, max_c = obj['bbox']
            h_obj = max_r - min_r + 1
            w_obj = max_c - min_c + 1
            result = [[bg]*w_obj for _ in range(h_obj)]
            for r, c in obj['cells']:
                result[r-min_r][c-min_c] = obj['color']
            return result
    return [[0]]


def _learn_tile_pattern(train_pairs):
    """Repetir input en patrón NxM."""
    for tile_r in [2, 3]:
        for tile_c in [2, 3]:
            matches = True
            for pair in train_pairs:
                inp, out = pair['input'], pair['output']
                hi, wi = _dims(inp)
                ho, wo = _dims(out)
                if ho != hi * tile_r or wo != wi * tile_c:
                    matches = False
                    break
                
                for tr in range(tile_r):
                    for tc in range(tile_c):
                        for r in range(hi):
                            for c in range(wi):
                                if out[tr*hi + r][tc*wi + c] != inp[r][c]:
                                    matches = False
                                    break
                            if not matches:
                                break
                        if not matches:
                            break
                    if not matches:
                        break
                
                if not matches:
                    break
            
            if matches:
                return (tile_r, tile_c)
    return None

def _apply_tile_pattern(grid, rules):
    tile_r, tile_c = rules
    h, w = _dims(grid)
    result = []
    for tr in range(tile_r):
        for r in range(h):
            row = []
            for tc in range(tile_c):
                row.extend(grid[r])
            result.append(row)
    return result


# Actualizar CONFIDENCE_MAP
CONFIDENCE_MAP.update({
    'flood_fill': 0.95,
    'keep_largest': 0.92,
    'replace_with_pattern': 0.95,
    'xor_overlay': 0.90,
    'extract_unique_object': 0.85,
    'tile_pattern': 0.92,
})


# Agregar a STRATEGIES antes de tier 3
STRATEGIES_TIER2_NEW = [
    ("flood_fill", _learn_flood_fill, _apply_flood_fill),
    ("keep_largest", _learn_keep_largest, _apply_keep_largest),
    ("replace_with_pattern", _learn_replace_with_pattern, _apply_replace_with_pattern),
    ("xor_overlay", _learn_xor_overlay, _apply_xor_overlay),
    ("extract_unique_object", _learn_extract_unique_object, _apply_extract_unique_object),
    ("tile_pattern", _learn_tile_pattern, _apply_tile_pattern),
]

# Insertar antes de tier 3
idx_tier3 = next(i for i, (name, _, _) in enumerate(STRATEGIES) if name in ('conditional_color', 'object_color_by_size'))
for new_strat in reversed(STRATEGIES_TIER2_NEW):
    STRATEGIES.insert(idx_tier3, new_strat)
