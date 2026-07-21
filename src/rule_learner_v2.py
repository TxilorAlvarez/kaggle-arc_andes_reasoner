"""
RULE LEARNER V2 — Estrategias adicionales de alto ROI para ARC
Complementa rule_learner.py sin reemplazarlo.
Cada estrategia: learn + validate_all_train + apply_to_test.
"""
from typing import Dict, Any, Optional, List, Tuple
import sys
sys.path.insert(0, "src")

# ============================================================
# UTILS (independientes de rule_learner.py)
# ============================================================

def _dims(g): return len(g), len(g[0]) if g else (0, 0)
def _copy(g): return [list(r) for r in g]
def _eq(a, b):
    if len(a) != len(b): return False
    return all(a[i] == b[i] for i in range(len(a))) if not isinstance(a[0], list) else \
           all(a[i][j] == b[i][j] for i in range(len(a)) for j in range(len(a[0])))

def _bg(g):
    from collections import Counter
    flat = [c for row in g for c in row]
    return Counter(flat).most_common(1)[0][0] if flat else 0

def _raw(g):
    if g is None: return None
    if hasattr(g, 'grid'): g = g.grid
    if hasattr(g, 'tolist'): g = g.tolist()
    return g

def _validate_all(apply_fn, rules, train_pairs):
    for pair in train_pairs:
        try:
            pred = apply_fn(pair['input'], rules)
            if pred is None: return False
            if not _eq(pred, pair['output']): return False
        except: return False
    return True

def _extract_objects(grid, bg=None):
    if bg is None: bg = _bg(grid)
    h, w = _dims(grid)
    visited = [[False]*w for _ in range(h)]
    objects = []
    for r in range(h):
        for c in range(w):
            if grid[r][c] != bg and not visited[r][c]:
                color = grid[r][c]
                cells = []
                stack = [(r, c)]
                while stack:
                    cr, cc = stack.pop()
                    if cr < 0 or cc < 0 or cr >= h or cc >= w: continue
                    if visited[cr][cc] or grid[cr][cc] != color: continue
                    visited[cr][cc] = True
                    cells.append((cr, cc))
                    stack.extend([(cr+1,cc),(cr-1,cc),(cr,cc+1),(cr,cc-1)])
                if cells:
                    rs = [x[0] for x in cells]
                    cs = [x[1] for x in cells]
                    objects.append({
                        'color': color, 'cells': cells, 'size': len(cells),
                        'bbox': (min(rs), min(cs), max(rs), max(cs))
                    })
    return objects

# ============================================================
# ESTRATEGIA 1: ROTATE_90/180/270 UNIFICADO
# ============================================================

def _rotate90(grid):
    h, w = _dims(grid)
    return [[grid[h-1-c][r] for c in range(h)] for r in range(w)]

def _rotate180(grid):
    return [list(reversed(row)) for row in reversed(grid)]

def _rotate270(grid):
    h, w = _dims(grid)
    return [[grid[c][w-1-r] for c in range(h)] for r in range(w)]

def _learn_rotation(train_pairs):
    for rot_fn, name in [(_rotate90,'rot90'),(_rotate180,'rot180'),(_rotate270,'rot270')]:
        ok = True
        for pair in train_pairs:
            try:
                pred = rot_fn(pair['input'])
                if not _eq(pred, pair['output']): ok = False; break
            except: ok = False; break
        if ok: return name
    return None

def _apply_rotation(grid, rules):
    return {'rot90': _rotate90, 'rot180': _rotate180, 'rot270': _rotate270}[rules](grid)

# ============================================================
# ESTRATEGIA 2: FLIP H/V UNIFICADO
# ============================================================

def _flip_h(grid): return [list(reversed(row)) for row in grid]
def _flip_v(grid): return list(reversed([list(r) for r in grid]))

def _learn_flip(train_pairs):
    for flip_fn, name in [(_flip_h,'flip_h'),(_flip_v,'flip_v')]:
        ok = True
        for pair in train_pairs:
            try:
                pred = flip_fn(pair['input'])
                if not _eq(pred, pair['output']): ok = False; break
            except: ok = False; break
        if ok: return name
    return None

def _apply_flip(grid, rules):
    return _flip_h(grid) if rules == 'flip_h' else _flip_v(grid)

# ============================================================
# ESTRATEGIA 3: COLOR FREQUENCY RECOLOR
# Cada color se mapea al color más frecuente que lo reemplaza
# ============================================================

def _learn_freq_recolor(train_pairs):
    mapping = {}
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        h, w = _dims(inp)
        for r in range(h):
            for c in range(w):
                i_col, o_col = inp[r][c], out[r][c]
                if i_col in mapping and mapping[i_col] != o_col: return None
                mapping[i_col] = o_col
    return mapping if mapping else None

def _apply_freq_recolor(grid, rules):
    return [[rules.get(c, c) for c in row] for row in grid]

# ============================================================
# ESTRATEGIA 4: OBJECT COUNT → OUTPUT SIZE
# El output es 1 celda cuyo valor es el número de objetos
# ============================================================

def _learn_count_objects(train_pairs):
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        ho, wo = _dims(out)
        if ho != 1 or wo != 1: return None
        bg = _bg(inp)
        objs = _extract_objects(inp, bg)
        if out[0][0] != len(objs): return None
    return True

def _apply_count_objects(grid, rules):
    bg = _bg(grid)
    n = len(_extract_objects(grid, bg))
    return [[n]]

# ============================================================
# ESTRATEGIA 5: MARK CORNERS OF OBJECTS
# ============================================================

def _learn_mark_corners(train_pairs):
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        bg = _bg(inp)
        h, w = _dims(inp)
        result = _copy(inp)
        for obj in _extract_objects(inp, bg):
            min_r, min_c, max_r, max_c = obj['bbox']
            corners = {(min_r,min_c),(min_r,max_c),(max_r,min_c),(max_r,max_c)}
            for r, c in corners:
                result[r][c] = obj['color']
        if not _eq(result, out): return None
    return True

def _apply_mark_corners(grid, rules):
    bg = _bg(grid)
    result = _copy(grid)
    for obj in _extract_objects(grid, bg):
        min_r, min_c, max_r, max_c = obj['bbox']
        for r, c in [(min_r,min_c),(min_r,max_c),(max_r,min_c),(max_r,max_c)]:
            result[r][c] = obj['color']
    return result

# ============================================================
# ESTRATEGIA 6: HOLLOW OBJECTS (keep border, fill interior bg)
# ============================================================

def _learn_hollow(train_pairs):
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        bg = _bg(inp)
        h, w = _dims(inp)
        result = _copy(inp)
        for obj in _extract_objects(inp, bg):
            for r, c in obj['cells']:
                neighbors = [(r+dr, c+dc) for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]]
                all_same = all(0<=nr<h and 0<=nc<w and inp[nr][nc]==obj['color']
                               for nr,nc in neighbors)
                if all_same:
                    result[r][c] = bg
        if not _eq(result, out): return None
    return True

def _apply_hollow(grid, rules):
    bg = _bg(grid)
    h, w = _dims(grid)
    result = _copy(grid)
    for obj in _extract_objects(grid, bg):
        for r, c in obj['cells']:
            neighbors = [(r+dr,c+dc) for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]]
            all_same = all(0<=nr<h and 0<=nc<w and grid[nr][nc]==obj['color']
                           for nr,nc in neighbors)
            if all_same: result[r][c] = bg
    return result

# ============================================================
# ESTRATEGIA 7: PAINT BACKGROUND WITH OBJECT COLOR
# ============================================================

def _learn_paint_bg(train_pairs):
    target_color = None
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        bg_in = _bg(inp)
        bg_out = _bg(out)
        if bg_out == bg_in: return None  # No cambio
        objs = _extract_objects(inp, bg_in)
        if not objs: return None
        # El color de fondo del output = algún color de objeto
        obj_colors = {o['color'] for o in objs}
        if bg_out not in obj_colors: return None
        if target_color is None: target_color = bg_out
        elif target_color != bg_out: return None
        h, w = _dims(inp)
        result = [[target_color if inp[r][c] == bg_in else inp[r][c]
                   for c in range(w)] for r in range(h)]
        if not _eq(result, out): return None
    return target_color

def _apply_paint_bg(grid, rules):
    bg = _bg(grid)
    h, w = _dims(grid)
    return [[rules if grid[r][c] == bg else grid[r][c] for c in range(w)] for r in range(h)]

# ============================================================
# ESTRATEGIA 8: EXTRACT OBJECT AT POSITION (top/bottom/left/right)
# ============================================================

def _learn_extract_positioned(train_pairs):
    for position in ['topmost','bottommost','leftmost','rightmost','smallest']:
        ok = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            bg = _bg(inp)
            objs = _extract_objects(inp, bg)
            if not objs: ok = False; break
            
            if position == 'topmost':
                obj = min(objs, key=lambda o: o['bbox'][0])
            elif position == 'bottommost':
                obj = max(objs, key=lambda o: o['bbox'][2])
            elif position == 'leftmost':
                obj = min(objs, key=lambda o: o['bbox'][1])
            elif position == 'rightmost':
                obj = max(objs, key=lambda o: o['bbox'][3])
            elif position == 'smallest':
                obj = min(objs, key=lambda o: o['size'])
            
            min_r, min_c, max_r, max_c = obj['bbox']
            h_obj = max_r - min_r + 1
            w_obj = max_c - min_c + 1
            extracted = [[bg]*w_obj for _ in range(h_obj)]
            for r, c in obj['cells']:
                extracted[r-min_r][c-min_c] = obj['color']
            
            if not _eq(extracted, out): ok = False; break
        
        if ok: return position
    return None

def _apply_extract_positioned(grid, rules):
    bg = _bg(grid)
    objs = _extract_objects(grid, bg)
    if not objs: return [[0]]
    
    if rules == 'topmost':    obj = min(objs, key=lambda o: o['bbox'][0])
    elif rules == 'bottommost': obj = max(objs, key=lambda o: o['bbox'][2])
    elif rules == 'leftmost':  obj = min(objs, key=lambda o: o['bbox'][1])
    elif rules == 'rightmost': obj = max(objs, key=lambda o: o['bbox'][3])
    elif rules == 'smallest':  obj = min(objs, key=lambda o: o['size'])
    else: return [[0]]
    
    min_r, min_c, max_r, max_c = obj['bbox']
    h_obj = max_r - min_r + 1
    w_obj = max_c - min_c + 1
    result = [[bg]*w_obj for _ in range(h_obj)]
    for r, c in obj['cells']:
        result[r-min_r][c-min_c] = obj['color']
    return result

# ============================================================
# ESTRATEGIA 9: FILL HOLES IN OBJECTS
# ============================================================

def _learn_fill_holes(train_pairs):
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        bg = _bg(inp)
        h, w = _dims(inp)
        # Find enclosed background regions (holes)
        result = _copy(inp)
        for r in range(h):
            for c in range(w):
                if inp[r][c] == bg:
                    # BFS to check if this bg region is enclosed
                    visited = set()
                    stack = [(r, c)]
                    cells = []
                    touches_edge = False
                    while stack:
                        cr, cc = stack.pop()
                        if (cr, cc) in visited: continue
                        if cr < 0 or cc < 0 or cr >= h or cc >= w:
                            touches_edge = True; continue
                        visited.add((cr, cc))
                        if inp[cr][cc] != bg: continue
                        cells.append((cr, cc))
                        stack.extend([(cr+1,cc),(cr-1,cc),(cr,cc+1),(cr,cc-1)])
                    
                    if not touches_edge and cells:
                        # Find surrounding color
                        surround = set()
                        for cr, cc in cells:
                            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                                nr, nc = cr+dr, cc+dc
                                if 0<=nr<h and 0<=nc<w and inp[nr][nc] != bg:
                                    surround.add(inp[nr][nc])
                        if len(surround) == 1:
                            fill_color = list(surround)[0]
                            for cr, cc in cells:
                                result[cr][cc] = fill_color
        
        if not _eq(result, out): return None
    return True

def _apply_fill_holes(grid, rules):
    bg = _bg(grid)
    h, w = _dims(grid)
    result = _copy(grid)
    visited_global = set()
    
    for r in range(h):
        for c in range(w):
            if grid[r][c] == bg and (r, c) not in visited_global:
                stack = [(r, c)]
                cells = []
                touches_edge = False
                visited = set()
                while stack:
                    cr, cc = stack.pop()
                    if (cr, cc) in visited: continue
                    if cr < 0 or cc < 0 or cr >= h or cc >= w:
                        touches_edge = True; continue
                    visited.add((cr, cc))
                    if grid[cr][cc] != bg: continue
                    cells.append((cr, cc))
                    stack.extend([(cr+1,cc),(cr-1,cc),(cr,cc+1),(cr,cc-1)])
                
                visited_global |= visited
                if not touches_edge and cells:
                    surround = set()
                    for cr, cc in cells:
                        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                            nr, nc = cr+dr, cc+dc
                            if 0<=nr<h and 0<=nc<w and grid[nr][nc] != bg:
                                surround.add(grid[nr][nc])
                    if len(surround) == 1:
                        fill_color = list(surround)[0]
                        for cr, cc in cells:
                            result[cr][cc] = fill_color
    return result

# ============================================================
# ESTRATEGIA 10: DIAGONAL MIRROR (transpose variants)
# ============================================================

def _transpose(g):
    h, w = _dims(g)
    return [[g[r][c] for r in range(h)] for c in range(w)]

def _anti_transpose(g):
    h, w = _dims(g)
    return [[g[h-1-c][w-1-r] for r in range(h)] for c in range(w)]

def _learn_transpose_variant(train_pairs):
    for fn, name in [(_transpose,'transpose'),(_anti_transpose,'anti_transpose')]:
        ok = True
        for pair in train_pairs:
            try:
                pred = fn(pair['input'])
                if not _eq(pred, pair['output']): ok = False; break
            except: ok = False; break
        if ok: return name
    return None

def _apply_transpose_variant(grid, rules):
    return _transpose(grid) if rules == 'transpose' else _anti_transpose(grid)

# ============================================================
# ESTRATEGIA 11: CROP TO SINGLE OBJECT
# ============================================================

def _learn_crop_single_object(train_pairs):
    for pair in train_pairs:
        inp, out = pair['input'], pair['output']
        bg = _bg(inp)
        objs = _extract_objects(inp, bg)
        if len(objs) != 1: return None
        obj = objs[0]
        min_r, min_c, max_r, max_c = obj['bbox']
        h_obj = max_r - min_r + 1
        w_obj = max_c - min_c + 1
        ho, wo = _dims(out)
        if h_obj != ho or w_obj != wo: return None
        extracted = [[bg]*w_obj for _ in range(h_obj)]
        for r, c in obj['cells']:
            extracted[r-min_r][c-min_c] = obj['color']
        if not _eq(extracted, out): return None
    return True

def _apply_crop_single_object(grid, rules):
    bg = _bg(grid)
    objs = _extract_objects(grid, bg)
    if not objs: return [[0]]
    obj = max(objs, key=lambda o: o['size'])
    min_r, min_c, max_r, max_c = obj['bbox']
    h_obj = max_r - min_r + 1
    w_obj = max_c - min_c + 1
    result = [[bg]*w_obj for _ in range(h_obj)]
    for r, c in obj['cells']:
        result[r-min_r][c-min_c] = obj['color']
    return result

# ============================================================
# ESTRATEGIA 12: UPSCALE BY PATTERN (cada pixel → NxN del mismo color)
# ============================================================

def _learn_upscale_uniform(train_pairs):
    for scale in [2, 3, 4, 5]:
        ok = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            hi, wi = _dims(inp)
            ho, wo = _dims(out)
            if ho != hi*scale or wo != wi*scale: ok = False; break
            for r in range(hi):
                for c in range(wi):
                    for dr in range(scale):
                        for dc in range(scale):
                            if out[r*scale+dr][c*scale+dc] != inp[r][c]:
                                ok = False; break
                        if not ok: break
                if not ok: break
            if not ok: break
        if ok: return scale
    return None

def _apply_upscale_uniform(grid, rules):
    scale = rules
    h, w = _dims(grid)
    result = []
    for r in range(h):
        new_row = []
        for c in range(w):
            new_row.extend([grid[r][c]] * scale)
        for _ in range(scale):
            result.append(list(new_row))
    return result

# ============================================================
# ESTRATEGIA 13: DOWNSCALE (opposite of upscale)
# ============================================================

def _learn_downscale(train_pairs):
    for scale in [2, 3, 4, 5]:
        ok = True
        for pair in train_pairs:
            inp, out = pair['input'], pair['output']
            hi, wi = _dims(inp)
            ho, wo = _dims(out)
            if hi != ho*scale or wi != wo*scale: ok = False; break
            for r in range(ho):
                for c in range(wo):
                    # All cells in the scale block must be the same
                    block = {inp[r*scale+dr][c*scale+dc]
                             for dr in range(scale) for dc in range(scale)}
                    if len(block) > 1: ok = False; break
                    if out[r][c] != inp[r*scale][c*scale]: ok = False; break
                if not ok: break
            if not ok: break
        if ok: return scale
    return None

def _apply_downscale(grid, rules):
    scale = rules
    h, w = _dims(grid)
    ho, wo = h//scale, w//scale
    return [[grid[r*scale][c*scale] for c in range(wo)] for r in range(ho)]

# ============================================================
# REGISTRY
# ============================================================

STRATEGIES_V2 = [
    ("rotation_v2",         _learn_rotation,           _apply_rotation,           0.98),
    ("flip_v2",             _learn_flip,               _apply_flip,               0.98),
    ("freq_recolor",        _learn_freq_recolor,       _apply_freq_recolor,       0.95),
    ("fill_holes",          _learn_fill_holes,         _apply_fill_holes,         0.93),
    ("hollow_objects",      _learn_hollow,             _apply_hollow,             0.90),
    ("upscale_uniform",     _learn_upscale_uniform,    _apply_upscale_uniform,    0.97),
    ("downscale",           _learn_downscale,          _apply_downscale,          0.97),
    ("transpose_v2",        _learn_transpose_variant,  _apply_transpose_variant,  0.98),
    ("extract_positioned",  _learn_extract_positioned, _apply_extract_positioned, 0.90),
    ("crop_single_object",  _learn_crop_single_object, _apply_crop_single_object, 0.88),
    ("paint_bg",            _learn_paint_bg,           _apply_paint_bg,           0.85),
    ("mark_corners",        _learn_mark_corners,       _apply_mark_corners,       0.88),
    ("count_objects",       _learn_count_objects,      _apply_count_objects,      0.85),
]


def rule_learner_v2_solve(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Versión extendida con 13 estrategias adicionales.
    Primero corre v1 (original), si falla, prueba v2.
    """
    train_pairs = task.get('train', [])
    test_pairs  = task.get('test', [])
    if not train_pairs or not test_pairs: return None

    safe_train = []
    for pair in train_pairs:
        inp = _raw(pair.get('input'))
        out = _raw(pair.get('output'))
        if inp is None or out is None: return None
        safe_train.append({'input': inp, 'output': out})

    for strategy_name, learn_fn, apply_fn, confidence in STRATEGIES_V2:
        try:
            rules = learn_fn(safe_train)
            if rules is None: continue
            if not _validate_all(apply_fn, rules, safe_train): continue

            test_predictions = []
            train_predictions = []
            for pair in safe_train:
                train_predictions.append(apply_fn(pair['input'], rules))
            for pair in test_pairs:
                inp = _raw(pair.get('input'))
                if inp is None: return None
                pred = apply_fn(inp, rules)
                if pred is None: return None
                test_predictions.append(pred)

            return {
                'train_predictions': train_predictions,
                'test_predictions': test_predictions,
                'strategy': strategy_name,
                'train_score': 1.0,
                'confidence': confidence,
                'tier': 1,
                'is_safe': True,
            }
        except Exception:
            continue

    return None
