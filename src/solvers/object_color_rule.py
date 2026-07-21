"""
OBJECT COLOR RULE SOLVER
Aprende y aplica reglas de color basadas en:
1. Color permutation simple (bijección de colores)
2. Count-neighbor rule (color depende de vecinos del mismo color)
3. Majority neighbor rule (color → color del vecino mayoritario)
4. Object-level recolor (objetos completos cambian de color por tamaño/posición)
5. Color context rule (color + contexto → nuevo color)
Validación estricta en train antes de aplicar en test.
"""
from typing import Dict, Any, Optional, List, Tuple
from collections import Counter, defaultdict

Grid = List[List[int]]

# ============================================================
# UTILS
# ============================================================

def _dims(g): 
    return len(g), (len(g[0]) if g else 0)

def _copy(g): 
    return [list(r) for r in g]

def _raw(g):
    if g is None: return None
    if hasattr(g, 'grid'): g = g.grid
    if hasattr(g, 'tolist'): g = g.tolist()
    return g

def _bg(g):
    flat = [c for row in g for c in row]
    return Counter(flat).most_common(1)[0][0] if flat else 0

def _grids_eq(a, b):
    if len(a) != len(b): return False
    return all(a[i][j] == b[i][j] 
               for i in range(len(a)) 
               for j in range(len(a[0])))

def _neighbors_4(g, r, c):
    h, w = _dims(g)
    return [g[r+dr][c+dc] 
            for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]
            if 0<=r+dr<h and 0<=c+dc<w]

def _neighbors_8(g, r, c):
    h, w = _dims(g)
    return [g[r+dr][c+dc] 
            for dr in [-1,0,1] for dc in [-1,0,1]
            if (dr,dc) != (0,0) and 0<=r+dr<h and 0<=c+dc<w]

def _count_same_4(g, r, c):
    return sum(1 for v in _neighbors_4(g,r,c) if v == g[r][c])

def _extract_objects_4(grid, bg):
    h, w = _dims(grid)
    visited = [[False]*w for _ in range(h)]
    objects = []
    for r in range(h):
        for c in range(w):
            if grid[r][c] != bg and not visited[r][c]:
                color = grid[r][c]
                cells, stack = [], [(r,c)]
                while stack:
                    cr,cc = stack.pop()
                    if not(0<=cr<h and 0<=cc<w) or visited[cr][cc]: continue
                    if grid[cr][cc] != color: continue
                    visited[cr][cc] = True
                    cells.append((cr,cc))
                    stack.extend([(cr+1,cc),(cr-1,cc),(cr,cc+1),(cr,cc-1)])
                if cells:
                    rs = [x[0] for x in cells]
                    cs = [x[1] for x in cells]
                    objects.append({
                        'color':color,'cells':cells,'size':len(cells),
                        'bbox':(min(rs),min(cs),max(rs),max(cs))
                    })
    return objects

def _validate_all(apply_fn, rules, train_pairs):
    for pair in train_pairs:
        try:
            pred = apply_fn(pair['input'], rules)
            if pred is None or not _grids_eq(pred, pair['output']): 
                return False
        except: 
            return False
    return True

# ============================================================
# RULE 1: SIMPLE COLOR PERMUTATION
# ============================================================

def _learn_color_perm(train):
    mapping = {}
    for pair in train:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        h, w = _dims(inp)
        for r in range(h):
            for c in range(w):
                ic, oc = inp[r][c], out[r][c]
                if ic in mapping and mapping[ic] != oc: return None
                mapping[ic] = oc
    return mapping if mapping else None

def _apply_color_perm(grid, rules):
    return [[rules.get(c, c) for c in row] for row in grid]

# ============================================================
# RULE 2: COUNT-SAME-NEIGHBORS → COLOR
# ============================================================

def _learn_count_neighbor(train):
    rule = {}
    for pair in train:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        h, w = _dims(inp)
        for r in range(h):
            for c in range(w):
                ic, oc = inp[r][c], out[r][c]
                cnt = _count_same_4(inp, r, c)
                key = (ic, cnt)
                if key in rule and rule[key] != oc: return None
                rule[key] = oc
    return rule if rule else None

def _apply_count_neighbor(grid, rules):
    h, w = _dims(grid)
    result = _copy(grid)
    for r in range(h):
        for c in range(w):
            key = (grid[r][c], _count_same_4(grid, r, c))
            if key in rules:
                result[r][c] = rules[key]
    return result

# ============================================================
# RULE 3: MAJORITY NEIGHBOR → RECOLOR
# ============================================================

def _learn_majority_neighbor(train):
    """Cada celda se convierte al color más frecuente en sus vecinos."""
    for pair in train:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        h, w = _dims(inp)
        result = _copy(inp)
        for r in range(h):
            for c in range(w):
                ns = _neighbors_4(inp, r, c)
                if not ns: continue
                cnt = Counter(ns)
                majority = cnt.most_common(1)[0][0]
                if cnt.most_common(1)[0][1] > len(ns)//2:
                    result[r][c] = majority
        if not _grids_eq(result, out): return None
    return True

def _apply_majority_neighbor(grid, rules):
    h, w = _dims(grid)
    result = _copy(grid)
    for r in range(h):
        for c in range(w):
            ns = _neighbors_4(grid, r, c)
            if not ns: continue
            cnt = Counter(ns)
            majority = cnt.most_common(1)[0][0]
            if cnt.most_common(1)[0][1] > len(ns)//2:
                result[r][c] = majority
    return result

# ============================================================
# RULE 4: OBJECT SIZE → COLOR
# ============================================================

def _learn_obj_size_color(train):
    rule = {}
    for pair in train:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        bg = _bg(inp)
        for obj in _extract_objects_4(inp, bg):
            out_colors = {out[r][c] for r,c in obj['cells']}
            if len(out_colors) != 1: return None
            oc = list(out_colors)[0]
            if obj['size'] in rule and rule[obj['size']] != oc: return None
            rule[obj['size']] = oc
    return rule if rule else None

def _apply_obj_size_color(grid, rules):
    bg = _bg(grid)
    result = _copy(grid)
    for obj in _extract_objects_4(grid, bg):
        if obj['size'] in rules:
            for r,c in obj['cells']:
                result[r][c] = rules[obj['size']]
    return result

# ============================================================
# RULE 5: OBJECT COLOR → NEW COLOR (flood fill recolor)
# ============================================================

def _learn_obj_color_remap(train):
    rule = {}
    for pair in train:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        bg = _bg(inp)
        for obj in _extract_objects_4(inp, bg):
            out_colors = {out[r][c] for r,c in obj['cells']}
            if len(out_colors) != 1: return None
            oc = list(out_colors)[0]
            ic = obj['color']
            if ic in rule and rule[ic] != oc: return None
            rule[ic] = oc
    return rule if rule else None

def _apply_obj_color_remap(grid, rules):
    bg = _bg(grid)
    result = _copy(grid)
    for obj in _extract_objects_4(grid, bg):
        if obj['color'] in rules:
            for r,c in obj['cells']:
                result[r][c] = rules[obj['color']]
    return result

# ============================================================
# RULE 6: NEIGHBOR COLOR CONTEXT RULE
# (color, has_neighbor_X) → new_color
# ============================================================

def _learn_context_rule(train):
    rule = {}
    bg_global = None
    for pair in train:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        bg = _bg(inp)
        if bg_global is None: bg_global = bg
        h, w = _dims(inp)
        for r in range(h):
            for c in range(w):
                ic, oc = inp[r][c], out[r][c]
                ns = set(_neighbors_4(inp, r, c))
                has_bg  = bg in ns
                has_nonbg = any(v != bg for v in ns)
                is_edge = (r==0 or c==0 or r==h-1 or c==w-1)
                n_same  = _count_same_4(inp, r, c)
                key = (ic, has_bg, has_nonbg, is_edge, n_same)
                if key in rule and rule[key] != oc: return None
                rule[key] = oc
    if not rule or len(rule) > 20: return None  # Too complex = overfit
    return (rule, bg_global)

def _apply_context_rule(grid, rules):
    rule, bg = rules
    h, w = _dims(grid)
    result = _copy(grid)
    for r in range(h):
        for c in range(w):
            ic = grid[r][c]
            ns = set(_neighbors_4(grid, r, c))
            has_bg    = bg in ns
            has_nonbg = any(v != bg for v in ns)
            is_edge   = (r==0 or c==0 or r==h-1 or c==w-1)
            n_same    = _count_same_4(grid, r, c)
            key = (ic, has_bg, has_nonbg, is_edge, n_same)
            if key in rule:
                result[r][c] = rule[key]
    return result

# ============================================================
# RULE 7: ROW/COL UNIQUE COLOR → MARK INTERSECTION
# ============================================================

def _learn_intersection_mark(train):
    """Si cada fila y col tiene un color único, marcar intersecciones."""
    for pair in train:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        h, w = _dims(inp)
        bg = _bg(inp)
        
        # Check: each row has one non-bg color
        row_color = {}
        col_color = {}
        valid = True
        
        for r in range(h):
            non_bg = [inp[r][c] for c in range(w) if inp[r][c] != bg]
            if not non_bg: continue
            if len(set(non_bg)) > 1: valid = False; break
            row_color[r] = non_bg[0]
        
        if not valid: return None
        
        for c in range(w):
            non_bg = [inp[r][c] for r in range(h) if inp[r][c] != bg]
            if not non_bg: continue
            if len(set(non_bg)) > 1: valid = False; break
            col_color[c] = non_bg[0]
        
        if not valid: return None
        if not row_color or not col_color: return None
        
        # Check output: intersection pixels marked
        result = _copy(inp)
        for r, rc in row_color.items():
            for c, cc in col_color.items():
                # What color at intersection?
                result[r][c] = out[r][c]
        
        if not _grids_eq(result, out): return None
    
    # Learn the intersection color rule
    return True

def _apply_intersection_mark(grid, rules):
    h, w = _dims(grid)
    bg = _bg(grid)
    row_color, col_color = {}, {}
    
    for r in range(h):
        non_bg = [grid[r][c] for c in range(w) if grid[r][c] != bg]
        if non_bg and len(set(non_bg)) == 1:
            row_color[r] = non_bg[0]
    
    for c in range(w):
        non_bg = [grid[r][c] for r in range(h) if grid[r][c] != bg]
        if non_bg and len(set(non_bg)) == 1:
            col_color[c] = non_bg[0]
    
    result = _copy(grid)
    for r, rc in row_color.items():
        for c, cc in col_color.items():
            # Use non-bg color (rc or cc, or mix)
            result[r][c] = rc  # Simple: use row color
    
    return result

# ============================================================
# RULE 8: BORDER PIXELS → FILL COLOR
# ============================================================

def _learn_border_fill(train):
    """Rellenar el interior con el color del borde."""
    for pair in train:
        inp, out = pair['input'], pair['output']
        if _dims(inp) != _dims(out): return None
        h, w = _dims(inp)
        
        # Get border color
        border = ([inp[0][c] for c in range(w)] + 
                  [inp[h-1][c] for c in range(w)] +
                  [inp[r][0] for r in range(h)] + 
                  [inp[r][w-1] for r in range(h)])
        bc = Counter(border).most_common(1)[0][0]
        
        # Build expected result
        result = [[bc]*w for _ in range(h)]
        if not _grids_eq(result, out): return None
    
    return True

def _apply_border_fill(grid, rules):
    h, w = _dims(grid)
    border = ([grid[0][c] for c in range(w)] + 
              [grid[h-1][c] for c in range(w)] +
              [grid[r][0] for r in range(h)] + 
              [grid[r][w-1] for r in range(h)])
    bc = Counter(border).most_common(1)[0][0]
    return [[bc]*w for _ in range(h)]

# ============================================================
# TASK-LEVEL SOLVER
# ============================================================

RULES = [
    ("color_perm",          _learn_color_perm,          _apply_color_perm),
    ("obj_color_remap",     _learn_obj_color_remap,     _apply_obj_color_remap),
    ("obj_size_color",      _learn_obj_size_color,      _apply_obj_size_color),
    ("count_neighbor",      _learn_count_neighbor,      _apply_count_neighbor),
    ("context_rule",        _learn_context_rule,        _apply_context_rule),
    ("majority_neighbor",   _learn_majority_neighbor,   _apply_majority_neighbor),
    ("border_fill",         _learn_border_fill,         _apply_border_fill),
    ("intersection_mark",   _learn_intersection_mark,   _apply_intersection_mark),
]

def solve_object_color_rule_task(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Aprende regla de color desde train, valida, aplica en test.
    Retorna dict con test_predictions si tiene éxito.
    """
    train = task.get('train', [])
    test  = task.get('test',  [])
    if not train or not test: return None

    safe_train = []
    for pair in train:
        inp = _raw(pair.get('input'))
        out = _raw(pair.get('output'))
        if inp is None or out is None: return None
        # Same shape requirement for most rules
        safe_train.append({'input': inp, 'output': out})

    for rule_name, learn_fn, apply_fn in RULES:
        try:
            rules = learn_fn(safe_train)
            if rules is None: continue
            if not _validate_all(apply_fn, rules, safe_train): continue

            preds = []
            train_predictions = []
            for pair in safe_train:
                train_predictions.append(apply_fn(pair['input'], rules))
            for pair in test:
                inp = _raw(pair.get('input'))
                if inp is None: return None
                pred = apply_fn(inp, rules)
                if pred is None: return None
                preds.append(pred)

            return {
                'train_predictions': train_predictions,
                'test_predictions': preds,
                'strategy': rule_name,
                'train_score': 1.0,
                'confidence': 0.90,
                'is_safe': True,
            }
        except Exception:
            continue

    return None
