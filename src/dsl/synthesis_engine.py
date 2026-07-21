"""
Program Synthesis Engine v1.0
==============================
A richer, faster program synthesis system for ARC tasks.

Approach: Type-directed bottom-up enumerative search
- Define typed primitives (Grid→Grid, Grid→Objects, Objects→Object, etc.)
- Enumerate programs up to a given depth
- Prune by: type compatibility, output shape, observational equivalence
- Validate on all train pairs

Key improvements over existing DSL:
1. Parameterized operations (for each color c, try keep_color(c))
2. Object-level operations (extract, select, transform, recompose)
3. Multi-step pipelines (extract → filter → transform → recompose)
4. Smart pruning based on input/output analysis
"""

from typing import Optional, List, Dict, Tuple, Any, Callable, Set
from collections import Counter, defaultdict, deque
import time

Grid = List[List[int]]

# ================================================================
# UTILITY FUNCTIONS
# ================================================================

def _eq(a: Grid, b: Grid) -> bool:
    if a is None or b is None: return False
    if len(a) != len(b): return False
    return all(list(ra) == list(rb) for ra, rb in zip(a, b))

def _bg(grid: Grid) -> int:
    return Counter(c for row in grid for c in row).most_common(1)[0][0]

def _colors(grid: Grid) -> Set[int]:
    return set(c for row in grid for c in row)

def _nonbg_colors(grid: Grid) -> Set[int]:
    bg = _bg(grid)
    return _colors(grid) - {bg}

def _copy(g: Grid) -> Grid:
    return [row[:] for row in g]

def _dims(g: Grid) -> Tuple[int, int]:
    return (len(g), len(g[0]) if g else 0)


# ================================================================
# OBJECT TYPE
# ================================================================

class Obj:
    __slots__ = ['pixels', 'color', 'colors', 'pos', 'size', 'area', 'grid', 'bbox']
    
    def __init__(self, pixels, grid_h, grid_w, bg=0):
        self.pixels = pixels  # list of (r, c, val)
        self.colors = set(v for _, _, v in pixels)
        self.color = Counter(v for _, _, v in pixels).most_common(1)[0][0]
        self.area = len(pixels)
        
        min_r = min(r for r, _, _ in pixels)
        min_c = min(c for _, c, _ in pixels)
        max_r = max(r for r, _, _ in pixels)
        max_c = max(c for _, c, _ in pixels)
        self.pos = (min_r, min_c)
        self.bbox = (min_r, min_c, max_r, max_c)
        h = max_r - min_r + 1
        w = max_c - min_c + 1
        self.size = (h, w)
        
        self.grid = [[bg] * w for _ in range(h)]
        for r, c, v in pixels:
            self.grid[r - min_r][c - min_c] = v


# ================================================================
# PRIMITIVE OPERATIONS: Grid → Grid
# ================================================================

def p_rot90(g): 
    h, w = len(g), len(g[0])
    return [[g[h-1-c][r] for c in range(h)] for r in range(w)]

def p_rot180(g): 
    return [row[::-1] for row in g[::-1]]

def p_rot270(g): 
    h, w = len(g), len(g[0])
    return [[g[c][w-1-r] for c in range(h)] for r in range(w)]

def p_fliph(g): 
    return [row[::-1] for row in g]

def p_flipv(g): 
    return g[::-1]

def p_transpose(g):
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]

def p_crop(g):
    bg = _bg(g)
    rows, cols = len(g), len(g[0])
    r1, r2, c1, c2 = rows, -1, cols, -1
    for r in range(rows):
        for c in range(cols):
            if g[r][c] != bg:
                r1, r2 = min(r1, r), max(r2, r)
                c1, c2 = min(c1, c), max(c2, c)
    if r2 < 0: return g
    return [g[r][c1:c2+1] for r in range(r1, r2+1)]

def p_gravity_down(g):
    bg = _bg(g)
    rows, cols = len(g), len(g[0])
    result = [[bg]*cols for _ in range(rows)]
    for c in range(cols):
        non_bg = [g[r][c] for r in range(rows) if g[r][c] != bg]
        for i, v in enumerate(reversed(non_bg)):
            result[rows-1-i][c] = v
    return result

def p_gravity_up(g):
    bg = _bg(g)
    rows, cols = len(g), len(g[0])
    result = [[bg]*cols for _ in range(rows)]
    for c in range(cols):
        non_bg = [g[r][c] for r in range(rows) if g[r][c] != bg]
        for i, v in enumerate(non_bg):
            result[i][c] = v
    return result

def p_gravity_left(g):
    bg = _bg(g)
    rows, cols = len(g), len(g[0])
    result = [[bg]*cols for _ in range(rows)]
    for r in range(rows):
        non_bg = [g[r][c] for c in range(cols) if g[r][c] != bg]
        for i, v in enumerate(non_bg):
            result[r][i] = v
    return result

def p_gravity_right(g):
    bg = _bg(g)
    rows, cols = len(g), len(g[0])
    result = [[bg]*cols for _ in range(rows)]
    for r in range(rows):
        non_bg = [g[r][c] for c in range(cols) if g[r][c] != bg]
        for i, v in enumerate(reversed(non_bg)):
            result[r][cols-1-i] = v
    return result

def p_fill_enclosed(g):
    """Fill all enclosed bg regions with the surrounding color."""
    bg = _bg(g)
    rows, cols = len(g), len(g[0])
    
    reachable = [[False]*cols for _ in range(rows)]
    queue = deque()
    for r in range(rows):
        for c in range(cols):
            if (r == 0 or r == rows-1 or c == 0 or c == cols-1) and g[r][c] == bg:
                reachable[r][c] = True
                queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and not reachable[nr][nc] and g[nr][nc] == bg:
                reachable[nr][nc] = True
                queue.append((nr, nc))
    
    result = _copy(g)
    visited = [[False]*cols for _ in range(rows)]
    
    for r in range(rows):
        for c in range(cols):
            if g[r][c] == bg and not reachable[r][c] and not visited[r][c]:
                # BFS to find region and surrounding colors
                region = []
                surround = Counter()
                q = deque([(r, c)])
                visited[r][c] = True
                while q:
                    cr, cc = q.popleft()
                    region.append((cr, cc))
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = cr+dr, cc+dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if not visited[nr][nc] and g[nr][nc] == bg and not reachable[nr][nc]:
                                visited[nr][nc] = True
                                q.append((nr, nc))
                            elif g[nr][nc] != bg:
                                surround[g[nr][nc]] += 1
                
                if surround:
                    fc = surround.most_common(1)[0][0]
                    for cr, cc in region:
                        result[cr][cc] = fc
    
    return result

def p_sym_h(g):
    """Complete horizontal symmetry (fill bg with mirror)."""
    bg = _bg(g)
    result = _copy(g)
    rows, cols = len(g), len(g[0])
    for r in range(rows):
        for c in range(cols):
            mc = cols - 1 - c
            if result[r][c] == bg and result[r][mc] != bg:
                result[r][c] = result[r][mc]
            elif result[r][mc] == bg and result[r][c] != bg:
                result[r][mc] = result[r][c]
    return result

def p_sym_v(g):
    """Complete vertical symmetry."""
    bg = _bg(g)
    result = _copy(g)
    rows, cols = len(g), len(g[0])
    for r in range(rows):
        mr = rows - 1 - r
        for c in range(cols):
            if result[r][c] == bg and result[mr][c] != bg:
                result[r][c] = result[mr][c]
            elif result[mr][c] == bg and result[r][c] != bg:
                result[mr][c] = result[r][c]
    return result

def p_sym_4(g):
    """Complete 4-fold symmetry."""
    return p_sym_h(p_sym_v(g))

def p_nonzero_mask(g):
    """Replace all non-zero with 1."""
    return [[1 if c != 0 else 0 for c in row] for row in g]


# ================================================================
# PARAMETERIZED OPERATIONS
# ================================================================

def make_keep_color(color):
    """Keep only pixels of given color, rest becomes bg."""
    def fn(g):
        bg = _bg(g)
        return [[c if c == color else bg for c in row] for row in g]
    fn.__name__ = f"keep_color_{color}"
    return fn

def make_remove_color(color):
    """Remove pixels of given color (replace with bg)."""
    def fn(g):
        bg = _bg(g)
        return [[bg if c == color else c for c in row] for row in g]
    fn.__name__ = f"remove_color_{color}"
    return fn

def make_recolor(from_c, to_c):
    """Replace one color with another."""
    def fn(g):
        return [[to_c if c == from_c else c for c in row] for row in g]
    fn.__name__ = f"recolor_{from_c}_to_{to_c}"
    return fn

def make_scale(factor):
    """Scale grid by integer factor."""
    def fn(g):
        result = []
        for row in g:
            new_row = []
            for c in row:
                new_row.extend([c] * factor)
            for _ in range(factor):
                result.append(new_row[:])
        return result
    fn.__name__ = f"scale_{factor}x"
    return fn

def make_tile(th, tw):
    """Tile grid th×tw times."""
    def fn(g):
        h, w = len(g), len(g[0])
        return [[g[r % h][c % w] for c in range(w * tw)] for r in range(h * th)]
    fn.__name__ = f"tile_{th}x{tw}"
    return fn

def make_downscale(factor, method='majority'):
    """Downscale by factor using given method."""
    def fn(g):
        h, w = len(g), len(g[0])
        oh, ow = h // factor, w // factor
        if oh == 0 or ow == 0: return g
        result = []
        bg = _bg(g)
        for r in range(oh):
            row = []
            for c in range(ow):
                cells = []
                for dr in range(factor):
                    for dc in range(factor):
                        rr, cc = r*factor+dr, c*factor+dc
                        if rr < h and cc < w:
                            cells.append(g[rr][cc])
                if method == 'majority':
                    row.append(Counter(cells).most_common(1)[0][0])
                elif method == 'nonbg':
                    nonbg = [x for x in cells if x != bg]
                    row.append(Counter(nonbg).most_common(1)[0][0] if nonbg else bg)
                else:
                    row.append(cells[0])
                row_out = row
            result.append(row_out)
        return result
    fn.__name__ = f"downscale_{factor}x_{method}"
    return fn


# ================================================================
# OBJECT EXTRACTION
# ================================================================

def extract_objects(g, bg=None, connectivity=4):
    """Extract connected components as Obj instances."""
    if bg is None: bg = _bg(g)
    rows, cols = len(g), len(g[0])
    visited = [[False]*cols for _ in range(rows)]
    objects = []
    
    deltas = [(-1,0),(1,0),(0,-1),(0,1)] if connectivity == 4 else \
             [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    
    for r in range(rows):
        for c in range(cols):
            if visited[r][c] or g[r][c] == bg:
                continue
            queue = deque([(r, c)])
            visited[r][c] = True
            pixels = []
            while queue:
                cr, cc = queue.popleft()
                pixels.append((cr, cc, g[cr][cc]))
                for dr, dc in deltas:
                    nr, nc = cr+dr, cc+dc
                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and g[nr][nc] != bg:
                        visited[nr][nc] = True
                        queue.append((nr, nc))
            
            objects.append(Obj(pixels, rows, cols, bg))
    
    return objects

def extract_mono_objects(g, bg=None, connectivity=4):
    """Extract connected components of SAME color."""
    if bg is None: bg = _bg(g)
    rows, cols = len(g), len(g[0])
    visited = [[False]*cols for _ in range(rows)]
    objects = []
    
    deltas = [(-1,0),(1,0),(0,-1),(0,1)] if connectivity == 4 else \
             [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    
    for r in range(rows):
        for c in range(cols):
            if visited[r][c] or g[r][c] == bg:
                continue
            color = g[r][c]
            queue = deque([(r, c)])
            visited[r][c] = True
            pixels = []
            while queue:
                cr, cc = queue.popleft()
                pixels.append((cr, cc, g[cr][cc]))
                for dr, dc in deltas:
                    nr, nc = cr+dr, cc+dc
                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and g[nr][nc] == color:
                        visited[nr][nc] = True
                        queue.append((nr, nc))
            
            objects.append(Obj(pixels, rows, cols, bg))
    
    return objects


# ================================================================
# OBJECT SELECTION
# ================================================================

def select_largest(objs): 
    return max(objs, key=lambda o: o.area) if objs else None

def select_smallest(objs): 
    return min(objs, key=lambda o: o.area) if objs else None

def select_unique_color(objs):
    colors = Counter(o.color for o in objs)
    for o in objs:
        if colors[o.color] == 1:
            return o
    return None

def select_most_common_color(objs):
    colors = Counter(o.color for o in objs)
    target = colors.most_common(1)[0][0]
    for o in objs:
        if o.color == target:
            return o
    return None

def select_by_color(objs, color):
    for o in objs:
        if o.color == color:
            return o
    return None


# ================================================================
# OBJECT → GRID
# ================================================================

def obj_to_grid(obj):
    """Render object as cropped grid."""
    return obj.grid

def obj_to_full_grid(obj, h, w, bg=0):
    """Render object on full-size canvas."""
    result = [[bg]*w for _ in range(h)]
    for r, c, v in obj.pixels:
        if 0 <= r < h and 0 <= c < w:
            result[r][c] = v
    return result


# ================================================================
# GRID PANEL OPERATIONS
# ================================================================

def split_panels(g):
    """Split grid by separator lines into panels."""
    bg = _bg(g)
    rows, cols = len(g), len(g[0])
    
    # Find separator color (forms full rows or cols)
    for sep_color in range(10):
        sep_rows = [r for r in range(rows) if all(g[r][c] == sep_color for c in range(cols))]
        sep_cols = [c for c in range(cols) if all(g[r][c] == sep_color for r in range(rows))]
        
        if not sep_rows and not sep_cols:
            continue
        
        row_ranges = []
        prev = 0
        for sr in sep_rows:
            if sr > prev: row_ranges.append((prev, sr))
            prev = sr + 1
        if prev < rows: row_ranges.append((prev, rows))
        
        col_ranges = []
        prev = 0
        for sc in sep_cols:
            if sc > prev: col_ranges.append((prev, sc))
            prev = sc + 1
        if prev < cols: col_ranges.append((prev, cols))
        
        if not row_ranges: row_ranges = [(0, rows)]
        if not col_ranges: col_ranges = [(0, cols)]
        
        panels = []
        for r1, r2 in row_ranges:
            for c1, c2 in col_ranges:
                panel = [g[r][c1:c2] for r in range(r1, r2)]
                if panel and panel[0]:
                    panels.append(panel)
        
        if len(panels) >= 2:
            return panels, sep_color
    
    return [], -1


def overlay_or(a, b, bg=0):
    if len(a) != len(b) or len(a[0]) != len(b[0]): return None
    return [[b[r][c] if a[r][c] == bg else a[r][c] for c in range(len(a[0]))] for r in range(len(a))]

def overlay_and(a, b, bg=0):
    if len(a) != len(b) or len(a[0]) != len(b[0]): return None
    return [[a[r][c] if a[r][c] != bg and b[r][c] != bg else bg for c in range(len(a[0]))] for r in range(len(a))]

def overlay_xor(a, b, bg=0):
    if len(a) != len(b) or len(a[0]) != len(b[0]): return None
    return [[a[r][c] if b[r][c] == bg else (b[r][c] if a[r][c] == bg else bg) for c in range(len(a[0]))] for r in range(len(a))]


# ================================================================
# TASK ANALYSIS
# ================================================================

def analyze_task(task):
    """Analyze task to determine what program types to try."""
    train = task['train']
    analysis = {
        'same_size': True,
        'output_smaller': False,
        'output_larger': False,
        'scale_factor': None,
        'only_bg_changes': True,
        'has_panels': False,
        'n_panels': 0,
        'input_colors': set(),
        'output_colors': set(),
        'new_colors': set(),
        'change_pct': 0.0,
    }
    
    for pair in train:
        inp, out = pair['input'], pair['output']
        ih, iw = len(inp), len(inp[0])
        oh, ow = len(out), len(out[0])
        
        if ih != oh or iw != ow:
            analysis['same_size'] = False
        if oh < ih or ow < iw:
            analysis['output_smaller'] = True
        if oh > ih or ow > iw:
            analysis['output_larger'] = True
        
        # Scale factor
        if oh > ih and ow > iw and oh % ih == 0 and ow % iw == 0:
            sh, sw = oh // ih, ow // iw
            if sh == sw:
                analysis['scale_factor'] = sh
        
        # Downscale factor
        if ih > oh and iw > ow and ih % oh == 0 and iw % ow == 0:
            sh, sw = ih // oh, iw // ow
            if sh == sw:
                analysis['scale_factor'] = -sh  # negative = downscale
        
        bg = _bg(inp)
        analysis['input_colors'] |= _colors(inp)
        analysis['output_colors'] |= _colors(out)
        
        if ih == oh and iw == ow:
            changes = 0
            total = ih * iw
            for r in range(ih):
                for c in range(iw):
                    if inp[r][c] != out[r][c]:
                        changes += 1
                        if inp[r][c] != bg:
                            analysis['only_bg_changes'] = False
            analysis['change_pct'] = changes / total if total > 0 else 0
    
    analysis['new_colors'] = analysis['output_colors'] - analysis['input_colors']
    
    # Check for panels
    panels, _ = split_panels(train[0]['input'])
    if len(panels) >= 2:
        analysis['has_panels'] = True
        analysis['n_panels'] = len(panels)
    
    return analysis


# ================================================================
# PROGRAM GENERATORS
# ================================================================

def _gen_geometric(task, analysis):
    """Generate geometric transform programs."""
    programs = []
    
    transforms = [
        ('rot90', p_rot90), ('rot180', p_rot180), ('rot270', p_rot270),
        ('fliph', p_fliph), ('flipv', p_flipv), ('transpose', p_transpose),
        ('crop', p_crop),
    ]
    
    for name, fn in transforms:
        programs.append(([fn], name))
    
    # Crop + transform
    for name, fn in transforms:
        if name != 'crop':
            programs.append(([p_crop, fn], f"crop+{name}"))
            programs.append(([fn, p_crop], f"{name}+crop"))
    
    # Double transforms
    for n1, f1 in transforms[:6]:
        for n2, f2 in transforms[:6]:
            if n1 != n2:
                programs.append(([f1, f2], f"{n1}+{n2}"))
    
    return programs


def _gen_color_ops(task, analysis):
    """Generate color manipulation programs."""
    programs = []
    bg = _bg(task['train'][0]['input'])
    
    inp_colors = _nonbg_colors(task['train'][0]['input'])
    
    # Keep only one color
    for c in inp_colors:
        programs.append(([make_keep_color(c)], f"keep_{c}"))
        programs.append(([make_keep_color(c), p_crop], f"keep_{c}+crop"))
    
    # Remove one color
    for c in inp_colors:
        programs.append(([make_remove_color(c)], f"remove_{c}"))
        programs.append(([make_remove_color(c), p_crop], f"remove_{c}+crop"))
    
    # Recolor
    all_colors = set(range(10))
    for fc in inp_colors:
        for tc in all_colors - {fc}:
            programs.append(([make_recolor(fc, tc)], f"recolor_{fc}_{tc}"))
    
    return programs


def _gen_object_extraction(task, analysis):
    """Generate object extraction programs."""
    programs = []
    bg = _bg(task['train'][0]['input'])
    
    extractors = [
        ('cc4', lambda g: extract_objects(g, bg, 4)),
        ('cc8', lambda g: extract_objects(g, bg, 8)),
        ('mono4', lambda g: extract_mono_objects(g, bg, 4)),
        ('mono8', lambda g: extract_mono_objects(g, bg, 8)),
    ]
    
    selectors = [
        ('largest', select_largest),
        ('smallest', select_smallest),
        ('unique', select_unique_color),
    ]
    
    renders = [
        ('crop', lambda o: obj_to_grid(o)),
    ]
    
    for ext_name, ext_fn in extractors:
        for sel_name, sel_fn in selectors:
            for ren_name, ren_fn in renders:
                def make_prog(ef, sf, rf):
                    def prog(g):
                        objs = ef(g)
                        if not objs: return None
                        obj = sf(objs)
                        if obj is None: return None
                        return rf(obj)
                    return prog
                
                fn = make_prog(ext_fn, sel_fn, ren_fn)
                name = f"{ext_name}>{sel_name}>{ren_name}"
                programs.append(([fn], name))
                
                # With post-transform
                for tname, tfn in [('rot90', p_rot90), ('rot180', p_rot180), 
                                    ('fliph', p_fliph), ('flipv', p_flipv)]:
                    programs.append(([fn, tfn], f"{name}+{tname}"))
    
    # Select by color
    inp_colors = _nonbg_colors(task['train'][0]['input'])
    for color in inp_colors:
        for ext_name, ext_fn in extractors:
            def make_prog(ef, c):
                def prog(g):
                    objs = ef(g)
                    obj = select_by_color(objs, c)
                    if obj is None: return None
                    return obj_to_grid(obj)
                return prog
            
            fn = make_prog(ext_fn, color)
            programs.append(([fn], f"{ext_name}>color_{color}>crop"))
    
    return programs


def _gen_scale_ops(task, analysis):
    """Generate scale/tile programs."""
    programs = []
    
    sf = analysis.get('scale_factor')
    
    if sf and sf > 0:
        # Upscale
        programs.append(([make_scale(sf)], f"scale_{sf}x"))
    
    if sf and sf < 0:
        # Downscale
        factor = -sf
        for method in ['majority', 'nonbg']:
            programs.append(([make_downscale(factor, method)], f"downscale_{factor}x_{method}"))
    
    # Try common scales
    for f in [2, 3]:
        programs.append(([make_scale(f)], f"scale_{f}x"))
        for method in ['majority', 'nonbg']:
            programs.append(([make_downscale(f, method)], f"downscale_{f}x_{method}"))
    
    # Tiling
    for th in range(1, 5):
        for tw in range(1, 5):
            if th == 1 and tw == 1:
                continue
            programs.append(([make_tile(th, tw)], f"tile_{th}x{tw}"))
    
    return programs


def _gen_same_size_ops(task, analysis):
    """Generate operations for same-size tasks."""
    programs = []
    
    # Gravity
    for name, fn in [('grav_down', p_gravity_down), ('grav_up', p_gravity_up),
                      ('grav_left', p_gravity_left), ('grav_right', p_gravity_right)]:
        programs.append(([fn], name))
    
    # Symmetry completion
    for name, fn in [('sym_h', p_sym_h), ('sym_v', p_sym_v), ('sym_4', p_sym_4)]:
        programs.append(([fn], name))
    
    # Fill enclosed
    programs.append(([p_fill_enclosed], "fill_enclosed"))
    
    # Gravity + symmetry combos
    for gn, gf in [('grav_down', p_gravity_down), ('grav_left', p_gravity_left)]:
        for sn, sf in [('sym_h', p_sym_h), ('sym_v', p_sym_v)]:
            programs.append(([gf, sf], f"{gn}+{sn}"))
            programs.append(([sf, gf], f"{sn}+{gn}"))
    
    return programs


def _gen_panel_ops(task, analysis):
    """Generate panel-based programs."""
    programs = []
    
    if not analysis['has_panels']:
        return programs
    
    def make_panel_op(op_fn, op_name, panel_indices):
        def prog(g):
            panels, sep = split_panels(g)
            if len(panels) <= max(panel_indices):
                return None
            p_list = [panels[i] for i in panel_indices]
            result = p_list[0]
            for p in p_list[1:]:
                result = op_fn(result, p)
                if result is None:
                    return None
            return result
        prog.__name__ = f"panels_{op_name}"
        return prog
    
    n = analysis['n_panels']
    ops = [
        ('or', overlay_or), ('and', overlay_and), ('xor', overlay_xor),
    ]
    
    for op_name, op_fn in ops:
        if n == 2:
            for i, j in [(0,1), (1,0)]:
                fn = make_panel_op(op_fn, f"{op_name}_{i}_{j}", [i, j])
                programs.append(([fn], f"panel_{op_name}_{i}_{j}"))
        
        # Fold all panels
        def make_fold(op):
            def prog(g):
                panels, _ = split_panels(g)
                if len(panels) < 2: return None
                result = panels[0]
                for p in panels[1:]:
                    result = op(result, p)
                    if result is None: return None
                return result
            return prog
        
        fn = make_fold(op_fn)
        programs.append(([fn], f"panel_fold_{op_name}"))
    
    return programs


# ================================================================
# MAIN SYNTHESIS FUNCTION
# ================================================================

def synthesize(task: dict, timeout: float = 5.0) -> Optional[Dict]:
    """
    Main synthesis entry point.
    Returns dict with train_predictions and test_predictions, or None.
    """
    deadline = time.time() + timeout
    train = task['train']
    
    # Analyze task
    analysis = analyze_task(task)
    
    # Generate candidate programs based on analysis
    all_programs = []
    
    # Always try geometric
    all_programs.extend(_gen_geometric(task, analysis))
    
    # Based on analysis, add specialized programs
    if analysis['output_smaller']:
        all_programs.extend(_gen_object_extraction(task, analysis))
        all_programs.extend(_gen_color_ops(task, analysis))
    
    if analysis['output_larger'] or analysis.get('scale_factor'):
        all_programs.extend(_gen_scale_ops(task, analysis))
    
    if analysis['same_size']:
        all_programs.extend(_gen_same_size_ops(task, analysis))
        all_programs.extend(_gen_color_ops(task, analysis))
    
    if analysis['has_panels']:
        all_programs.extend(_gen_panel_ops(task, analysis))
    
    # Always try scale ops (common pattern)
    all_programs.extend(_gen_scale_ops(task, analysis))
    
    # Evaluate each program
    for fns, name in all_programs:
        if time.time() > deadline:
            break
        
        try:
            # Test on all train pairs
            all_match = True
            train_preds = []
            
            for pair in train:
                inp = pair['input']
                expected = pair['output']
                
                # Apply program (chain of functions)
                result = inp
                for fn in fns:
                    if result is None:
                        break
                    result = fn(result)
                
                if result is None or not _eq(result, expected):
                    all_match = False
                    break
                
                train_preds.append(result)
            
            if all_match:
                # Generate test predictions
                test_preds = []
                for t in task.get('test', []):
                    result = t['input']
                    for fn in fns:
                        if result is None:
                            break
                        result = fn(result)
                    if result is None:
                        break
                    test_preds.append(result)
                else:
                    return {
                        'train_predictions': train_preds,
                        'test_predictions': test_preds,
                        'program': name,
                    }
        except Exception:
            continue
    
    return None


# ================================================================
# CONVENIENCE WRAPPERS
# ================================================================

def solve_synthesis(task: dict) -> Optional[Grid]:
    """Simple wrapper - returns first test prediction."""
    result = synthesize(task, timeout=5.0)
    if result and result.get('test_predictions'):
        return result['test_predictions'][0]
    return None


def solve_synthesis_task(task: dict):
    """Ensemble-compatible wrapper."""
    return synthesize(task, timeout=3.0)
