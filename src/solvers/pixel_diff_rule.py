"""
ANDES REASONER - Pixel Diff Rule Solver

Para tasks donde input y output tienen la misma forma y solo difieren
en unos pocos pixels. Aprende qué regla local determina el cambio.

Estrategias:
1. Color mapping simple (todos los pixels de color A → B)
2. Neighbor-count rule (pixel cambia si tiene N vecinos de color X)
3. Enclosed/surrounded rule (pixel cambia si está rodeado)
4. Symmetry completion (pixel cambia para completar simetría)
5. Pattern-based (pixel cambia si su vecindario 3x3 matchea un template)
"""

from typing import List, Optional, Dict, Tuple, Set
from collections import Counter


def _get_neighbors(grid, r, c, include_diag=True):
    """Retorna lista de (valor, dr, dc) de vecinos."""
    h, w = len(grid), len(grid[0])
    dirs = [(-1,0),(1,0),(0,-1),(0,1)]
    if include_diag:
        dirs += [(-1,-1),(-1,1),(1,-1),(1,1)]
    result = []
    for dr, dc in dirs:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            result.append((grid[nr][nc], dr, dc))
    return result


def _get_neighbor_counts(grid, r, c, include_diag=True):
    """Retorna Counter de colores vecinos."""
    neighbors = _get_neighbors(grid, r, c, include_diag)
    return Counter(v for v, _, _ in neighbors)


def _get_3x3_patch(grid, r, c, pad=-1):
    """Extrae el parche 3x3 centrado en (r,c). Pad para bordes."""
    h, w = len(grid), len(grid[0])
    patch = []
    for dr in [-1, 0, 1]:
        row = []
        for dc in [-1, 0, 1]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                row.append(grid[nr][nc])
            else:
                row.append(pad)
        patch.append(tuple(row))
    return tuple(patch)


def _get_cross_colors(grid, r, c):
    """Colores en las 4 direcciones cardinales (hasta el borde)."""
    h, w = len(grid), len(grid[0])
    dirs = {'up': [], 'down': [], 'left': [], 'right': []}
    for dr in range(1, h):
        nr = r - dr
        if nr >= 0:
            dirs['up'].append(grid[nr][c])
        else:
            break
    for dr in range(1, h):
        nr = r + dr
        if nr < h:
            dirs['down'].append(grid[nr][c])
        else:
            break
    for dc in range(1, w):
        nc = c - dc
        if nc >= 0:
            dirs['left'].append(grid[r][nc])
        else:
            break
    for dc in range(1, w):
        nc = c + dc
        if nc < w:
            dirs['right'].append(grid[r][nc])
        else:
            break
    return dirs


def _extract_diffs(inp, out):
    """Extrae lista de cambios entre input y output."""
    if len(inp) != len(out) or len(inp[0]) != len(out[0]):
        return None
    diffs = []
    for r in range(len(inp)):
        for c in range(len(inp[0])):
            if inp[r][c] != out[r][c]:
                diffs.append((r, c, inp[r][c], out[r][c]))
    return diffs


def _extract_nochange(inp, out):
    """Extrae pixels que NO cambian pero tienen el color 'from'."""
    if len(inp) != len(out) or len(inp[0]) != len(out[0]):
        return None
    same = []
    for r in range(len(inp)):
        for c in range(len(inp[0])):
            if inp[r][c] == out[r][c]:
                same.append((r, c, inp[r][c]))
    return same


def _raw(grid):
    if grid is None:
        return None

    if hasattr(grid, "grid"):
        grid = grid.grid

    if hasattr(grid, "tolist"):
        try:
            grid = grid.tolist()
        except Exception:
            pass

    if isinstance(grid, dict):
        for key in ("input", "output", "grid"):
            if key in grid:
                return _raw(grid[key])
        return None

    if isinstance(grid, (list, tuple)):
        try:
            return [[int(c) for c in row] for row in grid]
        except Exception:
            return None

    return None


# ================================================================
# ESTRATEGIA 1: Neighbor count rule
# "pixel de color A con exactamente N vecinos de color B → cambia a C"
# ================================================================

def _try_neighbor_count_rule(train):
    """Intenta aprender: pixel(color=A) con N vecinos de color B → color C."""
    # Recopilar todos los diffs y no-diffs
    all_changed = []     # (neighbor_counts, from_color, to_color)
    all_unchanged = []   # (neighbor_counts, color) -- pixels que NO cambian pero tienen from_color

    from_to_pairs = set()

    for ex in train:
        inp, out = ex['input'], ex['output']
        diffs = _extract_diffs(inp, out)
        if diffs is None:
            return None
        
        for r, c, old, new in diffs:
            nc = _get_neighbor_counts(inp, r, c, include_diag=True)
            all_changed.append((dict(nc), old, new, r, c))
            from_to_pairs.add((old, new))
    
    if not from_to_pairs:
        return None
    
    # Para cada from→to pair, buscar qué distingue los changed de los unchanged
    for from_c, to_c in from_to_pairs:
        # Recopilar features de pixels que SÍ cambian (from_c → to_c)
        changed_features = []
        for nc, old, new, r, c in all_changed:
            if old == from_c and new == to_c:
                changed_features.append(nc)
        
        if not changed_features:
            continue
        
        # Recopilar features de pixels que NO cambian pero tienen color from_c
        unchanged_features = []
        for ex in train:
            inp, out = ex['input'], ex['output']
            for r in range(len(inp)):
                for c in range(len(inp[0])):
                    if inp[r][c] == from_c and out[r][c] == from_c:
                        nc = _get_neighbor_counts(inp, r, c, include_diag=True)
                        unchanged_features.append(dict(nc))
        
        # Buscar un color de vecino y un count que separe changed de unchanged
        all_neighbor_colors = set()
        for nc in changed_features + unchanged_features:
            all_neighbor_colors.update(nc.keys())
        
        for check_color in all_neighbor_colors:
            # ¿Qué counts de check_color tienen los changed?
            changed_counts = [nc.get(check_color, 0) for nc in changed_features]
            unchanged_counts = [nc.get(check_color, 0) for nc in unchanged_features]
            
            # Buscar threshold: changed tienen >= T, unchanged tienen < T
            for threshold in range(0, 9):
                changed_pass = all(cc >= threshold for cc in changed_counts)
                unchanged_fail = all(uc < threshold for uc in unchanged_counts)
                
                if changed_pass and unchanged_fail and threshold > 0:
                    # Encontramos regla!
                    return {
                        'type': 'neighbor_count_ge',
                        'from_color': from_c,
                        'to_color': to_c,
                        'check_color': check_color,
                        'threshold': threshold,
                        'include_diag': True,
                    }
            
            # Buscar threshold: changed tienen == T exacto
            if len(set(changed_counts)) == 1:
                exact = changed_counts[0]
                if all(uc != exact for uc in unchanged_counts):
                    return {
                        'type': 'neighbor_count_eq',
                        'from_color': from_c,
                        'to_color': to_c,
                        'check_color': check_color,
                        'threshold': exact,
                        'include_diag': True,
                    }
        
        # Probar sin diagonales
        changed_features_4 = []
        for ex in train:
            inp, out = ex['input'], ex['output']
            for r, c, old, new in _extract_diffs(inp, out) or []:
                if old == from_c and new == to_c:
                    nc = _get_neighbor_counts(inp, r, c, include_diag=False)
                    changed_features_4.append(dict(nc))
        
        unchanged_features_4 = []
        for ex in train:
            inp, out = ex['input'], ex['output']
            for r in range(len(inp)):
                for c in range(len(inp[0])):
                    if inp[r][c] == from_c and out[r][c] == from_c:
                        nc = _get_neighbor_counts(inp, r, c, include_diag=False)
                        unchanged_features_4.append(dict(nc))
        
        all_nc4 = set()
        for nc in changed_features_4 + unchanged_features_4:
            all_nc4.update(nc.keys())
        
        for check_color in all_nc4:
            changed_counts = [nc.get(check_color, 0) for nc in changed_features_4]
            unchanged_counts = [nc.get(check_color, 0) for nc in unchanged_features_4]
            
            for threshold in range(0, 5):
                if all(cc >= threshold for cc in changed_counts) and \
                   all(uc < threshold for uc in unchanged_counts) and threshold > 0:
                    return {
                        'type': 'neighbor_count_ge',
                        'from_color': from_c,
                        'to_color': to_c,
                        'check_color': check_color,
                        'threshold': threshold,
                        'include_diag': False,
                    }
            
            if len(set(changed_counts)) == 1:
                exact = changed_counts[0]
                if all(uc != exact for uc in unchanged_counts):
                    return {
                        'type': 'neighbor_count_eq',
                        'from_color': from_c,
                        'to_color': to_c,
                        'check_color': check_color,
                        'threshold': exact,
                        'include_diag': False,
                    }
    
    return None


def _apply_neighbor_count_rule(grid, rule):
    """Aplica una regla de neighbor count al grid."""
    h, w = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    
    from_c = rule['from_color']
    to_c = rule['to_color']
    check_c = rule['check_color']
    threshold = rule['threshold']
    diag = rule['include_diag']
    rule_type = rule['type']
    
    for r in range(h):
        for c in range(w):
            if grid[r][c] != from_c:
                continue
            nc = _get_neighbor_counts(grid, r, c, include_diag=diag)
            count = nc.get(check_c, 0)
            
            if rule_type == 'neighbor_count_ge' and count >= threshold:
                out[r][c] = to_c
            elif rule_type == 'neighbor_count_eq' and count == threshold:
                out[r][c] = to_c
    
    return out


# ================================================================
# ESTRATEGIA 2: Row/column line fill
# "rellenar 0s entre dos pixels de color A en la misma fila/columna"
# ================================================================

def _try_line_fill_rule(train):
    """Intenta: fill 0s between same-color pixels on same row."""
    for fill_axis in ['row', 'col', 'both']:
        rule = {'type': 'line_fill', 'axis': fill_axis, 'pairs': set()}
        all_ok = True
        
        for ex in train:
            inp, out = ex['input'], ex['output']
            diffs = _extract_diffs(inp, out)
            if diffs is None:
                all_ok = False
                break
            
            # Intentar reproducir los diffs con line fill
            predicted = _apply_line_fill(inp, fill_axis)
            if predicted != out:
                all_ok = False
                break
        
        if all_ok:
            return {'type': 'line_fill', 'axis': fill_axis}
    
    return None


def _apply_line_fill(grid, axis):
    """Rellena gaps entre pixels del mismo color en filas/columnas."""
    h, w = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    
    if axis in ['row', 'both']:
        for r in range(h):
            _fill_gaps_in_line(out, r, 0, 0, 1, w)  # horizontal
    
    if axis in ['col', 'both']:
        for c in range(w):
            _fill_gaps_in_line(out, 0, c, 1, 0, h)  # vertical
    
    return out


def _fill_gaps_in_line(grid, start_r, start_c, dr, dc, length):
    """Rellena gaps de 0 entre dos pixels no-cero del mismo color en una línea."""
    # Recopilar la línea
    line = []
    for i in range(length):
        r = start_r + i * dr
        c = start_c + i * dc
        line.append((r, c, grid[r][c]))
    
    # Encontrar pares de mismo color con solo 0s entre ellos
    non_zero = [(i, r, c, v) for i, (r, c, v) in enumerate(line) if v != 0]
    
    for idx in range(len(non_zero) - 1):
        i1, r1, c1, v1 = non_zero[idx]
        i2, r2, c2, v2 = non_zero[idx + 1]
        
        if v1 == v2:
            # Verificar que todo entre ellos sea 0
            all_zero = all(line[j][2] == 0 for j in range(i1 + 1, i2))
            if all_zero and i2 - i1 > 1:
                # Rellenar con un nuevo color (usar un color específico)
                fill_color = _get_fill_color(v1)
                for j in range(i1 + 1, i2):
                    r, c, _ = line[j]
                    grid[r][c] = fill_color


def _get_fill_color(anchor_color):
    """Determina el color de relleno. Por defecto color 2 para gaps."""
    # Esto es heurístico - muchas tasks ARC usan color 2 para rellenar
    return 2


# ================================================================
# ESTRATEGIA 3: Enclosed pixel rule  
# "pixel de color A completamente rodeado por color B → cambia a C"
# ================================================================

def _try_enclosed_rule(train):
    """Pixel que está completamente encerrado por cierto color."""
    all_diffs_info = []
    
    for ex in train:
        inp, out = ex['input'], ex['output']
        diffs = _extract_diffs(inp, out)
        if diffs is None or not diffs:
            return None
        all_diffs_info.append((inp, diffs))
    
    # Buscar: pixel cambiado está rodeado (4-connected) por un solo color
    from_to = set()
    for inp, diffs in all_diffs_info:
        for r, c, old, new in diffs:
            from_to.add((old, new))
    
    for from_c, to_c in from_to:
        surround_color = None
        rule_ok = True
        
        for inp, diffs in all_diffs_info:
            for r, c, old, new in diffs:
                if old != from_c or new != to_c:
                    continue
                nc = _get_neighbor_counts(inp, r, c, include_diag=False)
                # Quitar from_c de los counts
                non_self = {k: v for k, v in nc.items() if k != from_c}
                if len(non_self) != 1:
                    rule_ok = False
                    break
                sc = list(non_self.keys())[0]
                if surround_color is None:
                    surround_color = sc
                elif surround_color != sc:
                    rule_ok = False
                    break
            if not rule_ok:
                break
        
        if rule_ok and surround_color is not None:
            # Verificar: pixels de from_c que NO cambian, NO están rodeados
            verify_ok = True
            for ex in train:
                inp, out = ex['input'], ex['output']
                for r in range(len(inp)):
                    for c in range(len(inp[0])):
                        if inp[r][c] == from_c and out[r][c] == from_c:
                            nc = _get_neighbor_counts(inp, r, c, include_diag=False)
                            non_self = {k: v for k, v in nc.items() if k != from_c}
                            if len(non_self) == 1 and list(non_self.keys())[0] == surround_color:
                                verify_ok = False
                                break
                    if not verify_ok:
                        break
                if not verify_ok:
                    break
            
            if verify_ok:
                return {
                    'type': 'enclosed',
                    'from_color': from_c,
                    'to_color': to_c,
                    'surround_color': surround_color,
                }
    
    return None


def _apply_enclosed_rule(grid, rule):
    h, w = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    from_c = rule['from_color']
    to_c = rule['to_color']
    sc = rule['surround_color']
    
    for r in range(h):
        for c in range(w):
            if grid[r][c] != from_c:
                continue
            nc = _get_neighbor_counts(grid, r, c, include_diag=False)
            non_self = {k: v for k, v in nc.items() if k != from_c}
            if len(non_self) == 1 and list(non_self.keys())[0] == sc:
                out[r][c] = to_c
    return out


# ================================================================
# ESTRATEGIA 4: Unique/outlier color replacement
# "el pixel cuyo color aparece menos veces → cambia al color dominante"
# ================================================================

def _try_outlier_replace_rule(train):
    """Pixel con color raro → se reemplaza."""
    rules = []
    
    for ex in train:
        inp, out = ex['input'], ex['output']
        diffs = _extract_diffs(inp, out)
        if diffs is None or len(diffs) != 1:
            return None
        
        r, c, old, new = diffs[0]
        
        # ¿old es un color que aparece exactamente 1 vez en el input?
        color_counts = Counter()
        for row in inp:
            for v in row:
                color_counts[v] += 1
        
        if color_counts.get(old, 0) != 1:
            return None
        
        rules.append({'from': old, 'to': new, 'from_count': 1})
    
    # Verificar consistencia: to_color es siempre uno basado en vecindario
    return {
        'type': 'outlier_replace',
        'to_rule': 'most_common_neighbor',
    }


def _apply_outlier_replace_rule(grid, rule):
    h, w = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    
    color_counts = Counter()
    for row in grid:
        for v in row:
            color_counts[v] += 1
    
    # Encontrar colores que aparecen exactamente 1 vez (excluyendo bg=0)
    unique_colors = {c for c, cnt in color_counts.items() if cnt == 1 and c != 0}
    
    if not unique_colors:
        return out
    
    for r in range(h):
        for c in range(w):
            if grid[r][c] in unique_colors:
                # Reemplazar con el vecino más común (excluyendo 0 y el propio color)
                nc = _get_neighbor_counts(grid, r, c, include_diag=True)
                candidates = {k: v for k, v in nc.items() if k != 0 and k != grid[r][c]}
                if candidates:
                    out[r][c] = max(candidates, key=candidates.get)
                else:
                    # Usar vecino más común incluyendo 0
                    nc_all = {k: v for k, v in nc.items() if k != grid[r][c]}
                    if nc_all:
                        out[r][c] = max(nc_all, key=nc_all.get)
    
    return out



# ================================================================
# ESTRATEGIA 5: Symmetry-based fill
# "fill 0s to complete horizontal/vertical/diagonal symmetry"
# ================================================================

def _find_symmetry_axis(grid):
    """Detecta si el grid tiene casi-simetría horizontal o vertical."""
    import copy
    h, w = len(grid), len(grid[0])
    
    # Horizontal (flip top-bottom)
    h_mismatches = 0
    h_fillable = 0  # mismatches where one side is 0
    for r in range(h // 2):
        for c in range(w):
            top = grid[r][c]
            bot = grid[h - 1 - r][c]
            if top != bot:
                h_mismatches += 1
                if top == 0 or bot == 0:
                    h_fillable += 1
    
    # Vertical (flip left-right)
    v_mismatches = 0
    v_fillable = 0
    for r in range(h):
        for c in range(w // 2):
            left = grid[r][c]
            right = grid[r][w - 1 - c]
            if left != right:
                v_mismatches += 1
                if left == 0 or right == 0:
                    v_fillable += 1
    
    # Diagonal (transpose)
    d_mismatches = 0
    d_fillable = 0
    if h == w:
        for r in range(h):
            for c in range(r + 1, w):
                a = grid[r][c]
                b = grid[c][r]
                if a != b:
                    d_mismatches += 1
                    if a == 0 or b == 0:
                        d_fillable += 1
    
    results = []
    if h_mismatches > 0 and h_fillable == h_mismatches:
        results.append(('horizontal', h_fillable))
    if v_mismatches > 0 and v_fillable == v_mismatches:
        results.append(('vertical', v_fillable))
    if d_mismatches > 0 and d_fillable == d_mismatches:
        results.append(('diagonal', d_fillable))
    
    return results


def _apply_symmetry_fill(grid, axis):
    h, w = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    
    if axis == 'horizontal':
        for r in range(h // 2):
            for c in range(w):
                top = grid[r][c]
                bot = grid[h - 1 - r][c]
                if top == 0 and bot != 0:
                    out[r][c] = bot
                elif bot == 0 and top != 0:
                    out[h - 1 - r][c] = top
    elif axis == 'vertical':
        for r in range(h):
            for c in range(w // 2):
                left = grid[r][c]
                right = grid[r][w - 1 - c]
                if left == 0 and right != 0:
                    out[r][c] = right
                elif right == 0 and left != 0:
                    out[r][w - 1 - c] = left
    elif axis == 'diagonal':
        for r in range(h):
            for c in range(r + 1, w):
                a = grid[r][c]
                b = grid[c][r]
                if a == 0 and b != 0:
                    out[r][c] = b
                elif b == 0 and a != 0:
                    out[c][r] = a
    
    return out


def _try_symmetry_fill_rule(train):
    """Intenta completar simetría rellenando 0s."""
    for ex in train:
        inp, out = ex['input'], ex['output']
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None
    
    # Determinar qué ejes probar
    axes = ['horizontal', 'vertical']
    # Solo probar diagonal si todos los grids son cuadrados
    if all(len(ex['input']) == len(ex['input'][0]) for ex in train):
        axes.append('diagonal')
    
    for axis in axes:
        all_match = True
        for ex in train:
            try:
                predicted = _apply_symmetry_fill(ex['input'], axis)
                if predicted != ex['output']:
                    all_match = False
                    break
            except (IndexError, Exception):
                all_match = False
                break
        if all_match:
            return {'type': 'symmetry_fill', 'axis': axis}
    
    return None


def _apply_symmetry_fill_from_rule(grid, rule):
    return _apply_symmetry_fill(grid, rule['axis'])


# ================================================================
# ESTRATEGIA 6: Flood fill enclosed regions
# "fill 0-regions that are completely enclosed by a non-zero color"
# ================================================================

def _flood_fill_at(grid, r, c, target, replacement):
    """Flood fill in-place, returns set of filled positions."""
    h, w = len(grid), len(grid[0])
    if grid[r][c] != target:
        return set()
    stack = [(r, c)]
    filled = set()
    while stack:
        cr, cc = stack.pop()
        if cr < 0 or cr >= h or cc < 0 or cc >= w:
            continue
        if grid[cr][cc] != target:
            continue
        if (cr, cc) in filled:
            continue
        filled.add((cr, cc))
        grid[cr][cc] = replacement
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            stack.append((cr + dr, cc + dc))
    return filled


def _find_enclosed_regions(grid, bg=0):
    """Find regions of bg color that don't touch the border."""
    h, w = len(grid), len(grid[0])
    # Mark all bg-connected-to-border as 'exterior'
    work = [row[:] for row in grid]
    MARKER = -999
    
    # Flood fill from all border bg cells
    for r in range(h):
        for c in range(w):
            if (r == 0 or r == h-1 or c == 0 or c == w-1) and work[r][c] == bg:
                _flood_fill_at(work, r, c, bg, MARKER)
    
    # Remaining bg cells are enclosed
    regions = []
    visited = [[False]*w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if work[r][c] == bg and not visited[r][c]:
                # BFS to find this region
                region = []
                stack = [(r, c)]
                visited[r][c] = True
                while stack:
                    cr, cc = stack.pop()
                    region.append((cr, cc))
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = cr+dr, cc+dc
                        if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and work[nr][nc] == bg:
                            visited[nr][nc] = True
                            stack.append((nr, nc))
                
                # Find surrounding color
                surround_colors = Counter()
                for pr, pc in region:
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = pr+dr, pc+dc
                        if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] != bg:
                            surround_colors[grid[nr][nc]] += 1
                
                regions.append({
                    'pixels': region,
                    'surround_colors': dict(surround_colors),
                })
    
    return regions


def _try_fill_enclosed_rule(train):
    """Fill enclosed 0-regions with a learned color."""
    for ex in train:
        if len(ex['input']) != len(ex['output']) or len(ex['input'][0]) != len(ex['output'][0]):
            return None
    
    # Determine what fill color is used
    fill_rules = []  # list of (surround_color -> fill_color) per example
    
    for ex in train:
        inp, out = ex['input'], ex['output']
        regions = _find_enclosed_regions(inp, bg=0)
        
        if not regions:
            return None
        
        local_rules = {}
        for region in regions:
            # What color was used to fill this region in the output?
            fill_colors = Counter()
            for r, c in region['pixels']:
                if out[r][c] != 0:
                    fill_colors[out[r][c]] += 1
            
            if not fill_colors:
                continue  # region stayed 0
            
            fill_color = fill_colors.most_common(1)[0][0]
            
            # What's the dominant surrounding color?
            if region['surround_colors']:
                surround = max(region['surround_colors'], key=region['surround_colors'].get)
                local_rules[surround] = fill_color
        
        if not local_rules:
            return None
        fill_rules.append(local_rules)
    
    if not fill_rules:
        return None
    
    # Check consistency: same surround→fill mapping across all examples
    # Try: fill_color = surround_color (most common pattern)
    use_surround = True
    for rules in fill_rules:
        for sc, fc in rules.items():
            if sc != fc:
                use_surround = False
                break
    
    if use_surround:
        return {'type': 'fill_enclosed', 'mode': 'use_surround_color'}
    
    # Try: single fixed fill color
    all_fill_colors = set()
    for rules in fill_rules:
        all_fill_colors.update(rules.values())
    
    if len(all_fill_colors) == 1:
        return {'type': 'fill_enclosed', 'mode': 'fixed_color', 'fill_color': list(all_fill_colors)[0]}
    
    # Try: fill based on surround mapping (learned)
    global_map = {}
    for rules in fill_rules:
        for sc, fc in rules.items():
            if sc in global_map and global_map[sc] != fc:
                return None
            global_map[sc] = fc
    
    if global_map:
        return {'type': 'fill_enclosed', 'mode': 'surround_map', 'map': global_map}
    
    return None


def _apply_fill_enclosed_rule(grid, rule):
    out = [row[:] for row in grid]
    regions = _find_enclosed_regions(grid, bg=0)
    
    mode = rule['mode']
    
    for region in regions:
        if not region['surround_colors']:
            continue
        surround = max(region['surround_colors'], key=region['surround_colors'].get)
        
        if mode == 'use_surround_color':
            fill = surround
        elif mode == 'fixed_color':
            fill = rule['fill_color']
        elif mode == 'surround_map':
            fill = rule['map'].get(surround)
            if fill is None:
                continue
        else:
            continue
        
        for r, c in region['pixels']:
            out[r][c] = fill
    
    return out


# ================================================================
# ESTRATEGIA 7: Color replacement by frequency/uniqueness
# "replace color that appears N times with another color"
# ================================================================

def _try_color_frequency_rule(train):
    """
    Detect rules like:
    - unique color (appears once) -> changes to X
    - minority color -> changes to majority neighbor
    - specific color -> 0 (delete)
    """
    for ex in train:
        if len(ex['input']) != len(ex['output']) or len(ex['input'][0]) != len(ex['output'][0]):
            return None
    
    # Collect diff patterns
    rules_per_example = []
    
    for ex in train:
        inp, out = ex['input'], ex['output']
        diffs = _extract_diffs(inp, out)
        if not diffs:
            return None
        
        # Color frequencies in input
        freq = Counter()
        for row in inp:
            for v in row:
                freq[v] += 1
        
        # Group diffs by from_color
        from_groups = {}
        for r, c, old, new in diffs:
            if old not in from_groups:
                from_groups[old] = {'to_colors': Counter(), 'count': 0, 'freq': freq.get(old, 0)}
            from_groups[old]['to_colors'][new] += 1
            from_groups[old]['count'] += 1
        
        # Check: does the from_color change COMPLETELY? (all instances change)
        complete_changes = {}
        for from_c, info in from_groups.items():
            if info['count'] == info['freq'] and len(info['to_colors']) == 1:
                to_c = list(info['to_colors'].keys())[0]
                complete_changes[from_c] = to_c
        
        rules_per_example.append({
            'from_groups': from_groups,
            'complete_changes': complete_changes,
            'freq': dict(freq),
        })
    
    if not rules_per_example:
        return None
    
    # Pattern 1: "delete minority color" (X -> 0, where X is least frequent non-zero)
    all_delete_minority = True
    for rpe in rules_per_example:
        cc = rpe['complete_changes']
        if not cc:
            all_delete_minority = False
            break
        # Check: all changes are X->0
        if not all(v == 0 for v in cc.values()):
            all_delete_minority = False
            break
        # Check: the changed color is the least frequent non-zero
        freq = rpe['freq']
        non_zero_freq = {k: v for k, v in freq.items() if k != 0}
        if non_zero_freq:
            min_color = min(non_zero_freq, key=non_zero_freq.get)
            changed_colors = set(cc.keys())
            if changed_colors != {min_color}:
                all_delete_minority = False
                break
    
    if all_delete_minority:
        return {'type': 'color_freq', 'mode': 'delete_minority'}
    
    # Pattern 2: "unique color -> most common neighbor"
    all_unique_replace = True
    for rpe in rules_per_example:
        cc = rpe['complete_changes']
        freq = rpe['freq']
        if not cc:
            all_unique_replace = False
            break
        for from_c in cc:
            if freq.get(from_c, 0) != 1:
                all_unique_replace = False
                break
        if not all_unique_replace:
            break
    
    if all_unique_replace:
        return {'type': 'color_freq', 'mode': 'replace_unique_with_neighbor'}
    
    return None


def _apply_color_frequency_rule(grid, rule):
    h, w = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    mode = rule['mode']
    
    freq = Counter()
    for row in grid:
        for v in row:
            freq[v] += 1
    
    if mode == 'delete_minority':
        non_zero_freq = {k: v for k, v in freq.items() if k != 0}
        if non_zero_freq:
            min_color = min(non_zero_freq, key=non_zero_freq.get)
            for r in range(h):
                for c in range(w):
                    if out[r][c] == min_color:
                        out[r][c] = 0
    
    elif mode == 'replace_unique_with_neighbor':
        unique_colors = {c for c, cnt in freq.items() if cnt == 1 and c != 0}
        for r in range(h):
            for c in range(w):
                if grid[r][c] in unique_colors:
                    nc = _get_neighbor_counts(grid, r, c, include_diag=True)
                    candidates = {k: v for k, v in nc.items() if k != 0 and k != grid[r][c]}
                    if candidates:
                        out[r][c] = max(candidates, key=candidates.get)
    
    return out


# ================================================================
# MAIN SOLVER
# ================================================================

def solve_pixel_diff_rule(task):
    """
    Solver principal: intenta resolver tasks donde input→output
    difiere en pocos pixels según una regla local.
    """
    train = task.get('train', [])
    test = task.get('test', [])
    
    if not train or not test:
        return None

    normalized_train = []
    for ex in train:
        inp = _raw(ex.get('input'))
        out = _raw(ex.get('output'))
        if inp is None or out is None:
            return None
        normalized_train.append({'input': inp, 'output': out})

    normalized_test = []
    for ex in test:
        inp = _raw(ex.get('input'))
        if inp is None:
            return None
        normalized_test.append({'input': inp})

    # Verificar que todos los train tienen misma forma input/output
    for ex in normalized_train:
        inp, out = ex['input'], ex['output']
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None
    
    # Verificar que hay pocas diferencias (< 20% de pixels)
    for ex in normalized_train:
        inp, out = ex['input'], ex['output']
        diffs = _extract_diffs(inp, out)
        if diffs is None:
            return None
        total = len(inp) * len(inp[0])
        if len(diffs) > total * 0.20:
            return None
    
    # Intentar cada estrategia
    strategies = [
        ('line_fill', _try_line_fill_rule, _apply_line_fill_from_rule),
        ('neighbor_count', _try_neighbor_count_rule, _apply_neighbor_count_rule),
        ('enclosed', _try_enclosed_rule, _apply_enclosed_rule),
        ('outlier_replace', _try_outlier_replace_rule, _apply_outlier_replace_rule),
        ('symmetry_fill', _try_symmetry_fill_rule, _apply_symmetry_fill_from_rule),
        ('fill_enclosed', _try_fill_enclosed_rule, _apply_fill_enclosed_rule),
        ('color_freq', _try_color_frequency_rule, _apply_color_frequency_rule),
    ]
    
    for name, try_fn, apply_fn in strategies:
        rule = try_fn(normalized_train)
        if rule is None:
            continue
        
        # Validar contra TODOS los train
        all_match = True
        for ex in normalized_train:
            inp, out = ex['input'], ex['output']
            predicted = apply_fn(inp, rule)
            if predicted != out:
                all_match = False
                break
        
        if all_match:
            # Generar train_predictions (requerido por _build_hypothesis)
            train_preds = []
            for ex in normalized_train:
                train_preds.append(apply_fn(ex['input'], rule))
            
            # Aplicar a test
            test_preds = []
            for tex in normalized_test:
                pred = apply_fn(tex['input'], rule)
                test_preds.append(pred)
            
            return {
                'train_predictions': train_preds,
                'test_predictions': test_preds,
                'engine_mode': f'pixel_diff_{name}',
            }
    
    return None


def _apply_line_fill_from_rule(grid, rule):
    return _apply_line_fill(grid, rule['axis'])


def _try_border_recolor_rule(train):
    """Estrategia 8: Pixels en borde de objetos cambian de color."""
    diffs = _extract_diffs(train)
    if not diffs:
        return None
    
    # Check if changed pixels are on borders
    rules = []
    for inp, out, diff_coords in diffs:
        h, w = len(inp), len(inp[0])
        
        # For each changed pixel, check if it's on border
        border_changes = []
        for r, c in diff_coords:
            color_in = inp[r][c]
            color_out = out[r][c]
            
            # Check if it's on border of a region
            is_border = False
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    if inp[nr][nc] != color_in:
                        is_border = True
                        break
            
            if is_border:
                border_changes.append((color_in, color_out))
        
        if len(border_changes) > len(diff_coords) * 0.7:  # 70% are borders
            # Learn color mapping
            from collections import Counter
            mapping = {}
            for c_in, c_out in border_changes:
                if c_in not in mapping:
                    mapping[c_in] = c_out
                elif mapping[c_in] != c_out:
                    return None  # Inconsistent
            
            rules.append(("border_recolor", mapping))
    
    if not rules:
        return None
    
    # Check consistency
    base_rule = rules[0]
    if not all(r == base_rule for r in rules):
        return None
    
    return base_rule


def _apply_border_recolor_rule(grid, rule):
    """Apply border recolor rule."""
    mode, mapping = rule
    if mode != "border_recolor":
        return None
    
    result = [row[:] for row in grid]
    h, w = len(grid), len(grid[0])
    
    for r in range(h):
        for c in range(w):
            color = grid[r][c]
            
            # Check if on border
            is_border = False
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    if grid[nr][nc] != color:
                        is_border = True
                        break
            
            if is_border and color in mapping:
                result[r][c] = mapping[color]
    
    return result


def _try_pattern_completion_rule(train):
    """Estrategia 9: Completar patrón detectado en input."""
    diffs = _extract_diffs(train)
    if not diffs:
        return None
    
    # Check if changes complete a repeating pattern
    for inp, out, diff_coords in diffs:
        h, w = len(inp), len(inp[0])
        
        # Look for 2x2 or 3x3 repeating tiles
        for tile_size in [2, 3]:
            if h % tile_size == 0 and w % tile_size == 0:
                # Check if output is tiled version
                tile_matches = True
                base_tile = None
                
                for tr in range(0, h, tile_size):
                    for tc in range(0, w, tile_size):
                        tile = [out[tr+i][tc:tc+tile_size] for i in range(tile_size)]
                        
                        if base_tile is None:
                            base_tile = tile
                        elif tile != base_tile:
                            tile_matches = False
                            break
                    if not tile_matches:
                        break
                
                if tile_matches and base_tile:
                    return ("pattern_tile", base_tile, tile_size)
    
    return None


def _apply_pattern_completion_rule(grid, rule):
    """Apply pattern completion rule."""
    if not rule or rule[0] != "pattern_tile":
        return None
    
    mode, base_tile, tile_size = rule
    h, w = len(grid), len(grid[0])
    
    # Tile the grid
    result = []
    for r in range(h):
        row = []
        for c in range(w):
            tr = r % tile_size
            tc = c % tile_size
            row.append(base_tile[tr][tc])
        result.append(row)
    
    return result


def _try_majority_fill_rule(train):
    """Estrategia 10: Rellenar 0s con color mayoritario en vecindario 3x3."""
    diffs = _extract_diffs(train)
    if not diffs:
        return None
    
    # Check if changes are 0→color based on majority neighbor
    for inp, out, diff_coords in diffs:
        h, w = len(inp), len(inp[0])
        
        all_zero_to_color = True
        for r, c in diff_coords:
            if inp[r][c] != 0:
                all_zero_to_color = False
                break
            
            # Get 3x3 neighborhood (excluding center)
            neighbors = []
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        neighbors.append(inp[nr][nc])
            
            # Check if output color is majority
            from collections import Counter
            if neighbors:
                most_common = Counter(neighbors).most_common(1)[0][0]
                if out[r][c] != most_common:
                    all_zero_to_color = False
                    break
        
        if not all_zero_to_color:
            return None
    
    return ("majority_fill", None)


def _apply_majority_fill_rule(grid, rule):
    """Apply majority fill rule."""
    if not rule or rule[0] != "majority_fill":
        return None
    
    result = [row[:] for row in grid]
    h, w = len(grid), len(grid[0])
    
    for r in range(h):
        for c in range(w):
            if grid[r][c] == 0:
                # Get neighbors
                neighbors = []
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w:
                            neighbors.append(grid[nr][nc])
                
                if neighbors:
                    from collections import Counter
                    most_common = Counter(neighbors).most_common(1)[0][0]
                    if most_common != 0:  # Don't fill with 0
                        result[r][c] = most_common
    
    return result
