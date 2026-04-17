"""
Solvers CONSTRUCTIVOS - Fase 6
Atacan las 711 tareas "near-miss" (tamaño correcto, color mal).
Filosofía: detectar patrones en train, aplicar a test.
"""
from typing import Optional, List, Dict, Tuple, Set
from collections import Counter
from src.io import Grid


def _to_raw(x) -> List[List[int]]:
    if hasattr(x, 'grid'):
        return x.grid
    return x


# ============== SOLVER 1: PIXEL OUTLIER ==============
# Tareas tipo 9f8de559, 27a77e38: un pixel "no encaja" y debe cambiar

def _get_neighbors(grid, r, c):
    """Retorna valores de vecinos 4-conectados."""
    rows, cols = len(grid), len(grid[0])
    neighbors = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            neighbors.append(grid[nr][nc])
    return neighbors


def _find_outlier_rule(train_pairs):
    """
    Analiza train para encontrar regla de 'pixel outlier':
    - En cada train, pocos pixels cambian
    - El pixel que cambia es el que 'no encaja' con sus vecinos
    Retorna: (target_color, strategy) o None
    """
    all_changes = []
    
    for pair in train_pairs:
        inp = _to_raw(pair['input'])
        out = _to_raw(pair['output'])
        rows, cols = len(inp), len(inp[0])
        
        if len(out) != rows or len(out[0]) != cols:
            return None
        
        changes = []
        for r in range(rows):
            for c in range(cols):
                if inp[r][c] != out[r][c]:
                    neighbors = _get_neighbors(inp, r, c)
                    changes.append({
                        'r': r, 'c': c,
                        'old': inp[r][c], 'new': out[r][c],
                        'neighbors': neighbors
                    })
        
        if len(changes) == 0 or len(changes) > 20:
            return None
        all_changes.append(changes)
    
    if not all_changes:
        return None
    
    # Detectar si todos los cambios van hacia un mismo color
    new_colors = set()
    for changes in all_changes:
        for ch in changes:
            new_colors.add(ch['new'])
    
    if len(new_colors) == 1:
        # Todos cambian al mismo color
        target = new_colors.pop()
        
        # Verificar que el pixel cambiado era "diferente a mayoría de vecinos"
        consistent = True
        for changes in all_changes:
            for ch in changes:
                neighbor_counts = Counter(ch['neighbors'])
                most_common_neighbor = neighbor_counts.most_common(1)[0][0] if neighbor_counts else None
                # El viejo valor debería ser diferente al entorno
                if ch['old'] == most_common_neighbor:
                    consistent = False
        
        if consistent:
            return ('all_to_target', target)
    
    # Detectar swap: old→new y new→old aparecen
    old_vals = set()
    new_vals = set()
    for changes in all_changes:
        for ch in changes:
            old_vals.add(ch['old'])
            new_vals.add(ch['new'])
    
    if old_vals == new_vals and len(old_vals) == 2:
        colors = list(old_vals)
        return ('swap_pair', tuple(colors))
    
    return None


def solve_pixel_outlier(grid_input) -> Optional[Grid]:
    """No se puede usar solo — necesita train context. Placeholder."""
    return None


def solve_pixel_outlier_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico: analiza train para encontrar regla de outlier,
    aplica a test.
    """
    train = task['train']
    rule = _find_outlier_rule(train)
    
    if rule is None:
        return None
    
    strategy, param = rule
    
    results = []
    for test_item in task['test']:
        inp = _to_raw(test_item['input'] if isinstance(test_item, dict) else test_item)
        result = [row[:] for row in inp]
        rows, cols = len(inp), len(inp[0])
        
        if strategy == 'all_to_target':
            target_color = param
            # Encontrar pixels que son "outliers" respecto a vecinos
            for r in range(rows):
                for c in range(cols):
                    if inp[r][c] == target_color:
                        continue
                    neighbors = _get_neighbors(inp, r, c)
                    if not neighbors:
                        continue
                    neighbor_counts = Counter(neighbors)
                    most_common = neighbor_counts.most_common(1)[0]
                    # Si este pixel es diferente a TODOS sus vecinos
                    if inp[r][c] not in neighbor_counts and most_common[0] != inp[r][c]:
                        result[r][c] = target_color
        
        elif strategy == 'swap_pair':
            color_a, color_b = param
            # Encontrar pixels que deberían ser el otro color según vecinos
            for r in range(rows):
                for c in range(cols):
                    if inp[r][c] not in (color_a, color_b):
                        continue
                    neighbors = _get_neighbors(inp, r, c)
                    same_color_neighbors = [n for n in neighbors if n == inp[r][c]]
                    diff_color_neighbors = [n for n in neighbors if n in (color_a, color_b) and n != inp[r][c]]
                    # Si mayoría de vecinos relevantes son del otro color → swap
                    if len(diff_color_neighbors) > len(same_color_neighbors) and len(diff_color_neighbors) >= 2:
                        result[r][c] = color_b if inp[r][c] == color_a else color_a
        
        results.append(result)
    
    return results


# ============== SOLVER 2: DIAGONAL FILL ==============
# Tareas tipo 0b17323b: rellenar diagonales con color nuevo

def _find_diagonal_rule(train_pairs):
    """Detecta si los cambios siguen un patrón diagonal."""
    for pair in train_pairs:
        inp = _to_raw(pair['input'])
        out = _to_raw(pair['output'])
        rows, cols = len(inp), len(inp[0])
        
        if len(out) != rows or len(out[0]) != cols:
            return None
        
        changes = []
        new_color = None
        for r in range(rows):
            for c in range(cols):
                if inp[r][c] != out[r][c]:
                    changes.append((r, c))
                    new_color = out[r][c]
        
        if not changes or new_color is None:
            return None
        
        # Verificar si cambios estan en diagonal (r-c constante o r+c constante)
        diffs_minus = set(r - c for r, c in changes)
        diffs_plus = set(r + c for r, c in changes)
        
        if len(diffs_minus) == 1:
            return ('diagonal_minus', new_color, diffs_minus.pop())
        if len(diffs_plus) == 1:
            return ('diagonal_plus', new_color, diffs_plus.pop())
    
    return None


def solve_diagonal_fill_task(task: dict) -> Optional[List[List[List[int]]]]:
    """Detecta y aplica patrones diagonales."""
    train = task['train']
    rule = _find_diagonal_rule(train)
    
    if rule is None:
        return None
    
    # Necesitamos inferir CUALES posiciones de la diagonal rellenar en test
    # Analizamos todos los train pairs para entender la regla completa
    
    all_rules = []
    for pair in train:
        inp = _to_raw(pair['input'])
        out = _to_raw(pair['output'])
        rows, cols = len(inp), len(inp[0])
        
        changes = []
        fill_color = None
        for r in range(rows):
            for c in range(cols):
                if inp[r][c] != out[r][c]:
                    changes.append((r, c, inp[r][c], out[r][c]))
                    fill_color = out[r][c]
        
        if changes:
            # Que tienen en comun los pixels que cambian?
            # Tipicamente: estan en posicion (r,c) donde inp[r][c] == 0 (background)
            # y estan en una diagonal principal
            all_rules.append({
                'changes': changes,
                'fill_color': fill_color,
                'old_colors': set(ch[2] for ch in changes)
            })
    
    if not all_rules:
        return None
    
    fill_color = all_rules[0]['fill_color']
    old_color = list(all_rules[0]['old_colors'])[0] if len(all_rules[0]['old_colors']) == 1 else 0
    
    results = []
    for test_item in task['test']:
        inp = _to_raw(test_item['input'] if isinstance(test_item, dict) else test_item)
        result = [row[:] for row in inp]
        rows, cols = len(inp), len(inp[0])
        
        # Rellenar posiciones en diagonal donde hay old_color
        # Inferir cual diagonal: buscar patron de otros colores
        for r in range(rows):
            for c in range(cols):
                if r == c and inp[r][c] == old_color:
                    result[r][c] = fill_color
        
        results.append(result)
    
    return results


# ============== SOLVER 3: ROW/COL PATTERN FILL ==============
# Tareas tipo af726779, 9f5f939b: rellenar posiciones especificas en filas/columnas

def _find_row_col_pattern(train_pairs):
    """Detecta si cambios siguen patron de filas o columnas especificas."""
    all_change_rows = []
    all_fill_colors = []
    
    for pair in train_pairs:
        inp = _to_raw(pair['input'])
        out = _to_raw(pair['output'])
        rows, cols = len(inp), len(inp[0])
        
        if len(out) != rows or len(out[0]) != cols:
            return None
        
        change_rows = {}
        for r in range(rows):
            for c in range(cols):
                if inp[r][c] != out[r][c]:
                    if r not in change_rows:
                        change_rows[r] = []
                    change_rows[r].append((c, inp[r][c], out[r][c]))
        
        if change_rows:
            all_change_rows.append(change_rows)
            # Coleccionar colores de relleno
            for r, changes in change_rows.items():
                for c, old, new in changes:
                    all_fill_colors.append(new)
    
    if not all_change_rows:
        return None
    
    # Si todos los cambios ocurren en filas especificas con espaciamiento regular
    fill_color_counter = Counter(all_fill_colors)
    if fill_color_counter:
        main_fill_color = fill_color_counter.most_common(1)[0][0]
        return ('row_fill', main_fill_color)
    
    return None


def solve_row_col_pattern_task(task: dict) -> Optional[List[List[List[int]]]]:
    """Detecta patrones de relleno por fila/columna."""
    rule = _find_row_col_pattern(task['train'])
    if rule is None:
        return None
    
    # Por ahora retornamos None — esta familia necesita más análisis
    # para ser precisa sin falsos positivos
    return None


# ============== SOLVER 4: FLOOD FILL ENCLOSED ==============
# Rellenar regiones cerradas

def _find_enclosed_regions(grid, border_color):
    """Encuentra regiones de background rodeadas por border_color."""
    rows, cols = len(grid), len(grid[0])
    visited = [[False] * cols for _ in range(rows)]
    regions = []
    
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 0 and not visited[r][c]:
                # BFS
                region = set()
                stack = [(r, c)]
                visited[r][c] = True
                touches_edge = False
                
                while stack:
                    cr, cc = stack.pop()
                    region.add((cr, cc))
                    
                    if cr == 0 or cr == rows - 1 or cc == 0 or cc == cols - 1:
                        touches_edge = True
                    
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                            if grid[nr][nc] == 0:
                                visited[nr][nc] = True
                                stack.append((nr, nc))
                
                if not touches_edge and len(region) > 0:
                    regions.append(region)
    
    return regions


def solve_fill_enclosed(grid_input) -> Optional[Grid]:
    """Rellena regiones cerradas de 0 con el color que las rodea."""
    inp = _to_raw(grid_input)
    if not inp or not inp[0]:
        return None
    
    rows, cols = len(inp), len(inp[0])
    
    # Encontrar colores no-background
    colors = set()
    for row in inp:
        colors.update(row)
    colors.discard(0)
    
    if not colors:
        return None
    
    # Buscar regiones encerradas
    all_regions = _find_enclosed_regions(inp, 0)
    
    if not all_regions:
        return None
    
    result = [row[:] for row in inp]
    
    for region in all_regions:
        # Determinar color de borde de esta region
        border_colors = Counter()
        for r, c in region:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in region:
                    if inp[nr][nc] != 0:
                        border_colors[inp[nr][nc]] += 1
        
        if border_colors:
            fill_color = border_colors.most_common(1)[0][0]
            for r, c in region:
                result[r][c] = fill_color
    
    return Grid(grid=result)


# ============== SOLVER 5: GRAVITY / DROP ==============
# Objetos "caen" hacia abajo (o dirección inferida)

def solve_gravity_down(grid_input) -> Optional[Grid]:
    """Mueve pixels no-background hacia abajo (gravedad)."""
    inp = _to_raw(grid_input)
    if not inp or not inp[0]:
        return None
    
    rows, cols = len(inp), len(inp[0])
    result = [[0] * cols for _ in range(rows)]
    
    for c in range(cols):
        # Coleccionar pixels no-zero en esta columna
        non_zero = []
        for r in range(rows):
            if inp[r][c] != 0:
                non_zero.append(inp[r][c])
        
        # Colocar desde abajo
        write_pos = rows - 1
        for val in reversed(non_zero):
            result[write_pos][c] = val
            write_pos -= 1
    
    return Grid(grid=result)


def solve_gravity_up(grid_input) -> Optional[Grid]:
    """Mueve pixels no-background hacia arriba."""
    inp = _to_raw(grid_input)
    if not inp or not inp[0]:
        return None
    
    rows, cols = len(inp), len(inp[0])
    result = [[0] * cols for _ in range(rows)]
    
    for c in range(cols):
        non_zero = []
        for r in range(rows):
            if inp[r][c] != 0:
                non_zero.append(inp[r][c])
        
        for i, val in enumerate(non_zero):
            result[i][c] = val
    
    return Grid(grid=result)



def _wrap_dynamic(fn):
    """Wrap a solver that returns List[Grid] into dict format."""
    def wrapped(task):
        # Validate on train: run solver with each train as test
        train = task.get("train", [])
        train_preds = []
        for i, ex in enumerate(train):
            fake_task = dict(task)
            fake_task["test"] = [{"input": ex["input"]}]
            result = fn(fake_task)
            if result is None or len(result) == 0:
                return None
            pred = result[0]
            if pred != ex["output"]:
                return None
            train_preds.append(pred)
        
        # Now run on actual test
        result = fn(task)
        if result is None:
            return None
        
        return {
            "train_predictions": train_preds,
            "test_predictions": result,
        }
    wrapped.__name__ = fn.__name__
    wrapped.__qualname__ = fn.__qualname__
    return wrapped

solve_pixel_outlier_task = _wrap_dynamic(solve_pixel_outlier_task)
solve_diagonal_fill_task = _wrap_dynamic(solve_diagonal_fill_task)
