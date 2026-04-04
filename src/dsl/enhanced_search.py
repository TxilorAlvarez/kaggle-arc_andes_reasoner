"""
Enhanced DSL patterns for ARC-AGI
Patrones adicionales de alto impacto
"""
from typing import Optional, List, Dict, Any, Tuple
import time

# ============================================================
# PATTERN 1: FLOOD FILL / CONECTIVIDAD
# ============================================================

def _flood_fill(grid, r, c, old_color, new_color, visited):
    """BFS flood fill"""
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    if r < 0 or r >= h or c < 0 or c >= w:
        return
    if visited[r][c] or grid[r][c] != old_color:
        return
    visited[r][c] = True
    grid[r][c] = new_color
    for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
        _flood_fill(grid, r+dr, c+dc, old_color, new_color, visited)

def _get_connected_components(grid, connectivity=4):
    """Retorna lista de componentes conectadas como conjuntos de (r,c,color)"""
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    visited = [[False]*w for _ in range(h)]
    components = []
    
    for r in range(h):
        for c in range(w):
            if not visited[r][c]:
                color = grid[r][c]
                component = []
                stack = [(r, c)]
                while stack:
                    cr, cc = stack.pop()
                    if cr < 0 or cr >= h or cc < 0 or cc >= w:
                        continue
                    if visited[cr][cc] or grid[cr][cc] != color:
                        continue
                    visited[cr][cc] = True
                    component.append((cr, cc, color))
                    for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
                        stack.append((cr+dr, cc+dc))
                    if connectivity == 8:
                        for dr, dc in [(1,1),(1,-1),(-1,1),(-1,-1)]:
                            stack.append((cr+dr, cc+dc))
                if component:
                    components.append(component)
    return components

# ============================================================
# PATTERN 2: SIMETRÍA AVANZADA
# ============================================================

def _detect_and_complete_symmetry(grid):
    """Detecta el eje de simetría y completa la grid"""
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    result = [row[:] for row in grid]
    
    # Probar simetría horizontal
    for r in range(h // 2):
        mirror_r = h - 1 - r
        for c in range(w):
            if result[r][c] == 0 and result[mirror_r][c] != 0:
                result[r][c] = result[mirror_r][c]
            elif result[mirror_r][c] == 0 and result[r][c] != 0:
                result[mirror_r][c] = result[r][c]
    return result

def _reflect_and_combine(grid):
    """Refleja y combina con el original"""
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    result = [row[:] for row in grid]
    flipped = [row[::-1] for row in grid]
    
    for r in range(h):
        for c in range(w):
            if result[r][c] == 0 and flipped[r][c] != 0:
                result[r][c] = flipped[r][c]
    return result

# ============================================================
# PATTERN 3: FILL INTERIOR DE OBJETOS
# ============================================================

def _fill_enclosed_regions(grid, fill_color=None):
    """Rellena regiones encerradas por un color de borde"""
    import copy
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    
    # Marcar todo lo alcanzable desde los bordes
    bg = grid[0][0]  # asume que esquina = background
    visited = [[False]*w for _ in range(h)]
    stack = []
    
    for r in range(h):
        for c in range(w):
            if (r == 0 or r == h-1 or c == 0 or c == w-1) and grid[r][c] == bg:
                stack.append((r, c))
    
    while stack:
        r, c = stack.pop()
        if r < 0 or r >= h or c < 0 or c >= w:
            continue
        if visited[r][c] or grid[r][c] != bg:
            continue
        visited[r][c] = True
        for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
            stack.append((r+dr, c+dc))
    
    result = copy.deepcopy(grid)
    fc = fill_color if fill_color is not None else 1
    for r in range(h):
        for c in range(w):
            if not visited[r][c] and grid[r][c] == bg:
                result[r][c] = fc
    return result

# ============================================================
# PATTERN 4: REPETICIÓN DE PATRONES / TILING INTELIGENTE
# ============================================================

def _find_minimal_tile(grid):
    """Encuentra el tile mínimo que se repite"""
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    
    for th in range(1, h+1):
        if h % th != 0:
            continue
        for tw in range(1, w+1):
            if w % tw != 0:
                continue
            tile = [grid[r][:tw] for r in range(th)]
            valid = True
            for r in range(h):
                for c in range(w):
                    if grid[r][c] != tile[r % th][c % tw]:
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                return tile
    return grid

# ============================================================
# PATTERN 5: MOVER OBJETOS POR REGLAS
# ============================================================

def _move_objects_to_gravity_target(grid, direction="down"):
    """Mueve objetos hacia un borde, apilando"""
    import copy
    result = copy.deepcopy(grid)
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    
    if direction == "down":
        for c in range(w):
            col = [result[r][c] for r in range(h)]
            non_zero = [x for x in col if x != 0]
            zeros = [0] * (h - len(non_zero))
            new_col = zeros + non_zero
            for r in range(h):
                result[r][c] = new_col[r]
    elif direction == "up":
        for c in range(w):
            col = [result[r][c] for r in range(h)]
            non_zero = [x for x in col if x != 0]
            zeros = [0] * (h - len(non_zero))
            new_col = non_zero + zeros
            for r in range(h):
                result[r][c] = new_col[r]
    elif direction == "right":
        for r in range(h):
            row = result[r]
            non_zero = [x for x in row if x != 0]
            zeros = [0] * (w - len(non_zero))
            result[r] = zeros + non_zero
    elif direction == "left":
        for r in range(h):
            row = result[r]
            non_zero = [x for x in row if x != 0]
            zeros = [0] * (w - len(non_zero))
            result[r] = non_zero + zeros
    
    return result

# ============================================================
# PATTERN 6: INFERENCIA DE REGLA COLOR → TRANSFORMACIÓN
# ============================================================

def _infer_color_rule(task: dict):
    """
    Infiere si hay un color 'señal' que determina la transformación.
    Ej: celda roja = aplicar rotación en esa región
    """
    train = task.get("train", [])
    if not train:
        return None
    
    # Detectar si input tiene un color único que no aparece en output
    signal_colors = []
    for pair in train:
        inp = pair["input"]
        out = pair["output"]
        inp_colors = set(c for row in inp for c in row)
        out_colors = set(c for row in out for c in row)
        unique_to_input = inp_colors - out_colors
        if unique_to_input:
            signal_colors.append(unique_to_input)
    
    if signal_colors:
        common_signals = signal_colors[0]
        for s in signal_colors[1:]:
            common_signals = common_signals & s
        if common_signals:
            return list(common_signals)[0]
    return None

# ============================================================
# PATTERN 7: COPIA DE PATRÓN CON TEMPLATE
# ============================================================

def _apply_template_pattern(grid, template, target_color=0):
    """
    Aplica un template: donde template tiene target_color,
    copia el patrón del grid
    """
    import copy
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    ht = len(template)
    wt = len(template[0]) if ht > 0 else 0
    
    if h != ht or w != wt:
        return None
    
    result = copy.deepcopy(grid)
    for r in range(h):
        for c in range(w):
            if template[r][c] == target_color:
                result[r][c] = target_color
    return result

# ============================================================
# PATTERN 8: SOLVER DE PATRONES DE CONTEO
# ============================================================

def _count_and_encode(grid):
    """Cuenta objetos de cada color y los codifica como grid de salida"""
    from collections import Counter
    flat = [c for row in grid for c in row if c != 0]
    counts = Counter(flat)
    
    if not counts:
        return grid
    
    max_count = max(counts.values())
    result = [[0]*max_count for _ in range(len(counts))]
    for i, (color, count) in enumerate(sorted(counts.items())):
        for j in range(count):
            result[i][j] = color
    return result

# ============================================================
# ENHANCED PROGRAM GENERATOR
# ============================================================

def generate_enhanced_programs(task: dict) -> List[List[Dict[str, Any]]]:
    """
    Genera programas adicionales basados en análisis de la tarea.
    Complementa los programas base del search.py original.
    """
    programs = []
    train = task.get("train", [])
    if not train:
        return programs
    
    # Analizar dimensiones input/output
    pair = train[0]
    try:
        inp = pair["input"]
        out = pair["output"]
        hi, wi = len(inp), len(inp[0]) if inp else 0
        ho, wo = len(out), len(out[0]) if out else 0
    except (KeyError, IndexError):
        return programs
    
    # CASO 1: Mismas dimensiones → transformaciones directas
    if hi == ho and wi == wo:
        # Completar simetría
        programs.append([{
            "name": "complete_symmetry",
            "fn": _detect_and_complete_symmetry,
            "mode": "grid"
        }])
        
        # Rellenar interior
        programs.append([{
            "name": "fill_enclosed",
            "fn": _fill_enclosed_regions,
            "mode": "grid"
        }])
        
        # Reflect and combine
        programs.append([{
            "name": "reflect_combine",
            "fn": _reflect_and_combine,
            "mode": "grid"
        }])
        
        # Gravity en 4 direcciones
        for direction in ["down", "up", "left", "right"]:
            programs.append([{
                "name": f"gravity_{direction}",
                "fn": lambda g, d=direction: _move_objects_to_gravity_target(g, d),
                "mode": "grid"
            }])
    
    # CASO 2: Output más pequeño → extracción/reducción
    if ho <= hi and wo <= wi:
        programs.append([{
            "name": "find_minimal_tile",
            "fn": _find_minimal_tile,
            "mode": "grid"
        }])
    
    # CASO 3: Detectar y usar color señal
    signal = _infer_color_rule(task)
    if signal is not None:
        # El color señal puede indicar qué transformar
        programs.append([{
            "name": f"remove_signal_color_{signal}",
            "fn": lambda g, s=signal: [[0 if c == s else c for c in row] for row in g],
            "mode": "grid"
        }])
    
    return programs