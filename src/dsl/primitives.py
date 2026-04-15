"""
src/dsl/primitives.py
Operaciones atómicas sobre grids ARC.
Cada primitiva: Grid -> Grid (o Grid + param -> Grid)
Son los bloques de construcción del DSL search engine.
"""
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Callable 

Grid = List[List[int]]


# ================================================================
# UTILIDADES INTERNAS
# ================================================================

def _g(grid: Grid) -> List[List[int]]:
    """Copia profunda segura."""
    return [row[:] for row in grid]

def _np(grid: Grid):
    return np.array(grid, dtype=np.int32)

def _from_np(arr) -> Grid:
    return arr.tolist()

def _h(grid: Grid) -> int:
    return len(grid)

def _w(grid: Grid) -> int:
    return len(grid[0]) if grid else 0

def _colors(grid: Grid) -> List[int]:
    seen = set()
    for row in grid:
        for c in row:
            seen.add(c)
    return sorted(seen)

def _bg(grid: Grid) -> int:
    """Color de fondo = el más frecuente."""
    from collections import Counter
    flat = [c for row in grid for c in row]
    return Counter(flat).most_common(1)[0][0]


# ================================================================
# GRUPO 1: TRANSFORMACIONES GEOMÉTRICAS
# ================================================================

def mirror_h(grid: Grid) -> Grid:
    """Espejo horizontal (flip left-right)."""
    return [row[::-1] for row in grid]

def mirror_v(grid: Grid) -> Grid:
    """Espejo vertical (flip up-down)."""
    return grid[::-1]

def rotate_90(grid: Grid) -> Grid:
    """Rotación 90° horario."""
    return _from_np(np.rot90(_np(grid), k=-1))

def rotate_180(grid: Grid) -> Grid:
    return _from_np(np.rot90(_np(grid), k=2))

def rotate_270(grid: Grid) -> Grid:
    return _from_np(np.rot90(_np(grid), k=1))

def transpose(grid: Grid) -> Grid:
    return _from_np(_np(grid).T)

def transpose_anti(grid: Grid) -> Grid:
    """Transponer sobre la anti-diagonal."""
    return rotate_90(mirror_h(grid))

def identity(grid: Grid) -> Grid:
    return _g(grid)


# ================================================================
# GRUPO 2: ESCALADO Y TILING
# ================================================================

def scale_2x(grid: Grid) -> Grid:
    """Escalar 2x (cada celda → bloque 2x2)."""
    out = []
    for row in grid:
        new_row = []
        for c in row:
            new_row.extend([c, c])
        out.append(new_row)
        out.append(new_row[:])
    return out

def scale_3x(grid: Grid) -> Grid:
    out = []
    for row in grid:
        new_row = []
        for c in row:
            new_row.extend([c, c, c])
        out.extend([new_row[:], new_row[:], new_row[:]])
    return out

def tile_2x2(grid: Grid) -> Grid:
    """Repetir el grid en mosaico 2x2."""
    row_tile = [row + row for row in grid]
    return row_tile + row_tile

def tile_3x3(grid: Grid) -> Grid:
    row_tile = [row * 3 for row in grid]
    return row_tile * 3

def upscale_by_factor(grid: Grid, factor: int) -> Grid:
    """Escalar por factor arbitrario."""
    out = []
    for row in grid:
        new_row = []
        for c in row:
            new_row.extend([c] * factor)
        for _ in range(factor):
            out.append(new_row[:])
    return out

def downscale_2x(grid: Grid) -> Grid:
    """Reducir 2x tomando cada 2 píxeles."""
    h, w = _h(grid), _w(grid)
    return [[grid[r][c] for c in range(0, w, 2)] for r in range(0, h, 2)]


# ================================================================
# GRUPO 3: CROP Y PADDING
# ================================================================

def crop_to_content(grid: Grid) -> Grid:
    """Recortar eliminando filas/columnas de fondo (color 0)."""
    bg = 0
    rows = [i for i, row in enumerate(grid) if any(c != bg for c in row)]
    cols = [j for j in range(_w(grid)) if any(grid[i][j] != bg for i in range(_h(grid)))]
    if not rows or not cols:
        return grid
    return [grid[i][cols[0]:cols[-1]+1] for i in rows]

def crop_bbox(grid: Grid, r1: int, c1: int, r2: int, c2: int) -> Grid:
    return [row[c1:c2+1] for row in grid[r1:r2+1]]

def pad_grid(grid: Grid, pad: int, color: int = 0) -> Grid:
    h, w = _h(grid), _w(grid)
    new_w = w + 2 * pad
    top_bot = [[color] * new_w]
    out = top_bot * pad
    for row in grid:
        out.append([color] * pad + row + [color] * pad)
    out += top_bot * pad
    return out


# ================================================================
# GRUPO 4: RECOLOR
# ================================================================

def recolor(grid: Grid, from_color: int, to_color: int) -> Grid:
    return [[to_color if c == from_color else c for c in row] for row in grid]

def recolor_all_nonzero(grid: Grid, color: int) -> Grid:
    return [[color if c != 0 else 0 for c in row] for row in grid]

def invert_colors_binary(grid: Grid) -> Grid:
    """Intercambiar 0 y el color más frecuente no-cero."""
    colors = [c for row in grid for c in row if c != 0]
    if not colors:
        return grid
    from collections import Counter
    main_color = Counter(colors).most_common(1)[0][0]
    return [[0 if c == main_color else (main_color if c == 0 else c) for c in row] for row in grid]

def swap_colors(grid: Grid, c1: int, c2: int) -> Grid:
    out = _g(grid)
    for r in range(_h(grid)):
        for c in range(_w(grid)):
            if out[r][c] == c1:
                out[r][c] = c2
            elif out[r][c] == c2:
                out[r][c] = c1
    return out

def map_colors(grid: Grid, mapping: Dict[int, int]) -> Grid:
    return [[mapping.get(c, c) for c in row] for row in grid]


# ================================================================
# GRUPO 5: OPERACIONES DE RELLENO
# ================================================================

def flood_fill(grid: Grid, r: int, c: int, new_color: int) -> Grid:
    out = _g(grid)
    h, w = _h(out), _w(out)
    old_color = out[r][c]
    if old_color == new_color:
        return out
    stack = [(r, c)]
    while stack:
        cr, cc = stack.pop()
        if 0 <= cr < h and 0 <= cc < w and out[cr][cc] == old_color:
            out[cr][cc] = new_color
            stack.extend([(cr+1,cc),(cr-1,cc),(cr,cc+1),(cr,cc-1)])
    return out

def fill_enclosed(grid: Grid, fill_color: int = 1) -> Grid:
    """Rellenar regiones completamente encerradas."""
    h, w = _h(grid), _w(grid)
    bg = _bg(grid)
    visited = [[False]*w for _ in range(h)]
    # BFS desde bordes
    from collections import deque
    q = deque()
    for r in range(h):
        for c in [0, w-1]:
            if grid[r][c] == bg and not visited[r][c]:
                q.append((r,c)); visited[r][c] = True
    for c in range(w):
        for r in [0, h-1]:
            if grid[r][c] == bg and not visited[r][c]:
                q.append((r,c)); visited[r][c] = True
    while q:
        r, c = q.popleft()
        for dr, dc in [(1,0),(-1,0),(0,1),(0,-1)]:
            nr, nc = r+dr, c+dc
            if 0<=nr<h and 0<=nc<w and not visited[nr][nc] and grid[nr][nc]==bg:
                visited[nr][nc] = True
                q.append((nr,nc))
    out = _g(grid)
    for r in range(h):
        for c in range(w):
            if grid[r][c] == bg and not visited[r][c]:
                out[r][c] = fill_color
    return out

def fill_background(grid: Grid, color: int) -> Grid:
    bg = _bg(grid)
    return recolor(grid, bg, color)


# ================================================================
# GRUPO 6: OBJETOS
# ================================================================

def extract_objects_raw(grid: Grid) -> List[Dict]:
    """Extraer objetos conectados (4-conectividad)."""
    h, w = _h(grid), _w(grid)
    bg = _bg(grid)
    visited = [[False]*w for _ in range(h)]
    objects = []

    for sr in range(h):
        for sc in range(w):
            if grid[sr][sc] != bg and not visited[sr][sc]:
                color = grid[sr][sc]
                cells = []
                stack = [(sr, sc)]
                while stack:
                    r, c = stack.pop()
                    if 0<=r<h and 0<=c<w and not visited[r][c] and grid[r][c]==color:
                        visited[r][c] = True
                        cells.append((r,c))
                        stack.extend([(r+1,c),(r-1,c),(r,c+1),(r,c-1)])
                if cells:
                    rs = [r for r,_ in cells]
                    cs = [c for _,c in cells]
                    objects.append({
                        "color": color,
                        "cells": cells,
                        "size": len(cells),
                        "bbox": (min(rs), min(cs), max(rs), max(cs))
                    })
    return objects

def select_largest_object(grid: Grid) -> Grid:
    """Retornar grid con solo el objeto más grande."""
    objs = extract_objects_raw(grid)
    if not objs:
        return grid
    obj = max(objs, key=lambda o: o["size"])
    h, w = _h(grid), _w(grid)
    out = [[0]*w for _ in range(h)]
    for r, c in obj["cells"]:
        out[r][c] = obj["color"]
    return out

def select_smallest_object(grid: Grid) -> Grid:
    objs = extract_objects_raw(grid)
    if not objs:
        return grid
    obj = min(objs, key=lambda o: o["size"])
    h, w = _h(grid), _w(grid)
    out = [[0]*w for _ in range(h)]
    for r, c in obj["cells"]:
        out[r][c] = obj["color"]
    return out

def count_objects(grid: Grid) -> int:
    return len(extract_objects_raw(grid))

def render_object_cropped(grid: Grid, obj: Dict) -> Grid:
    r1, c1, r2, c2 = obj["bbox"]
    h, w = r2-r1+1, c2-c1+1
    out = [[0]*w for _ in range(h)]
    for r, c in obj["cells"]:
        out[r-r1][c-c1] = obj["color"]
    return out


# ================================================================
# GRUPO 7: SIMETRÍA Y PATRONES
# ================================================================

def make_symmetric_h(grid: Grid) -> Grid:
    """Hacer el grid simétrico horizontalmente (mitad izquierda → derecha)."""
    out = _g(grid)
    w = _w(grid)
    for row in out:
        for c in range(w//2, w):
            row[c] = row[w-1-c]
    return out

def make_symmetric_v(grid: Grid) -> Grid:
    h = _h(grid)
    out = _g(grid)
    for r in range(h//2, h):
        out[r] = out[h-1-r][:]
    return out

def complete_pattern_tiling(grid: Grid) -> Grid:
    """Detectar y completar tiling si el grid tiene estructura repetitiva."""
    h, w = _h(grid), _w(grid)
    # Buscar periodo horizontal
    for ph in range(1, h//2+1):
        if h % ph == 0:
            tile = grid[:ph]
            reconstructed = tile * (h // ph)
            if reconstructed == grid:
                return tile
    return grid


# ================================================================
# GRUPO 8: MÁSCARAS Y OPERACIONES BOOLEANAS
# ================================================================

def overlay_and(grid_a: Grid, grid_b: Grid) -> Grid:
    h, w = _h(grid_a), _w(grid_a)
    return [[grid_a[r][c] if (grid_a[r][c] != 0 and grid_b[r][c] != 0) else 0
             for c in range(w)] for r in range(h)]

def overlay_or(grid_a: Grid, grid_b: Grid) -> Grid:
    h, w = _h(grid_a), _w(grid_a)
    return [[grid_a[r][c] if grid_a[r][c] != 0 else grid_b[r][c]
             for c in range(w)] for r in range(h)]

def overlay_xor(grid_a: Grid, grid_b: Grid) -> Grid:
    h, w = _h(grid_a), _w(grid_a)
    out = [[0]*w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            a, b = grid_a[r][c], grid_b[r][c]
            if (a != 0) != (b != 0):
                out[r][c] = a if a != 0 else b
    return out


# ================================================================
# GRUPO 9: GRAVEDAD Y MOVIMIENTO
# ================================================================

def gravity_down(grid: Grid) -> Grid:
    """Hacer caer todos los píxeles no-cero hacia abajo."""
    w = _w(grid)
    out = [[0]*w for _ in range(_h(grid))]
    for c in range(w):
        col = [grid[r][c] for r in range(_h(grid)) if grid[r][c] != 0]
        for i, val in enumerate(reversed(col)):
            out[_h(grid)-1-i][c] = val
    return out

def gravity_up(grid: Grid) -> Grid:
    w = _w(grid)
    out = [[0]*w for _ in range(_h(grid))]
    for c in range(w):
        col = [grid[r][c] for r in range(_h(grid)) if grid[r][c] != 0]
        for i, val in enumerate(col):
            out[i][c] = val
    return out

def gravity_left(grid: Grid) -> Grid:
    out = []
    for row in grid:
        nonzero = [c for c in row if c != 0]
        out.append(nonzero + [0]*(len(row)-len(nonzero)))
    return out

def gravity_right(grid: Grid) -> Grid:
    out = []
    for row in grid:
        nonzero = [c for c in row if c != 0]
        out.append([0]*(len(row)-len(nonzero)) + nonzero)
    return out


# ================================================================
# GRUPO 10: BORDER / FRAME
# ================================================================

def extract_border(grid: Grid) -> Grid:
    h, w = _h(grid), _w(grid)
    out = [[0]*w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if r == 0 or r == h-1 or c == 0 or c == w-1:
                out[r][c] = grid[r][c]
    return out

def extract_interior(grid: Grid) -> Grid:
    h, w = _h(grid), _w(grid)
    if h <= 2 or w <= 2:
        return grid
    return [row[1:-1] for row in grid[1:-1]]

def draw_border(grid: Grid, color: int) -> Grid:
    h, w = _h(grid), _w(grid)
    out = _g(grid)
    for c in range(w):
        out[0][c] = color
        out[h-1][c] = color
    for r in range(h):
        out[r][0] = color
        out[r][w-1] = color
    return out


def recolor_largest_object(grid: Grid, new_color: int) -> Grid:
    """Cambia el color del objeto más grande, deja el resto igual."""
    objs = extract_objects_raw(grid)
    if not objs: return grid
    largest = max(objs, key=lambda o: len(o["cells"]))
    out = [row[:] for row in grid]
    for r, c in largest["cells"]:
        out[r][c] = new_color
    return out

def remove_smallest_object(grid: Grid) -> Grid:
    """Elimina el objeto más pequeño (suele ser ruido/noise) pintándolo del color de fondo."""
    objs = extract_objects_raw(grid)
    if not objs: return grid
    smallest = min(objs, key=lambda o: len(o["cells"]))
    bg_color = _bg(grid)
    out = [row[:] for row in grid]
    for r, c in smallest["cells"]:
        out[r][c] = bg_color
    return out

def keep_color_mask(grid: Grid, color: int) -> Grid:
    """Deja solo los píxeles del color especificado, el resto a fondo."""
    bg_color = _bg(grid)
    return [[val if val == color else bg_color for val in row] for row in grid]

# ============================================
# PRIMITIVA 1: Flood fill por componente conexo
# ============================================
def extract_connected_components(grid, color=None, connectivity=4):
    """
    Extrae todos los componentes conexos de un grid.
    Si color=None, extrae de todos los colores (excepto 0=fondo).
    Retorna lista de dicts: [{'color': c, 'pixels': [(r,c),...], 'bbox': (r1,c1,r2,c2)}]
    """
    import numpy as np
    grid = np.array(grid)
    rows, cols = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    components = []
    
    dirs_4 = [(-1,0),(1,0),(0,-1),(0,1)]
    dirs_8 = dirs_4 + [(-1,-1),(-1,1),(1,-1),(1,1)]
    dirs = dirs_4 if connectivity == 4 else dirs_8
    
    for r in range(rows):
        for c in range(cols):
            if visited[r][c]:
                continue
            val = grid[r][c]
            if val == 0:  # fondo
                visited[r][c] = True
                continue
            if color is not None and val != color:
                visited[r][c] = True
                continue
            
            # BFS
            pixels = []
            queue = [(r, c)]
            visited[r][c] = True
            while queue:
                cr, cc = queue.pop(0)
                pixels.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and grid[nr][nc] == val:
                        visited[nr][nc] = True
                        queue.append((nr, nc))
            
            rs = [p[0] for p in pixels]
            cs = [p[1] for p in pixels]
            components.append({
                'color': int(val),
                'pixels': pixels,
                'bbox': (min(rs), min(cs), max(rs), max(cs)),
                'size': len(pixels)
            })
    
    return components


# ============================================
# PRIMITIVA 2: Dividir grid por líneas separadoras
# ============================================
def split_grid_by_separator(grid, sep_color=None):
    """
    Detecta líneas horizontales y verticales completas de un color
    y divide el grid en sub-grids.
    """
    import numpy as np
    grid = np.array(grid)
    rows, cols = grid.shape
    
    # Auto-detectar color separador si no se especifica
    if sep_color is None:
        for c in range(10):
            # Buscar filas completas de color c
            h_lines = [r for r in range(rows) if all(grid[r, :] == c)]
            v_lines = [col for col in range(cols) if all(grid[:, col] == c)]
            if len(h_lines) >= 1 or len(v_lines) >= 1:
                sep_color = c
                break
        if sep_color is None:
            return [grid.tolist()]
    
    # Encontrar filas y columnas separadoras
    h_seps = [r for r in range(rows) if all(grid[r, :] == sep_color)]
    v_seps = [c for c in range(cols) if all(grid[:, c] == sep_color)]
    
    # Crear rangos de filas
    row_ranges = []
    prev = 0
    for h in h_seps:
        if h > prev:
            row_ranges.append((prev, h))
        prev = h + 1
    if prev < rows:
        row_ranges.append((prev, rows))
    
    # Crear rangos de columnas
    col_ranges = []
    prev = 0
    for v in v_seps:
        if v > prev:
            col_ranges.append((prev, v))
        prev = v + 1
    if prev < cols:
        col_ranges.append((prev, cols))
    
    # Extraer sub-grids
    sub_grids = []
    for r1, r2 in row_ranges:
        row_of_grids = []
        for c1, c2 in col_ranges:
            sub = grid[r1:r2, c1:c2].tolist()
            row_of_grids.append(sub)
        sub_grids.append(row_of_grids)
    
    return sub_grids


# ============================================
# PRIMITIVA 3: Contar colores
# ============================================
def count_colors(grid, exclude_background=True):
    """Retorna dict {color: count} ordenado por frecuencia."""
    import numpy as np
    grid = np.array(grid)
    unique, counts = np.unique(grid, return_counts=True)
    result = {}
    for u, c in sorted(zip(unique, counts), key=lambda x: -x[1]):
        if exclude_background and u == 0:
            continue
        result[int(u)] = int(c)
    return result


# ============================================
# PRIMITIVA 4: Aplicar transformación por objeto
# ============================================
def apply_per_object(grid, transform_fn, background=0):
    """
    Extrae cada componente conexo, aplica transform_fn a cada uno,
    y recompone el grid.
    transform_fn recibe un sub-grid (recortado al bbox del objeto) 
    y retorna un sub-grid transformado.
    """
    import numpy as np
    grid = np.array(grid)
    result = np.full_like(grid, background)
    components = extract_connected_components(grid)
    
    for comp in components:
        r1, c1, r2, c2 = comp['bbox']
        # Extraer sub-grid del objeto
        sub = np.full((r2-r1+1, c2-c1+1), background, dtype=grid.dtype)
        for (r, c) in comp['pixels']:
            sub[r-r1][c-c1] = grid[r][c]
        
        # Aplicar transformación
        transformed = np.array(transform_fn(sub.tolist()))
        
        # Pegar de vuelta (centrado en el mismo bbox)
        tr, tc = transformed.shape
        for r in range(min(tr, result.shape[0]-r1)):
            for c in range(min(tc, result.shape[1]-c1)):
                if transformed[r][c] != background:
                    result[r1+r][c1+c] = transformed[r][c]
    
    return result.tolist()


# ============================================
# PRIMITIVA 5: Ordenar objetos por tamaño
# ============================================
def sort_objects_by_size(grid, descending=True):
    """Retorna lista de componentes ordenados por número de píxeles."""
    components = extract_connected_components(grid)
    return sorted(components, key=lambda x: x['size'], reverse=descending)

# ================================================================
# REGISTRO DE PRIMITIVAS
# ================================================================

# Primitivas que toman UN grid y retornan UN grid (las más buscables)
UNARY_PRIMITIVES: List[Tuple[str, Callable]] = [
    ("identity",          identity),
    ("mirror_h",          mirror_h),
    ("mirror_v",          mirror_v),
    ("rotate_90",         rotate_90),
    ("rotate_180",        rotate_180),
    ("rotate_270",        rotate_270),
    ("transpose",         transpose),
    ("transpose_anti",    transpose_anti),
    ("scale_2x",          scale_2x),
    ("scale_3x",          scale_3x),
    ("tile_2x2",          tile_2x2),
    ("tile_3x3",          tile_3x3),
    ("downscale_2x",      downscale_2x),
    ("crop_to_content",   crop_to_content),
    ("fill_enclosed",     fill_enclosed),
    ("select_largest",    select_largest_object),
    ("select_smallest",   select_smallest_object),
    ("gravity_down",      gravity_down),
    ("gravity_up",        gravity_up),
    ("gravity_left",      gravity_left),
    ("gravity_right",     gravity_right),
    ("extract_border",    extract_border),
    ("extract_interior",  extract_interior),
    ("make_symmetric_h",  make_symmetric_h),
    ("make_symmetric_v",  make_symmetric_v),
    ("complete_pattern",  complete_pattern_tiling),
    ("invert_binary",     invert_colors_binary),
    ("recolor_largest_object", recolor_largest_object),
    ("remove_smallest_object", remove_smallest_object),
    ("keep_color_mask", keep_color_mask),
    
]

PRIMITIVES = {
    # ... existentes ...
    'extract_connected_components': extract_connected_components,
    'split_grid_by_separator': split_grid_by_separator,
    'count_colors': count_colors,
    'apply_per_object': apply_per_object,
    'sort_objects_by_size': sort_objects_by_size,
}
# Para lookup rápido
PRIMITIVES_BY_NAME: Dict[str, Callable] = {name: fn for name, fn in UNARY_PRIMITIVES}

