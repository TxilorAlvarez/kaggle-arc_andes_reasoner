# src/solvers/construction.py
"""Solvers CONSTRUCTIVOS: generan grids nuevos, no transforman inputs."""
from typing import Optional, List, Set, Tuple
from collections import Counter
from src.io import Grid
from src.objects import find_objects, get_bbox
from src.grid_ops import make_grid


def _is_enclosed_region(grid: List[List[int]], region: Set[Tuple[int, int]], 
                        border_colors: Set[int]) -> bool:
    """Verifica si una región está completamente rodeada por colores de borde."""
    rows, cols = len(grid), len(grid[0]) if grid else 0
    for r, c in region:
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if (nr, nc) not in region and grid[nr][nc] not in border_colors:
                    return False  # Vecino fuera de región no es borde válido
            # Si está en borde de grid, consideramos que "exterior" no es válido
    return True


def _find_enclosed_regions(grid: List[List[int]], 
                          border_color: int) -> List[Set[Tuple[int, int]]]:
    """Encuentra regiones de 0 (background) completamente rodeadas por border_color."""
    if not grid or not grid[0]:
        return []
    
    rows, cols = len(grid), len(grid[0])
    visited = [[False]*cols for _ in range(rows)]
    regions = []
    
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 0 and not visited[r][c]:
                # BFS para encontrar componente conexo de 0s
                region = set()
                stack = [(r, c)]
                visited[r][c] = True
                
                touches_border = False  # ¿Toca borde del grid? = no está encerrada
                
                while stack:
                    cr, cc = stack.pop()
                    region.add((cr, cc))
                    
                    # Verificar si toca borde del grid
                    if cr == 0 or cr == rows-1 or cc == 0 or cc == cols-1:
                        touches_border = True
                    
                    for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if not visited[nr][nc] and grid[nr][nc] == 0:
                                visited[nr][nc] = True
                                stack.append((nr, nc))
                
                if not touches_border:
                    # Verificar que esté rodeada por border_color
                    if _is_enclosed_by(grid, region, border_color):
                        regions.append(region)
    
    return regions


def _is_enclosed_by(grid: List[List[int]], region: Set[Tuple[int, int]], 
                    border_color: int) -> bool:
    """Verifica que todos los píxeles adyacentes a la región sean border_color."""
    rows, cols = len(grid), len(grid[0])
    for r, c in region:
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in region:
                if grid[nr][nc] != border_color:
                    return False
    return True


def solve_fill_enclosed(grid: Grid) -> Optional[Grid]:
    """
    Rellena regiones cerradas de 0 con el color que las encierra.
    Precondición: debe existir al menos una región 0 encerrada por un color.
    """
    if not grid.grid:
        return None
    
    # Detectar colores que podrían ser "marcos" (no 0, no background común)
    all_colors = set()
    for row in grid.grid:
        all_colors.update(row)
    
    candidate_borders = all_colors - {0}
    
    best_regions = []
    best_border_color = None
    
    for border_color in candidate_borders:
        regions = _find_enclosed_regions(grid.grid, border_color)
        if len(regions) > len(best_regions):
            best_regions = regions
            best_border_color = border_color
    
    if not best_regions or best_border_color is None:
        return None
    
    # Aplicar relleno
    result = [row[:] for row in grid.grid]
    for region in best_regions:
        for r, c in region:
            result[r][c] = best_border_color
    
    return Grid(grid=result)


def _extract_pattern_template(grid: List[List[int]], obj: dict) -> List[List[int]]:
    """Extrae el patrón de un objeto para replicación."""
    bbox = obj['bbox']  # (min_r, min_c, max_r, max_c)
    pattern = []
    for r in range(bbox[0], bbox[2] + 1):
        row = []
        for c in range(bbox[1], bbox[3] + 1):
            if (r, c) in obj['pixels']:
                row.append(obj['color'])
            else:
                row.append(0)  # transparente en template
        pattern.append(row)
    return pattern


def _replicate_pattern(pattern: List[List[int]], n_rows: int, n_cols: int) -> List[List[int]]:
    """Replica un patrón en grid de tamaño destino."""
    p_height, p_width = len(pattern), len(pattern[0]) if pattern else (0, 0)
    
    result = [[0]*n_cols for _ in range(n_rows)]
    
    for r in range(n_rows):
        for c in range(n_cols):
            pr = r % p_height
            pc = c % p_width
            if pattern[pr][pc] != 0:  # no transparente
                result[r][c] = pattern[pr][pc]
    
    return result


def solve_count_and_replicate(grid: Grid, task_train: Optional[List] = None) -> Optional[Grid]:
    """
    Detecta: N objetos de tipo A → replica patrón en grid N×M.
    Si se proporciona task_train, infiere tamaño output de ahí.
    """
    objects = find_objects(grid.grid)
    
    if len(objects) < 1:
        return None
    
    # Heurística 1: contar por color, buscar "indicador" único vs "ítems" múltiples
    color_counts = Counter(obj['color'] for obj in objects)
    
    # Estrategia A: hay exactamente 1 objeto de un color = indicador, resto = ítems
    single_color = None
    for color, count in color_counts.items():
        if count == 1:
            single_color = color
            break
    
    n_items = len(objects)
    if single_color:
        n_items = sum(1 for obj in objects if obj['color'] != single_color)
        # El indicador puede definir el patrón a replicar
        indicator_obj = next(o for o in objects if o['color'] == single_color)
        template = _extract_pattern_template(grid.grid, indicator_obj)
    else:
        # Sin indicador claro: usar objeto más común o más grande
        most_common = color_counts.most_common(1)[0][0]
        template_obj = next(o for o in objects if o['color'] == most_common)
        template = _extract_pattern_template(grid.grid, template_obj)
    
    # Inferir tamaño output: si tenemos train, usarlo; si no, heurística n_items × n_items
    if task_train and len(task_train) > 0:
        # Usar tamaño del primer output de train como hint
        train_out = task_train[0]['output']
        out_rows, out_cols = len(train_out), len(train_out[0]) if train_out else (n_items, n_items)
    else:
        # Heurística: grid cuadrado o lineal según disposición de objetos
        out_rows = out_cols = n_items
    
    # Generar output
    new_grid = _replicate_pattern(template, out_rows, out_cols)
    return Grid(grid=new_grid)


def solve_largest_as_frame(grid: Grid) -> Optional[Grid]:
    """
    El objeto más grande define el tamaño del output.
    Otros objetos se colocan relativamente dentro (o se ignora, depende de task).
    """
    objects = find_objects(grid.grid)
    if len(objects) < 2:
        return None
    
    # Encontrar objeto más grande por área de bbox
    def bbox_area(obj):
        bbox = obj['bbox']
        return (bbox[2] - bbox[0] + 1) * (bbox[3] - bbox[1] + 1)
    
    largest = max(objects, key=bbox_area)
    others = [o for o in objects if o != largest]
    
    # Crear output del tamaño del objeto más grande, posiblemente con contenido recoloreado
    lbbox = largest['bbox']
    out_h = lbbox[2] - lbbox[0] + 1
    out_w = lbbox[3] - lbbox[1] + 1
    
    # Inicializar con color del objeto más grande o con 0s
    result = [[largest['color']]*out_w for _ in range(out_h)]
    
    # Si hay objetos dentro del más grande, proyectarlos
    for other in others:
        # Verificar si está contenido
        ob = other['bbox']
        if (lbbox[0] <= ob[0] and ob[2] <= lbbox[2] and 
            lbbox[1] <= ob[1] and ob[3] <= lbbox[3]):
            # Proyectar relativo
            for r, c in other['pixels']:
                rel_r = r - lbbox[0]
                rel_c = c - lbbox[1]
                if 0 <= rel_r < out_h and 0 <= rel_c < out_w:
                    result[rel_r][rel_c] = other['color']
    
    return Grid(grid=result)