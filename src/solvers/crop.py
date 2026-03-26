from src.io import Grid
from src.grid_ops import grid_to_list
from src.objects import find_objects

def solve_crop(grid: Grid) -> Grid:
    """Recorta la imagen eliminando los bordes de fondo (color 0)."""
    g = grid_to_list(grid)
    objs = find_objects(grid, bg_color=0)
    if not objs:
        return Grid(grid=g)  # Si está vacío, devuelve igual
    
    min_r = min(obj['bbox'][0] for obj in objs)
    max_r = max(obj['bbox'][2] for obj in objs)
    min_c = min(obj['bbox'][1] for obj in objs)
    max_c = max(obj['bbox'][3] for obj in objs)
    
    cropped = []
    for r in range(min_r, max_r + 1):
        cropped.append(g[r][min_c:max_c + 1])
    return Grid(grid=cropped)