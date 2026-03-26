from src.io import Grid
from src.grid_ops import grid_to_list
from src.objects import find_objects

def solve_largest_object(grid: Grid) -> Grid:
    """Encuentra el objeto más grande (ignorando el fondo 0) y lo extrae en su Bounding Box."""
    g = grid_to_list(grid)
    objs = find_objects(grid, bg_color=0)
    
    if not objs:
        return Grid(grid=g) # Falla segura
        
    # Ordenar por cantidad de pixeles (el más grande)
    largest = max(objs, key=lambda o: len(o['pixels']))
    min_r, min_c, max_r, max_c = largest['bbox']
    
    # Construir la nueva grilla solo con ese objeto
    cropped = []
    for r in range(min_r, max_r + 1):
        row = []
        for c in range(min_c, max_c + 1):
            if (r, c) in largest['pixels']:
                row.append(g[r][c])
            else:
                row.append(0) # Rellenar con negro lo que no es del objeto
        cropped.append(row)
        