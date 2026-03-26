from typing import List, Tuple, Set
from src.io import Grid
from src.grid_ops import grid_to_list, grid_size

def find_objects(grid: Grid, bg_color: int = 0) -> List[dict]:
    """Encuentra objetos conectados (mismo color) usando BFS."""
    g = grid_to_list(grid)
    h, w = grid_size(grid)
    visited = set()
    objects = []

    for r in range(h):
        for c in range(w):
            if (r, c) not in visited and g[r][c] != bg_color:
                color = g[r][c]
                q = [(r, c)]
                visited.add((r, c))
                pixels = []
                
                while q:
                    curr_r, curr_c = q.pop(0)
                    pixels.append((curr_r, curr_c))
                    # 4-vecinos
                    for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                        nr, nc = curr_r + dr, curr_c + dc
                        if 0 <= nr < h and 0 <= nc < w:
                            if (nr, nc) not in visited and g[nr][nc] == color:
                                visited.add((nr, nc))
                                q.append((nr, nc))
                
                min_r = min(p[0] for p in pixels)
                max_r = max(p[0] for p in pixels)
                min_c = min(p[1] for p in pixels)
                max_c = max(p[1] for p in pixels)
                
                objects.append({
                    'color': color,
                    'pixels': pixels,
                    'bbox': (min_r, min_c, max_r, max_c)
                })
    return objects