from collections import deque
from typing import List, Tuple, Dict, Any

from src.io import Grid
from src.grid_ops import grid_to_list, grid_size


def find_objects(grid: Grid, bg_color: int = 0) -> List[Dict[str, Any]]:
    """
    Encuentra objetos conectados por 4-vecindad y mismo color.

    Retorna una lista de dicts con:
    - color
    - pixels
    - bbox = (min_r, min_c, max_r, max_c)
    - height
    - width
    - area
    """
    g = grid_to_list(grid)
    h, w = grid_size(grid)

    if not g or h == 0 or w == 0:
        return []

    visited = set()
    objects: List[Dict[str, Any]] = []

    for r in range(h):
        for c in range(w):
            if (r, c) in visited:
                continue
            if g[r][c] == bg_color:
                continue

            color = g[r][c]
            q = deque([(r, c)])
            visited.add((r, c))
            pixels: List[Tuple[int, int]] = []

            while q:
                curr_r, curr_c = q.popleft()
                pixels.append((curr_r, curr_c))

                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = curr_r + dr, curr_c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if (nr, nc) not in visited and g[nr][nc] == color:
                            visited.add((nr, nc))
                            q.append((nr, nc))

            if not pixels:
                continue

            min_r = min(p[0] for p in pixels)
            max_r = max(p[0] for p in pixels)
            min_c = min(p[1] for p in pixels)
            max_c = max(p[1] for p in pixels)

            obj = {
                "color": color,
                "pixels": pixels,
                "bbox": (min_r, min_c, max_r, max_c),
                "height": max_r - min_r + 1,
                "width": max_c - min_c + 1,
                "area": len(pixels),
            }
            objects.append(obj)

    return objects