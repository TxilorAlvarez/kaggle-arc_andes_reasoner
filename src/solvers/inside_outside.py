# src/solvers/inside_outside.py
from typing import Optional, List, Tuple, Dict
from collections import Counter, deque

try:
    from src.io import Grid
except Exception:
    Grid = None


def _to_raw(grid_input):
    return grid_input.grid if hasattr(grid_input, "grid") else grid_input


def _wrap(grid):
    if Grid is not None:
        return Grid(grid=grid)
    return grid


def _copy_grid(grid):
    return [row[:] for row in grid]


def _find_background_color(grid: List[List[int]]) -> int:
    vals = [v for row in grid for v in row]
    if not vals:
        return 0
    return Counter(vals).most_common(1)[0][0]


def _find_frame_color(grid: List[List[int]]) -> Optional[int]:
    h, w = len(grid), len(grid[0])
    border = []

    for c in range(w):
        border.append(grid[0][c])
        border.append(grid[h - 1][c])
    for r in range(1, h - 1):
        border.append(grid[r][0])
        border.append(grid[r][w - 1])

    nonzero = [v for v in border if v != 0]
    if not nonzero:
        return None

    color, count = Counter(nonzero).most_common(1)[0]
    ratio = count / len(nonzero)
    return color if ratio >= 0.6 else None


def _flood_outside_mask(grid: List[List[int]], wall_color: int) -> List[List[bool]]:
    """
    Marca celdas alcanzables desde el borde sin cruzar wall_color.
    """
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    q = deque()

    for r in range(h):
        for c in [0, w - 1]:
            if not visited[r][c] and grid[r][c] != wall_color:
                visited[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in [0, h - 1]:
            if not visited[r][c] and grid[r][c] != wall_color:
                visited[r][c] = True
                q.append((r, c))

    while q:
        r, c = q.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                if not visited[nr][nc] and grid[nr][nc] != wall_color:
                    visited[nr][nc] = True
                    q.append((nr, nc))

    return visited


def _enclosed_cells(grid: List[List[int]], wall_color: int) -> List[Tuple[int, int]]:
    outside = _flood_outside_mask(grid, wall_color)
    h, w = len(grid), len(grid[0])
    enclosed = []

    for r in range(h):
        for c in range(w):
            if grid[r][c] != wall_color and not outside[r][c]:
                enclosed.append((r, c))

    return enclosed


def solve_inside_fill_static(grid_input) -> Optional["Grid"]:
    """
    Solver estático conservador:
    si detecta un frame/color de pared dominante y región encerrada vacía,
    rellena la región interior con el color dominante no-wall, no-bg.
    """
    grid = _to_raw(grid_input)
    h, w = len(grid), len(grid[0])

    if h < 3 or w < 3:
        return None

    wall_color = _find_frame_color(grid)
    if wall_color is None:
        return None

    enclosed = _enclosed_cells(grid, wall_color)
    if not enclosed:
        return None

    bg = _find_background_color(grid)
    vals = [v for row in grid for v in row if v not in (bg, wall_color)]
    if not vals:
        return None

    fill_color = Counter(vals).most_common(1)[0][0]
    out = _copy_grid(grid)

    changed = False
    for r, c in enclosed:
        if out[r][c] == bg:
            out[r][c] = fill_color
            changed = True

    if not changed:
        return None

    return _wrap(out)


def _infer_inside_outside_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    """
    Intenta inferir:
    - color de pared/frame
    - color a usar dentro de región encerrada
    Regla conservadora: solo si consistente.
    """
    inferred_wall = None
    inferred_fill = None

    for pair in train_pairs:
        inp = pair["input"]
        out = pair["output"]

        wall = _find_frame_color(inp)
        if wall is None:
            return None

        enclosed = _enclosed_cells(inp, wall)
        if not enclosed:
            return None

        fill_candidates = []
        for r, c in enclosed:
            fill_candidates.append(out[r][c])

        fill_candidates = [v for v in fill_candidates if v != wall]
        if not fill_candidates:
            return None

        fill = Counter(fill_candidates).most_common(1)[0][0]

        # verificar consistencia
        for r, c in enclosed:
            if out[r][c] != fill and inp[r][c] != out[r][c]:
                return None

        if inferred_wall is None:
            inferred_wall = wall
        elif inferred_wall != wall:
            return None

        if inferred_fill is None:
            inferred_fill = fill
        elif inferred_fill != fill:
            return None

    return {
        "wall_color": inferred_wall,
        "fill_color": inferred_fill,
    }


def solve_inside_outside_recolor(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico:
    aprende en train un patrón de recolor del interior encerrado por un frame.
    Aplica el color inferido a las regiones encerradas del test.
    """
    train_pairs = []
    for pair in task["train"]:
        train_pairs.append({
            "input": _to_raw(pair["input"]),
            "output": _to_raw(pair["output"]),
        })

    rule = _infer_inside_outside_rule(train_pairs)
    if rule is None:
        return None

    wall_color = rule["wall_color"]
    fill_color = rule["fill_color"]

    preds = []
    for pair in task["test"]:
        inp = _to_raw(pair["input"])
        enclosed = _enclosed_cells(inp, wall_color)
        if not enclosed:
            return None

        out = _copy_grid(inp)
        for r, c in enclosed:
            if out[r][c] != wall_color:
                out[r][c] = fill_color
        preds.append(out)

    return preds


def _wrap_dynamic_io(fn):
    """Wrap a solver that returns List[Grid] into dict format."""
    def wrapped(task):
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

solve_inside_outside_recolor = _wrap_dynamic_io(solve_inside_outside_recolor)
