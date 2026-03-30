# src/solvers/minimal_tile.py
from typing import Optional, List, Dict, Tuple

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


def _subgrid(grid: List[List[int]], r0: int, c0: int, h: int, w: int) -> List[List[int]]:
    return [row[c0:c0 + w] for row in grid[r0:r0 + h]]


def _tile_repeat(tile: List[List[int]], out_h: int, out_w: int) -> List[List[int]]:
    th, tw = len(tile), len(tile[0])
    out = [[0 for _ in range(out_w)] for _ in range(out_h)]
    for r in range(out_h):
        for c in range(out_w):
            out[r][c] = tile[r % th][c % tw]
    return out


def _find_minimal_repeating_tile(grid: List[List[int]]) -> Optional[List[List[int]]]:
    h, w = len(grid), len(grid[0])

    for th in range(1, h + 1):
        if h % th != 0:
            continue
        for tw in range(1, w + 1):
            if w % tw != 0:
                continue

            tile = _subgrid(grid, 0, 0, th, tw)
            rebuilt = _tile_repeat(tile, h, w)
            if rebuilt == grid:
                return tile

    return None


def solve_extract_minimal_tile(grid_input) -> Optional["Grid"]:
    """
    Solver estático:
    si el grid completo es repetición perfecta de un tile menor,
    devuelve el tile mínimo.
    """
    grid = _to_raw(grid_input)
    tile = _find_minimal_repeating_tile(grid)
    if tile is None:
        return None

    if tile == grid:
        return None

    return _wrap(tile)


def _infer_minimal_tile_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    """
    Detecta dos modos:
    - extract: output = minimal tile del input
    - expand: output = repetición del input hasta tamaño output
    """
    inferred_mode = None

    for pair in train_pairs:
        inp = pair["input"]
        out = pair["output"]

        tile = _find_minimal_repeating_tile(inp)

        # Modo extract
        if tile is not None and tile == out:
            mode = "extract"
        else:
            # Modo expand: output es repetición del input
            pred_expand = _tile_repeat(inp, len(out), len(out[0]))
            if pred_expand == out:
                mode = "expand"
            else:
                return None

        if inferred_mode is None:
            inferred_mode = mode
        elif inferred_mode != mode:
            return None

    return {"mode": inferred_mode}


def solve_minimal_tile_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico:
    aprende si debe extraer el tile mínimo o expandir por repetición.
    """
    train_pairs = []
    for pair in task["train"]:
        train_pairs.append({
            "input": _to_raw(pair["input"]),
            "output": _to_raw(pair["output"]),
        })

    rule = _infer_minimal_tile_rule(train_pairs)
    if rule is None:
        return None

    mode = rule["mode"]
    preds = []

    for pair in task["test"]:
        inp = _to_raw(pair["input"])

        if mode == "extract":
            tile = _find_minimal_repeating_tile(inp)
            if tile is None:
                return None
            preds.append(tile)

        elif mode == "expand":
            # Para test, el tamaño de output es desconocido en ARC.
            # Este modo solo es útil si train enseña un factor fijo.
            return None
        else:
            return None

    return preds