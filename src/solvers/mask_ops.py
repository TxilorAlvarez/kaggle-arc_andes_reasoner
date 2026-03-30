# src/solvers/mask_ops.py
from typing import Optional, List, Dict, Tuple
from collections import Counter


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


def _make_zero_grid(h: int, w: int):
    return [[0 for _ in range(w)] for _ in range(h)]


def _nonzero_colors(grid):
    return sorted(set(v for row in grid for v in row if v != 0))


def _color_mask(grid, color: int):
    h, w = len(grid), len(grid[0])
    return [[grid[r][c] == color for c in range(w)] for r in range(h)]


def _union_masks(mask_a, mask_b):
    h, w = len(mask_a), len(mask_a[0])
    return [[mask_a[r][c] or mask_b[r][c] for c in range(w)] for r in range(h)]


def _intersect_masks(mask_a, mask_b):
    h, w = len(mask_a), len(mask_a[0])
    return [[mask_a[r][c] and mask_b[r][c] for c in range(w)] for r in range(h)]


def _mask_bbox(mask):
    cells = [(r, c) for r in range(len(mask)) for c in range(len(mask[0])) if mask[r][c]]
    if not cells:
        return None
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs), max(cs)


def _crop_bbox(grid, bbox):
    if bbox is None:
        return None
    r1, c1, r2, c2 = bbox
    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def _dominant_nonzero_color(grid) -> Optional[int]:
    vals = [v for row in grid for v in row if v != 0]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def solve_crop_nonzero_mask(grid_input) -> Optional["Grid"]:
    """
    Recorta el bbox de todas las celdas no-cero.
    Similar a crop clásico, pero útil como familia DSL/mask explícita.
    """
    grid = _to_raw(grid_input)
    h, w = len(grid), len(grid[0])
    mask = [[grid[r][c] != 0 for c in range(w)] for r in range(h)]
    bbox = _mask_bbox(mask)
    if bbox is None:
        return None
    out = _crop_bbox(grid, bbox)
    if out == grid:
        return None
    return _wrap(out)


def solve_extract_dominant_color_mask(grid_input) -> Optional["Grid"]:
    """
    Extrae el bbox del color dominante no-cero.
    """
    grid = _to_raw(grid_input)
    color = _dominant_nonzero_color(grid)
    if color is None:
        return None
    mask = _color_mask(grid, color)
    bbox = _mask_bbox(mask)
    if bbox is None:
        return None
    out = _crop_bbox(grid, bbox)
    if out == grid:
        return None
    return _wrap(out)


def solve_union_two_colors_mask(grid_input) -> Optional["Grid"]:
    """
    Une las máscaras de dos colores no-cero y recorta su bbox conjunto.
    Solo aplica si existen exactamente dos colores no-cero.
    """
    grid = _to_raw(grid_input)
    colors = _nonzero_colors(grid)
    if len(colors) != 2:
        return None

    mask_a = _color_mask(grid, colors[0])
    mask_b = _color_mask(grid, colors[1])
    union = _union_masks(mask_a, mask_b)
    bbox = _mask_bbox(union)
    if bbox is None:
        return None

    out = _crop_bbox(grid, bbox)
    if out == grid:
        return None
    return _wrap(out)


def _infer_mask_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    """
    Reglas simples:
    - crop_nonzero
    - extract_dominant_color
    - union_two_colors_bbox
    """
    candidates = ["crop_nonzero", "extract_dominant_color", "union_two_colors_bbox"]
    valid = []

    for rule in candidates:
        ok = True

        for pair in train_pairs:
            inp = pair["input"]
            out = pair["output"]

            pred = None
            if rule == "crop_nonzero":
                h, w = len(inp), len(inp[0])
                mask = [[inp[r][c] != 0 for c in range(w)] for r in range(h)]
                bbox = _mask_bbox(mask)
                pred = _crop_bbox(inp, bbox) if bbox is not None else None

            elif rule == "extract_dominant_color":
                color = _dominant_nonzero_color(inp)
                if color is None:
                    pred = None
                else:
                    mask = _color_mask(inp, color)
                    bbox = _mask_bbox(mask)
                    pred = _crop_bbox(inp, bbox) if bbox is not None else None

            elif rule == "union_two_colors_bbox":
                colors = _nonzero_colors(inp)
                if len(colors) != 2:
                    pred = None
                else:
                    mask_a = _color_mask(inp, colors[0])
                    mask_b = _color_mask(inp, colors[1])
                    union = _union_masks(mask_a, mask_b)
                    bbox = _mask_bbox(union)
                    pred = _crop_bbox(inp, bbox) if bbox is not None else None

            if pred is None or pred != out:
                ok = False
                break

        if ok:
            valid.append(rule)

    if not valid:
        return None

    return {"rule": valid[0]}


def solve_mask_rule_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Solver dinámico de reglas simples sobre máscaras.
    """
    train_pairs = [{"input": _to_raw(p["input"]), "output": _to_raw(p["output"])} for p in task["train"]]
    inferred = _infer_mask_rule(train_pairs)
    if inferred is None:
        return None

    rule = inferred["rule"]
    preds = []

    for pair in task["test"]:
        inp = _to_raw(pair["input"])
        pred = None

        if rule == "crop_nonzero":
            h, w = len(inp), len(inp[0])
            mask = [[inp[r][c] != 0 for c in range(w)] for r in range(h)]
            bbox = _mask_bbox(mask)
            pred = _crop_bbox(inp, bbox) if bbox is not None else None

        elif rule == "extract_dominant_color":
            color = _dominant_nonzero_color(inp)
            if color is not None:
                mask = _color_mask(inp, color)
                bbox = _mask_bbox(mask)
                pred = _crop_bbox(inp, bbox) if bbox is not None else None

        elif rule == "union_two_colors_bbox":
            colors = _nonzero_colors(inp)
            if len(colors) == 2:
                mask_a = _color_mask(inp, colors[0])
                mask_b = _color_mask(inp, colors[1])
                union = _union_masks(mask_a, mask_b)
                bbox = _mask_bbox(union)
                pred = _crop_bbox(inp, bbox) if bbox is not None else None

        if pred is None:
            return None

        preds.append(pred)

    return preds