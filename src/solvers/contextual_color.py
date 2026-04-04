"""
Fase 10/12: Contextual color solvers.

Contrato dinámico unificado:
{
    "train_predictions": [...],
    "test_predictions": [...]
}
o None
"""

from typing import Optional, List, Dict, Tuple, Any
from src.grid_ops import grid_to_list


# ============================================================
# HELPERS
# ============================================================

def _to_list(x):
    return grid_to_list(x)


def _same_shape(a, b) -> bool:
    return len(a) == len(b) and len(a[0]) == len(b[0])


def _majority_neighbor_color(grid: List[List[int]], r: int, c: int) -> Optional[int]:
    h, w = len(grid), len(grid[0])
    counts = {}
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            color = grid[nr][nc]
            if color != 0:
                counts[color] = counts.get(color, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda x: (x[1], x[0]))[0]


def _bbox_nonzero(grid: List[List[int]]) -> Optional[Tuple[int, int, int, int]]:
    cells = [(r, c) for r in range(len(grid)) for c in range(len(grid[0])) if grid[r][c] != 0]
    if not cells:
        return None
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs), max(cs)


def _pack(train_predictions, test_predictions, mode: str) -> Dict[str, Any]:
    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "solver_mode": mode,
    }


# ============================================================
# DYNAMIC SOLVERS
# ============================================================

def solve_recolor_inside_bbox_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]
    learned = None

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if not _same_shape(inp, out):
            return None

        bbox = _bbox_nonzero(inp)
        if bbox is None:
            return None
        r1, c1, r2, c2 = bbox

        local_mapping = {}
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                inside = r1 <= r <= r2 and c1 <= c <= c2
                if inside and inp[r][c] != out[r][c]:
                    if inp[r][c] in local_mapping and local_mapping[inp[r][c]] != out[r][c]:
                        return None
                    local_mapping[inp[r][c]] = out[r][c]
                elif not inside and inp[r][c] != out[r][c]:
                    return None

        if not local_mapping:
            return None

        if learned is None:
            learned = local_mapping
        elif learned != local_mapping:
            return None

    if learned is None:
        return None

    train_predictions = []
    for pair in train:
        g = _to_list(pair["input"])
        bbox = _bbox_nonzero(g)
        if bbox is None:
            return None
        r1, c1, r2, c2 = bbox
        pred = [row[:] for row in g]
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                pred[r][c] = learned.get(g[r][c], g[r][c])
        if pred != _to_list(pair["output"]):
            return None
        train_predictions.append(pred)

    test_predictions = []
    for pair in task["test"]:
        g = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        bbox = _bbox_nonzero(g)
        if bbox is None:
            return None
        r1, c1, r2, c2 = bbox
        pred = [row[:] for row in g]
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                pred[r][c] = learned.get(g[r][c], g[r][c])
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "recolor_inside_bbox")


def solve_recolor_by_neighbor_majority_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]

    def transform(g):
        h, w = len(g), len(g[0])
        pred = [row[:] for row in g]
        changed = False
        for r in range(h):
            for c in range(w):
                maj = _majority_neighbor_color(g, r, c)
                if maj is not None and g[r][c] != maj:
                    pred[r][c] = maj
                    changed = True
        return pred, changed

    train_predictions = []
    any_change = False

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if not _same_shape(inp, out):
            return None

        pred, changed = transform(inp)
        if pred != out:
            return None
        any_change = any_change or changed
        train_predictions.append(pred)

    if not any_change:
        return None

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        pred, _ = transform(inp)
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "neighbor_majority")


def solve_fill_zero_with_border_color_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]
    learned_color = None

    def dominant_border_color(inp):
        h, w = len(inp), len(inp[0])
        border_cells = []

        for c in range(w):
            border_cells.append(inp[0][c])
            border_cells.append(inp[h - 1][c])
        for r in range(1, h - 1):
            border_cells.append(inp[r][0])
            border_cells.append(inp[r][w - 1])

        border_counts = {}
        for v in border_cells:
            if v != 0:
                border_counts[v] = border_counts.get(v, 0) + 1

        if not border_counts:
            return None
        return max(border_counts.items(), key=lambda x: (x[1], x[0]))[0]

    train_predictions = []

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if not _same_shape(inp, out):
            return None

        color = dominant_border_color(inp)
        if color is None:
            return None

        if learned_color is None:
            learned_color = color
        elif learned_color != color:
            return None

        h, w = len(inp), len(inp[0])
        pred = [row[:] for row in inp]
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if pred[r][c] == 0:
                    pred[r][c] = color

        if pred != out:
            return None

        train_predictions.append(pred)

    if learned_color is None:
        return None

    test_predictions = []
    for pair in task["test"]:
        g = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        h, w = len(g), len(g[0])
        pred = [row[:] for row in g]
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if pred[r][c] == 0:
                    pred[r][c] = learned_color
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "fill_zero_with_border_color")