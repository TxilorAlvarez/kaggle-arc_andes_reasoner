"""
Fase 13: Contextual color solvers — expanded.

Contrato dinámico unificado:
{
    "train_predictions": [...],
    "test_predictions": [...]
}
o None

Solvers incluidos:
EXISTENTES (corregidos):
  - solve_recolor_inside_bbox_task
  - solve_recolor_by_neighbor_majority_task
  - solve_fill_zero_with_border_color_task
  - solve_recolor_by_indicator (FIX: return None instead of {})

NUEVOS (Fase 13):
  - solve_global_color_map_task — robust pixel-level consistent color mapping
  - solve_fill_enclosed_regions_task — fill enclosed 0-regions with surrounding color
  - solve_symmetry_completion_task — complete h/v symmetry by filling
  - solve_majority_color_fill_task — replace 0 with majority non-zero color
  - solve_replace_color_pair_task — learn which single color gets replaced with which
  - solve_color_by_neighbor_count_task — color depends on number of non-zero neighbors
"""

from typing import Optional, List, Dict, Tuple, Any
from collections import Counter
from src.grid_ops import grid_to_list


# ============================================================
# HELPERS
# ============================================================

def _to_list(x):
    return grid_to_list(x)


def _get_input(pair):
    """Safely extract input grid from a pair dict or raw grid."""
    if isinstance(pair, dict):
        return _to_list(pair["input"])
    return _to_list(pair)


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


def _color_histogram(grid: List[List[int]]) -> Counter:
    return Counter(v for row in grid for v in row)


def _nonzero_histogram(grid: List[List[int]]) -> Counter:
    return Counter(v for row in grid for v in row if v != 0)


def _count_nonzero_neighbors(grid: List[List[int]], r: int, c: int) -> int:
    h, w = len(grid), len(grid[0])
    count = 0
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] != 0:
            count += 1
    return count


def _count_all_neighbors(grid: List[List[int]], r: int, c: int,
                          include_diag: bool = False) -> Counter:
    """Count colors of all neighbors."""
    h, w = len(grid), len(grid[0])
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if include_diag:
        dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    counts: Counter = Counter()
    for dr, dc in dirs:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            counts[grid[nr][nc]] += 1
    return counts


def _find_color_mapping(inp: List[List[int]], out: List[List[int]]) -> Optional[Dict[int, int]]:
    """
    Find a pixel-level consistent color mapping inp->out.
    Returns the mapping dict if consistent, None otherwise.
    """
    if not _same_shape(inp, out):
        return None
    mapping: Dict[int, int] = {}
    for r in range(len(inp)):
        for c in range(len(inp[0])):
            ci = inp[r][c]
            co = out[r][c]
            if ci in mapping:
                if mapping[ci] != co:
                    return None
            else:
                mapping[ci] = co
    return mapping


def _apply_color_mapping(grid: List[List[int]], mapping: Dict[int, int]) -> List[List[int]]:
    """Apply a color mapping to a grid."""
    return [[mapping.get(c, c) for c in row] for row in grid]


def _flood_fill_regions(grid: List[List[int]], target: int = 0) -> List[List[Tuple[int, int]]]:
    """
    Find all connected regions of a specific color.
    Returns list of regions, each region is a list of (r, c) coordinates.
    """
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    regions = []

    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] != target:
                continue
            region = []
            stack = [(r, c)]
            visited[r][c] = True
            while stack:
                cr, cc = stack.pop()
                region.append((cr, cc))
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and grid[nr][nc] == target:
                        visited[nr][nc] = True
                        stack.append((nr, nc))
            regions.append(region)
    return regions


def _region_border_colors(grid: List[List[int]], region: List[Tuple[int, int]]) -> Counter:
    """
    For a region of cells, find all non-zero colors adjacent to (but not in) the region.
    """
    h, w = len(grid), len(grid[0])
    region_set = set(region)
    border_colors: Counter = Counter()
    for r, c in region:
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in region_set:
                neighbor_color = grid[nr][nc]
                if neighbor_color != 0:
                    border_colors[neighbor_color] += 1
    return border_colors


def _is_region_enclosed(grid: List[List[int]], region: List[Tuple[int, int]]) -> bool:
    """Check if a region of 0s is enclosed (doesn't touch grid border)."""
    h, w = len(grid), len(grid[0])
    for r, c in region:
        if r == 0 or r == h - 1 or c == 0 or c == w - 1:
            return False
    return True


def _pack(train_predictions, test_predictions, mode: str) -> Dict[str, Any]:
    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "solver_mode": mode,
    }


# ============================================================
# EXISTING DYNAMIC SOLVERS (corrected)
# ============================================================

def solve_recolor_inside_bbox_task(task: dict) -> Optional[Dict[str, Any]]:
    """Recolor pixels inside the nonzero bounding box using a learned mapping."""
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
        g = _get_input(pair)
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
    """Replace each pixel with the majority color of its 4-neighbors."""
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
        inp = _get_input(pair)
        pred, _ = transform(inp)
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "neighbor_majority")


def solve_fill_zero_with_border_color_task(task: dict) -> Optional[Dict[str, Any]]:
    """Fill interior zeros with the dominant border color."""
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
        g = _get_input(pair)
        h, w = len(g), len(g[0])
        pred = [row[:] for row in g]
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if pred[r][c] == 0:
                    pred[r][c] = learned_color
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "fill_zero_with_border_color")


# ============================================================
# EXISTING: solve_recolor_by_indicator (FIXED: returns None not {})
# ============================================================

def solve_recolor_by_indicator(task: dict) -> Optional[Dict[str, Any]]:
    """
    Detects indicator patterns (rare color, singleton, marker)
    and uses them to determine recoloring rules.

    Strategies:
    1. Global consistent pixel-level color mapping
    2. Rare color as indicator — swap with background
    3. Singleton position determines rule (fill row/col/cross)
    """
    train = task.get("train", [])
    test = task.get("test", [])
    if not train or not test:
        return None

    # Check all shapes match
    all_same = all(
        _same_shape(_to_list(p["input"]), _to_list(p["output"]))
        for p in train
    )
    if not all_same:
        return None

    # ── STRATEGY 1: Global consistent color mapping ──

    global_map = None
    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        m = _find_color_mapping(inp, out)
        if m is None:
            global_map = None
            break
        if global_map is None:
            global_map = dict(m)
        else:
            for k, v in m.items():
                if k in global_map:
                    if global_map[k] != v:
                        global_map = None
                        break
                else:
                    global_map[k] = v
            if global_map is None:
                break

    if global_map and any(k != v for k, v in global_map.items()):
        train_preds = []
        valid = True
        for pair in train:
            inp = _to_list(pair["input"])
            out = _to_list(pair["output"])
            pred = _apply_color_mapping(inp, global_map)
            if pred != out:
                valid = False
                break
            train_preds.append(pred)

        if valid:
            test_preds = [_apply_color_mapping(_get_input(p), global_map) for p in test]
            return _pack(train_preds, test_preds, "recolor_by_indicator_global_map")

    # ── STRATEGY 2: Rare color swaps with background ──

    try:
        def _rarest_color(grid):
            c = _nonzero_histogram(grid)
            if not c:
                return None
            return min(c.keys(), key=lambda k: c[k])

        def _most_common_color(grid):
            c = _color_histogram(grid)
            if not c:
                return 0
            return max(c.keys(), key=lambda k: c[k])

        swap_valid = True
        train_preds_s2 = []
        for pair in train:
            inp = _to_list(pair["input"])
            out = _to_list(pair["output"])
            rare = _rarest_color(inp)
            bg = _most_common_color(inp)
            if rare is None:
                swap_valid = False
                break
            pred = []
            for row in inp:
                pred.append([rare if c == bg else (bg if c == rare else c) for c in row])
            if pred != out:
                swap_valid = False
                break
            train_preds_s2.append(pred)

        if swap_valid and train_preds_s2:
            test_preds = []
            for p in test:
                inp = _get_input(p)
                rare = _rarest_color(inp)
                bg = _most_common_color(inp)
                if rare is None:
                    test_preds.append(inp)
                else:
                    test_preds.append([
                        [rare if c == bg else (bg if c == rare else c) for c in row]
                        for row in inp
                    ])
            return _pack(train_preds_s2, test_preds, "recolor_by_indicator_rare_swap")
    except Exception:
        pass

    # ── STRATEGY 3: Singleton position determines fill ──

    try:
        singleton_data = []
        for pair in train:
            inp = _to_list(pair["input"])
            out = _to_list(pair["output"])
            cc = _color_histogram(inp)
            singletons = [color for color, count in cc.items() if count == 1 and color != 0]
            if not singletons:
                singleton_data = []
                break

            sc = singletons[0]
            sp = None
            for r, row in enumerate(inp):
                for ci, v in enumerate(row):
                    if v == sc:
                        sp = (r, ci)
                        break
                if sp:
                    break

            if sp is None:
                singleton_data = []
                break

            singleton_data.append({"sc": sc, "sp": sp, "inp": inp, "out": out})

        if singleton_data and len(singleton_data) == len(train):
            bg_color_fn = lambda grid: max(
                _color_histogram(grid).items(), key=lambda x: x[1]
            )[0]

            # 3a: Fill background with singleton color
            valid_3a = True
            train_preds_3a = []
            for sd in singleton_data:
                bg = bg_color_fn(sd["inp"])
                pred = [
                    [sd["sc"] if c == bg else c for c in row]
                    for row in sd["inp"]
                ]
                if pred != sd["out"]:
                    valid_3a = False
                    break
                train_preds_3a.append(pred)

            if valid_3a:
                test_preds = []
                for p in test:
                    inp = _get_input(p)
                    cc = _color_histogram(inp)
                    sings = [color for color, count in cc.items() if count == 1 and color != 0]
                    bg = bg_color_fn(inp)
                    sc = sings[0] if sings else 0
                    test_preds.append([
                        [sc if c == bg else c for c in row] for row in inp
                    ])
                return _pack(train_preds_3a, test_preds, "recolor_indicator_fill_bg")

            # 3b: Fill zeros in singleton's row
            valid_3b = True
            train_preds_3b = []
            for sd in singleton_data:
                pred = [list(row) for row in sd["inp"]]
                sr = sd["sp"][0]
                for ci in range(len(pred[sr])):
                    if pred[sr][ci] == 0:
                        pred[sr][ci] = sd["sc"]
                if pred != sd["out"]:
                    valid_3b = False
                    break
                train_preds_3b.append(pred)

            if valid_3b:
                test_preds = []
                for p in test:
                    inp = _get_input(p)
                    cc = _color_histogram(inp)
                    sings = [color for color, count in cc.items() if count == 1 and color != 0]
                    if not sings:
                        test_preds.append(inp)
                        continue
                    sc = sings[0]
                    sp = None
                    for r, row in enumerate(inp):
                        for ci, v in enumerate(row):
                            if v == sc:
                                sp = (r, ci)
                                break
                        if sp:
                            break
                    if sp is None:
                        test_preds.append(inp)
                        continue
                    pred = [list(row) for row in inp]
                    for ci in range(len(pred[sp[0]])):
                        if pred[sp[0]][ci] == 0:
                            pred[sp[0]][ci] = sc
                    test_preds.append(pred)
                return _pack(train_preds_3b, test_preds, "recolor_indicator_fill_row")

            # 3c: Fill zeros in singleton's column
            valid_3c = True
            train_preds_3c = []
            for sd in singleton_data:
                pred = [list(row) for row in sd["inp"]]
                sc_col = sd["sp"][1]
                for r in range(len(pred)):
                    if pred[r][sc_col] == 0:
                        pred[r][sc_col] = sd["sc"]
                if pred != sd["out"]:
                    valid_3c = False
                    break
                train_preds_3c.append(pred)

            if valid_3c:
                test_preds = []
                for p in test:
                    inp = _get_input(p)
                    cc = _color_histogram(inp)
                    sings = [color for color, count in cc.items() if count == 1 and color != 0]
                    if not sings:
                        test_preds.append(inp)
                        continue
                    sc = sings[0]
                    sp = None
                    for r, row in enumerate(inp):
                        for ci, v in enumerate(row):
                            if v == sc:
                                sp = (r, ci)
                                break
                        if sp:
                            break
                    if sp is None:
                        test_preds.append(inp)
                        continue
                    pred = [list(row) for row in inp]
                    for r in range(len(pred)):
                        if pred[r][sp[1]] == 0:
                            pred[r][sp[1]] = sc
                    test_preds.append(pred)
                return _pack(train_preds_3c, test_preds, "recolor_indicator_fill_col")

            # 3d: Fill zeros in singleton's row AND column (cross)
            valid_3d = True
            train_preds_3d = []
            for sd in singleton_data:
                pred = [list(row) for row in sd["inp"]]
                sr, sc_col = sd["sp"]
                for ci in range(len(pred[sr])):
                    if pred[sr][ci] == 0:
                        pred[sr][ci] = sd["sc"]
                for r in range(len(pred)):
                    if pred[r][sc_col] == 0:
                        pred[r][sc_col] = sd["sc"]
                if pred != sd["out"]:
                    valid_3d = False
                    break
                train_preds_3d.append(pred)

            if valid_3d:
                test_preds = []
                for p in test:
                    inp = _get_input(p)
                    cc = _color_histogram(inp)
                    sings = [color for color, count in cc.items() if count == 1 and color != 0]
                    if not sings:
                        test_preds.append(inp)
                        continue
                    sc = sings[0]
                    sp = None
                    for r, row in enumerate(inp):
                        for ci, v in enumerate(row):
                            if v == sc:
                                sp = (r, ci)
                                break
                        if sp:
                            break
                    if sp is None:
                        test_preds.append(inp)
                        continue
                    pred = [list(row) for row in inp]
                    for ci in range(len(pred[sp[0]])):
                        if pred[sp[0]][ci] == 0:
                            pred[sp[0]][ci] = sc
                    for r in range(len(pred)):
                        if pred[r][sp[1]] == 0:
                            pred[r][sp[1]] = sc
                    test_preds.append(pred)
                return _pack(train_preds_3d, test_preds, "recolor_indicator_fill_cross")

    except Exception:
        pass

    # All strategies failed
    return None


# ============================================================
# NEW FASE 13: solve_global_color_map_task
# ============================================================

def solve_global_color_map_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Robust per-pair color mapping: learns the mapping from each training pair
    independently and applies each pair's own mapping logic to test.

    Handles cases where the mapping differs per pair (e.g., depends on input palette).

    Strategy A: Same mapping across all pairs (most common)
    Strategy B: Per-pair mapping where mapping rule is deterministic from input
    """
    train = task["train"]
    test = task.get("test", [])
    if not train or not test:
        return None

    # Strategy A: same mapping across all pairs
    mappings = []
    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        m = _find_color_mapping(inp, out)
        if m is None:
            mappings = []
            break
        mappings.append(m)

    if mappings:
        # Check: all same mapping?
        ref = mappings[0]
        all_same = all(m == ref for m in mappings)
        if all_same and any(k != v for k, v in ref.items()):
            # Validate on train
            train_preds = []
            for pair in train:
                inp = _to_list(pair["input"])
                out = _to_list(pair["output"])
                pred = _apply_color_mapping(inp, ref)
                if pred != out:
                    return None
                train_preds.append(pred)
            test_preds = [_apply_color_mapping(_get_input(p), ref) for p in test]
            return _pack(train_preds, test_preds, "global_color_map_fixed")

    # Strategy B: mapping depends on input colors, but the RULE is consistent
    # E.g., "swap the two most frequent colors" or "map color X to color Y
    # where X is the rarest and Y is the second rarest"
    # We try several rule templates:

    # Rule B1: swap the two most frequent non-zero colors
    try:
        valid = True
        train_preds_b1 = []
        for pair in train:
            inp = _to_list(pair["input"])
            out = _to_list(pair["output"])
            if not _same_shape(inp, out):
                valid = False
                break
            hist = _nonzero_histogram(inp)
            if len(hist) < 2:
                valid = False
                break
            top2 = hist.most_common(2)
            c1, c2 = top2[0][0], top2[1][0]
            pred = [[c2 if v == c1 else (c1 if v == c2 else v) for v in row] for row in inp]
            if pred != out:
                valid = False
                break
            train_preds_b1.append(pred)

        if valid and train_preds_b1:
            test_preds = []
            for p in test:
                inp = _get_input(p)
                hist = _nonzero_histogram(inp)
                if len(hist) < 2:
                    test_preds.append(inp)
                    continue
                top2 = hist.most_common(2)
                c1, c2 = top2[0][0], top2[1][0]
                test_preds.append([
                    [c2 if v == c1 else (c1 if v == c2 else v) for v in row]
                    for row in inp
                ])
            return _pack(train_preds_b1, test_preds, "global_color_map_swap_top2")
    except Exception:
        pass

    # Rule B2: rarest non-zero -> second rarest non-zero
    try:
        valid = True
        train_preds_b2 = []
        for pair in train:
            inp = _to_list(pair["input"])
            out = _to_list(pair["output"])
            if not _same_shape(inp, out):
                valid = False
                break
            hist = _nonzero_histogram(inp)
            if len(hist) < 2:
                valid = False
                break
            by_freq = hist.most_common()
            rarest = by_freq[-1][0]
            second_rarest = by_freq[-2][0]
            pred = [[second_rarest if v == rarest else v for v in row] for row in inp]
            if pred != out:
                valid = False
                break
            train_preds_b2.append(pred)

        if valid and train_preds_b2:
            test_preds = []
            for p in test:
                inp = _get_input(p)
                hist = _nonzero_histogram(inp)
                if len(hist) < 2:
                    test_preds.append(inp)
                    continue
                by_freq = hist.most_common()
                rarest = by_freq[-1][0]
                second_rarest = by_freq[-2][0]
                test_preds.append([
                    [second_rarest if v == rarest else v for v in row] for row in inp
                ])
            return _pack(train_preds_b2, test_preds, "global_color_map_rarest_to_second")
    except Exception:
        pass

    return None


# ============================================================
# NEW FASE 13: solve_fill_enclosed_regions_task
# ============================================================

def solve_fill_enclosed_regions_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Fill enclosed zero-regions with the dominant border color of that region.
    Very common ARC pattern: holes inside shapes get filled.
    """
    train = task["train"]
    test = task.get("test", [])
    if not train or not test:
        return None

    def transform(grid: List[List[int]]) -> List[List[int]]:
        pred = [row[:] for row in grid]
        regions = _flood_fill_regions(grid, target=0)
        for region in regions:
            if not _is_region_enclosed(grid, region):
                continue
            border_colors = _region_border_colors(grid, region)
            if not border_colors:
                continue
            fill_color = border_colors.most_common(1)[0][0]
            for r, c in region:
                pred[r][c] = fill_color
        return pred

    # Validate on train
    train_preds = []
    any_change = False
    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        if not _same_shape(inp, out):
            return None
        pred = transform(inp)
        if pred != out:
            return None
        if pred != inp:
            any_change = True
        train_preds.append(pred)

    if not any_change:
        return None

    test_preds = [transform(_get_input(p)) for p in test]
    return _pack(train_preds, test_preds, "fill_enclosed_regions")


# ============================================================
# NEW FASE 13: solve_symmetry_completion_task
# ============================================================

def solve_symmetry_completion_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Complete a grid to be horizontally or vertically symmetric.
    Fills 0-cells to make the grid symmetric. Common ARC pattern.
    """
    train = task["train"]
    test = task.get("test", [])
    if not train or not test:
        return None

    def complete_h_sym(grid: List[List[int]]) -> List[List[int]]:
        """Make grid horizontally symmetric (left-right mirror)."""
        h, w = len(grid), len(grid[0])
        pred = [row[:] for row in grid]
        for r in range(h):
            for c in range(w):
                mirror_c = w - 1 - c
                if pred[r][c] == 0 and pred[r][mirror_c] != 0:
                    pred[r][c] = pred[r][mirror_c]
                elif pred[r][c] != 0 and pred[r][mirror_c] == 0:
                    pred[r][mirror_c] = pred[r][c]
        return pred

    def complete_v_sym(grid: List[List[int]]) -> List[List[int]]:
        """Make grid vertically symmetric (top-bottom mirror)."""
        h, w = len(grid), len(grid[0])
        pred = [row[:] for row in grid]
        for r in range(h):
            mirror_r = h - 1 - r
            for c in range(w):
                if pred[r][c] == 0 and pred[mirror_r][c] != 0:
                    pred[r][c] = pred[mirror_r][c]
                elif pred[r][c] != 0 and pred[mirror_r][c] == 0:
                    pred[mirror_r][c] = pred[r][c]
        return pred

    def complete_both_sym(grid: List[List[int]]) -> List[List[int]]:
        """Complete both h and v symmetry."""
        pred = complete_h_sym(grid)
        pred = complete_v_sym(pred)
        # Second pass to catch cross-dependencies
        pred = complete_h_sym(pred)
        pred = complete_v_sym(pred)
        return pred

    # Try each symmetry type
    for name, fn in [
        ("h_sym", complete_h_sym),
        ("v_sym", complete_v_sym),
        ("hv_sym", complete_both_sym),
    ]:
        valid = True
        any_change = False
        train_preds = []
        for pair in train:
            inp = _to_list(pair["input"])
            out = _to_list(pair["output"])
            if not _same_shape(inp, out):
                valid = False
                break
            pred = fn(inp)
            if pred != out:
                valid = False
                break
            if pred != inp:
                any_change = True
            train_preds.append(pred)

        if valid and any_change:
            test_preds = [fn(_get_input(p)) for p in test]
            return _pack(train_preds, test_preds, f"symmetry_completion_{name}")

    return None


# ============================================================
# NEW FASE 13: solve_majority_color_fill_task
# ============================================================

def solve_majority_color_fill_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Replace all 0s with the majority non-zero color in the grid.
    Simple but surprisingly common in ARC.
    """
    train = task["train"]
    test = task.get("test", [])
    if not train or not test:
        return None

    def transform(grid: List[List[int]]) -> Optional[List[List[int]]]:
        hist = _nonzero_histogram(grid)
        if not hist:
            return None
        majority = hist.most_common(1)[0][0]
        return [[majority if v == 0 else v for v in row] for row in grid]

    train_preds = []
    any_change = False
    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        if not _same_shape(inp, out):
            return None
        pred = transform(inp)
        if pred is None or pred != out:
            return None
        if pred != inp:
            any_change = True
        train_preds.append(pred)

    if not any_change:
        return None

    test_preds = []
    for p in test:
        inp = _get_input(p)
        pred = transform(inp)
        if pred is None:
            return None
        test_preds.append(pred)

    return _pack(train_preds, test_preds, "majority_color_fill")


# ============================================================
# NEW FASE 13: solve_replace_color_pair_task
# ============================================================

def solve_replace_color_pair_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Learn which single color gets replaced with which other single color.
    Only ONE color changes, everything else stays. Very common ARC pattern.
    """
    train = task["train"]
    test = task.get("test", [])
    if not train or not test:
        return None

    learned_from = None
    learned_to = None

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        if not _same_shape(inp, out):
            return None

        # Find which pixels changed
        changes = {}
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] != out[r][c]:
                    ci, co = inp[r][c], out[r][c]
                    if ci in changes:
                        if changes[ci] != co:
                            return None  # multiple targets for same source
                    changes[ci] = co

        if len(changes) != 1:
            return None  # exactly one color must change

        from_c = list(changes.keys())[0]
        to_c = changes[from_c]

        if learned_from is None:
            learned_from = from_c
            learned_to = to_c
        elif learned_from != from_c or learned_to != to_c:
            return None

    if learned_from is None or learned_to is None:
        return None

    # Validate
    train_preds = []
    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        pred = [[learned_to if v == learned_from else v for v in row] for row in inp]
        if pred != out:
            return None
        train_preds.append(pred)

    test_preds = [
        [[learned_to if v == learned_from else v for v in row] for row in _get_input(p)]
        for p in test
    ]
    return _pack(train_preds, test_preds, "replace_color_pair")


# ============================================================
# NEW FASE 13: solve_color_by_neighbor_count_task
# ============================================================

def solve_color_by_neighbor_count_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Zero-cells get colored based on the NUMBER of non-zero 4-neighbors.
    Learns mapping: neighbor_count -> color from training data.
    """
    train = task["train"]
    test = task.get("test", [])
    if not train or not test:
        return None

    # Learn count -> color mapping
    count_to_color: Optional[Dict[int, int]] = None

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        if not _same_shape(inp, out):
            return None

        local_map: Dict[int, int] = {}
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] == 0 and out[r][c] != 0:
                    nn = _count_nonzero_neighbors(inp, r, c)
                    if nn in local_map:
                        if local_map[nn] != out[r][c]:
                            return None
                    else:
                        local_map[nn] = out[r][c]
                elif inp[r][c] != out[r][c]:
                    return None  # non-zero cells shouldn't change

        if not local_map:
            return None

        if count_to_color is None:
            count_to_color = local_map
        else:
            for k, v in local_map.items():
                if k in count_to_color:
                    if count_to_color[k] != v:
                        return None
                else:
                    count_to_color[k] = v

    if not count_to_color:
        return None

    # Validate on train
    train_preds = []
    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        pred = [row[:] for row in inp]
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] == 0:
                    nn = _count_nonzero_neighbors(inp, r, c)
                    if nn in count_to_color:
                        pred[r][c] = count_to_color[nn]
        if pred != out:
            return None
        train_preds.append(pred)

    # Apply to test
    test_preds = []
    for p in test:
        inp = _get_input(p)
        pred = [row[:] for row in inp]
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] == 0:
                    nn = _count_nonzero_neighbors(inp, r, c)
                    if nn in count_to_color:
                        pred[r][c] = count_to_color[nn]
        test_preds.append(pred)

    return _pack(train_preds, test_preds, "color_by_neighbor_count")
    