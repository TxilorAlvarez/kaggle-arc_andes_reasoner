"""
src/solvers/grid_panel.py

Grid Panel Solver — detects grids divided into panels by separator lines
and derives output from comparing/combining panels.

Common ARC patterns:
- Output = panel A XOR panel B
- Output = panel A AND panel B (overlay)
- Output = panel A OR panel B
- Output = the panel that is different
- Output = the panel that is the same
"""

from typing import Optional, Dict, List, Tuple, Any
from src.grid_ops import grid_to_list


def _to_list(x):
    return grid_to_list(x)


def _get_input(pair):
    if isinstance(pair, dict):
        return _to_list(pair["input"])
    return _to_list(pair)


def _find_separator_rows(grid: List[List[int]]) -> List[Tuple[int, int]]:
    """Find rows that are entirely one color (potential separators)."""
    h, w = len(grid), len(grid[0])
    separators = []
    for r in range(h):
        vals = set(grid[r])
        if len(vals) == 1:
            separators.append((r, grid[r][0]))
    return separators


def _find_separator_cols(grid: List[List[int]]) -> List[Tuple[int, int]]:
    """Find columns that are entirely one color."""
    h, w = len(grid), len(grid[0])
    separators = []
    for c in range(w):
        vals = set(grid[r][c] for r in range(h))
        if len(vals) == 1:
            separators.append((c, list(vals)[0]))
    return separators


def _split_by_rows(grid: List[List[int]], sep_rows: List[int]) -> List[List[List[int]]]:
    """Split grid into panels using separator rows."""
    h = len(grid)
    boundaries = [-1] + sep_rows + [h]
    panels = []
    for i in range(len(boundaries) - 1):
        start = boundaries[i] + 1
        end = boundaries[i + 1]
        if start < end:
            panels.append([row[:] for row in grid[start:end]])
    return panels


def _split_by_cols(grid: List[List[int]], sep_cols: List[int]) -> List[List[List[int]]]:
    """Split grid into panels using separator columns."""
    w = len(grid[0])
    boundaries = [-1] + sep_cols + [w]
    panels = []
    for i in range(len(boundaries) - 1):
        start = boundaries[i] + 1
        end = boundaries[i + 1]
        if start < end:
            panels.append([row[start:end] for row in grid])
    return panels


def _panels_same_shape(panels: List[List[List[int]]]) -> bool:
    """Check if all panels have the same dimensions."""
    if not panels:
        return False
    h0, w0 = len(panels[0]), len(panels[0][0])
    return all(len(p) == h0 and len(p[0]) == w0 for p in panels)


def _panel_xor(a: List[List[int]], b: List[List[int]], bg: int = 0) -> List[List[int]]:
    """XOR of two panels: cells that differ."""
    h, w = len(a), len(a[0])
    return [[a[r][c] if a[r][c] != b[r][c] else bg for c in range(w)] for r in range(h)]


def _panel_and(a: List[List[int]], b: List[List[int]], bg: int = 0) -> List[List[int]]:
    """AND of two panels: cells where both are non-bg."""
    h, w = len(a), len(a[0])
    return [[a[r][c] if a[r][c] != bg and b[r][c] != bg else bg for c in range(w)] for r in range(h)]


def _panel_or(a: List[List[int]], b: List[List[int]], bg: int = 0) -> List[List[int]]:
    """OR of two panels: take non-bg from either."""
    h, w = len(a), len(a[0])
    result = [[bg] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if a[r][c] != bg:
                result[r][c] = a[r][c]
            elif b[r][c] != bg:
                result[r][c] = b[r][c]
    return result


def _panel_overlay(panels: List[List[List[int]]], bg: int = 0) -> List[List[int]]:
    """Overlay all panels: last non-bg wins."""
    if not panels:
        return []
    h, w = len(panels[0]), len(panels[0][0])
    result = [[bg] * w for _ in range(h)]
    for panel in panels:
        for r in range(h):
            for c in range(w):
                if panel[r][c] != bg:
                    result[r][c] = panel[r][c]
    return result


def _find_different_panel(panels: List[List[List[int]]]) -> Optional[List[List[int]]]:
    """Find the panel that is different from the others."""
    if len(panels) < 3:
        return None
    for i, p in enumerate(panels):
        others = [panels[j] for j in range(len(panels)) if j != i]
        if all(o == others[0] for o in others):
            return p
    return None


def _find_unique_panel(panels: List[List[List[int]]]) -> Optional[List[List[int]]]:
    """Find the panel that appears exactly once."""
    if len(panels) < 2:
        return None
    # Convert to tuples for hashing
    panel_tuples = [tuple(tuple(row) for row in p) for p in panels]
    from collections import Counter
    counts = Counter(panel_tuples)
    for pt, count in counts.items():
        if count == 1:
            return [list(row) for row in pt]
    return None


def _detect_panels(grid: List[List[int]]) -> Optional[Dict[str, Any]]:
    """
    Detect if a grid is divided into panels by separator lines.
    Returns panel info or None.
    """
    h, w = len(grid), len(grid[0])
    if h < 3 and w < 3:
        return None

    # Try horizontal split (separator rows)
    sep_rows = _find_separator_rows(grid)
    if sep_rows:
        # Find the most common separator color
        sep_color = max(set(c for _, c in sep_rows), key=lambda c: sum(1 for _, sc in sep_rows if sc == c))
        actual_seps = [r for r, c in sep_rows if c == sep_color]

        # Filter: separators should be evenly spaced or at reasonable positions
        if actual_seps:
            panels = _split_by_rows(grid, actual_seps)
            if len(panels) >= 2 and _panels_same_shape(panels):
                return {
                    "direction": "horizontal",
                    "panels": panels,
                    "separator_color": sep_color,
                    "n_panels": len(panels),
                }

    # Try vertical split (separator columns)
    sep_cols = _find_separator_cols(grid)
    if sep_cols:
        sep_color = max(set(c for _, c in sep_cols), key=lambda c: sum(1 for _, sc in sep_cols if sc == c))
        actual_seps = [c for c, sc in sep_cols if sc == sep_color]

        if actual_seps:
            panels = _split_by_cols(grid, actual_seps)
            if len(panels) >= 2 and _panels_same_shape(panels):
                return {
                    "direction": "vertical",
                    "panels": panels,
                    "separator_color": sep_color,
                    "n_panels": len(panels),
                }

    # Try equal split without explicit separators
    for n in [2, 3, 4]:
        if h % n == 0:
            ph = h // n
            panels = [grid[i * ph:(i + 1) * ph] for i in range(n)]
            if _panels_same_shape(panels) and len(panels) >= 2:
                return {
                    "direction": "horizontal_equal",
                    "panels": panels,
                    "separator_color": None,
                    "n_panels": n,
                }
        if w % n == 0:
            pw = w // n
            panels = [[row[i * pw:(i + 1) * pw] for row in grid] for i in range(n)]
            if _panels_same_shape(panels) and len(panels) >= 2:
                return {
                    "direction": "vertical_equal",
                    "panels": panels,
                    "separator_color": None,
                    "n_panels": n,
                }

    return None


def _pack(train_preds, test_preds, mode):
    return {
        "train_predictions": train_preds,
        "test_predictions": test_preds,
        "solver_mode": f"grid_panel_{mode}",
    }


def solve_grid_panel_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Main solver: detect panels in input, try all combination strategies,
    validate against training outputs.
    """
    train = task.get("train", [])
    test = task.get("test", [])
    if not train or not test:
        return None

    # Detect panels in first input
    first_inp = _to_list(train[0]["input"])
    first_info = _detect_panels(first_inp)
    if first_info is None:
        return None

    # Verify all inputs have same panel structure
    all_infos = []
    for pair in train:
        inp = _to_list(pair["input"])
        info = _detect_panels(inp)
        if info is None or info["n_panels"] != first_info["n_panels"]:
            return None
        all_infos.append(info)

    n_panels = first_info["n_panels"]
    bg = first_info["separator_color"] if first_info["separator_color"] is not None else 0

    # Define strategies for 2 panels
    strategies_2 = [
        ("xor", lambda ps: _panel_xor(ps[0], ps[1], bg)),
        ("and", lambda ps: _panel_and(ps[0], ps[1], bg)),
        ("or", lambda ps: _panel_or(ps[0], ps[1], bg)),
        ("overlay", lambda ps: _panel_overlay(ps, bg)),
        ("first", lambda ps: ps[0]),
        ("second", lambda ps: ps[1]),
        ("xor_01", lambda ps: _panel_xor(ps[0], ps[1], 0)),
        ("and_01", lambda ps: _panel_and(ps[0], ps[1], 0)),
        ("or_01", lambda ps: _panel_or(ps[0], ps[1], 0)),
    ]

    # Define strategies for 3+ panels
    strategies_multi = [
        ("overlay", lambda ps: _panel_overlay(ps, bg)),
        ("different", lambda ps: _find_different_panel(ps)),
        ("unique", lambda ps: _find_unique_panel(ps)),
        ("first", lambda ps: ps[0]),
        ("last", lambda ps: ps[-1]),
        ("overlay_0", lambda ps: _panel_overlay(ps, 0)),
    ]

    strategies = strategies_2 if n_panels == 2 else strategies_multi

    # Also try XOR/AND/OR with all pairs for multi-panel
    if n_panels >= 3:
        for i in range(n_panels):
            for j in range(i + 1, n_panels):
                strategies.append(
                    (f"xor_{i}_{j}", lambda ps, ii=i, jj=j: _panel_xor(ps[ii], ps[jj], bg))
                )
                strategies.append(
                    (f"and_{i}_{j}", lambda ps, ii=i, jj=j: _panel_and(ps[ii], ps[jj], bg))
                )

    for strat_name, strat_fn in strategies:
        valid = True
        train_preds = []

        for idx, pair in enumerate(train):
            panels = all_infos[idx]["panels"]
            out = _to_list(pair["output"])

            try:
                pred = strat_fn(panels)
            except Exception:
                valid = False
                break

            if pred is None or pred != out:
                valid = False
                break

            train_preds.append(pred)

        if valid and train_preds:
            # Apply to test
            test_preds = []
            for pair in test:
                inp = _get_input(pair)
                info = _detect_panels(inp)
                if info is None or info["n_panels"] != n_panels:
                    return None
                try:
                    pred = strat_fn(info["panels"])
                except Exception:
                    return None
                if pred is None:
                    return None
                test_preds.append(pred)

            return _pack(train_preds, test_preds, strat_name)

    return None