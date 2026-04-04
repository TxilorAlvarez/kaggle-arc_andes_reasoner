"""
Fase 8/12: Solvers de patrones comunes en ARC.

Estáticos:
- Grid -> Grid

Dinámicos:
- task -> {
    "train_predictions": [...],
    "test_predictions": [...]
  }
"""

from typing import Optional, List, Dict, Any
from src.io import Grid
from src.grid_ops import grid_to_list


# ============================================================
# ESTÁTICOS
# ============================================================

def solve_border(grid: Grid) -> Optional[Grid]:
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])
    if rows < 3 or cols < 3:
        return None
    result = []
    for r in range(rows):
        row = []
        for c in range(cols):
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                row.append(g[r][c])
            else:
                row.append(0)
        result.append(row)
    return Grid(grid=result)


def solve_inner(grid: Grid) -> Optional[Grid]:
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])
    if rows < 3 or cols < 3:
        return None
    result = [g[r][1:cols - 1] for r in range(1, rows - 1)]
    return Grid(grid=result)


def solve_denoise(grid: Grid) -> Optional[Grid]:
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])
    if rows < 2 or cols < 2:
        return None

    result = [row[:] for row in g]
    changed = False

    for r in range(rows):
        for c in range(cols):
            if g[r][c] == 0:
                continue
            color = g[r][c]
            has_neighbor = False
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and g[nr][nc] == color:
                    has_neighbor = True
                    break
            if not has_neighbor:
                result[r][c] = 0
                changed = True

    if not changed:
        return None
    return Grid(grid=result)


def solve_remove_empty_rows_cols(grid: Grid) -> Optional[Grid]:
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])

    non_empty_rows = [r for r in range(rows) if any(g[r][c] != 0 for c in range(cols))]
    non_empty_cols = [c for c in range(cols) if any(g[r][c] != 0 for r in range(rows))]

    if not non_empty_rows or not non_empty_cols:
        return None
    if len(non_empty_rows) == rows and len(non_empty_cols) == cols:
        return None

    result = [[g[r][c] for c in non_empty_cols] for r in non_empty_rows]
    return Grid(grid=result)


def solve_replace_minority(grid: Grid) -> Optional[Grid]:
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])

    counts = {}
    for r in range(rows):
        for c in range(cols):
            v = g[r][c]
            if v != 0:
                counts[v] = counts.get(v, 0) + 1

    if len(counts) < 2:
        return None

    sorted_colors = sorted(counts.items(), key=lambda x: x[1])
    least = sorted_colors[0][0]
    most = sorted_colors[-1][0]

    if least == most:
        return None

    result = [
        [most if g[r][c] == least else g[r][c] for c in range(cols)]
        for r in range(rows)
    ]
    return Grid(grid=result)


def solve_gravity_left(grid: Grid) -> Optional[Grid]:
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])
    result = []
    changed = False
    for r in range(rows):
        non_zero = [g[r][c] for c in range(cols) if g[r][c] != 0]
        zeros = [0] * (cols - len(non_zero))
        new_row = non_zero + zeros
        if new_row != g[r]:
            changed = True
        result.append(new_row)
    if not changed:
        return None
    return Grid(grid=result)


def solve_gravity_right(grid: Grid) -> Optional[Grid]:
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])
    result = []
    changed = False
    for r in range(rows):
        non_zero = [g[r][c] for c in range(cols) if g[r][c] != 0]
        zeros = [0] * (cols - len(non_zero))
        new_row = zeros + non_zero
        if new_row != g[r]:
            changed = True
        result.append(new_row)
    if not changed:
        return None
    return Grid(grid=result)


# ============================================================
# HELPERS DINÁMICOS
# ============================================================

def _to_list(x):
    if hasattr(x, "grid"):
        return x.grid
    return x


def _get_inp_out(pair):
    return _to_list(pair["input"]), _to_list(pair["output"])


def _pack(train_predictions, test_predictions, mode: str) -> Dict[str, Any]:
    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "solver_mode": mode,
    }


# ============================================================
# OVERLAY HELPERS
# ============================================================

def _overlay_and(inp, split_mode):
    h, w = len(inp), len(inp[0])

    if split_mode == "horizontal":
        if h % 2 != 0:
            return None
        half = h // 2
        top = [inp[r][:] for r in range(half)]
        bot = [inp[r][:] for r in range(half, h)]
        pred = []
        for r in range(half):
            row = []
            for c in range(w):
                row.append(top[r][c] if top[r][c] != 0 and bot[r][c] != 0 else 0)
            pred.append(row)
        return pred

    if w % 2 != 0:
        return None
    half = w // 2
    left = [inp[r][:half] for r in range(h)]
    right = [inp[r][half:] for r in range(h)]
    pred = []
    for r in range(h):
        row = []
        for c in range(half):
            row.append(left[r][c] if left[r][c] != 0 and right[r][c] != 0 else 0)
        pred.append(row)
    return pred


def _overlay_or(inp, split_mode):
    h, w = len(inp), len(inp[0])

    if split_mode == "horizontal":
        if h % 2 != 0:
            return None
        half = h // 2
        pred = []
        for r in range(half):
            row = []
            for c in range(w):
                if inp[r][c] != 0:
                    row.append(inp[r][c])
                elif inp[r + half][c] != 0:
                    row.append(inp[r + half][c])
                else:
                    row.append(0)
            pred.append(row)
        return pred

    if w % 2 != 0:
        return None
    half = w // 2
    pred = []
    for r in range(h):
        row = []
        for c in range(half):
            if inp[r][c] != 0:
                row.append(inp[r][c])
            elif inp[r][c + half] != 0:
                row.append(inp[r][c + half])
            else:
                row.append(0)
        pred.append(row)
    return pred


def _overlay_xor(inp, split_mode):
    h, w = len(inp), len(inp[0])

    if split_mode == "horizontal":
        if h % 2 != 0:
            return None
        half = h // 2
        pred = []
        for r in range(half):
            row = []
            for c in range(w):
                t_on = inp[r][c] != 0
                b_on = inp[r + half][c] != 0
                if t_on and not b_on:
                    row.append(inp[r][c])
                elif b_on and not t_on:
                    row.append(inp[r + half][c])
                else:
                    row.append(0)
            pred.append(row)
        return pred

    if w % 2 != 0:
        return None
    half = w // 2
    pred = []
    for r in range(h):
        row = []
        for c in range(half):
            l_on = inp[r][c] != 0
            r_on = inp[r][c + half] != 0
            if l_on and not r_on:
                row.append(inp[r][c])
            elif r_on and not l_on:
                row.append(inp[r][c + half])
            else:
                row.append(0)
        pred.append(row)
    return pred


# ============================================================
# DINÁMICOS
# ============================================================

def solve_overlay_and_task(task: dict) -> Optional[Dict[str, Any]]:
    for split_mode in ["horizontal", "vertical"]:
        train_predictions = []
        valid = True

        for pair in task["train"]:
            inp, out = _get_inp_out(pair)
            pred = _overlay_and(inp, split_mode)
            if pred is None or pred != out:
                valid = False
                break
            train_predictions.append(pred)

        if valid:
            test_predictions = []
            for pair in task["test"]:
                inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
                pred = _overlay_and(inp, split_mode)
                if pred is None:
                    return None
                test_predictions.append(pred)
            return _pack(train_predictions, test_predictions, f"overlay_and_{split_mode}")

    return None


def solve_overlay_or_task(task: dict) -> Optional[Dict[str, Any]]:
    for split_mode in ["horizontal", "vertical"]:
        train_predictions = []
        valid = True

        for pair in task["train"]:
            inp, out = _get_inp_out(pair)
            pred = _overlay_or(inp, split_mode)
            if pred is None or pred != out:
                valid = False
                break
            train_predictions.append(pred)

        if valid:
            test_predictions = []
            for pair in task["test"]:
                inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
                pred = _overlay_or(inp, split_mode)
                if pred is None:
                    return None
                test_predictions.append(pred)
            return _pack(train_predictions, test_predictions, f"overlay_or_{split_mode}")

    return None


def solve_overlay_xor_task(task: dict) -> Optional[Dict[str, Any]]:
    for split_mode in ["horizontal", "vertical"]:
        train_predictions = []
        valid = True

        for pair in task["train"]:
            inp, out = _get_inp_out(pair)
            pred = _overlay_xor(inp, split_mode)
            if pred is None or pred != out:
                valid = False
                break
            train_predictions.append(pred)

        if valid:
            test_predictions = []
            for pair in task["test"]:
                inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
                pred = _overlay_xor(inp, split_mode)
                if pred is None:
                    return None
                test_predictions.append(pred)
            return _pack(train_predictions, test_predictions, f"overlay_xor_{split_mode}")

    return None


def solve_majority_panels_task(task: dict) -> Optional[Dict[str, Any]]:
    def build_pred(inp, n_panels, axis):
        h, w = len(inp), len(inp[0])

        if axis == "h":
            if h % n_panels != 0:
                return None
            ph = h // n_panels
            panels = [[inp[r][:] for r in range(p * ph, (p + 1) * ph)] for p in range(n_panels)]
            panel_h, panel_w = ph, w
        else:
            if w % n_panels != 0:
                return None
            pw = w // n_panels
            panels = [[inp[r][p * pw:(p + 1) * pw] for r in range(h)] for p in range(n_panels)]
            panel_h, panel_w = h, pw

        pred = []
        for r in range(panel_h):
            row = []
            for c in range(panel_w):
                votes = {}
                for p in range(n_panels):
                    v = panels[p][r][c]
                    votes[v] = votes.get(v, 0) + 1
                best = max(votes.items(), key=lambda x: (x[1], x[0] != 0, x[0]))
                row.append(best[0])
            pred.append(row)
        return pred

    for n_panels, axis in [(2, "h"), (2, "v"), (3, "h"), (3, "v")]:
        train_predictions = []
        valid = True

        for pair in task["train"]:
            inp, out = _get_inp_out(pair)
            pred = build_pred(inp, n_panels, axis)
            if pred is None or pred != out:
                valid = False
                break
            train_predictions.append(pred)

        if valid:
            test_predictions = []
            for pair in task["test"]:
                inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
                pred = build_pred(inp, n_panels, axis)
                if pred is None:
                    return None
                test_predictions.append(pred)
            return _pack(train_predictions, test_predictions, f"majority_panels_{n_panels}_{axis}")

    return None


def solve_connect_horizontal_task(task: dict) -> Optional[Dict[str, Any]]:
    def connect_h(grid):
        h, w = len(grid), len(grid[0])
        result = [row[:] for row in grid]
        for r in range(h):
            color_positions = {}
            for c in range(w):
                if grid[r][c] != 0:
                    color = grid[r][c]
                    color_positions.setdefault(color, []).append(c)
            for color, positions in color_positions.items():
                if len(positions) >= 2:
                    for c in range(min(positions), max(positions) + 1):
                        result[r][c] = color
        return result

    train_predictions = []
    for pair in task["train"]:
        inp, out = _get_inp_out(pair)
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None
        pred = connect_h(inp)
        if pred != out:
            return None
        train_predictions.append(pred)

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        test_predictions.append(connect_h(inp))

    return _pack(train_predictions, test_predictions, "connect_horizontal")


def solve_connect_vertical_task(task: dict) -> Optional[Dict[str, Any]]:
    def connect_v(grid):
        h, w = len(grid), len(grid[0])
        result = [row[:] for row in grid]
        for c in range(w):
            color_positions = {}
            for r in range(h):
                if grid[r][c] != 0:
                    color = grid[r][c]
                    color_positions.setdefault(color, []).append(r)
            for color, positions in color_positions.items():
                if len(positions) >= 2:
                    for r in range(min(positions), max(positions) + 1):
                        result[r][c] = color
        return result

    train_predictions = []
    for pair in task["train"]:
        inp, out = _get_inp_out(pair)
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None
        pred = connect_v(inp)
        if pred != out:
            return None
        train_predictions.append(pred)

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        test_predictions.append(connect_v(inp))

    return _pack(train_predictions, test_predictions, "connect_vertical")


def solve_swap_two_colors_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]
    swaps = set()

    for pair in train:
        inp, out = _get_inp_out(pair)
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] != out[r][c]:
                    swaps.add((inp[r][c], out[r][c]))

    if len(swaps) != 2:
        return None

    swap_list = list(swaps)
    a, b = swap_list[0]
    if swap_list[1] != (b, a):
        return None

    def apply_swap(grid):
        return [
            [b if v == a else a if v == b else v for v in row]
            for row in grid
        ]

    train_predictions = []
    for pair in train:
        inp, out = _get_inp_out(pair)
        pred = apply_swap(inp)
        if pred != out:
            return None
        train_predictions.append(pred)

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        test_predictions.append(apply_swap(inp))

    return _pack(train_predictions, test_predictions, "swap_two_colors")


def solve_repeat_input_pattern_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]
    ratios = set()

    for pair in train:
        inp, out = _get_inp_out(pair)
        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = len(out), len(out[0])
        if h_out % h_in != 0 or w_out % w_in != 0:
            return None
        rh, rw = h_out // h_in, w_out // w_in
        ratios.add((rh, rw))

    if len(ratios) != 1:
        return None

    rh, rw = ratios.pop()
    if rh < 1 or rw < 1 or (rh == 1 and rw == 1):
        return None

    def tile(inp):
        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = h_in * rh, w_in * rw
        if h_out > 30 or w_out > 30:
            return None
        return [[inp[r % h_in][c % w_in] for c in range(w_out)] for r in range(h_out)]

    train_predictions = []
    for pair in train:
        inp, out = _get_inp_out(pair)
        pred = tile(inp)
        if pred is None or pred != out:
            return None
        train_predictions.append(pred)

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        pred = tile(inp)
        if pred is None:
            return None
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "repeat_input_pattern")