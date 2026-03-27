# src/solvers/patterns.py
"""
Fase 8: Solvers de patrones comunes en ARC.
Familias: overlay, denoise, border/frame, fill, connect, compress.
"""

from typing import Optional, List
from src.io import Grid
from src.grid_ops import grid_to_list


# ============================================================
# ESTÁTICOS (Grid → Grid) — se agregan a my_solvers[]
# ============================================================

def solve_border(grid: Grid) -> Optional[Grid]:
    """Extrae solo el borde de 1 pixel de la grilla."""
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
    """Extrae el interior (quita borde de 1 pixel)."""
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])
    if rows < 3 or cols < 3:
        return None
    result = [g[r][1:cols - 1] for r in range(1, rows - 1)]
    return Grid(grid=result)


def solve_denoise(grid: Grid) -> Optional[Grid]:
    """
    Quita pixels aislados: si un pixel no-background no tiene
    ningún vecino (4-conectado) del mismo color, se vuelve 0.
    """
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
    """Comprime: elimina filas y columnas que son todo background (0)."""
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])

    # Filas no vacías
    non_empty_rows = [r for r in range(rows) if any(g[r][c] != 0 for c in range(cols))]
    # Columnas no vacías
    non_empty_cols = [c for c in range(cols) if any(g[r][c] != 0 for r in range(rows))]

    if not non_empty_rows or not non_empty_cols:
        return None
    if len(non_empty_rows) == rows and len(non_empty_cols) == cols:
        return None  # Nada que comprimir

    result = [[g[r][c] for c in non_empty_cols] for r in non_empty_rows]
    return Grid(grid=result)


def solve_replace_minority(grid: Grid) -> Optional[Grid]:
    """Reemplaza el color menos frecuente (no-bg) con el más frecuente (no-bg)."""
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
    """Gravedad: pixels no-bg caen hacia la izquierda en cada fila."""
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
    """Gravedad: pixels no-bg caen hacia la derecha en cada fila."""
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
# DINÁMICOS (task-level) — se llaman con task completo
# ============================================================

def _to_list(x):
    """Helper: convierte Grid o lista cruda a list-of-lists."""
    if hasattr(x, 'grid'):
        return x.grid
    return x


def _get_inp_out(pair):
    """Helper: extrae input y output como listas."""
    inp = _to_list(pair['input'])
    out = _to_list(pair['output'])
    return inp, out


def solve_overlay_and_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Detecta que el input se divide en 2 mitades (H o V) y el output
    es el AND lógico: pixel != 0 solo donde AMBAS mitades tienen != 0.
    """
    train = task['train']

    # Probar split horizontal (mitad superior + mitad inferior)
    for split_mode in ['horizontal', 'vertical']:
        valid = True
        for pair in train:
            inp, out = _get_inp_out(pair)
            h, w = len(inp), len(inp[0])
            oh, ow = len(out), len(out[0])

            if split_mode == 'horizontal':
                if h % 2 != 0:
                    valid = False
                    break
                half = h // 2
                if oh != half or ow != w:
                    valid = False
                    break
                top = [inp[r][:] for r in range(half)]
                bot = [inp[r][:] for r in range(half, h)]
                pred = []
                for r in range(half):
                    row = []
                    for c in range(w):
                        if top[r][c] != 0 and bot[r][c] != 0:
                            row.append(top[r][c])
                        else:
                            row.append(0)
                    pred.append(row)
            else:  # vertical
                if w % 2 != 0:
                    valid = False
                    break
                half = w // 2
                if oh != h or ow != half:
                    valid = False
                    break
                left = [inp[r][:half] for r in range(h)]
                right = [inp[r][half:] for r in range(h)]
                pred = []
                for r in range(h):
                    row = []
                    for c in range(half):
                        if left[r][c] != 0 and right[r][c] != 0:
                            row.append(left[r][c])
                        else:
                            row.append(0)
                    pred.append(row)

            if pred != out:
                valid = False
                break

        if valid:
            results = []
            for test_pair in task['test']:
                test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
                h, w = len(test_inp), len(test_inp[0])

                if split_mode == 'horizontal':
                    if h % 2 != 0:
                        return None
                    half = h // 2
                    top = [test_inp[r][:] for r in range(half)]
                    bot = [test_inp[r][:] for r in range(half, h)]
                    pred = []
                    for r in range(half):
                        row = []
                        for c in range(w):
                            if top[r][c] != 0 and bot[r][c] != 0:
                                row.append(top[r][c])
                            else:
                                row.append(0)
                        pred.append(row)
                else:
                    if w % 2 != 0:
                        return None
                    half = w // 2
                    left = [test_inp[r][:half] for r in range(h)]
                    right = [test_inp[r][half:] for r in range(h)]
                    pred = []
                    for r in range(h):
                        row = []
                        for c in range(half):
                            if left[r][c] != 0 and right[r][c] != 0:
                                row.append(left[r][c])
                            else:
                                row.append(0)
                        pred.append(row)
                results.append(pred)
            return results

    return None


def solve_overlay_or_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Input dividido en 2 mitades, output = OR: pixel != 0 si ALGUNA mitad tiene != 0.
    """
    train = task['train']

    for split_mode in ['horizontal', 'vertical']:
        valid = True
        for pair in train:
            inp, out = _get_inp_out(pair)
            h, w = len(inp), len(inp[0])
            oh, ow = len(out), len(out[0])

            if split_mode == 'horizontal':
                if h % 2 != 0:
                    valid = False
                    break
                half = h // 2
                if oh != half or ow != w:
                    valid = False
                    break
                top = [inp[r][:] for r in range(half)]
                bot = [inp[r][:] for r in range(half, h)]
                pred = []
                for r in range(half):
                    row = []
                    for c in range(w):
                        if top[r][c] != 0:
                            row.append(top[r][c])
                        elif bot[r][c] != 0:
                            row.append(bot[r][c])
                        else:
                            row.append(0)
                    pred.append(row)
            else:
                if w % 2 != 0:
                    valid = False
                    break
                half = w // 2
                if oh != h or ow != half:
                    valid = False
                    break
                left = [inp[r][:half] for r in range(h)]
                right = [inp[r][half:] for r in range(h)]
                pred = []
                for r in range(h):
                    row = []
                    for c in range(half):
                        if left[r][c] != 0:
                            row.append(left[r][c])
                        elif right[r][c] != 0:
                            row.append(right[r][c])
                        else:
                            row.append(0)
                    pred.append(row)

            if pred != out:
                valid = False
                break

        if valid:
            results = []
            for test_pair in task['test']:
                test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
                h, w = len(test_inp), len(test_inp[0])

                if split_mode == 'horizontal':
                    if h % 2 != 0:
                        return None
                    half = h // 2
                    pred = []
                    for r in range(half):
                        row = []
                        for c in range(w):
                            if test_inp[r][c] != 0:
                                row.append(test_inp[r][c])
                            elif test_inp[r + half][c] != 0:
                                row.append(test_inp[r + half][c])
                            else:
                                row.append(0)
                        pred.append(row)
                else:
                    if w % 2 != 0:
                        return None
                    half = w // 2
                    pred = []
                    for r in range(h):
                        row = []
                        for c in range(half):
                            if test_inp[r][c] != 0:
                                row.append(test_inp[r][c])
                            elif test_inp[r][c + half] != 0:
                                row.append(test_inp[r][c + half])
                            else:
                                row.append(0)
                        pred.append(row)
                results.append(pred)
            return results

    return None


def solve_overlay_xor_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Input dividido en 2 mitades, output = XOR: pixel != 0 solo donde
    EXACTAMENTE UNA mitad tiene != 0.
    """
    train = task['train']

    for split_mode in ['horizontal', 'vertical']:
        valid = True
        for pair in train:
            inp, out = _get_inp_out(pair)
            h, w = len(inp), len(inp[0])
            oh, ow = len(out), len(out[0])

            if split_mode == 'horizontal':
                if h % 2 != 0:
                    valid = False
                    break
                half = h // 2
                if oh != half or ow != w:
                    valid = False
                    break
                top = [inp[r][:] for r in range(half)]
                bot = [inp[r][:] for r in range(half, h)]
                pred = []
                for r in range(half):
                    row = []
                    for c in range(w):
                        t_on = top[r][c] != 0
                        b_on = bot[r][c] != 0
                        if t_on and not b_on:
                            row.append(top[r][c])
                        elif b_on and not t_on:
                            row.append(bot[r][c])
                        else:
                            row.append(0)
                    pred.append(row)
            else:
                if w % 2 != 0:
                    valid = False
                    break
                half = w // 2
                if oh != h or ow != half:
                    valid = False
                    break
                left = [inp[r][:half] for r in range(h)]
                right = [inp[r][half:] for r in range(h)]
                pred = []
                for r in range(h):
                    row = []
                    for c in range(half):
                        l_on = left[r][c] != 0
                        r_on = right[r][c] != 0
                        if l_on and not r_on:
                            row.append(left[r][c])
                        elif r_on and not l_on:
                            row.append(right[r][c])
                        else:
                            row.append(0)
                    pred.append(row)

            if pred != out:
                valid = False
                break

        if valid:
            results = []
            for test_pair in task['test']:
                test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
                h, w = len(test_inp), len(test_inp[0])

                if split_mode == 'horizontal':
                    if h % 2 != 0:
                        return None
                    half = h // 2
                    pred = []
                    for r in range(half):
                        row = []
                        for c in range(w):
                            t_on = test_inp[r][c] != 0
                            b_on = test_inp[r + half][c] != 0
                            if t_on and not b_on:
                                row.append(test_inp[r][c])
                            elif b_on and not t_on:
                                row.append(test_inp[r + half][c])
                            else:
                                row.append(0)
                        pred.append(row)
                else:
                    if w % 2 != 0:
                        return None
                    half = w // 2
                    pred = []
                    for r in range(h):
                        row = []
                        for c in range(half):
                            l_on = test_inp[r][c] != 0
                            r_on = test_inp[r][c + half] != 0
                            if l_on and not r_on:
                                row.append(test_inp[r][c])
                            elif r_on and not l_on:
                                row.append(test_inp[r][c + half])
                            else:
                                row.append(0)
                        pred.append(row)
                results.append(pred)
            return results

    return None


def solve_majority_panels_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Detecta que el input se divide en N paneles iguales (separados por línea divisoria
    o por mitades), y el output es el majority vote pixel-a-pixel entre paneles.
    """
    train = task['train']

    # Probar divisiones: 2 horizontal, 2 vertical, 3 horizontal, 3 vertical
    for n_panels, axis in [(2, 'h'), (2, 'v'), (3, 'h'), (3, 'v')]:
        valid = True
        for pair in train:
            inp, out = _get_inp_out(pair)
            h, w = len(inp), len(inp[0])
            oh, ow = len(out), len(out[0])

            if axis == 'h':
                if h % n_panels != 0:
                    valid = False
                    break
                ph = h // n_panels
                if oh != ph or ow != w:
                    valid = False
                    break
                panels = []
                for p in range(n_panels):
                    panels.append([inp[r][:] for r in range(p * ph, (p + 1) * ph)])
            else:
                if w % n_panels != 0:
                    valid = False
                    break
                pw = w // n_panels
                if oh != h or ow != pw:
                    valid = False
                    break
                panels = []
                for p in range(n_panels):
                    panels.append([inp[r][p * pw:(p + 1) * pw] for r in range(h)])

            if not valid:
                break

            # Majority vote
            panel_h = len(panels[0])
            panel_w = len(panels[0][0])
            pred = []
            for r in range(panel_h):
                row = []
                for c in range(panel_w):
                    votes = {}
                    for p in range(n_panels):
                        v = panels[p][r][c]
                        votes[v] = votes.get(v, 0) + 1
                    # Más votado, desempate por valor más alto (no-zero preferred)
                    best = max(votes.items(), key=lambda x: (x[1], x[0] != 0))
                    row.append(best[0])
                pred.append(row)

            if pred != out:
                valid = False
                break

        if valid:
            results = []
            for test_pair in task['test']:
                test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
                h, w = len(test_inp), len(test_inp[0])

                if axis == 'h':
                    if h % n_panels != 0:
                        return None
                    ph = h // n_panels
                    panels = [[test_inp[r][:] for r in range(p * ph, (p + 1) * ph)] for p in range(n_panels)]
                    panel_h, panel_w = ph, w
                else:
                    if w % n_panels != 0:
                        return None
                    pw = w // n_panels
                    panels = [[test_inp[r][p * pw:(p + 1) * pw] for r in range(h)] for p in range(n_panels)]
                    panel_h, panel_w = h, pw

                pred = []
                for r in range(panel_h):
                    row = []
                    for c in range(panel_w):
                        votes = {}
                        for p in range(n_panels):
                            v = panels[p][r][c]
                            votes[v] = votes.get(v, 0) + 1
                        best = max(votes.items(), key=lambda x: (x[1], x[0] != 0))
                        row.append(best[0])
                    pred.append(row)
                results.append(pred)
            return results

    return None


def solve_connect_horizontal_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Detecta que el output conecta horizontalmente puntos del mismo color
    (dibuja línea entre ellos en la misma fila).
    """
    train = task['train']

    for pair in train:
        inp, out = _get_inp_out(pair)
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None

    # Verificar patrón: para cada fila, entre pixels del mismo color, rellenar
    def connect_h(grid):
        h, w = len(grid), len(grid[0])
        result = [row[:] for row in grid]
        for r in range(h):
            # Para cada color no-bg, encontrar min y max col
            color_positions = {}
            for c in range(w):
                if grid[r][c] != 0:
                    color = grid[r][c]
                    if color not in color_positions:
                        color_positions[color] = []
                    color_positions[color].append(c)
            # Rellenar entre min y max
            for color, positions in color_positions.items():
                if len(positions) >= 2:
                    min_c, max_c = min(positions), max(positions)
                    for c in range(min_c, max_c + 1):
                        result[r][c] = color
        return result

    # Verificar contra train
    for pair in train:
        inp, out = _get_inp_out(pair)
        pred = connect_h(inp)
        if pred != out:
            return None

    # Aplicar al test
    results = []
    for test_pair in task['test']:
        test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
        results.append(connect_h(test_inp))
    return results


def solve_connect_vertical_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Conecta verticalmente puntos del mismo color
    (dibuja línea entre ellos en la misma columna).
    """
    train = task['train']

    for pair in train:
        inp, out = _get_inp_out(pair)
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None

    def connect_v(grid):
        h, w = len(grid), len(grid[0])
        result = [row[:] for row in grid]
        for c in range(w):
            color_positions = {}
            for r in range(h):
                if grid[r][c] != 0:
                    color = grid[r][c]
                    if color not in color_positions:
                        color_positions[color] = []
                    color_positions[color].append(r)
            for color, positions in color_positions.items():
                if len(positions) >= 2:
                    min_r, max_r = min(positions), max(positions)
                    for r in range(min_r, max_r + 1):
                        result[r][c] = color
        return result

    for pair in train:
        inp, out = _get_inp_out(pair)
        pred = connect_v(inp)
        if pred != out:
            return None

    results = []
    for test_pair in task['test']:
        test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
        results.append(connect_v(test_inp))
    return results


def solve_swap_two_colors_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Detecta que exactamente 2 colores no-bg se intercambian (A↔B).
    Más específico que color_permutation: solo 2 colores swap, el resto igual.
    """
    train = task['train']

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
    # Verificar que es un swap simétrico: (a→b) y (b→a)
    if swap_list[1] != (b, a):
        return None

    # Verificar contra train
    for pair in train:
        inp, out = _get_inp_out(pair)
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                expected = inp[r][c]
                if expected == a:
                    expected = b
                elif expected == b:
                    expected = a
                if expected != out[r][c]:
                    return None

    # Aplicar al test
    results = []
    for test_pair in task['test']:
        test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
        result = []
        for r in range(len(test_inp)):
            row = []
            for c in range(len(test_inp[0])):
                v = test_inp[r][c]
                if v == a:
                    row.append(b)
                elif v == b:
                    row.append(a)
                else:
                    row.append(v)
            result.append(row)
        results.append(result)
    return results


def solve_repeat_input_pattern_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Detecta que el output es el input repetido/tileado NxM veces.
    Detecta factor del train.
    """
    train = task['train']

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

    # Verificar que es tiling exacto
    for pair in train:
        inp, out = _get_inp_out(pair)
        h_in, w_in = len(inp), len(inp[0])
        for r in range(len(out)):
            for c in range(len(out[0])):
                if out[r][c] != inp[r % h_in][c % w_in]:
                    return None

    # Aplicar al test
    results = []
    for test_pair in task['test']:
        test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
        h_in, w_in = len(test_inp), len(test_inp[0])
        h_out, w_out = h_in * rh, w_in * rw
        if h_out > 30 or w_out > 30:
            return None
        result = []
        for r in range(h_out):
            row = [test_inp[r % h_in][c % w_in] for c in range(w_out)]
            result.append(row)
        results.append(result)
    return results