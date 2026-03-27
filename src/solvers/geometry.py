# src/solvers/geometry.py

from typing import Optional, List
from src.io import Grid
from src.grid_ops import grid_to_list


# ============================================================
# ESTÁTICOS (Grid → Grid) — se agregan a my_solvers[]
# ============================================================

def solve_rotate_90(grid: Grid) -> Grid:
    """Rota la grilla 90 grados a la derecha."""
    g = grid_to_list(grid)
    return Grid(grid=[list(row) for row in zip(*g[::-1])])


def solve_rotate_180(grid: Grid) -> Grid:
    """Rota la grilla 180 grados (de cabeza)."""
    g = grid_to_list(grid)
    return Grid(grid=[row[::-1] for row in g[::-1]])


def solve_rotate_270(grid: Grid) -> Grid:
    """Rota la grilla 270 grados a la derecha (o 90 a la izquierda)."""
    g = grid_to_list(grid)
    return Grid(grid=[list(row) for row in zip(*g)][::-1])


def solve_scale_2x(grid: Grid) -> Grid:
    """Hace un 'Zoom In' de 2x. Cada píxel se convierte en un bloque de 2x2."""
    g = grid_to_list(grid)
    out = []
    for row in g:
        new_row = []
        for val in row:
            new_row.extend([val, val])
        out.append(new_row)
        out.append(list(new_row))
    return Grid(grid=out)


def solve_transpose(grid: Grid) -> Optional[Grid]:
    """Transpone la grilla (swap filas↔columnas)."""
    g = grid_to_list(grid)
    rows, cols = len(g), len(g[0])
    result = [[g[r][c] for r in range(rows)] for c in range(cols)]
    return Grid(grid=result)


# ============================================================
# DINÁMICOS (task-level) — se llaman desde ensemble.py
# ============================================================

def _to_list(x):
    """Helper: convierte Grid o lista cruda a list-of-lists."""
    return grid_to_list(x)


def solve_scale_dynamic_task(task: dict) -> Optional[List[List[List[int]]]]:
    """Detecta factor de escala N del train y aplica al test."""
    train = task['train']

    factors = set()
    for pair in train:
        inp = _to_list(pair['input'])
        out = _to_list(pair['output'])
        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = len(out), len(out[0])
        if h_out % h_in != 0 or w_out % w_in != 0:
            return None
        fh, fw = h_out // h_in, w_out // w_in
        if fh != fw:
            return None
        factors.add(fh)

    if len(factors) != 1:
        return None
    factor = factors.pop()
    if factor < 2 or factor > 10:
        return None

    # Verificar que el contenido coincide
    for pair in train:
        inp = _to_list(pair['input'])
        out = _to_list(pair['output'])
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                for dr in range(factor):
                    for dc in range(factor):
                        if out[r * factor + dr][c * factor + dc] != inp[r][c]:
                            return None

    # Aplicar al test
    results = []
    for test_pair in task['test']:
        test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
        h, w = len(test_inp), len(test_inp[0])
        if h * factor > 30 or w * factor > 30:
            return None
        result = []
        for r in range(h):
            for dr in range(factor):
                row = []
                for c in range(w):
                    for dc in range(factor):
                        row.append(test_inp[r][c])
                result.append(row)
        results.append(result)

    return results


def solve_downscale_task(task: dict) -> Optional[List[List[List[int]]]]:
    """Detecta que output = input reducido por factor N (majority vote)."""
    train = task['train']

    factors = set()
    for pair in train:
        inp = _to_list(pair['input'])
        out = _to_list(pair['output'])
        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = len(out), len(out[0])
        if h_in % h_out != 0 or w_in % w_out != 0:
            return None
        fh, fw = h_in // h_out, w_in // w_out
        if fh != fw:
            return None
        factors.add(fh)

    if len(factors) != 1:
        return None
    factor = factors.pop()
    if factor < 2:
        return None

    def downscale(grid, f):
        h, w = len(grid), len(grid[0])
        result = []
        for r in range(0, h, f):
            row = []
            for c in range(0, w, f):
                counts = {}
                for dr in range(f):
                    for dc in range(f):
                        if r + dr < h and c + dc < w:
                            v = grid[r + dr][c + dc]
                            counts[v] = counts.get(v, 0) + 1
                row.append(max(counts, key=counts.get))
            result.append(row)
        return result

    # Verificar contra train
    for pair in train:
        inp = _to_list(pair['input'])
        out = _to_list(pair['output'])
        pred = downscale(inp, factor)
        if pred != out:
            return None

    results = []
    for test_pair in task['test']:
        test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
        results.append(downscale(test_inp, factor))
    return results


def solve_extract_subgrid_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Detecta que el output es una subgrilla específica del input.
    Ej: input 9x9 dividido en 3x3 bloques, output = uno de los bloques.
    """
    train = task['train']

    positions = []
    for pair in train:
        inp = _to_list(pair['input'])
        out = _to_list(pair['output'])
        h_out, w_out = len(out), len(out[0])
        h_in, w_in = len(inp), len(inp[0])

        found = None
        for r in range(h_in - h_out + 1):
            for c in range(w_in - w_out + 1):
                match = True
                for dr in range(h_out):
                    for dc in range(w_out):
                        if inp[r + dr][c + dc] != out[dr][dc]:
                            match = False
                            break
                    if not match:
                        break
                if match:
                    found = (r, c, h_out, w_out)
                    break
            if found:
                break

        if found is None:
            return None
        positions.append(found)

    if len(set(positions)) != 1:
        return None

    r0, c0, h, w = positions[0]

    results = []
    for test_pair in task['test']:
        test_inp = _to_list(test_pair['input'] if isinstance(test_pair, dict) else test_pair)
        if r0 + h > len(test_inp) or c0 + w > len(test_inp[0]):
            return None
        result = [
            [test_inp[r0 + dr][c0 + dc] for dc in range(w)]
            for dr in range(h)
        ]
        results.append(result)
    return results