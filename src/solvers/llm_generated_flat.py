"""
Solvers generados por LLM Offline (Verificados manualmente).
Cada función resuelve una FAMILIA de tareas, no solo una tarea específica.
"""
from src.io import Grid
from src.grid_ops import grid_to_list, grid_size

# --- SOLVER FAMILIA 1: Mosaico Espejado Alternado ---
def solve_alternating_tile(grid: Grid) -> Grid:
    """Input NxN -> Output 3Nx3N con filas alternas espejadas."""
    g = grid_to_list(grid)
    h, w = grid_size(grid)

    out = []
    for block_row in range(3):
        for r in range(h):
            row = []
            for block_col in range(3):
                if (block_row + block_col) % 2 == 0:
                    row.extend(g[r])
                else:
                    row.extend(g[r][::-1])
            out.append(row)
    return Grid(grid=out)


# --- SOLVER FAMILIA 2: Auto-Convolución (Kronecker) ---
def solve_self_tiling(grid: Grid) -> Grid:
    """Cada celda no-cero se reemplaza por copia del grid. Cero -> bloque de ceros."""
    g = grid_to_list(grid)
    h, w = grid_size(grid)

    out = []
    for r in range(h):
        for sub_r in range(h):
            row = []
            for c in range(w):
                if g[r][c] != 0:
                    row.extend(g[sub_r])
                else:
                    row.extend([0] * w)
            out.append(row)
    return Grid(grid=out)


# --- SOLVER FAMILIA 3: Recolorear por Indicador + Eliminar Indicador ---
def solve_recolor_by_indicator(task: dict) -> list:
    """
    Aprende el mapeo FORMA_DEL_INDICADOR -> COLOR_REEMPLAZO desde los ejemplos de train.

    Logica:
    - El indicador es un objeto pequeno de un color minoritario (ej. color 1)
    - Su forma canonica (hash normalizado de bounding-box) determina el color de
      reemplazo del objeto principal (habitualmente color 8).
    - El indicador desaparece en el output (se vuelve 0).

    Compatible con tareas donde input y output tienen la misma dimension.
    """
    from collections import Counter

    def _extract_grid(raw):
        if isinstance(raw, dict):
            raw = raw.get('input', raw.get('output', raw))
        if hasattr(raw, 'grid'):
            raw = raw.grid
        if hasattr(raw, 'tolist'):
            raw = raw.tolist()
        return raw

    def _normalize_shape(g, color):
        rows_with = [r for r, row in enumerate(g) if any(v == color for v in row)]
        cols_with = [c for row in g for c, v in enumerate(row) if v == color]
        if not rows_with or not cols_with:
            return None
        r0, r1 = rows_with[0], rows_with[-1]
        c0, c1 = min(cols_with), max(cols_with)
        cropped = tuple(
            tuple(1 if g[r][c] == color else 0 for c in range(c0, c1 + 1))
            for r in range(r0, r1 + 1)
        )
        return cropped

    def _main_color(g):
        flat = [v for row in g for v in row if v != 0]
        if not flat:
            return None
        return Counter(flat).most_common(1)[0][0]

    def _indicator_color(g, main_col):
        flat = [v for row in g for v in row if v != 0 and v != main_col]
        if not flat:
            return None
        counts = Counter(flat)
        return counts.most_common()[-1][0]

    def _solve_single(train_examples, test_raw):
        test_g = _extract_grid(test_raw)
        if not test_g:
            return []

        h = len(test_g)
        w = len(test_g[0]) if test_g else 0

        shape_to_color = {}
        count_to_color = {}

        for ex in train_examples:
            inp = _extract_grid(ex.get('input', ex))
            outp = _extract_grid(ex.get('output', ex))
            if not inp or not outp:
                continue

            main_col = _main_color(inp)
            if main_col is None:
                continue
            ind_col = _indicator_color(inp, main_col)
            if ind_col is None:
                continue

            replacement = None
            for r in range(len(inp)):
                for c in range(len(inp[r])):
                    if inp[r][c] == main_col:
                        oc = outp[r][c] if r < len(outp) and c < len(outp[r]) else 0
                        if oc != 0 and oc != main_col:
                            replacement = oc
                            break
                if replacement is not None:
                    break

            if replacement is None:
                continue

            shape_hash = _normalize_shape(inp, ind_col)
            if shape_hash is not None:
                shape_to_color[shape_hash] = replacement

            cnt = sum(v == ind_col for row in inp for v in row)
            count_to_color[cnt] = replacement

        if not shape_to_color and not count_to_color:
            return []

        main_col_t = _main_color(test_g)
        if main_col_t is None:
            return []
        ind_col_t = _indicator_color(test_g, main_col_t)
        if ind_col_t is None:
            return []

        test_shape = _normalize_shape(test_g, ind_col_t)
        new_color = shape_to_color.get(test_shape)

        if new_color is None:
            cnt_t = sum(v == ind_col_t for row in test_g for v in row)
            new_color = count_to_color.get(cnt_t)

        if new_color is None:
            new_color = (
                next(iter(shape_to_color.values()), None)
                or next(iter(count_to_color.values()), 2)
            )

        out = []
        for r in range(h):
            row = []
            for c in range(w):
                v = test_g[r][c]
                if v == main_col_t:
                    row.append(new_color)
                elif v == ind_col_t:
                    row.append(0)
                else:
                    row.append(v)
            out.append(row)
        return out

    train_examples = task.get('train', [])

    # This is a hypothesis generator, not an unconditional recoloring rule.
    # The ensemble accepts task-level list solvers as train-validated, so this
    # function must establish that contract itself.  Fitting a mapping with
    # the same example being predicted made many unrelated color changes look
    # exact and previously allowed this solver to win hundreds of tasks.
    #
    # First, the inferred rule must reconstruct every training output.  This
    # model is a lookup by indicator shape, so leave-one-out would incorrectly
    # reject legitimate ARC tasks whose test indicator repeats one observed
    # shape.  Instead, we require that exact interpolation evidence below.
    if not isinstance(train_examples, list) or len(train_examples) < 2:
        return []

    known_indicator_shapes = set()
    for example in train_examples:
        if not isinstance(example, dict) or "input" not in example or "output" not in example:
            return []
        input_grid = _extract_grid(example.get('input'))
        main_color = _main_color(input_grid) if input_grid else None
        indicator_color = _indicator_color(input_grid, main_color) if main_color is not None else None
        indicator_shape = _normalize_shape(input_grid, indicator_color) if indicator_color is not None else None
        if indicator_shape is None:
            return []
        known_indicator_shapes.add(indicator_shape)

        predicted = _solve_single(train_examples, input_grid)
        expected = _extract_grid(example.get('output'))
        if not predicted or predicted != expected:
            return []

    results = []
    for test_item in task.get('test', []):
        test_grid = _extract_grid(test_item)
        test_main_color = _main_color(test_grid) if test_grid else None
        test_indicator_color = _indicator_color(test_grid, test_main_color) if test_main_color is not None else None
        test_indicator_shape = _normalize_shape(test_grid, test_indicator_color) if test_indicator_color is not None else None
        # A missing indicator shape would force the solver's arbitrary default
        # color.  Do not emit an ungrounded hypothesis in that case.
        if test_indicator_shape not in known_indicator_shapes:
            return []
        predicted = _solve_single(train_examples, test_item)
        if not predicted:
            return []
        results.append(predicted)
    return results


# Lista de solvers para el ensemble
llm_solvers_list = [
    solve_alternating_tile,
    solve_self_tiling,
]
