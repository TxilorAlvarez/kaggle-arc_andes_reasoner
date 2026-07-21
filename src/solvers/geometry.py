# src/solvers/geometry.py

from typing import Optional, List, Tuple, Callable, Dict, Any, Set
from collections import Counter

from src.io import Grid
from src.grid_ops import grid_to_list


# ============================================================
# HELPERS GENERALES
# ============================================================

GridList = List[List[int]]
TaskPredictions = List[List[List[int]]]


def _to_list(x) -> GridList:
    """
    Convierte Grid, dict tipo {"grid": ...} o lista cruda a list-of-lists.
    Intenta usar grid_to_list primero para mantener compatibilidad con tu framework.
    """
    if isinstance(x, dict) and "grid" in x:
        x = x["grid"]

    try:
        g = grid_to_list(x)
    except Exception:
        if hasattr(x, "grid"):
            g = x.grid
        else:
            g = x

    return [list(row) for row in g]


def _make_grid(g: GridList) -> Grid:
    return Grid(grid=[list(row) for row in g])


def _shape(g: GridList) -> Tuple[int, int]:
    return len(g), len(g[0]) if g else 0


def _same(a: GridList, b: GridList) -> bool:
    return a == b


def _in_arc_bounds(g: GridList, max_size: int = 30) -> bool:
    h, w = _shape(g)
    return 1 <= h <= max_size and 1 <= w <= max_size


def _get_train(task: dict):
    return task.get("train", [])


def _get_test_inputs(task: dict) -> List[GridList]:
    result = []
    for item in task.get("test", []):
        if isinstance(item, dict):
            result.append(_to_list(item["input"]))
        else:
            result.append(_to_list(item))
    return result


def _validate_task_solver(
    task: dict,
    fn: Callable[[GridList], Optional[GridList]],
    check_arc_bounds: bool = True,
) -> bool:
    """
    Valida que fn(input) == output para todos los ejemplos train.
    """
    for pair in _get_train(task):
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])
        pred = fn(inp)

        if pred is None:
            return False

        if check_arc_bounds and not _in_arc_bounds(pred):
            return False

        if not _same(pred, out):
            return False

    return True


def _predict_tests(
    task: dict,
    fn: Callable[[GridList], Optional[GridList]],
    check_arc_bounds: bool = True,
) -> Optional[TaskPredictions]:
    """
    Aplica fn a todos los tests.
    """
    results = []
    for inp in _get_test_inputs(task):
        pred = fn(inp)
        if pred is None:
            return None
        if check_arc_bounds and not _in_arc_bounds(pred):
            return None
        results.append(pred)
    return results


def _colors(g: GridList) -> List[int]:
    return sorted(set(v for row in g for v in row))


def _most_common_color(g: GridList) -> int:
    counts = Counter(v for row in g for v in row)
    return counts.most_common(1)[0][0]


def _background_candidates(g: GridList) -> List[int]:
    """
    En ARC el fondo suele ser 0, pero no siempre.
    Probamos 0, el color más común y todos los colores presentes.
    """
    cands = [0, _most_common_color(g)] + _colors(g)

    out = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


# ============================================================
# TRANSFORMACIONES GEOMÉTRICAS PURAS
# ============================================================

def _rotate_90(g: GridList) -> GridList:
    """90 grados a la derecha."""
    return [list(row) for row in zip(*g[::-1])]


def _rotate_180(g: GridList) -> GridList:
    return [row[::-1] for row in g[::-1]]


def _rotate_270(g: GridList) -> GridList:
    """270 grados a la derecha / 90 a la izquierda."""
    return [list(row) for row in zip(*g)][::-1]


def _flip_horizontal(g: GridList) -> GridList:
    """Espejo izquierda-derecha."""
    return [row[::-1] for row in g]


def _flip_vertical(g: GridList) -> GridList:
    """Espejo arriba-abajo."""
    return g[::-1]


def _transpose(g: GridList) -> GridList:
    rows, cols = _shape(g)
    return [[g[r][c] for r in range(rows)] for c in range(cols)]


def _anti_transpose(g: GridList) -> GridList:
    """
    Reflexión sobre la anti-diagonal.
    Equivalente a transpose(rotate_180(g)).
    """
    return _transpose(_rotate_180(g))


def _identity(g: GridList) -> GridList:
    return [list(row) for row in g]


GEOMETRIC_TRANSFORMS: Dict[str, Callable[[GridList], GridList]] = {
    "identity": _identity,
    "rotate_90": _rotate_90,
    "rotate_180": _rotate_180,
    "rotate_270": _rotate_270,
    "flip_horizontal": _flip_horizontal,
    "flip_vertical": _flip_vertical,
    "transpose": _transpose,
    "anti_transpose": _anti_transpose,
}


# ============================================================
# ESTÁTICOS Grid → Grid
# Se pueden agregar directamente a my_solvers[]
# ============================================================

def solve_rotate_90(grid: Grid) -> Grid:
    """Rota la grilla 90 grados a la derecha."""
    return _make_grid(_rotate_90(_to_list(grid)))


def solve_rotate_180(grid: Grid) -> Grid:
    """Rota la grilla 180 grados."""
    return _make_grid(_rotate_180(_to_list(grid)))


def solve_rotate_270(grid: Grid) -> Grid:
    """Rota la grilla 270 grados a la derecha, o 90 a la izquierda."""
    return _make_grid(_rotate_270(_to_list(grid)))


def solve_flip_horizontal(grid: Grid) -> Grid:
    """Refleja la grilla izquierda-derecha."""
    return _make_grid(_flip_horizontal(_to_list(grid)))


def solve_flip_vertical(grid: Grid) -> Grid:
    """Refleja la grilla arriba-abajo."""
    return _make_grid(_flip_vertical(_to_list(grid)))


def solve_mirror_horizontal(grid: Grid) -> Grid:
    """
    Alias de compatibilidad.
    Reflejo horizontal: izquierda-derecha.
    """
    return solve_flip_horizontal(grid)


def solve_mirror_vertical(grid: Grid) -> Grid:
    """
    Alias de compatibilidad.
    Reflejo vertical: arriba-abajo.
    """
    return solve_flip_vertical(grid)


def solve_transpose(grid: Grid) -> Grid:
    """Transpone la grilla, intercambiando filas y columnas."""
    return _make_grid(_transpose(_to_list(grid)))


def solve_anti_transpose(grid: Grid) -> Grid:
    """Refleja la grilla sobre la anti-diagonal."""
    return _make_grid(_anti_transpose(_to_list(grid)))


def _scale_grid(g: GridList, fh: int, fw: int) -> GridList:
    """
    Escala una grilla.
    Cada celda se convierte en un bloque fh x fw.
    """
    out = []
    for row in g:
        expanded_row = []
        for val in row:
            expanded_row.extend([val] * fw)

        for _ in range(fh):
            out.append(list(expanded_row))

    return out


def solve_scale_2x(grid: Grid) -> Grid:
    """Zoom in 2x. Cada píxel se convierte en un bloque 2x2."""
    return _make_grid(_scale_grid(_to_list(grid), 2, 2))


def solve_scale_3x(grid: Grid) -> Grid:
    """Zoom in 3x. Cada píxel se convierte en un bloque 3x3."""
    return _make_grid(_scale_grid(_to_list(grid), 3, 3))


# ============================================================
# DINÁMICO 1:
# Transformación geométrica pura a nivel task
# ============================================================

def solve_geometric_transform_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta si todos los pares train cumplen:
        output = transform(input)

    Donde transform puede ser:
    - identity
    - rotate_90
    - rotate_180
    - rotate_270
    - flip_horizontal
    - flip_vertical
    - transpose
    - anti_transpose
    """
    for name, transform in GEOMETRIC_TRANSFORMS.items():

        def predictor(g: GridList, transform=transform) -> GridList:
            return transform(g)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


# ============================================================
# DINÁMICO 2:
# Escalado exacto input → output
# ============================================================

def solve_scale_dynamic_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta escalado exacto desde train y aplica al test.

    A diferencia de la versión básica, esta permite:
    - escala cuadrada: 2x, 3x, 4x...
    - escala rectangular: fh x fw

    Ejemplo:
        input 3x4 → output 6x8  => fh=2, fw=2
        input 3x4 → output 6x12 => fh=2, fw=3
    """
    train = _get_train(task)
    factors: Set[Tuple[int, int]] = set()

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        h_in, w_in = _shape(inp)
        h_out, w_out = _shape(out)

        if h_in == 0 or w_in == 0:
            return None

        if h_out % h_in != 0 or w_out % w_in != 0:
            return None

        fh = h_out // h_in
        fw = w_out // w_in

        if fh < 1 or fw < 1:
            return None

        factors.add((fh, fw))

    if len(factors) != 1:
        return None

    fh, fw = next(iter(factors))

    # Evitamos que este solver capture identidad.
    if fh == 1 and fw == 1:
        return None

    # Límite razonable para ARC.
    if fh > 10 or fw > 10:
        return None

    def predictor(g: GridList, fh=fh, fw=fw) -> GridList:
        return _scale_grid(g, fh, fw)

    if not _validate_task_solver(task, predictor):
        return None

    return _predict_tests(task, predictor)


# ============================================================
# DINÁMICO 3:
# Downscale input → output
# ============================================================

def _block_values(g: GridList, r0: int, c0: int, fh: int, fw: int) -> List[int]:
    vals = []
    for dr in range(fh):
        for dc in range(fw):
            vals.append(g[r0 + dr][c0 + dc])
    return vals


def _select_from_block(vals: List[int], mode: str) -> Optional[int]:
    """
    Selecciona un valor representativo de un bloque.
    """
    if not vals:
        return None

    counts = Counter(vals)

    if mode == "uniform":
        return vals[0] if len(counts) == 1 else None

    if mode == "majority_min":
        max_count = max(counts.values())
        candidates = [v for v, c in counts.items() if c == max_count]
        return min(candidates)

    if mode == "majority_max":
        max_count = max(counts.values())
        candidates = [v for v, c in counts.items() if c == max_count]
        return max(candidates)

    if mode == "minority_min":
        min_count = min(counts.values())
        candidates = [v for v, c in counts.items() if c == min_count]
        return min(candidates)

    if mode == "minority_max":
        min_count = min(counts.values())
        candidates = [v for v, c in counts.items() if c == min_count]
        return max(candidates)

    return None


def _downscale_grid(g: GridList, fh: int, fw: int, mode: str) -> Optional[GridList]:
    """
    Reduce una grilla tomando bloques fh x fw.
    """
    h, w = _shape(g)

    if h % fh != 0 or w % fw != 0:
        return None

    out_h = h // fh
    out_w = w // fw
    out = []

    for br in range(out_h):
        row = []
        for bc in range(out_w):
            r0 = br * fh
            c0 = bc * fw

            if mode == "top_left":
                val = g[r0][c0]

            elif mode == "top_right":
                val = g[r0][c0 + fw - 1]

            elif mode == "bottom_left":
                val = g[r0 + fh - 1][c0]

            elif mode == "bottom_right":
                val = g[r0 + fh - 1][c0 + fw - 1]

            elif mode == "center":
                if fh % 2 == 0 or fw % 2 == 0:
                    return None
                val = g[r0 + fh // 2][c0 + fw // 2]

            else:
                vals = _block_values(g, r0, c0, fh, fw)
                val = _select_from_block(vals, mode)
                if val is None:
                    return None

            row.append(val)

        out.append(row)

    return out


def solve_downscale_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta que:
        output = downscale(input)

    Soporta:
    - reducción por bloques uniformes;
    - majority vote;
    - minority vote;
    - top_left;
    - top_right;
    - bottom_left;
    - bottom_right;
    - center.

    Permite factores rectangulares fh x fw.
    """
    train = _get_train(task)
    factors: Set[Tuple[int, int]] = set()

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        h_in, w_in = _shape(inp)
        h_out, w_out = _shape(out)

        if h_out == 0 or w_out == 0:
            return None

        if h_in % h_out != 0 or w_in % w_out != 0:
            return None

        fh = h_in // h_out
        fw = w_in // w_out

        if fh < 1 or fw < 1:
            return None

        factors.add((fh, fw))

    if len(factors) != 1:
        return None

    fh, fw = next(iter(factors))

    # Evitamos capturar identidad.
    if fh == 1 and fw == 1:
        return None

    modes = [
        "uniform",
        "majority_min",
        "majority_max",
        "minority_min",
        "minority_max",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
        "center",
    ]

    for mode in modes:

        def predictor(g: GridList, fh=fh, fw=fw, mode=mode) -> Optional[GridList]:
            return _downscale_grid(g, fh, fw, mode)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


# ============================================================
# DINÁMICO 4:
# Extracción de subgrilla exacta
# ============================================================

def _find_subgrid_positions(inp: GridList, out: GridList) -> List[Tuple[int, int]]:
    """
    Devuelve todas las posiciones donde out aparece exactamente dentro de inp.
    """
    h_in, w_in = _shape(inp)
    h_out, w_out = _shape(out)

    positions = []

    if h_out > h_in or w_out > w_in:
        return positions

    for r in range(h_in - h_out + 1):
        for c in range(w_in - w_out + 1):
            ok = True
            for dr in range(h_out):
                if inp[r + dr][c:c + w_out] != out[dr]:
                    ok = False
                    break

            if ok:
                positions.append((r, c))

    return positions


def _subgrid_by_anchor(
    g: GridList,
    h: int,
    w: int,
    anchor: str,
    abs_r: Optional[int] = None,
    abs_c: Optional[int] = None,
) -> Optional[GridList]:
    """
    Extrae subgrilla según anchor.
    """
    H, W = _shape(g)

    if h > H or w > W:
        return None

    if anchor == "absolute":
        if abs_r is None or abs_c is None:
            return None
        r0, c0 = abs_r, abs_c

    elif anchor == "top_left":
        r0, c0 = 0, 0

    elif anchor == "top_right":
        r0, c0 = 0, W - w

    elif anchor == "bottom_left":
        r0, c0 = H - h, 0

    elif anchor == "bottom_right":
        r0, c0 = H - h, W - w

    elif anchor == "center":
        if (H - h) % 2 != 0 or (W - w) % 2 != 0:
            return None
        r0, c0 = (H - h) // 2, (W - w) // 2

    else:
        return None

    if r0 < 0 or c0 < 0 or r0 + h > H or c0 + w > W:
        return None

    return [row[c0:c0 + w] for row in g[r0:r0 + h]]


def solve_extract_subgrid_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta que el output es una subgrilla exacta del input.

    Aprende estrategias como:
    - posición absoluta fija;
    - top_left;
    - top_right;
    - bottom_left;
    - bottom_right;
    - center.

    Esta es una mejora sobre el enfoque básico que solo aceptaba una posición
    absoluta idéntica.
    """
    train = _get_train(task)

    if not train:
        return None

    output_shapes = set()
    candidate_specs = None

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        h_out, w_out = _shape(out)
        output_shapes.add((h_out, w_out))

        positions = _find_subgrid_positions(inp, out)
        if not positions:
            return None

        H, W = _shape(inp)

        local_specs = set()

        for r, c in positions:
            local_specs.add(("absolute", r, c, h_out, w_out))

            if r == 0 and c == 0:
                local_specs.add(("top_left", None, None, h_out, w_out))

            if r == 0 and c == W - w_out:
                local_specs.add(("top_right", None, None, h_out, w_out))

            if r == H - h_out and c == 0:
                local_specs.add(("bottom_left", None, None, h_out, w_out))

            if r == H - h_out and c == W - w_out:
                local_specs.add(("bottom_right", None, None, h_out, w_out))

            if r * 2 == H - h_out and c * 2 == W - w_out:
                local_specs.add(("center", None, None, h_out, w_out))

        if candidate_specs is None:
            candidate_specs = local_specs
        else:
            candidate_specs &= local_specs

    if not candidate_specs:
        return None

    # Preferimos anchors semánticos antes que absolute.
    priority = {
        "center": 0,
        "top_left": 1,
        "top_right": 2,
        "bottom_left": 3,
        "bottom_right": 4,
        "absolute": 5,
    }

    sorted_specs = sorted(candidate_specs, key=lambda x: priority.get(x[0], 99))

    for anchor, r, c, h, w in sorted_specs:

        def predictor(
            g: GridList,
            anchor=anchor,
            r=r,
            c=c,
            h=h,
            w=w,
        ) -> Optional[GridList]:
            return _subgrid_by_anchor(g, h, w, anchor, r, c)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


# ============================================================
# DINÁMICO 5:
# Extracción de bloque lógico
# ============================================================

def _extract_block(
    g: GridList,
    n_rows: int,
    n_cols: int,
    block_r: int,
    block_c: int,
) -> Optional[GridList]:
    """
    Divide la grilla en n_rows x n_cols bloques iguales
    y extrae el bloque block_r, block_c.
    """
    H, W = _shape(g)

    if H % n_rows != 0 or W % n_cols != 0:
        return None

    bh = H // n_rows
    bw = W // n_cols

    r0 = block_r * bh
    c0 = block_c * bw

    return [row[c0:c0 + bw] for row in g[r0:r0 + bh]]


def solve_extract_block_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta casos tipo:
        input 9x9 dividido en bloques 3x3
        output = bloque central

    Prueba divisiones:
    - 1x2, 2x1
    - 2x2
    - 3x3
    - 4x4
    - hasta 6x6
    """
    possible_specs = None

    for pair in _get_train(task):
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        H, W = _shape(inp)
        h_out, w_out = _shape(out)

        local_specs = set()

        for n_rows in range(1, 7):
            for n_cols in range(1, 7):
                if n_rows == 1 and n_cols == 1:
                    continue

                if H % n_rows != 0 or W % n_cols != 0:
                    continue

                bh = H // n_rows
                bw = W // n_cols

                if bh != h_out or bw != w_out:
                    continue

                for br in range(n_rows):
                    for bc in range(n_cols):
                        block = _extract_block(inp, n_rows, n_cols, br, bc)
                        if block == out:
                            local_specs.add((n_rows, n_cols, br, bc))

        if possible_specs is None:
            possible_specs = local_specs
        else:
            possible_specs &= local_specs

    if not possible_specs:
        return None

    # Preferimos divisiones más pequeñas y luego bloque central si existe.
    def spec_priority(spec):
        n_rows, n_cols, br, bc = spec
        center_score = abs(br - (n_rows - 1) / 2) + abs(bc - (n_cols - 1) / 2)
        return (n_rows * n_cols, center_score)

    for n_rows, n_cols, br, bc in sorted(possible_specs, key=spec_priority):

        def predictor(
            g: GridList,
            n_rows=n_rows,
            n_cols=n_cols,
            br=br,
            bc=bc,
        ) -> Optional[GridList]:
            return _extract_block(g, n_rows, n_cols, br, bc)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


# ============================================================
# DINÁMICO 6:
# Crop por bounding box de fondo
# ============================================================

def _bbox_non_bg(g: GridList, bg: int) -> Optional[Tuple[int, int, int, int]]:
    """
    Bounding box de todos los píxeles != bg.
    Devuelve:
        r_min, r_max_exclusive, c_min, c_max_exclusive
    """
    H, W = _shape(g)

    rows = []
    cols = []

    for r in range(H):
        for c in range(W):
            if g[r][c] != bg:
                rows.append(r)
                cols.append(c)

    if not rows:
        return None

    return min(rows), max(rows) + 1, min(cols), max(cols) + 1


def _crop_non_bg(g: GridList, bg: int) -> Optional[GridList]:
    bb = _bbox_non_bg(g, bg)
    if bb is None:
        return None

    r1, r2, c1, c2 = bb
    return [row[c1:c2] for row in g[r1:r2]]


def solve_crop_non_background_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta:
        output = crop del contenido no-fondo

    Prueba varios fondos:
    - 0
    - color más común
    - todos los colores del primer input
    """
    train = _get_train(task)

    if not train:
        return None

    first_input = _to_list(train[0]["input"])
    bg_candidates = _background_candidates(first_input)

    for bg in bg_candidates:

        def predictor(g: GridList, bg=bg) -> Optional[GridList]:
            return _crop_non_bg(g, bg)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


# ============================================================
# DINÁMICO 7:
# Tiling / repetición de patrón
# ============================================================

def _tile_grid(g: GridList, th: int, tw: int) -> GridList:
    """
    Repite la grilla th veces verticalmente y tw veces horizontalmente.
    """
    H, W = _shape(g)
    out = []

    for tr in range(th):
        for r in range(H):
            row = []
            for tc in range(tw):
                row.extend(g[r])
            out.append(row)

    return out


def solve_tile_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta:
        output = input repetido como patrón

    Ejemplo:
        input 2x2
        output 4x6
        => tile 2 x 3
    """
    train = _get_train(task)
    factors = set()

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        h_in, w_in = _shape(inp)
        h_out, w_out = _shape(out)

        if h_in == 0 or w_in == 0:
            return None

        if h_out % h_in != 0 or w_out % w_in != 0:
            return None

        th = h_out // h_in
        tw = w_out // w_in

        if th < 1 or tw < 1:
            return None

        factors.add((th, tw))

    if len(factors) != 1:
        return None

    th, tw = next(iter(factors))

    # Evitamos identidad.
    if th == 1 and tw == 1:
        return None

    # Diferencia importante:
    # scale_grid repite cada celda.
    # tile_grid repite toda la grilla como patrón.
    def predictor(g: GridList, th=th, tw=tw) -> GridList:
        return _tile_grid(g, th, tw)

    if not _validate_task_solver(task, predictor):
        return None

    return _predict_tests(task, predictor)


# ============================================================
# DINÁMICO 8:
# Crop después de transformación geométrica
# ============================================================

def solve_transform_then_crop_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta:
        output = crop_non_background(transform(input))

    Esto cubre tareas donde primero hay una rotación/reflexión y luego se recorta
    el objeto no-fondo.
    """
    train = _get_train(task)

    if not train:
        return None

    first_input = _to_list(train[0]["input"])
    bg_candidates = _background_candidates(first_input)

    for transform_name, transform in GEOMETRIC_TRANSFORMS.items():
        if transform_name == "identity":
            continue

        for bg in bg_candidates:

            def predictor(
                g: GridList,
                transform=transform,
                bg=bg,
            ) -> Optional[GridList]:
                transformed = transform(g)
                return _crop_non_bg(transformed, bg)

            if _validate_task_solver(task, predictor):
                return _predict_tests(task, predictor)

    return None


# ============================================================
# DINÁMICO 9:
# Crop y luego transformación geométrica
# ============================================================

def solve_crop_then_transform_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta:
        output = transform(crop_non_background(input))
    """
    train = _get_train(task)

    if not train:
        return None

    first_input = _to_list(train[0]["input"])
    bg_candidates = _background_candidates(first_input)

    for bg in bg_candidates:
        for transform_name, transform in GEOMETRIC_TRANSFORMS.items():
            if transform_name == "identity":
                continue

            def predictor(
                g: GridList,
                bg=bg,
                transform=transform,
            ) -> Optional[GridList]:
                cropped = _crop_non_bg(g, bg)
                if cropped is None:
                    return None
                return transform(cropped)

            if _validate_task_solver(task, predictor):
                return _predict_tests(task, predictor)

    return None


# ============================================================
# DINÁMICO 10:
# Subgrid + transformación geométrica
# ============================================================

def solve_subgrid_transform_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta casos donde:
        output = transform(subgrid(input))

    Útil cuando el output aparece dentro del input pero rotado/reflejado.
    """
    train = _get_train(task)

    if not train:
        return None

    possible_specs = None

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        H, W = _shape(inp)
        h_out, w_out = _shape(out)

        local_specs = set()

        for transform_name, transform in GEOMETRIC_TRANSFORMS.items():
            if transform_name == "identity":
                continue

            # Para encontrar el subgrid original, aplicamos la inversa por fuerza bruta:
            # probamos todos los subgrids posibles cuyo transform tenga shape de output.
            for h in range(1, H + 1):
                for w in range(1, W + 1):
                    for r in range(0, H - h + 1):
                        for c in range(0, W - w + 1):
                            sub = [row[c:c + w] for row in inp[r:r + h]]
                            transformed = transform(sub)

                            if transformed == out:
                                local_specs.add(("absolute", r, c, h, w, transform_name))

                                if r == 0 and c == 0:
                                    local_specs.add(("top_left", None, None, h, w, transform_name))

                                if r == 0 and c == W - w:
                                    local_specs.add(("top_right", None, None, h, w, transform_name))

                                if r == H - h and c == 0:
                                    local_specs.add(("bottom_left", None, None, h, w, transform_name))

                                if r == H - h and c == W - w:
                                    local_specs.add(("bottom_right", None, None, h, w, transform_name))

                                if r * 2 == H - h and c * 2 == W - w:
                                    local_specs.add(("center", None, None, h, w, transform_name))

        if possible_specs is None:
            possible_specs = local_specs
        else:
            possible_specs &= local_specs

    if not possible_specs:
        return None

    priority = {
        "center": 0,
        "top_left": 1,
        "top_right": 2,
        "bottom_left": 3,
        "bottom_right": 4,
        "absolute": 5,
    }

    sorted_specs = sorted(possible_specs, key=lambda x: priority.get(x[0], 99))

    for anchor, r, c, h, w, transform_name in sorted_specs:
        transform = GEOMETRIC_TRANSFORMS[transform_name]

        def predictor(
            g: GridList,
            anchor=anchor,
            r=r,
            c=c,
            h=h,
            w=w,
            transform=transform,
        ) -> Optional[GridList]:
            sub = _subgrid_by_anchor(g, h, w, anchor, r, c)
            if sub is None:
                return None
            return transform(sub)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


# ============================================================
# LISTA DE SOLVERS DINÁMICOS PARA ensemble.py
# ============================================================

GEOMETRY_TASK_SOLVERS = [
    solve_geometric_transform_task,
    solve_scale_dynamic_task,
    solve_downscale_task,
    solve_extract_subgrid_task,
    solve_extract_block_task,
    solve_crop_non_background_task,
    solve_tile_task,
    solve_transform_then_crop_task,
    solve_crop_then_transform_task,
    solve_subgrid_transform_task,
]


def solve_geometry_task(task: dict, return_all: bool = False):
    """
    Ejecuta todos los solvers dinámicos de geometría.

    Si return_all=False:
        devuelve la primera predicción válida.

    Si return_all=True:
        devuelve todas las predicciones válidas únicas.
    """
    predictions = []

    for solver in GEOMETRY_TASK_SOLVERS:
        try:
            pred = solver(task)
        except Exception:
            pred = None

        if pred is not None:
            if not return_all:
                return pred

            key = repr(pred)
            if key not in {repr(p) for p in predictions}:
                predictions.append(pred)

    if return_all:
        return predictions

    return None


# Alias opcionales para integrarlo fácilmente.
def solve_task(task: dict):
    return solve_geometry_task(task)


def solve(task: dict):
    return solve_geometry_task(task)