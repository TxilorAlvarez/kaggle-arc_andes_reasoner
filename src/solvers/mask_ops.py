# src/solvers/mask_ops.py

from typing import Optional, List, Dict, Tuple, Callable, Any, Set
from collections import Counter
from itertools import combinations


try:
    from src.io import Grid
except Exception:
    Grid = None


try:
    from src.grid_ops import grid_to_list
except Exception:
    grid_to_list = None


# ============================================================
# TYPES
# ============================================================

GridList = List[List[int]]
Mask = List[List[bool]]
TaskPredictions = List[List[List[int]]]


# ============================================================
# HELPERS BÁSICOS
# ============================================================

def _to_raw(grid_input) -> GridList:
    """
    Convierte Grid, dict {"grid": ...}, dict {"input": ...} o lista cruda
    a list-of-lists.

    Mantiene compatibilidad con tu framework actual.
    """
    if isinstance(grid_input, dict):
        if "grid" in grid_input:
            grid_input = grid_input["grid"]
        elif "input" in grid_input:
            grid_input = grid_input["input"]

    if grid_to_list is not None:
        try:
            return [list(row) for row in grid_to_list(grid_input)]
        except Exception:
            pass

    if hasattr(grid_input, "grid"):
        return [list(row) for row in grid_input.grid]

    return [list(row) for row in grid_input]


def _wrap(grid: GridList):
    if Grid is not None:
        return Grid(grid=grid)
    return grid


def _shape(grid: GridList) -> Tuple[int, int]:
    if not grid:
        return 0, 0
    return len(grid), len(grid[0])


def _same(a: GridList, b: GridList) -> bool:
    return a == b


def _copy_grid(grid: GridList) -> GridList:
    return [list(row) for row in grid]


def _make_grid(h: int, w: int, fill: int = 0) -> GridList:
    return [[fill for _ in range(w)] for _ in range(h)]


def _make_zero_grid(h: int, w: int) -> GridList:
    return _make_grid(h, w, 0)


def _in_arc_bounds(grid: GridList, max_size: int = 30) -> bool:
    h, w = _shape(grid)
    return 1 <= h <= max_size and 1 <= w <= max_size


def _get_train(task: dict) -> List[Dict]:
    return task.get("train", [])


def _get_test_inputs(task: dict) -> List[GridList]:
    tests = []
    for pair in task.get("test", []):
        if isinstance(pair, dict) and "input" in pair:
            tests.append(_to_raw(pair["input"]))
        else:
            tests.append(_to_raw(pair))
    return tests


def _validate_task_solver(
    task: dict,
    predictor: Callable[[GridList], Optional[GridList]],
    check_bounds: bool = True,
) -> bool:
    for pair in _get_train(task):
        inp = _to_raw(pair["input"])
        out = _to_raw(pair["output"])

        pred = predictor(inp)

        if pred is None:
            return False

        if check_bounds and not _in_arc_bounds(pred):
            return False

        if not _same(pred, out):
            return False

    return True


def _predict_tests(
    task: dict,
    predictor: Callable[[GridList], Optional[GridList]],
    check_bounds: bool = True,
) -> Optional[TaskPredictions]:
    preds = []

    for inp in _get_test_inputs(task):
        pred = predictor(inp)

        if pred is None:
            return None

        if check_bounds and not _in_arc_bounds(pred):
            return None

        preds.append(pred)

    return preds


# ============================================================
# COLOR HELPERS
# ============================================================

def _all_values(grid: GridList) -> List[int]:
    return [v for row in grid for v in row]


def _colors(grid: GridList) -> List[int]:
    return sorted(set(_all_values(grid)))


def _nonzero_colors(grid: GridList) -> List[int]:
    return sorted(set(v for row in grid for v in row if v != 0))


def _color_counts(grid: GridList) -> Counter:
    return Counter(_all_values(grid))


def _most_common_color(grid: GridList) -> int:
    return _color_counts(grid).most_common(1)[0][0]


def _least_common_color(grid: GridList) -> int:
    counts = _color_counts(grid)
    min_count = min(counts.values())
    return min(c for c, n in counts.items() if n == min_count)


def _dominant_nonzero_color(grid: GridList) -> Optional[int]:
    vals = [v for row in grid for v in row if v != 0]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def _minority_nonzero_color(grid: GridList) -> Optional[int]:
    vals = [v for row in grid for v in row if v != 0]
    if not vals:
        return None
    counts = Counter(vals)
    min_count = min(counts.values())
    return min(c for c, n in counts.items() if n == min_count)


def _background_candidates(grid: GridList) -> List[int]:
    """
    En ARC el fondo suele ser 0, pero no siempre.
    Probamos:
    - 0
    - color más frecuente
    - color menos frecuente
    - todos los colores presentes
    """
    cands = []

    if grid:
        cands.append(0)
        cands.append(_most_common_color(grid))
        cands.append(_least_common_color(grid))
        cands.extend(_colors(grid))

    out = []
    for c in cands:
        if c not in out:
            out.append(c)

    return out


def _foreground_candidates(grid: GridList) -> List[int]:
    """
    Colores razonables para usar como color foreground en una máscara.
    """
    cands = []

    nz_dom = _dominant_nonzero_color(grid)
    nz_min = _minority_nonzero_color(grid)

    if nz_dom is not None:
        cands.append(nz_dom)
    if nz_min is not None:
        cands.append(nz_min)

    cands.extend(_nonzero_colors(grid))
    cands.extend(_colors(grid))

    out = []
    for c in cands:
        if c not in out:
            out.append(c)

    return out


# ============================================================
# MASK HELPERS
# ============================================================

def _color_mask(grid: GridList, color: int) -> Mask:
    h, w = _shape(grid)
    return [[grid[r][c] == color for c in range(w)] for r in range(h)]


def _colors_mask(grid: GridList, selected_colors: Set[int]) -> Mask:
    h, w = _shape(grid)
    return [[grid[r][c] in selected_colors for c in range(w)] for r in range(h)]


def _non_bg_mask(grid: GridList, bg: int = 0) -> Mask:
    h, w = _shape(grid)
    return [[grid[r][c] != bg for c in range(w)] for r in range(h)]


def _invert_mask(mask: Mask) -> Mask:
    h, w = _shape(mask)
    return [[not mask[r][c] for c in range(w)] for r in range(h)]


def _union_masks(mask_a: Mask, mask_b: Mask) -> Mask:
    h, w = _shape(mask_a)
    return [[mask_a[r][c] or mask_b[r][c] for c in range(w)] for r in range(h)]


def _intersect_masks(mask_a: Mask, mask_b: Mask) -> Mask:
    h, w = _shape(mask_a)
    return [[mask_a[r][c] and mask_b[r][c] for c in range(w)] for r in range(h)]


def _subtract_masks(mask_a: Mask, mask_b: Mask) -> Mask:
    """
    A - B.
    """
    h, w = _shape(mask_a)
    return [[mask_a[r][c] and not mask_b[r][c] for c in range(w)] for r in range(h)]


def _mask_area(mask: Mask) -> int:
    return sum(1 for row in mask for v in row if v)


def _mask_empty(mask: Mask) -> bool:
    return _mask_area(mask) == 0


def _mask_bbox(mask: Mask) -> Optional[Tuple[int, int, int, int]]:
    """
    Devuelve bbox inclusivo:
        r1, c1, r2, c2
    """
    cells = [
        (r, c)
        for r in range(len(mask))
        for c in range(len(mask[0]))
        if mask[r][c]
    ]

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]

    return min(rs), min(cs), max(rs), max(cs)


def _crop_bbox(grid: GridList, bbox: Optional[Tuple[int, int, int, int]]) -> Optional[GridList]:
    if bbox is None:
        return None

    r1, c1, r2, c2 = bbox
    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def _crop_mask(mask: Mask, bbox: Optional[Tuple[int, int, int, int]]) -> Optional[Mask]:
    if bbox is None:
        return None

    r1, c1, r2, c2 = bbox
    return [row[c1:c2 + 1] for row in mask[r1:r2 + 1]]


def _apply_mask_keep_original(
    grid: GridList,
    mask: Mask,
    bg: int = 0,
) -> GridList:
    """
    Mantiene los valores originales donde mask=True.
    En el resto pone bg.
    """
    h, w = _shape(grid)
    out = _make_grid(h, w, bg)

    for r in range(h):
        for c in range(w):
            if mask[r][c]:
                out[r][c] = grid[r][c]

    return out


def _mask_to_grid(
    mask: Mask,
    fg: int = 1,
    bg: int = 0,
) -> GridList:
    h, w = _shape(mask)
    return [[fg if mask[r][c] else bg for c in range(w)] for r in range(h)]


def _fill_bbox_grid(
    shape: Tuple[int, int],
    bbox: Optional[Tuple[int, int, int, int]],
    fill: int,
    bg: int = 0,
) -> Optional[GridList]:
    if bbox is None:
        return None

    h, w = shape
    r1, c1, r2, c2 = bbox

    out = _make_grid(h, w, bg)

    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            out[r][c] = fill

    return out


def _solid_bbox_crop(
    bbox: Optional[Tuple[int, int, int, int]],
    fill: int,
) -> Optional[GridList]:
    if bbox is None:
        return None

    r1, c1, r2, c2 = bbox
    h = r2 - r1 + 1
    w = c2 - c1 + 1

    return _make_grid(h, w, fill)


# ============================================================
# SELECTORES DE MÁSCARA
# ============================================================

def _color_by_selector(grid: GridList, selector: Tuple) -> Optional[int]:
    """
    selector:
      ("color", c)
      ("dominant_nonzero",)
      ("minority_nonzero",)
      ("most_common",)
      ("least_common",)
      ("rank_nonzero_desc", rank)
      ("rank_nonzero_asc", rank)
    """
    kind = selector[0]

    if kind == "color":
        return selector[1]

    if kind == "dominant_nonzero":
        return _dominant_nonzero_color(grid)

    if kind == "minority_nonzero":
        return _minority_nonzero_color(grid)

    if kind == "most_common":
        return _most_common_color(grid)

    if kind == "least_common":
        return _least_common_color(grid)

    if kind == "rank_nonzero_desc":
        rank = selector[1]
        vals = [v for row in grid for v in row if v != 0]
        if not vals:
            return None
        counts = Counter(vals)
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if rank >= len(ordered):
            return None
        return ordered[rank][0]

    if kind == "rank_nonzero_asc":
        rank = selector[1]
        vals = [v for row in grid for v in row if v != 0]
        if not vals:
            return None
        counts = Counter(vals)
        ordered = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
        if rank >= len(ordered):
            return None
        return ordered[rank][0]

    return None


def _mask_from_spec(grid: GridList, spec: Tuple) -> Optional[Mask]:
    """
    Construye una máscara desde una especificación.

    spec ejemplos:
      ("non_bg", bg)
      ("color_selector", selector)
      ("colors", frozenset({1, 2}))
      ("all_nonzero",)
      ("not_color_selector", selector)
      ("union_color_selectors", selector_a, selector_b)
      ("minus_color_selector", bg, selector)
    """
    kind = spec[0]

    if kind == "non_bg":
        bg = spec[1]
        return _non_bg_mask(grid, bg)

    if kind == "all_nonzero":
        return _non_bg_mask(grid, 0)

    if kind == "color_selector":
        selector = spec[1]
        color = _color_by_selector(grid, selector)
        if color is None:
            return None
        return _color_mask(grid, color)

    if kind == "colors":
        selected = set(spec[1])
        return _colors_mask(grid, selected)

    if kind == "not_color_selector":
        selector = spec[1]
        color = _color_by_selector(grid, selector)
        if color is None:
            return None
        return _invert_mask(_color_mask(grid, color))

    if kind == "union_color_selectors":
        selector_a = spec[1]
        selector_b = spec[2]

        color_a = _color_by_selector(grid, selector_a)
        color_b = _color_by_selector(grid, selector_b)

        if color_a is None or color_b is None:
            return None

        return _colors_mask(grid, {color_a, color_b})

    if kind == "minus_color_selector":
        bg = spec[1]
        selector = spec[2]

        base = _non_bg_mask(grid, bg)
        color = _color_by_selector(grid, selector)
        if color is None:
            return None

        remove = _color_mask(grid, color)
        return _subtract_masks(base, remove)

    return None


def _candidate_mask_specs_from_grid(grid: GridList) -> List[Tuple]:
    """
    Genera especificaciones razonables de máscaras a partir de un input.

    No genera todas las combinaciones posibles, solo las más útiles para ARC.
    """
    specs = []

    # No-fondo usando distintos fondos.
    for bg in _background_candidates(grid):
        specs.append(("non_bg", bg))

    specs.append(("all_nonzero",))

    # Colores concretos.
    for c in _colors(grid):
        specs.append(("color_selector", ("color", c)))

    # Selectores por frecuencia.
    specs.extend([
        ("color_selector", ("dominant_nonzero",)),
        ("color_selector", ("minority_nonzero",)),
        ("color_selector", ("most_common",)),
        ("color_selector", ("least_common",)),
        ("color_selector", ("rank_nonzero_desc", 0)),
        ("color_selector", ("rank_nonzero_asc", 0)),
    ])

    # Segundo y tercer color por ranking, cuando existan.
    specs.extend([
        ("color_selector", ("rank_nonzero_desc", 1)),
        ("color_selector", ("rank_nonzero_desc", 2)),
        ("color_selector", ("rank_nonzero_asc", 1)),
        ("color_selector", ("rank_nonzero_asc", 2)),
    ])

    # Unión de dos colores concretos.
    cols = _colors(grid)
    for a, b in combinations(cols, 2):
        specs.append(("colors", frozenset({a, b})))

    # Unión de dos colores no-cero concretos.
    nz = _nonzero_colors(grid)
    for a, b in combinations(nz, 2):
        specs.append(("colors", frozenset({a, b})))

    # No-fondo menos color dominante/minoritario.
    for bg in _background_candidates(grid):
        specs.append(("minus_color_selector", bg, ("dominant_nonzero",)))
        specs.append(("minus_color_selector", bg, ("minority_nonzero",)))

    # Quitar duplicados.
    out = []
    seen = set()
    for s in specs:
        key = repr(s)
        if key not in seen:
            seen.add(key)
            out.append(s)

    return out


# ============================================================
# MODOS DE SALIDA DESDE MÁSCARA
# ============================================================

def _output_from_mask(
    grid: GridList,
    mask: Mask,
    mode: Tuple,
) -> Optional[GridList]:
    """
    mode ejemplos:
      ("crop_original",)
      ("crop_keep_mask", bg)
      ("full_keep_mask", bg)
      ("crop_binary", fg, bg)
      ("full_binary", fg, bg)
      ("crop_solid_bbox", fill)
      ("full_solid_bbox", fill, bg)
      ("crop_mask_values", selected_color, bg)
    """
    if mask is None or _mask_empty(mask):
        return None

    h, w = _shape(grid)
    bbox = _mask_bbox(mask)

    kind = mode[0]

    if kind == "crop_original":
        return _crop_bbox(grid, bbox)

    if kind == "crop_keep_mask":
        bg = mode[1]
        kept = _apply_mask_keep_original(grid, mask, bg)
        return _crop_bbox(kept, bbox)

    if kind == "full_keep_mask":
        bg = mode[1]
        return _apply_mask_keep_original(grid, mask, bg)

    if kind == "crop_binary":
        fg, bg = mode[1], mode[2]
        cropped_mask = _crop_mask(mask, bbox)
        if cropped_mask is None:
            return None
        return _mask_to_grid(cropped_mask, fg=fg, bg=bg)

    if kind == "full_binary":
        fg, bg = mode[1], mode[2]
        return _mask_to_grid(mask, fg=fg, bg=bg)

    if kind == "crop_solid_bbox":
        fill = mode[1]
        return _solid_bbox_crop(bbox, fill)

    if kind == "full_solid_bbox":
        fill, bg = mode[1], mode[2]
        return _fill_bbox_grid((h, w), bbox, fill=fill, bg=bg)

    return None


def _candidate_output_modes_from_pair(inp: GridList, out: GridList) -> List[Tuple]:
    """
    Genera modos de salida candidatos usando colores observados en input/output.
    """
    modes = []

    input_colors = _colors(inp)
    output_colors = _colors(out)

    bg_candidates = []
    bg_candidates.extend(_background_candidates(inp))
    bg_candidates.extend(_background_candidates(out))

    fg_candidates = []
    fg_candidates.extend(_foreground_candidates(inp))
    fg_candidates.extend(_foreground_candidates(out))
    fg_candidates.extend(output_colors)

    # Crop del input original dentro del bbox.
    modes.append(("crop_original",))

    # Mantener solo máscara.
    for bg in bg_candidates:
        modes.append(("crop_keep_mask", bg))
        modes.append(("full_keep_mask", bg))

    # Máscara binaria/coloreada.
    for fg in fg_candidates:
        for bg in bg_candidates:
            if fg != bg:
                modes.append(("crop_binary", fg, bg))
                modes.append(("full_binary", fg, bg))

    # Rectángulo sólido del bbox.
    for fill in fg_candidates:
        modes.append(("crop_solid_bbox", fill))

        for bg in bg_candidates:
            if fill != bg:
                modes.append(("full_solid_bbox", fill, bg))

    # Quitar duplicados.
    unique = []
    seen = set()

    for m in modes:
        key = repr(m)
        if key not in seen:
            seen.add(key)
            unique.append(m)

    return unique


# ============================================================
# SOLVERS ESTÁTICOS Grid -> Grid
# ============================================================

def solve_crop_nonzero_mask(grid_input) -> Optional["Any"]:
    """
    Recorta el bbox de todas las celdas no-cero.
    """
    grid = _to_raw(grid_input)
    mask = _non_bg_mask(grid, 0)
    bbox = _mask_bbox(mask)

    if bbox is None:
        return None

    out = _crop_bbox(grid, bbox)

    if out is None or out == grid:
        return None

    return _wrap(out)


def solve_extract_dominant_color_mask(grid_input) -> Optional["Any"]:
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

    if out is None or out == grid:
        return None

    return _wrap(out)


def solve_extract_minority_color_mask(grid_input) -> Optional["Any"]:
    """
    Extrae el bbox del color no-cero menos frecuente.
    """
    grid = _to_raw(grid_input)
    color = _minority_nonzero_color(grid)

    if color is None:
        return None

    mask = _color_mask(grid, color)
    bbox = _mask_bbox(mask)

    if bbox is None:
        return None

    out = _crop_bbox(grid, bbox)

    if out is None or out == grid:
        return None

    return _wrap(out)


def solve_union_two_colors_mask(grid_input) -> Optional["Any"]:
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

    if out is None or out == grid:
        return None

    return _wrap(out)


def solve_keep_dominant_color_only(grid_input) -> Optional["Any"]:
    """
    Mantiene solo el color dominante no-cero.
    El resto se vuelve 0.
    """
    grid = _to_raw(grid_input)
    color = _dominant_nonzero_color(grid)

    if color is None:
        return None

    mask = _color_mask(grid, color)
    out = _apply_mask_keep_original(grid, mask, bg=0)

    if out == grid:
        return None

    return _wrap(out)


def solve_keep_minority_color_only(grid_input) -> Optional["Any"]:
    """
    Mantiene solo el color no-cero menos frecuente.
    El resto se vuelve 0.
    """
    grid = _to_raw(grid_input)
    color = _minority_nonzero_color(grid)

    if color is None:
        return None

    mask = _color_mask(grid, color)
    out = _apply_mask_keep_original(grid, mask, bg=0)

    if out == grid:
        return None

    return _wrap(out)


def solve_binary_nonzero_mask(grid_input) -> Optional["Any"]:
    """
    Convierte toda celda no-cero en 1 y toda celda cero en 0.
    """
    grid = _to_raw(grid_input)
    mask = _non_bg_mask(grid, 0)

    if _mask_empty(mask):
        return None

    out = _mask_to_grid(mask, fg=1, bg=0)

    if out == grid:
        return None

    return _wrap(out)


def solve_crop_binary_nonzero_mask(grid_input) -> Optional["Any"]:
    """
    Recorta el bbox no-cero y devuelve la máscara binaria croppeada.
    """
    grid = _to_raw(grid_input)
    mask = _non_bg_mask(grid, 0)
    bbox = _mask_bbox(mask)

    if bbox is None:
        return None

    cropped = _crop_mask(mask, bbox)

    if cropped is None:
        return None

    out = _mask_to_grid(cropped, fg=1, bg=0)

    if out == grid:
        return None

    return _wrap(out)


# ============================================================
# INFERENCIA DINÁMICA DE REGLAS DE MÁSCARA
# ============================================================

def _candidate_specs_from_task(task: dict) -> List[Tuple[Tuple, Tuple]]:
    """
    Devuelve candidatos:
        (mask_spec, output_mode)

    La generación se basa en el primer ejemplo train, pero la validación se hace
    contra todos los ejemplos train.
    """
    train = _get_train(task)

    if not train:
        return []

    first_inp = _to_raw(train[0]["input"])
    first_out = _to_raw(train[0]["output"])

    mask_specs = _candidate_mask_specs_from_grid(first_inp)
    output_modes = _candidate_output_modes_from_pair(first_inp, first_out)

    candidates = []

    for ms in mask_specs:
        for om in output_modes:
            candidates.append((ms, om))

    return candidates


def _predict_from_mask_rule(
    grid: GridList,
    mask_spec: Tuple,
    output_mode: Tuple,
) -> Optional[GridList]:
    mask = _mask_from_spec(grid, mask_spec)

    if mask is None or _mask_empty(mask):
        return None

    return _output_from_mask(grid, mask, output_mode)


def solve_mask_rule_task(task: dict) -> Optional[TaskPredictions]:
    """
    Solver dinámico principal de máscaras.

    Aprende una regla validando contra todos los pares train:
        mask = f(input)
        output = g(input, mask)

    Donde f puede ser:
    - no fondo;
    - color específico;
    - color dominante;
    - color minoritario;
    - color por ranking de frecuencia;
    - unión de colores;
    - no-fondo menos color dominante/minoritario.

    Y g puede ser:
    - crop original del bbox;
    - mantener solo máscara;
    - máscara binaria completa;
    - máscara binaria croppeada;
    - bbox sólido;
    - bbox sólido completo.
    """
    candidates = _candidate_specs_from_task(task)

    for mask_spec, output_mode in candidates:

        def predictor(
            g: GridList,
            mask_spec=mask_spec,
            output_mode=output_mode,
        ) -> Optional[GridList]:
            return _predict_from_mask_rule(g, mask_spec, output_mode)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


# ============================================================
# SOLVERS DINÁMICOS ESPECIALIZADOS
# ============================================================

def solve_crop_by_learned_background_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta:
        output = crop de todo lo que no es bg

    A diferencia de crop_nonzero, aprende bg desde train.
    """
    train = _get_train(task)

    if not train:
        return None

    first_inp = _to_raw(train[0]["input"])

    for bg in _background_candidates(first_inp):

        def predictor(g: GridList, bg=bg) -> Optional[GridList]:
            mask = _non_bg_mask(g, bg)
            bbox = _mask_bbox(mask)
            if bbox is None:
                return None
            return _crop_bbox(g, bbox)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


def solve_crop_selected_color_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta que output es el bbox de un color seleccionado por regla:
    - color fijo;
    - dominante no-cero;
    - minoritario no-cero;
    - más frecuente;
    - menos frecuente.
    """
    train = _get_train(task)

    if not train:
        return None

    first_inp = _to_raw(train[0]["input"])

    selectors = []

    for c in _colors(first_inp):
        selectors.append(("color", c))

    selectors.extend([
        ("dominant_nonzero",),
        ("minority_nonzero",),
        ("most_common",),
        ("least_common",),
        ("rank_nonzero_desc", 0),
        ("rank_nonzero_desc", 1),
        ("rank_nonzero_asc", 0),
        ("rank_nonzero_asc", 1),
    ])

    for selector in selectors:

        def predictor(g: GridList, selector=selector) -> Optional[GridList]:
            color = _color_by_selector(g, selector)
            if color is None:
                return None

            mask = _color_mask(g, color)
            bbox = _mask_bbox(mask)

            if bbox is None:
                return None

            return _crop_bbox(g, bbox)

        if _validate_task_solver(task, predictor):
            return _predict_tests(task, predictor)

    return None


def solve_keep_selected_color_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta:
        output = input con solo un color conservado, resto bg.
    """
    train = _get_train(task)

    if not train:
        return None

    first_inp = _to_raw(train[0]["input"])

    selectors = []

    for c in _colors(first_inp):
        selectors.append(("color", c))

    selectors.extend([
        ("dominant_nonzero",),
        ("minority_nonzero",),
        ("most_common",),
        ("least_common",),
        ("rank_nonzero_desc", 0),
        ("rank_nonzero_desc", 1),
        ("rank_nonzero_asc", 0),
        ("rank_nonzero_asc", 1),
    ])

    bg_candidates = _background_candidates(first_inp)

    for selector in selectors:
        for bg in bg_candidates:

            def predictor(g: GridList, selector=selector, bg=bg) -> Optional[GridList]:
                color = _color_by_selector(g, selector)
                if color is None:
                    return None

                mask = _color_mask(g, color)

                if _mask_empty(mask):
                    return None

                return _apply_mask_keep_original(g, mask, bg=bg)

            if _validate_task_solver(task, predictor):
                return _predict_tests(task, predictor)

    return None


def solve_binary_mask_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta que output es una máscara binaria o coloreada.
    Puede ser full-size o croppeada al bbox.
    """
    train = _get_train(task)

    if not train:
        return None

    first_inp = _to_raw(train[0]["input"])
    first_out = _to_raw(train[0]["output"])

    mask_specs = _candidate_mask_specs_from_grid(first_inp)

    fg_candidates = _foreground_candidates(first_out) + _foreground_candidates(first_inp)
    bg_candidates = _background_candidates(first_out) + _background_candidates(first_inp)

    modes = []

    for fg in fg_candidates:
        for bg in bg_candidates:
            if fg == bg:
                continue
            modes.append(("full_binary", fg, bg))
            modes.append(("crop_binary", fg, bg))

    # Dedupe
    unique_modes = []
    seen = set()
    for m in modes:
        if repr(m) not in seen:
            seen.add(repr(m))
            unique_modes.append(m)

    for mask_spec in mask_specs:
        for mode in unique_modes:

            def predictor(
                g: GridList,
                mask_spec=mask_spec,
                mode=mode,
            ) -> Optional[GridList]:
                mask = _mask_from_spec(g, mask_spec)
                if mask is None or _mask_empty(mask):
                    return None
                return _output_from_mask(g, mask, mode)

            if _validate_task_solver(task, predictor):
                return _predict_tests(task, predictor)

    return None


def solve_bbox_fill_task(task: dict) -> Optional[TaskPredictions]:
    """
    Detecta tareas donde el output es el bbox de una máscara rellenado.

    Casos:
    - output es solo el rectángulo sólido croppeado.
    - output es la grilla completa con el rectángulo sólido dibujado.
    """
    train = _get_train(task)

    if not train:
        return None

    first_inp = _to_raw(train[0]["input"])
    first_out = _to_raw(train[0]["output"])

    mask_specs = _candidate_mask_specs_from_grid(first_inp)

    fill_candidates = _foreground_candidates(first_out) + _foreground_candidates(first_inp)
    bg_candidates = _background_candidates(first_out) + _background_candidates(first_inp)

    modes = []

    for fill in fill_candidates:
        modes.append(("crop_solid_bbox", fill))

        for bg in bg_candidates:
            if fill != bg:
                modes.append(("full_solid_bbox", fill, bg))

    # Dedupe
    unique_modes = []
    seen = set()
    for m in modes:
        if repr(m) not in seen:
            seen.add(repr(m))
            unique_modes.append(m)

    for mask_spec in mask_specs:
        for mode in unique_modes:

            def predictor(
                g: GridList,
                mask_spec=mask_spec,
                mode=mode,
            ) -> Optional[GridList]:
                mask = _mask_from_spec(g, mask_spec)
                if mask is None or _mask_empty(mask):
                    return None
                return _output_from_mask(g, mask, mode)

            if _validate_task_solver(task, predictor):
                return _predict_tests(task, predictor)

    return None


def solve_mask_boolean_ops_task(task: dict) -> Optional[TaskPredictions]:
    """
    Solver para operaciones booleanas simples entre máscaras de colores.

    Busca reglas como:
    - máscara color A OR color B;
    - máscara no-bg MINUS color A;
    - crop de esas máscaras;
    - full mask binaria/coloreada.

    Parte de esto ya está cubierto por solve_mask_rule_task, pero este solver
    lo hace de manera más explícita y compacta.
    """
    train = _get_train(task)

    if not train:
        return None

    first_inp = _to_raw(train[0]["input"])
    first_out = _to_raw(train[0]["output"])

    colors = _colors(first_inp)
    nonzero = _nonzero_colors(first_inp)

    mask_specs = []

    # OR de dos colores.
    for a, b in combinations(colors, 2):
        mask_specs.append(("colors", frozenset({a, b})))

    # OR de dos colores no-cero.
    for a, b in combinations(nonzero, 2):
        mask_specs.append(("colors", frozenset({a, b})))

    # No fondo menos un color.
    for bg in _background_candidates(first_inp):
        for c in colors:
            mask_specs.append(("minus_color_selector", bg, ("color", c)))

    output_modes = _candidate_output_modes_from_pair(first_inp, first_out)

    for mask_spec in mask_specs:
        for output_mode in output_modes:

            def predictor(
                g: GridList,
                mask_spec=mask_spec,
                output_mode=output_mode,
            ) -> Optional[GridList]:
                return _predict_from_mask_rule(g, mask_spec, output_mode)

            if _validate_task_solver(task, predictor):
                return _predict_tests(task, predictor)

    return None


# ============================================================
# COMPATIBILIDAD CON TU INFERENCIA ANTERIOR
# ============================================================

def _infer_mask_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    """
    Versión de compatibilidad.

    Antes solo devolvía:
    - crop_nonzero
    - extract_dominant_color
    - union_two_colors_bbox

    Ahora intenta esas reglas primero para conservar comportamiento esperado.
    """
    candidates = [
        "crop_nonzero",
        "extract_dominant_color",
        "extract_minority_color",
        "union_two_colors_bbox",
        "binary_nonzero_crop",
    ]

    valid = []

    for rule in candidates:
        ok = True

        for pair in train_pairs:
            inp = _to_raw(pair["input"])
            out = _to_raw(pair["output"])

            pred = None

            if rule == "crop_nonzero":
                mask = _non_bg_mask(inp, 0)
                bbox = _mask_bbox(mask)
                pred = _crop_bbox(inp, bbox) if bbox is not None else None

            elif rule == "extract_dominant_color":
                color = _dominant_nonzero_color(inp)
                if color is not None:
                    mask = _color_mask(inp, color)
                    bbox = _mask_bbox(mask)
                    pred = _crop_bbox(inp, bbox) if bbox is not None else None

            elif rule == "extract_minority_color":
                color = _minority_nonzero_color(inp)
                if color is not None:
                    mask = _color_mask(inp, color)
                    bbox = _mask_bbox(mask)
                    pred = _crop_bbox(inp, bbox) if bbox is not None else None

            elif rule == "union_two_colors_bbox":
                cols = _nonzero_colors(inp)
                if len(cols) == 2:
                    mask = _colors_mask(inp, set(cols))
                    bbox = _mask_bbox(mask)
                    pred = _crop_bbox(inp, bbox) if bbox is not None else None

            elif rule == "binary_nonzero_crop":
                mask = _non_bg_mask(inp, 0)
                bbox = _mask_bbox(mask)
                cropped = _crop_mask(mask, bbox) if bbox is not None else None
                pred = _mask_to_grid(cropped, fg=1, bg=0) if cropped is not None else None

            if pred is None or pred != out:
                ok = False
                break

        if ok:
            valid.append(rule)

    if not valid:
        return None

    return {"rule": valid[0]}


def solve_legacy_mask_rule_task(task: dict) -> Optional[TaskPredictions]:
    """
    Solver compatible con la lógica anterior.
    Se mantiene por si tu ensemble dependía de este comportamiento.
    """
    train_pairs = [
        {
            "input": _to_raw(p["input"]),
            "output": _to_raw(p["output"]),
        }
        for p in task.get("train", [])
    ]

    inferred = _infer_mask_rule(train_pairs)

    if inferred is None:
        return None

    rule = inferred["rule"]
    preds = []

    for pair in task.get("test", []):
        inp = _to_raw(pair["input"] if isinstance(pair, dict) and "input" in pair else pair)

        pred = None

        if rule == "crop_nonzero":
            mask = _non_bg_mask(inp, 0)
            bbox = _mask_bbox(mask)
            pred = _crop_bbox(inp, bbox) if bbox is not None else None

        elif rule == "extract_dominant_color":
            color = _dominant_nonzero_color(inp)
            if color is not None:
                mask = _color_mask(inp, color)
                bbox = _mask_bbox(mask)
                pred = _crop_bbox(inp, bbox) if bbox is not None else None

        elif rule == "extract_minority_color":
            color = _minority_nonzero_color(inp)
            if color is not None:
                mask = _color_mask(inp, color)
                bbox = _mask_bbox(mask)
                pred = _crop_bbox(inp, bbox) if bbox is not None else None

        elif rule == "union_two_colors_bbox":
            cols = _nonzero_colors(inp)
            if len(cols) == 2:
                mask = _colors_mask(inp, set(cols))
                bbox = _mask_bbox(mask)
                pred = _crop_bbox(inp, bbox) if bbox is not None else None

        elif rule == "binary_nonzero_crop":
            mask = _non_bg_mask(inp, 0)
            bbox = _mask_bbox(mask)
            cropped = _crop_mask(mask, bbox) if bbox is not None else None
            pred = _mask_to_grid(cropped, fg=1, bg=0) if cropped is not None else None

        if pred is None:
            return None

        preds.append(pred)

    return preds


# ============================================================
# LISTAS PARA INTEGRACIÓN EN ENSEMBLE
# ============================================================

MASK_STATIC_SOLVERS = [
    solve_crop_nonzero_mask,
    solve_extract_dominant_color_mask,
    solve_extract_minority_color_mask,
    solve_union_two_colors_mask,
    solve_keep_dominant_color_only,
    solve_keep_minority_color_only,
    solve_binary_nonzero_mask,
    solve_crop_binary_nonzero_mask,
]


MASK_TASK_SOLVERS = [
    solve_legacy_mask_rule_task,
    solve_crop_by_learned_background_task,
    solve_crop_selected_color_task,
    solve_keep_selected_color_task,
    solve_binary_mask_task,
    solve_bbox_fill_task,
    solve_mask_boolean_ops_task,
    solve_mask_rule_task,
]


def solve_mask_ops_task(task: dict, return_all: bool = False):
    """
    Ejecuta todos los solvers dinámicos de máscaras.

    return_all=False:
        devuelve la primera predicción válida.

    return_all=True:
        devuelve todas las predicciones válidas únicas.
    """
    predictions = []
    seen = set()

    for solver in MASK_TASK_SOLVERS:
        try:
            pred = solver(task)
        except Exception:
            pred = None

        if pred is None:
            continue

        if not return_all:
            return pred

        key = repr(pred)
        if key not in seen:
            seen.add(key)
            predictions.append(pred)

    if return_all:
        return predictions

    return None


# Alias compatibles.
def solve_task(task: dict):
    return solve_mask_ops_task(task)


def solve(task: dict):
    return solve_mask_ops_task(task)