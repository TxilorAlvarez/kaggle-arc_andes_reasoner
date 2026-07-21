"""
ANDES REASONER - Tiling Solver Pro

Solver estratégico para tareas ARC basadas en repetición, mosaicos y patrones
periódicos.

Cubre:
- tile 1x2, 2x1, 2x2, 3x3, 4x4, etc.
- repetición con factores aprendidos desde train
- repetición hasta shape fijo aprendido
- repetición hasta shape proporcional al input
- crop de contenido y tile
- tile con espejo horizontal / vertical
- tile en cuadrantes con simetría
- completar patrones periódicos en la misma grilla
- completar patrones periódicos en expansión
- background no-cero
- validación estricta en train

Compatibilidad:
- Mantiene solve_tile_2x2(grid)
- Mantiene solve_tile_3x3(grid)
- Agrega solve(task) para uso inductivo en el pipeline
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple
from collections import Counter

from src.io import Grid as IOGrid
from src.grid_ops import grid_to_list


RawGrid = List[List[int]]
Program = Callable[[RawGrid], Optional[RawGrid]]


# ============================================================
# NORMALIZATION / WRAPPING
# ============================================================

def _to_list(grid: Any) -> Optional[RawGrid]:
    if grid is None:
        return None

    if hasattr(grid, "grid"):
        grid = grid.grid

    if hasattr(grid, "tolist"):
        grid = grid.tolist()

    try:
        grid = grid_to_list(grid)
    except Exception:
        pass

    if not isinstance(grid, list) or not grid:
        return None

    out: RawGrid = []

    for row in grid:
        if hasattr(row, "tolist"):
            row = row.tolist()

        if isinstance(row, tuple):
            row = list(row)

        if not isinstance(row, list):
            return None

        try:
            out.append([int(x) for x in row])
        except Exception:
            return None

    if not out or not out[0]:
        return None

    w = len(out[0])
    if any(len(row) != w for row in out):
        return None

    return out


def _wrap(grid: RawGrid) -> Any:
    """
    Compatible con solvers antiguos que retornan IOGrid.
    Si IOGrid no está disponible o falla, retorna lista cruda.
    """
    try:
        return IOGrid(grid=grid)
    except Exception:
        return grid


def _valid_grid(grid: Any) -> bool:
    g = _to_list(grid)
    return (
        isinstance(g, list)
        and len(g) > 0
        and isinstance(g[0], list)
        and len(g[0]) > 0
    )


def _dims(grid: RawGrid) -> Tuple[int, int]:
    return len(grid), len(grid[0]) if grid and grid[0] else 0


def _clone(grid: RawGrid) -> RawGrid:
    return [row[:] for row in grid]


def _make_canvas(h: int, w: int, fill: int = 0) -> RawGrid:
    return [[int(fill) for _ in range(w)] for _ in range(h)]


def _detect_background(grid: RawGrid) -> int:
    counts = Counter()

    for row in grid:
        for v in row:
            counts[int(v)] += 1

    return counts.most_common(1)[0][0] if counts else 0


def _colors(grid: RawGrid) -> set:
    return set(int(v) for row in grid for v in row)


def _background_candidates(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
) -> List[int]:
    vals = [0]

    for g in train_inputs + train_outputs + test_inputs:
        vals.append(_detect_background(g))

    return list(dict.fromkeys(vals))


# ============================================================
# BASIC TILE OPERATIONS
# ============================================================

def _repeat_grid(grid: RawGrid, repeat_r: int, repeat_c: int) -> Optional[RawGrid]:
    if repeat_r <= 0 or repeat_c <= 0:
        return None

    out: RawGrid = []

    for _ in range(repeat_r):
        for row in grid:
            new_row: List[int] = []
            for _ in range(repeat_c):
                new_row.extend(row)
            out.append(new_row)

    return out


def _tile_to_shape(
    tile: RawGrid,
    out_h: int,
    out_w: int,
    offset_r: int = 0,
    offset_c: int = 0,
) -> Optional[RawGrid]:
    th, tw = _dims(tile)

    if th <= 0 or tw <= 0 or out_h <= 0 or out_w <= 0:
        return None

    out = _make_canvas(out_h, out_w, 0)

    for r in range(out_h):
        for c in range(out_w):
            out[r][c] = tile[(r + offset_r) % th][(c + offset_c) % tw]

    return out


def _mirror_h(grid: RawGrid) -> RawGrid:
    return [row[::-1] for row in grid]


def _mirror_v(grid: RawGrid) -> RawGrid:
    return grid[::-1]


def _rot180(grid: RawGrid) -> RawGrid:
    return [row[::-1] for row in grid[::-1]]


def _concat_h(left: RawGrid, right: RawGrid) -> Optional[RawGrid]:
    h1, w1 = _dims(left)
    h2, w2 = _dims(right)

    if h1 != h2 or h1 <= 0:
        return None

    return [left[r] + right[r] for r in range(h1)]


def _concat_v(top: RawGrid, bottom: RawGrid) -> Optional[RawGrid]:
    h1, w1 = _dims(top)
    h2, w2 = _dims(bottom)

    if w1 != w2 or w1 <= 0:
        return None

    return _clone(top) + _clone(bottom)


def _crop_content(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)

    cells = [
        (r, c)
        for r in range(h)
        for c in range(w)
        if int(grid[r][c]) != int(bg)
    ]

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]

    r1, r2 = min(rs), max(rs)
    c1, c2 = min(cs), max(cs)

    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def _same_grid(a: Optional[RawGrid], b: Optional[RawGrid]) -> bool:
    return a is not None and b is not None and a == b


# ============================================================
# PUBLIC SINGLE-GRID FUNCTIONS
# ============================================================

def solve_tile_2x2(grid: Any) -> Any:
    """Repite la grilla 2 veces en horizontal y 2 en vertical."""
    g = _to_list(grid)

    if g is None:
        return None

    out = _repeat_grid(g, 2, 2)

    if out is None:
        return None

    return _wrap(out)


def solve_tile_3x3(grid: Any) -> Any:
    """Repite la grilla 3 veces en horizontal y 3 en vertical."""
    g = _to_list(grid)

    if g is None:
        return None

    out = _repeat_grid(g, 3, 3)

    if out is None:
        return None

    return _wrap(out)


def solve_tile_1x2(grid: Any) -> Any:
    g = _to_list(grid)

    if g is None:
        return None

    out = _repeat_grid(g, 1, 2)

    if out is None:
        return None

    return _wrap(out)


def solve_tile_2x1(grid: Any) -> Any:
    g = _to_list(grid)

    if g is None:
        return None

    out = _repeat_grid(g, 2, 1)

    if out is None:
        return None

    return _wrap(out)


def solve_tile_1x3(grid: Any) -> Any:
    g = _to_list(grid)

    if g is None:
        return None

    out = _repeat_grid(g, 1, 3)

    if out is None:
        return None

    return _wrap(out)


def solve_tile_3x1(grid: Any) -> Any:
    g = _to_list(grid)

    if g is None:
        return None

    out = _repeat_grid(g, 3, 1)

    if out is None:
        return None

    return _wrap(out)


# Aliases comunes
solve_repeat_2x2 = solve_tile_2x2
solve_repeat_3x3 = solve_tile_3x3
solve_repeat_h2 = solve_tile_1x2
solve_repeat_v2 = solve_tile_2x1
solve_repeat_h3 = solve_tile_1x3
solve_repeat_v3 = solve_tile_3x1


# ============================================================
# TASK SOLVER
# ============================================================

def solve(task: Dict[str, Any]) -> Optional[List[RawGrid]]:
    """
    Solver inductivo para tareas ARC de tiling.

    Retorna:
        List[RawGrid] si alguna hipótesis reproduce exactamente todos los train.
        None si no hay hipótesis segura.
    """
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_inputs: List[RawGrid] = []
    train_outputs: List[RawGrid] = []
    test_inputs: List[RawGrid] = []

    for ex in train:
        inp = _to_list(ex.get("input"))
        out = _to_list(ex.get("output"))

        if inp is None or out is None:
            return None

        train_inputs.append(inp)
        train_outputs.append(out)

    for ex in test:
        inp = _to_list(ex.get("input"))

        if inp is None:
            return None

        test_inputs.append(inp)

    programs = _generate_programs(train_inputs, train_outputs, test_inputs)

    for name, program in programs:
        if _fits_all_train(train_inputs, train_outputs, program):
            preds: List[RawGrid] = []
            ok = True

            for inp in test_inputs:
                pred = program(inp)

                if pred is None or not _valid_grid(pred):
                    ok = False
                    break

                preds.append(pred)

            if ok:
                return preds

    return None


def solve_tiling(task: Dict[str, Any]) -> Optional[List[RawGrid]]:
    return solve(task)


def solve_tiling_task(task: Dict[str, Any]) -> Optional[List[RawGrid]]:
    return solve(task)


def analyze_tiling(task: Dict[str, Any]) -> Optional[List[RawGrid]]:
    return solve(task)


# ============================================================
# TRAIN VALIDATION
# ============================================================

def _fits_all_train(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    program: Program,
) -> bool:
    for inp, out in zip(train_inputs, train_outputs):
        pred = program(inp)

        if pred is None:
            return False

        if pred != out:
            return False

    return True


# ============================================================
# PROGRAM GENERATION
# ============================================================

def _generate_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)

    # 1. Repeticiones directas pequeñas.
    programs.extend(_fixed_repeat_programs())

    # 2. Repetición con factores aprendidos desde train.
    programs.extend(_learned_scale_repeat_programs(train_inputs, train_outputs))

    # 3. Repetición hacia shape fijo aprendido.
    programs.extend(_fixed_output_shape_tile_programs(train_outputs))

    # 4. Crop de contenido y tile.
    for bg in bg_candidates:
        programs.extend(_crop_content_tile_programs(train_inputs, train_outputs, bg))

    # 5. Tiling con espejo / simetría.
    programs.extend(_mirror_tile_programs())

    # 6. Pattern completion same-canvas.
    for bg in bg_candidates:
        programs.extend(_periodic_completion_programs(bg))

    # 7. Pattern expansion usando periodos aprendidos.
    programs.extend(_periodic_expansion_programs(train_inputs, train_outputs))

    # 8. Constante, solo si todos los train outputs son idénticos.
    # Debe ir al final.
    programs.extend(_constant_output_programs(train_outputs))

    return programs


# ============================================================
# FIXED REPEAT PROGRAMS
# ============================================================

def _fixed_repeat_programs() -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    factors = [
        (1, 2),
        (2, 1),
        (2, 2),
        (1, 3),
        (3, 1),
        (3, 3),
        (1, 4),
        (4, 1),
        (4, 4),
        (1, 5),
        (5, 1),
        (5, 5),
    ]

    for rr, cc in factors:
        def _make(rr: int, cc: int) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                return _repeat_grid(grid, rr, cc)
            return _program

        programs.append((f"tile_fixed_{rr}x{cc}", _make(rr, cc)))

    return programs


# ============================================================
# LEARNED SCALE REPEAT PROGRAMS
# ============================================================

def _learned_scale_repeat_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    if not train_inputs or not train_outputs:
        return programs

    ratios: List[Tuple[int, int]] = []

    for inp, out in zip(train_inputs, train_outputs):
        ih, iw = _dims(inp)
        oh, ow = _dims(out)

        if ih <= 0 or iw <= 0:
            return programs

        if oh % ih != 0 or ow % iw != 0:
            return programs

        rr = oh // ih
        cc = ow // iw

        if rr <= 0 or cc <= 0:
            return programs

        ratios.append((rr, cc))

    if ratios and all(r == ratios[0] for r in ratios):
        rr, cc = ratios[0]

        def _program(grid: RawGrid) -> Optional[RawGrid]:
            return _repeat_grid(grid, rr, cc)

        programs.append((f"tile_learned_scale_{rr}x{cc}", _program))

    return programs


# ============================================================
# FIXED OUTPUT SHAPE TILE PROGRAMS
# ============================================================

def _fixed_output_shape_tile_programs(
    train_outputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    if not train_outputs:
        return programs

    shapes = [_dims(out) for out in train_outputs]

    if not all(s == shapes[0] for s in shapes):
        return programs

    out_h, out_w = shapes[0]

    # Variantes con diferentes offsets de fase.
    for off_r in range(3):
        for off_c in range(3):
            def _make(off_r: int, off_c: int) -> Program:
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    return _tile_to_shape(grid, out_h, out_w, off_r, off_c)
                return _program

            programs.append((
                f"tile_to_fixed_shape_{out_h}x{out_w}_offset_{off_r}_{off_c}",
                _make(off_r, off_c),
            ))

    return programs


# ============================================================
# CROP CONTENT TILE PROGRAMS
# ============================================================

def _crop_content_tile_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg: int,
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    # A) Crop content, repeat with learned scale.
    ratios: List[Tuple[int, int]] = []
    valid = True

    for inp, out in zip(train_inputs, train_outputs):
        tile = _crop_content(inp, bg)

        if tile is None:
            valid = False
            break

        th, tw = _dims(tile)
        oh, ow = _dims(out)

        if th <= 0 or tw <= 0 or oh % th != 0 or ow % tw != 0:
            valid = False
            break

        ratios.append((oh // th, ow // tw))

    if valid and ratios and all(r == ratios[0] for r in ratios):
        rr, cc = ratios[0]

        def _program(grid: RawGrid) -> Optional[RawGrid]:
            tile = _crop_content(grid, bg)

            if tile is None:
                return None

            return _repeat_grid(tile, rr, cc)

        programs.append((f"tile_crop_content_scale_{rr}x{cc}_bg{bg}", _program))

    # B) Crop content, tile to fixed output shape.
    shapes = [_dims(out) for out in train_outputs]

    if shapes and all(s == shapes[0] for s in shapes):
        out_h, out_w = shapes[0]

        for off_r in range(3):
            for off_c in range(3):
                def _make(off_r: int, off_c: int) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        tile = _crop_content(grid, bg)

                        if tile is None:
                            return None

                        return _tile_to_shape(tile, out_h, out_w, off_r, off_c)

                    return _program

                programs.append((
                    f"tile_crop_content_to_fixed_{out_h}x{out_w}_offset_{off_r}_{off_c}_bg{bg}",
                    _make(off_r, off_c),
                ))

    return programs


# ============================================================
# MIRROR TILE PROGRAMS
# ============================================================

def _mirror_tile_programs() -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    def h_mirror_pair(grid: RawGrid) -> Optional[RawGrid]:
        return _concat_h(grid, _mirror_h(grid))

    def h_mirror_pair_reverse(grid: RawGrid) -> Optional[RawGrid]:
        return _concat_h(_mirror_h(grid), grid)

    def v_mirror_pair(grid: RawGrid) -> Optional[RawGrid]:
        return _concat_v(grid, _mirror_v(grid))

    def v_mirror_pair_reverse(grid: RawGrid) -> Optional[RawGrid]:
        return _concat_v(_mirror_v(grid), grid)

    def quadrant_mirror(grid: RawGrid) -> Optional[RawGrid]:
        top = _concat_h(grid, _mirror_h(grid))

        if top is None:
            return None

        bottom = _mirror_v(top)
        return _concat_v(top, bottom)

    def quadrant_mirror_reverse(grid: RawGrid) -> Optional[RawGrid]:
        bottom = _concat_h(_mirror_h(grid), grid)

        if bottom is None:
            return None

        top = _mirror_v(bottom)
        return _concat_v(top, bottom)

    def checker_mirror_2x2(grid: RawGrid) -> Optional[RawGrid]:
        top = _concat_h(grid, _mirror_h(grid))
        bottom = _concat_h(_mirror_v(grid), _rot180(grid))

        if top is None or bottom is None:
            return None

        return _concat_v(top, bottom)

    def checker_mirror_2x2_alt(grid: RawGrid) -> Optional[RawGrid]:
        top = _concat_h(_rot180(grid), _mirror_v(grid))
        bottom = _concat_h(_mirror_h(grid), grid)

        if top is None or bottom is None:
            return None

        return _concat_v(top, bottom)

    programs.extend([
        ("tile_mirror_h_pair", h_mirror_pair),
        ("tile_mirror_h_pair_reverse", h_mirror_pair_reverse),
        ("tile_mirror_v_pair", v_mirror_pair),
        ("tile_mirror_v_pair_reverse", v_mirror_pair_reverse),
        ("tile_quadrant_mirror", quadrant_mirror),
        ("tile_quadrant_mirror_reverse", quadrant_mirror_reverse),
        ("tile_checker_mirror_2x2", checker_mirror_2x2),
        ("tile_checker_mirror_2x2_alt", checker_mirror_2x2_alt),
    ])

    return programs


# ============================================================
# PERIODIC COMPLETION SAME CANVAS
# ============================================================

def _periodic_completion_programs(bg: int) -> List[Tuple[str, Program]]:
    """
    Completa una grilla del mismo tamaño usando un patrón periódico inferido
    desde las celdas no-background del input.

    Útil para tareas donde el input tiene huecos y el output llena esos huecos
    respetando un periodo.
    """
    programs: List[Tuple[str, Program]] = []

    max_period = 10

    for pr in range(1, max_period + 1):
        for pc in range(1, max_period + 1):
            for mode in ["fill_bg_only", "overwrite_all"]:
                def _make(pr: int, pc: int, mode: str) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _complete_periodic_same_shape(
                            grid,
                            period_r=pr,
                            period_c=pc,
                            bg=bg,
                            mode=mode,
                        )
                    return _program

                programs.append((
                    f"periodic_complete_same_shape_pr{pr}_pc{pc}_{mode}_bg{bg}",
                    _make(pr, pc, mode),
                ))

    return programs


def _complete_periodic_same_shape(
    grid: RawGrid,
    period_r: int,
    period_c: int,
    bg: int = 0,
    mode: str = "fill_bg_only",
) -> Optional[RawGrid]:
    h, w = _dims(grid)

    if period_r <= 0 or period_c <= 0:
        return None

    # Inferimos el patrón base por clases modulares.
    buckets: Dict[Tuple[int, int], Counter] = {}

    for r in range(h):
        for c in range(w):
            val = int(grid[r][c])

            if val == int(bg):
                continue

            key = (r % period_r, c % period_c)

            if key not in buckets:
                buckets[key] = Counter()

            buckets[key][val] += 1

    if not buckets:
        return None

    pattern: Dict[Tuple[int, int], int] = {}

    for key, cnt in buckets.items():
        if not cnt:
            continue

        # Si hay empate, es ambiguo. No usar.
        most = cnt.most_common()

        if len(most) > 1 and most[0][1] == most[1][1]:
            return None

        pattern[key] = most[0][0]

    out = _clone(grid)

    for r in range(h):
        for c in range(w):
            key = (r % period_r, c % period_c)

            if key not in pattern:
                continue

            if mode == "fill_bg_only":
                if int(out[r][c]) == int(bg):
                    out[r][c] = pattern[key]
            elif mode == "overwrite_all":
                out[r][c] = pattern[key]
            else:
                return None

    return out


# ============================================================
# PERIODIC EXPANSION PROGRAMS
# ============================================================

def _periodic_expansion_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    """
    Aprende: input es un patrón base o patrón parcial; output es una expansión
    periódica de tamaño proporcional al input o fijo.
    """
    programs: List[Tuple[str, Program]] = []

    if not train_inputs or not train_outputs:
        return programs

    # A) Usar input completo como tile, pero con offsets, hacia shape proporcional.
    ratios: List[Tuple[int, int]] = []
    proportional_ok = True

    for inp, out in zip(train_inputs, train_outputs):
        ih, iw = _dims(inp)
        oh, ow = _dims(out)

        if ih <= 0 or iw <= 0 or oh % ih != 0 or ow % iw != 0:
            proportional_ok = False
            break

        ratios.append((oh // ih, ow // iw))

    if proportional_ok and ratios and all(r == ratios[0] for r in ratios):
        rr, cc = ratios[0]

        for off_r in range(3):
            for off_c in range(3):
                def _make(rr: int, cc: int, off_r: int, off_c: int) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        h, w = _dims(grid)
                        return _tile_to_shape(
                            grid,
                            h * rr,
                            w * cc,
                            offset_r=off_r,
                            offset_c=off_c,
                        )
                    return _program

                programs.append((
                    f"periodic_expand_input_scale_{rr}x{cc}_offset_{off_r}_{off_c}",
                    _make(rr, cc, off_r, off_c),
                ))

    # B) Si todos los outputs tienen misma shape, tilear el input a esa shape.
    shapes = [_dims(out) for out in train_outputs]

    if shapes and all(s == shapes[0] for s in shapes):
        out_h, out_w = shapes[0]

        for off_r in range(5):
            for off_c in range(5):
                def _make(off_r: int, off_c: int) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _tile_to_shape(
                            grid,
                            out_h,
                            out_w,
                            offset_r=off_r,
                            offset_c=off_c,
                        )
                    return _program

                programs.append((
                    f"periodic_expand_input_fixed_{out_h}x{out_w}_offset_{off_r}_{off_c}",
                    _make(off_r, off_c),
                ))

    return programs


# ============================================================
# CONSTANT OUTPUT
# ============================================================

def _constant_output_programs(train_outputs: List[RawGrid]) -> List[Tuple[str, Program]]:
    """
    Candidato final muy conservador.

    Solo se activa si todos los outputs de train son exactamente iguales.
    """
    if not train_outputs:
        return []

    first = train_outputs[0]

    if not all(out == first for out in train_outputs):
        return []

    const = _clone(first)

    def _program(_: RawGrid) -> Optional[RawGrid]:
        return _clone(const)

    return [("tiling_constant_output", _program)]


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "solve",
    "solve_tiling",
    "solve_tiling_task",
    "analyze_tiling",

    "solve_tile_2x2",
    "solve_tile_3x3",
    "solve_tile_1x2",
    "solve_tile_2x1",
    "solve_tile_1x3",
    "solve_tile_3x1",

    "solve_repeat_2x2",
    "solve_repeat_3x3",
    "solve_repeat_h2",
    "solve_repeat_v2",
    "solve_repeat_h3",
    "solve_repeat_v3",
]