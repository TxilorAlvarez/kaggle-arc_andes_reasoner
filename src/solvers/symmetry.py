"""
ANDES REASONER - Symmetry Solver Pro

Solver estratégico para tareas ARC basadas en simetría.

Cubre:
- mirror horizontal / vertical
- rotaciones 90 / 180 / 270
- transpose / diagonales
- completar simetría izquierda-derecha
- completar simetría arriba-abajo
- completar simetría diagonal
- expansión por espejo: H, V, cuadrantes
- reflexión alrededor de líneas separadoras
- reparación de grillas casi simétricas
- soporte de background no-cero
- validación estricta en train

Compatibilidad:
- Mantiene solve_mirror_h(grid)
- Mantiene solve_mirror_v(grid)
- Agrega solve(task) para pipeline inductivo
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
    Mantiene compatibilidad con los solvers viejos que retornan IOGrid.
    Si IOGrid falla por alguna razón, retorna lista cruda.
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


def _background_candidates(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
) -> List[int]:
    vals = [0]

    for g in train_inputs + train_outputs + test_inputs:
        vals.append(_detect_background(g))

    return list(dict.fromkeys(vals))


def _same_grid(a: RawGrid, b: RawGrid) -> bool:
    return a == b


# ============================================================
# BASIC GRID TRANSFORMS
# ============================================================

def _mirror_h_raw(grid: RawGrid) -> RawGrid:
    """Left-right mirror."""
    return [row[::-1] for row in grid]


def _mirror_v_raw(grid: RawGrid) -> RawGrid:
    """Top-bottom mirror."""
    return grid[::-1]


def _rot90_raw(grid: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*grid[::-1])]


def _rot180_raw(grid: RawGrid) -> RawGrid:
    return [row[::-1] for row in grid[::-1]]


def _rot270_raw(grid: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*grid)][::-1]


def _transpose_raw(grid: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*grid)]


def _anti_transpose_raw(grid: RawGrid) -> RawGrid:
    """
    Reflection across anti-diagonal.
    Equivalent to rot90 -> transpose -> rot270 style transform.
    """
    return _rot180_raw(_transpose_raw(grid))


def _identity_raw(grid: RawGrid) -> RawGrid:
    return _clone(grid)


# ============================================================
# PUBLIC SINGLE-GRID FUNCTIONS
# ============================================================

def solve_mirror_h(grid: Any) -> Any:
    """Refleja la imagen horizontalmente: espejo izquierda-derecha."""
    g = _to_list(grid)
    if g is None:
        return None
    return _wrap(_mirror_h_raw(g))


def solve_mirror_v(grid: Any) -> Any:
    """Refleja la imagen verticalmente: espejo arriba-abajo."""
    g = _to_list(grid)
    if g is None:
        return None
    return _wrap(_mirror_v_raw(g))


def solve_rotate_90(grid: Any) -> Any:
    g = _to_list(grid)
    if g is None:
        return None
    return _wrap(_rot90_raw(g))


def solve_rotate_180(grid: Any) -> Any:
    g = _to_list(grid)
    if g is None:
        return None
    return _wrap(_rot180_raw(g))


def solve_rotate_270(grid: Any) -> Any:
    g = _to_list(grid)
    if g is None:
        return None
    return _wrap(_rot270_raw(g))


def solve_transpose(grid: Any) -> Any:
    g = _to_list(grid)
    if g is None:
        return None
    return _wrap(_transpose_raw(g))


def solve_anti_transpose(grid: Any) -> Any:
    g = _to_list(grid)
    if g is None:
        return None
    return _wrap(_anti_transpose_raw(g))


# Aliases comunes
solve_flip_h = solve_mirror_h
solve_flip_v = solve_mirror_v
solve_reflect_lr = solve_mirror_h
solve_reflect_tb = solve_mirror_v
solve_rot90 = solve_rotate_90
solve_rot180 = solve_rotate_180
solve_rot270 = solve_rotate_270


# ============================================================
# TRAIN-VALIDATED TASK SOLVER
# ============================================================

def solve(task: Dict[str, Any]) -> Optional[List[RawGrid]]:
    """
    Solver inductivo para tareas completas ARC.

    Retorna:
        List[RawGrid] para los test si alguna hipótesis valida exacto en train.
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


def solve_symmetry_task(task: Dict[str, Any]) -> Optional[List[RawGrid]]:
    return solve(task)


def solve_symmetry(task: Dict[str, Any]) -> Optional[List[RawGrid]]:
    return solve(task)


def analyze_symmetry(task: Dict[str, Any]) -> Optional[List[RawGrid]]:
    return solve(task)


# ============================================================
# VALIDATION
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

        if not _same_grid(pred, out):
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

    # 1. Transformaciones globales puras.
    programs.extend(_basic_transform_programs())

    # 2. Reparación / completado de simetría usando backgrounds.
    for bg in bg_candidates:
        programs.extend(_symmetry_completion_programs(bg))

    # 3. Expansiones por espejo.
    for bg in bg_candidates:
        programs.extend(_mirror_expansion_programs(bg))

    # 4. Reflexión alrededor de separadores explícitos.
    for bg in bg_candidates:
        programs.extend(_separator_reflection_programs(bg))

    # 5. Programas diagonales.
    for bg in bg_candidates:
        programs.extend(_diagonal_completion_programs(bg))

    # 6. Constante solo si todos los train outputs son idénticos.
    # Va al final para no contaminar.
    programs.extend(_constant_output_programs(train_outputs))

    return programs


# ============================================================
# BASIC TRANSFORM PROGRAMS
# ============================================================

def _basic_transform_programs() -> List[Tuple[str, Program]]:
    transforms: List[Tuple[str, Callable[[RawGrid], RawGrid]]] = [
        ("mirror_h", _mirror_h_raw),
        ("mirror_v", _mirror_v_raw),
        ("rot90", _rot90_raw),
        ("rot180", _rot180_raw),
        ("rot270", _rot270_raw),
        ("transpose", _transpose_raw),
        ("anti_transpose", _anti_transpose_raw),
    ]

    programs: List[Tuple[str, Program]] = []

    for name, fn in transforms:
        def _make(fn: Callable[[RawGrid], RawGrid]) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                return fn(grid)
            return _program

        programs.append((f"symmetry_basic_{name}", _make(fn)))

    return programs


# ============================================================
# OVERLAY HELPERS
# ============================================================

def _overlay_non_bg(base: RawGrid, overlay: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h1, w1 = _dims(base)
    h2, w2 = _dims(overlay)

    if h1 != h2 or w1 != w2:
        return None

    out = _clone(base)

    for r in range(h1):
        for c in range(w1):
            if int(overlay[r][c]) != int(bg):
                out[r][c] = overlay[r][c]

    return out


def _overlay_only_into_bg(base: RawGrid, overlay: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h1, w1 = _dims(base)
    h2, w2 = _dims(overlay)

    if h1 != h2 or w1 != w2:
        return None

    out = _clone(base)

    for r in range(h1):
        for c in range(w1):
            if int(out[r][c]) == int(bg) and int(overlay[r][c]) != int(bg):
                out[r][c] = overlay[r][c]

    return out


# ============================================================
# SYMMETRY COMPLETION SAME CANVAS
# ============================================================

def _symmetry_completion_programs(bg: int) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    def complete_lr_bidirectional(grid: RawGrid) -> Optional[RawGrid]:
        return _overlay_only_into_bg(grid, _mirror_h_raw(grid), bg)

    def complete_tb_bidirectional(grid: RawGrid) -> Optional[RawGrid]:
        return _overlay_only_into_bg(grid, _mirror_v_raw(grid), bg)

    def overlay_lr(grid: RawGrid) -> Optional[RawGrid]:
        return _overlay_non_bg(grid, _mirror_h_raw(grid), bg)

    def overlay_tb(grid: RawGrid) -> Optional[RawGrid]:
        return _overlay_non_bg(grid, _mirror_v_raw(grid), bg)

    def left_to_right(grid: RawGrid) -> Optional[RawGrid]:
        return _copy_lr(grid, bg, source="left")

    def right_to_left(grid: RawGrid) -> Optional[RawGrid]:
        return _copy_lr(grid, bg, source="right")

    def top_to_bottom(grid: RawGrid) -> Optional[RawGrid]:
        return _copy_tb(grid, bg, source="top")

    def bottom_to_top(grid: RawGrid) -> Optional[RawGrid]:
        return _copy_tb(grid, bg, source="bottom")

    programs.extend([
        (f"sym_complete_lr_bidirectional_bg{bg}", complete_lr_bidirectional),
        (f"sym_complete_tb_bidirectional_bg{bg}", complete_tb_bidirectional),
        (f"sym_overlay_lr_bg{bg}", overlay_lr),
        (f"sym_overlay_tb_bg{bg}", overlay_tb),
        (f"sym_copy_left_to_right_bg{bg}", left_to_right),
        (f"sym_copy_right_to_left_bg{bg}", right_to_left),
        (f"sym_copy_top_to_bottom_bg{bg}", top_to_bottom),
        (f"sym_copy_bottom_to_top_bg{bg}", bottom_to_top),
    ])

    return programs


def _copy_lr(grid: RawGrid, bg: int = 0, source: str = "left") -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)

    if source == "left":
        cols = range(0, w // 2)
    elif source == "right":
        cols = range((w + 1) // 2, w)
    else:
        return None

    for r in range(h):
        for c in cols:
            mc = w - 1 - c

            if int(grid[r][c]) != int(bg):
                out[r][mc] = grid[r][c]

    return out


def _copy_tb(grid: RawGrid, bg: int = 0, source: str = "top") -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)

    if source == "top":
        rows = range(0, h // 2)
    elif source == "bottom":
        rows = range((h + 1) // 2, h)
    else:
        return None

    for r in rows:
        mr = h - 1 - r

        for c in range(w):
            if int(grid[r][c]) != int(bg):
                out[mr][c] = grid[r][c]

    return out


# ============================================================
# MIRROR EXPANSION PROGRAMS
# ============================================================

def _mirror_expansion_programs(bg: int) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    def expand_h_duplicate(grid: RawGrid) -> Optional[RawGrid]:
        return [row + row[::-1] for row in grid]

    def expand_h_axis_right(grid: RawGrid) -> Optional[RawGrid]:
        # La última columna actúa como eje, no se duplica.
        return [row + row[-2::-1] for row in grid]

    def expand_h_axis_left(grid: RawGrid) -> Optional[RawGrid]:
        # La primera columna actúa como eje, no se duplica.
        return [row[:0:-1] + row for row in grid]

    def expand_v_duplicate(grid: RawGrid) -> Optional[RawGrid]:
        return _clone(grid) + _mirror_v_raw(grid)

    def expand_v_axis_bottom(grid: RawGrid) -> Optional[RawGrid]:
        # La última fila actúa como eje, no se duplica.
        return _clone(grid) + grid[-2::-1]

    def expand_v_axis_top(grid: RawGrid) -> Optional[RawGrid]:
        # La primera fila actúa como eje, no se duplica.
        return grid[:0:-1] + _clone(grid)

    def expand_quadrant_full(grid: RawGrid) -> Optional[RawGrid]:
        top = [row + row[::-1] for row in grid]
        bottom = [row[::-1] + row for row in grid[::-1]]
        return top + bottom

    def expand_quadrant_axis_right_bottom(grid: RawGrid) -> Optional[RawGrid]:
        # Expansión 2h-1 x 2w-1 usando borde derecho e inferior como ejes.
        top = [row + row[-2::-1] for row in grid]
        bottom_source = grid[-2::-1]
        bottom = [row + row[-2::-1] for row in bottom_source]
        return top + bottom

    def expand_quadrant_axis_left_top(grid: RawGrid) -> Optional[RawGrid]:
        # Expansión 2h-1 x 2w-1 usando borde izquierdo y superior como ejes.
        mirrored_rows = grid[:0:-1]
        top = [row[:0:-1] + row for row in mirrored_rows]
        bottom = [row[:0:-1] + row for row in grid]
        return top + bottom

    programs.extend([
        (f"sym_expand_h_duplicate_bg{bg}", expand_h_duplicate),
        (f"sym_expand_h_axis_right_bg{bg}", expand_h_axis_right),
        (f"sym_expand_h_axis_left_bg{bg}", expand_h_axis_left),
        (f"sym_expand_v_duplicate_bg{bg}", expand_v_duplicate),
        (f"sym_expand_v_axis_bottom_bg{bg}", expand_v_axis_bottom),
        (f"sym_expand_v_axis_top_bg{bg}", expand_v_axis_top),
        (f"sym_expand_quadrant_full_bg{bg}", expand_quadrant_full),
        (f"sym_expand_quadrant_axis_right_bottom_bg{bg}", expand_quadrant_axis_right_bottom),
        (f"sym_expand_quadrant_axis_left_top_bg{bg}", expand_quadrant_axis_left_top),
    ])

    return programs


# ============================================================
# SEPARATOR-BASED REFLECTION
# ============================================================

def _separator_reflection_programs(bg: int) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    axis_policies = ["unique", "first", "last"]
    modes = [
        "both",
        "left_to_right",
        "right_to_left",
        "top_to_bottom",
        "bottom_to_top",
    ]

    for policy in axis_policies:
        for mode in modes:
            if mode in ("both", "left_to_right", "right_to_left"):
                def _make_col(policy: str, mode: str) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _reflect_around_separator_col(
                            grid,
                            bg=bg,
                            policy=policy,
                            mode=mode,
                        )
                    return _program

                programs.append((
                    f"sym_separator_col_{policy}_{mode}_bg{bg}",
                    _make_col(policy, mode),
                ))

            if mode in ("both", "top_to_bottom", "bottom_to_top"):
                def _make_row(policy: str, mode: str) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _reflect_around_separator_row(
                            grid,
                            bg=bg,
                            policy=policy,
                            mode=mode,
                        )
                    return _program

                programs.append((
                    f"sym_separator_row_{policy}_{mode}_bg{bg}",
                    _make_row(policy, mode),
                ))

    return programs


def _separator_cols(grid: RawGrid, bg: int = 0) -> List[int]:
    h, w = _dims(grid)
    cols: List[int] = []

    for c in range(w):
        values = [int(grid[r][c]) for r in range(h)]

        if len(set(values)) == 1 and values[0] != int(bg):
            cols.append(c)

    return cols


def _separator_rows(grid: RawGrid, bg: int = 0) -> List[int]:
    h, w = _dims(grid)
    rows: List[int] = []

    for r in range(h):
        values = [int(grid[r][c]) for c in range(w)]

        if len(set(values)) == 1 and values[0] != int(bg):
            rows.append(r)

    return rows


def _select_axis(axes: List[int], policy: str) -> Optional[int]:
    if not axes:
        return None

    if policy == "unique":
        return axes[0] if len(axes) == 1 else None

    if policy == "first":
        return axes[0]

    if policy == "last":
        return axes[-1]

    return None


def _reflect_around_separator_col(
    grid: RawGrid,
    bg: int = 0,
    policy: str = "unique",
    mode: str = "both",
) -> Optional[RawGrid]:
    h, w = _dims(grid)
    axes = _separator_cols(grid, bg)
    axis = _select_axis(axes, policy)

    if axis is None:
        return None

    out = _clone(grid)

    for r in range(h):
        for c in range(w):
            if c == axis:
                continue

            if int(grid[r][c]) == int(bg):
                continue

            if mode == "left_to_right" and not (c < axis):
                continue

            if mode == "right_to_left" and not (c > axis):
                continue

            if mode in ("top_to_bottom", "bottom_to_top"):
                continue

            mc = 2 * axis - c

            if 0 <= mc < w:
                out[r][mc] = grid[r][c]

    return out


def _reflect_around_separator_row(
    grid: RawGrid,
    bg: int = 0,
    policy: str = "unique",
    mode: str = "both",
) -> Optional[RawGrid]:
    h, w = _dims(grid)
    axes = _separator_rows(grid, bg)
    axis = _select_axis(axes, policy)

    if axis is None:
        return None

    out = _clone(grid)

    for r in range(h):
        for c in range(w):
            if r == axis:
                continue

            if int(grid[r][c]) == int(bg):
                continue

            if mode == "top_to_bottom" and not (r < axis):
                continue

            if mode == "bottom_to_top" and not (r > axis):
                continue

            if mode in ("left_to_right", "right_to_left"):
                continue

            mr = 2 * axis - r

            if 0 <= mr < h:
                out[mr][c] = grid[r][c]

    return out


# ============================================================
# DIAGONAL SYMMETRY COMPLETION
# ============================================================

def _diagonal_completion_programs(bg: int) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    def main_diag_overlay(grid: RawGrid) -> Optional[RawGrid]:
        h, w = _dims(grid)

        if h != w:
            return None

        return _overlay_only_into_bg(grid, _transpose_raw(grid), bg)

    def anti_diag_overlay(grid: RawGrid) -> Optional[RawGrid]:
        h, w = _dims(grid)

        if h != w:
            return None

        return _overlay_only_into_bg(grid, _anti_transpose_raw(grid), bg)

    def copy_upper_to_lower_main(grid: RawGrid) -> Optional[RawGrid]:
        return _copy_main_diag(grid, bg, source="upper")

    def copy_lower_to_upper_main(grid: RawGrid) -> Optional[RawGrid]:
        return _copy_main_diag(grid, bg, source="lower")

    def copy_upper_to_lower_anti(grid: RawGrid) -> Optional[RawGrid]:
        return _copy_anti_diag(grid, bg, source="upper")

    def copy_lower_to_upper_anti(grid: RawGrid) -> Optional[RawGrid]:
        return _copy_anti_diag(grid, bg, source="lower")

    programs.extend([
        (f"sym_main_diag_overlay_bg{bg}", main_diag_overlay),
        (f"sym_anti_diag_overlay_bg{bg}", anti_diag_overlay),
        (f"sym_main_diag_upper_to_lower_bg{bg}", copy_upper_to_lower_main),
        (f"sym_main_diag_lower_to_upper_bg{bg}", copy_lower_to_upper_main),
        (f"sym_anti_diag_upper_to_lower_bg{bg}", copy_upper_to_lower_anti),
        (f"sym_anti_diag_lower_to_upper_bg{bg}", copy_lower_to_upper_anti),
    ])

    return programs


def _copy_main_diag(grid: RawGrid, bg: int = 0, source: str = "upper") -> Optional[RawGrid]:
    h, w = _dims(grid)

    if h != w:
        return None

    out = _clone(grid)

    for r in range(h):
        for c in range(w):
            if r == c:
                continue

            if int(grid[r][c]) == int(bg):
                continue

            if source == "upper" and not (r < c):
                continue

            if source == "lower" and not (r > c):
                continue

            out[c][r] = grid[r][c]

    return out


def _copy_anti_diag(grid: RawGrid, bg: int = 0, source: str = "upper") -> Optional[RawGrid]:
    h, w = _dims(grid)

    if h != w:
        return None

    out = _clone(grid)
    n = h

    for r in range(n):
        for c in range(n):
            if r + c == n - 1:
                continue

            if int(grid[r][c]) == int(bg):
                continue

            # Reflejo anti-diagonal:
            mr = n - 1 - c
            mc = n - 1 - r

            # "upper" aquí significa región arriba de la anti-diagonal.
            if source == "upper" and not (r + c < n - 1):
                continue

            if source == "lower" and not (r + c > n - 1):
                continue

            out[mr][mc] = grid[r][c]

    return out


# ============================================================
# CONSTANT OUTPUT PROGRAM
# ============================================================

def _constant_output_programs(train_outputs: List[RawGrid]) -> List[Tuple[str, Program]]:
    if not train_outputs:
        return []

    first = train_outputs[0]

    if not all(out == first for out in train_outputs):
        return []

    const = _clone(first)

    def _program(_: RawGrid) -> Optional[RawGrid]:
        return _clone(const)

    return [("sym_constant_output", _program)]


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "solve",
    "solve_symmetry",
    "solve_symmetry_task",
    "analyze_symmetry",
    "solve_mirror_h",
    "solve_mirror_v",
    "solve_flip_h",
    "solve_flip_v",
    "solve_reflect_lr",
    "solve_reflect_tb",
    "solve_rotate_90",
    "solve_rotate_180",
    "solve_rotate_270",
    "solve_rot90",
    "solve_rot180",
    "solve_rot270",
    "solve_transpose",
    "solve_anti_transpose",
]