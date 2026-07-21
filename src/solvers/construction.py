"""
construction.py

Solvers CONSTRUCTIVOS - ANDES REASONER Pro

Atacan tareas ARC donde:
- el tamaño output suele ser igual al input,
- la estructura está casi correcta,
- faltan colores, líneas, rellenos, regiones, gravedad o reparación local.

Filosofía:
    generar programas candidatos -> validar exacto en train -> aplicar a test.

Cubre:
- reparación de pixel outlier / denoise local
- majority-neighbor repair
- swap local por vecinos
- diagonal fill
- row / column completion
- line fill between endpoints
- flood fill enclosed regions
- gravity up/down/left/right
- periodic completion same-canvas
- dilation / expansion local
- bbox fill / outline por color
- background no-cero
- validación estricta en train

APIs principales:
    solve_constructive_task(task)
    solve(task)

Compatibilidad:
    solve_pixel_outlier_task(task)
    solve_diagonal_fill_task(task)
    solve_row_col_pattern_task(task)
    solve_fill_enclosed(grid_input)
    solve_gravity_down(grid_input)
    solve_gravity_up(grid_input)
"""

from __future__ import annotations

from typing import Optional, List, Dict, Tuple, Set, Any, Callable
from collections import Counter, defaultdict

try:
    from src.io import Grid as IOGrid
except Exception:
    IOGrid = None


RawGrid = List[List[int]]
Program = Callable[[RawGrid], Optional[RawGrid]]
NamedProgram = Tuple[str, Program, int, Dict[str, Any], str]


# ============================================================
# NORMALIZATION / BASIC UTILS
# ============================================================

def _to_raw(x: Any) -> Optional[RawGrid]:
    if x is None:
        return None

    if hasattr(x, "grid"):
        x = x.grid

    if hasattr(x, "tolist"):
        try:
            x = x.tolist()
        except Exception:
            pass

    if not isinstance(x, list) or not x:
        return None

    out: RawGrid = []

    for row in x:
        if hasattr(row, "tolist"):
            try:
                row = row.tolist()
            except Exception:
                pass

        if isinstance(row, tuple):
            row = list(row)

        if not isinstance(row, list):
            return None

        try:
            out.append([int(v) for v in row])
        except Exception:
            return None

    if not out or not out[0]:
        return None

    w = len(out[0])
    if w <= 0:
        return None

    if any(len(row) != w for row in out):
        return None

    return out


def _wrap_grid(g: RawGrid) -> Any:
    if IOGrid is not None:
        try:
            return IOGrid(grid=g)
        except Exception:
            pass
    return g


def _valid_grid(g: Any) -> bool:
    g = _to_raw(g)
    return (
        isinstance(g, list)
        and len(g) > 0
        and isinstance(g[0], list)
        and len(g[0]) > 0
        and all(isinstance(row, list) and len(row) == len(g[0]) for row in g)
    )


def _dims(g: RawGrid) -> Tuple[int, int]:
    return len(g), len(g[0]) if g and g[0] else 0


def _clone(g: RawGrid) -> RawGrid:
    return [row[:] for row in g]


def _make_canvas(h: int, w: int, fill: int = 0) -> RawGrid:
    return [[int(fill) for _ in range(w)] for _ in range(h)]


def _colors(g: RawGrid) -> Set[int]:
    return set(int(v) for row in g for v in row)


def _detect_background(g: RawGrid) -> int:
    counts = Counter()

    for row in g:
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


def _all_colors(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: Optional[List[RawGrid]] = None,
) -> List[int]:
    s: Set[int] = set()

    for g in train_inputs + train_outputs + (test_inputs or []):
        s |= _colors(g)

    return sorted(s)


def _extract_task_grids(task: dict) -> Optional[Tuple[List[RawGrid], List[RawGrid], List[RawGrid]]]:
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_inputs: List[RawGrid] = []
    train_outputs: List[RawGrid] = []
    test_inputs: List[RawGrid] = []

    for ex in train:
        inp = _to_raw(ex.get("input"))
        out = _to_raw(ex.get("output"))

        if inp is None or out is None:
            return None

        train_inputs.append(inp)
        train_outputs.append(out)

    for ex in test:
        inp = _to_raw(ex.get("input") if isinstance(ex, dict) else ex)

        if inp is None:
            return None

        test_inputs.append(inp)

    return train_inputs, train_outputs, test_inputs


def _same_shape_train(train_inputs: List[RawGrid], train_outputs: List[RawGrid]) -> bool:
    return all(_dims(a) == _dims(b) for a, b in zip(train_inputs, train_outputs))


# ============================================================
# VALIDATION
# ============================================================

def _program_changed_input(train_inputs: List[RawGrid], preds: List[RawGrid]) -> bool:
    for inp, pred in zip(train_inputs, preds):
        if _dims(inp) != _dims(pred):
            return True
        if inp != pred:
            return True
    return False


def _validate_program_exact(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    program: Program,
    require_changed: bool = True,
) -> Optional[List[RawGrid]]:
    preds: List[RawGrid] = []

    for inp, out in zip(train_inputs, train_outputs):
        pred = program(inp)

        if pred is None:
            return None

        if not _valid_grid(pred):
            return None

        if pred != out:
            return None

        preds.append(pred)

    if require_changed and not _program_changed_input(train_inputs, preds):
        return None

    return preds


def _predict_test(test_inputs: List[RawGrid], program: Program) -> Optional[List[RawGrid]]:
    preds: List[RawGrid] = []

    for inp in test_inputs:
        pred = program(inp)

        if pred is None:
            return None

        if not _valid_grid(pred):
            return None

        preds.append(pred)

    return preds


def _build_result(
    train_predictions: List[RawGrid],
    test_predictions: List[RawGrid],
    engine_mode: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "engine_mode": engine_mode,
        "solver_mode": engine_mode,
        "train_score": 1.0,
    }

    if meta:
        result.update(meta)

    return result


# ============================================================
# NEIGHBORS
# ============================================================

def _neighbor_dirs(kind: str = "4") -> List[Tuple[int, int]]:
    if kind == "8":
        return [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]

    return [(-1, 0), (1, 0), (0, -1), (0, 1)]


def _get_neighbors(grid: RawGrid, r: int, c: int, kind: str = "4") -> List[int]:
    rows, cols = _dims(grid)
    neighbors = []

    for dr, dc in _neighbor_dirs(kind):
        nr, nc = r + dr, c + dc

        if 0 <= nr < rows and 0 <= nc < cols:
            neighbors.append(int(grid[nr][nc]))

    return neighbors


def _neighbor_counter(grid: RawGrid, r: int, c: int, kind: str = "4") -> Counter:
    return Counter(_get_neighbors(grid, r, c, kind))


# ============================================================
# FAMILY 1: PIXEL OUTLIER / LOCAL REPAIR
# ============================================================

def _repair_neighbor_majority(
    grid: RawGrid,
    kind: str = "4",
    min_count: int = 2,
    only_bg: Optional[int] = None,
    fixed_target: Optional[int] = None,
) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for r in range(h):
        for c in range(w):
            val = int(grid[r][c])

            if only_bg is not None and val != int(only_bg):
                continue

            cnt = _neighbor_counter(grid, r, c, kind)

            if not cnt:
                continue

            majority, n = cnt.most_common(1)[0]

            if n < min_count:
                continue

            if val == majority:
                continue

            out[r][c] = int(fixed_target if fixed_target is not None else majority)
            changed = True

    return out if changed else _clone(grid)


def _repair_swap_pair_by_neighbors(
    grid: RawGrid,
    color_a: int,
    color_b: int,
    kind: str = "4",
    min_other: int = 2,
) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    pair = {int(color_a), int(color_b)}

    for r in range(h):
        for c in range(w):
            val = int(grid[r][c])

            if val not in pair:
                continue

            other = int(color_b) if val == int(color_a) else int(color_a)
            neighbors = _get_neighbors(grid, r, c, kind)
            same_count = sum(1 for n in neighbors if n == val)
            other_count = sum(1 for n in neighbors if n == other)

            if other_count >= min_other and other_count > same_count:
                out[r][c] = other
                changed = True

    return out if changed else _clone(grid)


def _find_outlier_rule(train_pairs):
    """
    Backward-compatible helper.

    Analiza cambios locales simples:
    - todos los cambios hacia un mismo target
    - swap entre dos colores
    """
    all_changes = []

    for pair in train_pairs:
        inp = _to_raw(pair.get("input"))
        out = _to_raw(pair.get("output"))

        if inp is None or out is None:
            return None

        if _dims(inp) != _dims(out):
            return None

        h, w = _dims(inp)
        changes = []

        for r in range(h):
            for c in range(w):
                if inp[r][c] != out[r][c]:
                    changes.append({
                        "r": r,
                        "c": c,
                        "old": inp[r][c],
                        "new": out[r][c],
                        "neighbors": _get_neighbors(inp, r, c, "4"),
                    })

        if len(changes) == 0 or len(changes) > max(20, (h * w) // 3):
            return None

        all_changes.append(changes)

    if not all_changes:
        return None

    new_colors = {ch["new"] for changes in all_changes for ch in changes}
    old_colors = {ch["old"] for changes in all_changes for ch in changes}

    if len(new_colors) == 1:
        target = next(iter(new_colors))
        return ("all_to_target", target)

    if old_colors == new_colors and len(old_colors) == 2:
        return ("swap_pair", tuple(sorted(old_colors)))

    return None


def _generate_outlier_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    if not _same_shape_train(train_inputs, train_outputs):
        return programs

    colors = _all_colors(train_inputs, train_outputs, test_inputs)

    # A) Pure neighbor majority denoise.
    for kind in ("4", "8"):
        for min_count in (2, 3, 4):
            def _make(kind=kind, min_count=min_count) -> Program:
                def _program(g: RawGrid) -> Optional[RawGrid]:
                    return _repair_neighbor_majority(
                        g,
                        kind=kind,
                        min_count=min_count,
                        only_bg=None,
                        fixed_target=None,
                    )
                return _program

            programs.append((
                f"constructive_outlier_majority_kind{kind}_min{min_count}",
                _make(),
                110,
                {"family": "pixel_outlier", "kind": kind, "min_count": min_count},
                "pixel_outlier",
            ))

    # B) Background hole fill by neighbor majority.
    for bg in bg_candidates:
        for kind in ("4", "8"):
            for min_count in (2, 3, 4):
                def _make(bg=bg, kind=kind, min_count=min_count) -> Program:
                    def _program(g: RawGrid) -> Optional[RawGrid]:
                        return _repair_neighbor_majority(
                            g,
                            kind=kind,
                            min_count=min_count,
                            only_bg=bg,
                            fixed_target=None,
                        )
                    return _program

                programs.append((
                    f"constructive_bg_hole_majority_bg{bg}_kind{kind}_min{min_count}",
                    _make(),
                    105,
                    {"family": "pixel_outlier", "bg": bg, "kind": kind, "min_count": min_count},
                    "pixel_outlier",
                ))

    # C) Outlier changes to fixed target color.
    for target in colors:
        for kind in ("4", "8"):
            for min_count in (2, 3):
                def _make(target=target, kind=kind, min_count=min_count) -> Program:
                    def _program(g: RawGrid) -> Optional[RawGrid]:
                        return _repair_neighbor_majority(
                            g,
                            kind=kind,
                            min_count=min_count,
                            only_bg=None,
                            fixed_target=target,
                        )
                    return _program

                programs.append((
                    f"constructive_outlier_to_fixed{target}_kind{kind}_min{min_count}",
                    _make(),
                    95,
                    {"family": "pixel_outlier", "target": target, "kind": kind, "min_count": min_count},
                    "pixel_outlier",
                ))

    # D) Swap pair by local neighbor pressure.
    for i, a in enumerate(colors):
        for b in colors[i + 1:]:
            for kind in ("4", "8"):
                for min_other in (2, 3):
                    def _make(a=a, b=b, kind=kind, min_other=min_other) -> Program:
                        def _program(g: RawGrid) -> Optional[RawGrid]:
                            return _repair_swap_pair_by_neighbors(
                                g,
                                a,
                                b,
                                kind=kind,
                                min_other=min_other,
                            )
                        return _program

                    programs.append((
                        f"constructive_swap_pair_{a}_{b}_kind{kind}_min{min_other}",
                        _make(),
                        90,
                        {"family": "pixel_outlier", "colors": [a, b], "kind": kind},
                        "pixel_outlier",
                    ))

    return programs


def solve_pixel_outlier(grid_input) -> Optional[Any]:
    """
    Single-grid helper. Conservative local denoise using 4-neighbor majority.
    Dynamic task version is solve_pixel_outlier_task.
    """
    inp = _to_raw(grid_input)

    if inp is None:
        return None

    out = _repair_neighbor_majority(inp, kind="4", min_count=3)

    if out is None or out == inp:
        return None

    return _wrap_grid(out)


# ============================================================
# FAMILY 2: DIAGONAL FILL
# ============================================================

def _diagonal_positions(h: int, w: int, mode: str, offset: int = 0) -> List[Tuple[int, int]]:
    cells = []

    for r in range(h):
        for c in range(w):
            if mode == "main" and r == c:
                cells.append((r, c))
            elif mode == "anti" and r + c == w - 1:
                cells.append((r, c))
            elif mode == "minus_offset" and r - c == offset:
                cells.append((r, c))
            elif mode == "plus_offset" and r + c == offset:
                cells.append((r, c))

    return cells


def _fill_diagonal(
    grid: RawGrid,
    mode: str,
    fill_color: int,
    old_color: Optional[int] = None,
    offset: int = 0,
) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for r, c in _diagonal_positions(h, w, mode, offset):
        if old_color is None or int(grid[r][c]) == int(old_color):
            if int(out[r][c]) != int(fill_color):
                out[r][c] = int(fill_color)
                changed = True

    return out if changed else _clone(grid)


def _changed_diagonal_offsets(train_inputs: List[RawGrid], train_outputs: List[RawGrid]) -> Tuple[Set[int], Set[int]]:
    minus_offsets: Set[int] = set()
    plus_offsets: Set[int] = set()

    for inp, out in zip(train_inputs, train_outputs):
        if _dims(inp) != _dims(out):
            continue

        h, w = _dims(inp)

        for r in range(h):
            for c in range(w):
                if inp[r][c] != out[r][c]:
                    minus_offsets.add(r - c)
                    plus_offsets.add(r + c)

    return minus_offsets, plus_offsets


def _find_diagonal_rule(train_pairs):
    """
    Backward-compatible helper.
    """
    train_inputs = []
    train_outputs = []

    for pair in train_pairs:
        inp = _to_raw(pair.get("input"))
        out = _to_raw(pair.get("output"))

        if inp is None or out is None:
            return None

        train_inputs.append(inp)
        train_outputs.append(out)

    if not _same_shape_train(train_inputs, train_outputs):
        return None

    minus_offsets, plus_offsets = _changed_diagonal_offsets(train_inputs, train_outputs)

    if len(minus_offsets) == 1:
        fill = None
        for inp, out in zip(train_inputs, train_outputs):
            h, w = _dims(inp)
            for r in range(h):
                for c in range(w):
                    if inp[r][c] != out[r][c]:
                        fill = out[r][c]
        return ("diagonal_minus", fill, next(iter(minus_offsets)))

    if len(plus_offsets) == 1:
        fill = None
        for inp, out in zip(train_inputs, train_outputs):
            h, w = _dims(inp)
            for r in range(h):
                for c in range(w):
                    if inp[r][c] != out[r][c]:
                        fill = out[r][c]
        return ("diagonal_plus", fill, next(iter(plus_offsets)))

    return None


def _generate_diagonal_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    if not _same_shape_train(train_inputs, train_outputs):
        return programs

    colors = _all_colors(train_inputs, train_outputs, test_inputs)
    minus_offsets, plus_offsets = _changed_diagonal_offsets(train_inputs, train_outputs)

    old_color_candidates = list(dict.fromkeys(bg_candidates + colors + [None]))

    modes_offsets: List[Tuple[str, int]] = [
        ("main", 0),
        ("anti", 0),
    ]

    for off in sorted(minus_offsets):
        modes_offsets.append(("minus_offset", off))

    for off in sorted(plus_offsets):
        modes_offsets.append(("plus_offset", off))

    for mode, offset in modes_offsets:
        for fill_color in colors:
            for old_color in old_color_candidates:
                def _make(mode=mode, offset=offset, fill_color=fill_color, old_color=old_color) -> Program:
                    def _program(g: RawGrid) -> Optional[RawGrid]:
                        return _fill_diagonal(
                            g,
                            mode=mode,
                            offset=offset,
                            fill_color=fill_color,
                            old_color=old_color,
                        )
                    return _program

                programs.append((
                    f"constructive_diagonal_{mode}_off{offset}_old{old_color}_fill{fill_color}",
                    _make(),
                    85,
                    {
                        "family": "diagonal_fill",
                        "mode": mode,
                        "offset": offset,
                        "old_color": old_color,
                        "fill_color": fill_color,
                    },
                    "diagonal_fill",
                ))

    return programs


# ============================================================
# FAMILY 3: ROW / COLUMN PATTERN FILL
# ============================================================

def _complete_rows_single_color(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for r in range(h):
        non_bg = [int(v) for v in grid[r] if int(v) != int(bg)]
        unique = sorted(set(non_bg))

        if len(unique) != 1:
            continue

        color = unique[0]

        for c in range(w):
            if int(out[r][c]) == int(bg):
                out[r][c] = color
                changed = True

    return out if changed else _clone(grid)


def _complete_cols_single_color(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for c in range(w):
        vals = [int(grid[r][c]) for r in range(h)]
        non_bg = [v for v in vals if v != int(bg)]
        unique = sorted(set(non_bg))

        if len(unique) != 1:
            continue

        color = unique[0]

        for r in range(h):
            if int(out[r][c]) == int(bg):
                out[r][c] = color
                changed = True

    return out if changed else _clone(grid)


def _fill_between_same_color_rows(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for r in range(h):
        positions_by_color: Dict[int, List[int]] = defaultdict(list)

        for c in range(w):
            val = int(grid[r][c])
            if val != int(bg):
                positions_by_color[val].append(c)

        for color, cols in positions_by_color.items():
            if len(cols) < 2:
                continue

            c1, c2 = min(cols), max(cols)

            for c in range(c1, c2 + 1):
                if int(out[r][c]) == int(bg):
                    out[r][c] = int(color)
                    changed = True

    return out if changed else _clone(grid)


def _fill_between_same_color_cols(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for c in range(w):
        positions_by_color: Dict[int, List[int]] = defaultdict(list)

        for r in range(h):
            val = int(grid[r][c])
            if val != int(bg):
                positions_by_color[val].append(r)

        for color, rows in positions_by_color.items():
            if len(rows) < 2:
                continue

            r1, r2 = min(rows), max(rows)

            for r in range(r1, r2 + 1):
                if int(out[r][c]) == int(bg):
                    out[r][c] = int(color)
                    changed = True

    return out if changed else _clone(grid)


def _fill_full_row_from_marker(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for r in range(h):
        non_bg = [int(v) for v in grid[r] if int(v) != int(bg)]
        unique = sorted(set(non_bg))

        if len(unique) == 1:
            color = unique[0]
            for c in range(w):
                if int(out[r][c]) != color:
                    out[r][c] = color
                    changed = True

    return out if changed else _clone(grid)


def _fill_full_col_from_marker(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for c in range(w):
        non_bg = [int(grid[r][c]) for r in range(h) if int(grid[r][c]) != int(bg)]
        unique = sorted(set(non_bg))

        if len(unique) == 1:
            color = unique[0]
            for r in range(h):
                if int(out[r][c]) != color:
                    out[r][c] = color
                    changed = True

    return out if changed else _clone(grid)


def _find_row_col_pattern(train_pairs):
    """
    Backward-compatible helper.
    """
    fill_colors = []

    for pair in train_pairs:
        inp = _to_raw(pair.get("input"))
        out = _to_raw(pair.get("output"))

        if inp is None or out is None:
            return None

        if _dims(inp) != _dims(out):
            return None

        h, w = _dims(inp)

        for r in range(h):
            for c in range(w):
                if inp[r][c] != out[r][c]:
                    fill_colors.append(out[r][c])

    if not fill_colors:
        return None

    return ("row_col_fill", Counter(fill_colors).most_common(1)[0][0])


def _generate_row_col_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    if not _same_shape_train(train_inputs, train_outputs):
        return programs

    for bg in bg_candidates:
        factories = [
            ("complete_rows_single_color", lambda bg=bg: lambda g: _complete_rows_single_color(g, bg)),
            ("complete_cols_single_color", lambda bg=bg: lambda g: _complete_cols_single_color(g, bg)),
            ("fill_between_rows", lambda bg=bg: lambda g: _fill_between_same_color_rows(g, bg)),
            ("fill_between_cols", lambda bg=bg: lambda g: _fill_between_same_color_cols(g, bg)),
            ("fill_full_row_from_marker", lambda bg=bg: lambda g: _fill_full_row_from_marker(g, bg)),
            ("fill_full_col_from_marker", lambda bg=bg: lambda g: _fill_full_col_from_marker(g, bg)),
        ]

        for name, make_fn in factories:
            programs.append((
                f"constructive_rowcol_{name}_bg{bg}",
                make_fn(),
                90,
                {"family": "row_col_pattern", "mode": name, "bg": bg},
                "row_col_pattern",
            ))

        # Combined row + column line completion.
        def _make_both(bg=bg) -> Program:
            def _program(g: RawGrid) -> Optional[RawGrid]:
                a = _fill_between_same_color_rows(g, bg)
                if a is None:
                    return None
                b = _fill_between_same_color_cols(a, bg)
                return b
            return _program

        programs.append((
            f"constructive_rowcol_fill_between_both_bg{bg}",
            _make_both(),
            95,
            {"family": "row_col_pattern", "mode": "fill_between_both", "bg": bg},
            "row_col_pattern",
        ))

    return programs


# ============================================================
# FAMILY 4: FLOOD FILL ENCLOSED
# ============================================================

def _find_enclosed_regions(grid: RawGrid, bg: int = 0) -> List[Set[Tuple[int, int]]]:
    rows, cols = _dims(grid)
    visited = [[False] * cols for _ in range(rows)]
    regions: List[Set[Tuple[int, int]]] = []

    for r in range(rows):
        for c in range(cols):
            if visited[r][c] or int(grid[r][c]) != int(bg):
                continue

            region: Set[Tuple[int, int]] = set()
            stack = [(r, c)]
            visited[r][c] = True
            touches_edge = False

            while stack:
                cr, cc = stack.pop()
                region.add((cr, cc))

                if cr == 0 or cr == rows - 1 or cc == 0 or cc == cols - 1:
                    touches_edge = True

                for dr, dc in _neighbor_dirs("4"):
                    nr, nc = cr + dr, cc + dc

                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                        if int(grid[nr][nc]) == int(bg):
                            visited[nr][nc] = True
                            stack.append((nr, nc))

            if not touches_edge and region:
                regions.append(region)

    return regions


def _fill_enclosed_regions(
    grid: RawGrid,
    bg: int = 0,
    mode: str = "border_majority",
    fixed_color: Optional[int] = None,
) -> Optional[RawGrid]:
    h, w = _dims(grid)
    regions = _find_enclosed_regions(grid, bg)

    if not regions:
        return _clone(grid)

    out = _clone(grid)
    changed = False

    for region in regions:
        border_colors = Counter()

        for r, c in region:
            for dr, dc in _neighbor_dirs("4"):
                nr, nc = r + dr, c + dc

                if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in region:
                    val = int(grid[nr][nc])
                    if val != int(bg):
                        border_colors[val] += 1

        if fixed_color is not None:
            fill_color = int(fixed_color)
        elif mode == "border_majority":
            if not border_colors:
                continue
            fill_color = border_colors.most_common(1)[0][0]
        elif mode == "border_unique":
            if len(border_colors) != 1:
                continue
            fill_color = next(iter(border_colors.keys()))
        else:
            return None

        for r, c in region:
            if int(out[r][c]) != fill_color:
                out[r][c] = fill_color
                changed = True

    return out if changed else _clone(grid)


def solve_fill_enclosed(grid_input) -> Optional[Any]:
    """
    Single-grid helper.

    Rellena regiones cerradas de background con el color mayoritario de borde.
    """
    inp = _to_raw(grid_input)

    if inp is None:
        return None

    bg = _detect_background(inp)
    result = _fill_enclosed_regions(inp, bg=bg, mode="border_majority")

    if result is None or result == inp:
        return None

    return _wrap_grid(result)


def _generate_enclosed_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    if not _same_shape_train(train_inputs, train_outputs):
        return programs

    colors = _all_colors(train_inputs, train_outputs, test_inputs)

    for bg in bg_candidates:
        for mode in ("border_majority", "border_unique"):
            def _make(bg=bg, mode=mode) -> Program:
                def _program(g: RawGrid) -> Optional[RawGrid]:
                    return _fill_enclosed_regions(g, bg=bg, mode=mode)
                return _program

            programs.append((
                f"constructive_fill_enclosed_{mode}_bg{bg}",
                _make(),
                100,
                {"family": "fill_enclosed", "mode": mode, "bg": bg},
                "fill_enclosed",
            ))

        for fixed in colors:
            def _make_fixed(bg=bg, fixed=fixed) -> Program:
                def _program(g: RawGrid) -> Optional[RawGrid]:
                    return _fill_enclosed_regions(g, bg=bg, mode="fixed", fixed_color=fixed)
                return _program

            programs.append((
                f"constructive_fill_enclosed_fixed{fixed}_bg{bg}",
                _make_fixed(),
                80,
                {"family": "fill_enclosed", "mode": "fixed", "fill_color": fixed, "bg": bg},
                "fill_enclosed",
            ))

    return programs


# ============================================================
# FAMILY 5: GRAVITY / DROP
# ============================================================

def _gravity(grid: RawGrid, direction: str = "down", bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _make_canvas(h, w, bg)

    if direction == "down":
        for c in range(w):
            vals = [int(grid[r][c]) for r in range(h) if int(grid[r][c]) != int(bg)]
            start = h - len(vals)
            for i, v in enumerate(vals):
                out[start + i][c] = v

    elif direction == "up":
        for c in range(w):
            vals = [int(grid[r][c]) for r in range(h) if int(grid[r][c]) != int(bg)]
            for i, v in enumerate(vals):
                out[i][c] = v

    elif direction == "left":
        for r in range(h):
            vals = [int(grid[r][c]) for c in range(w) if int(grid[r][c]) != int(bg)]
            for i, v in enumerate(vals):
                out[r][i] = v

    elif direction == "right":
        for r in range(h):
            vals = [int(grid[r][c]) for c in range(w) if int(grid[r][c]) != int(bg)]
            start = w - len(vals)
            for i, v in enumerate(vals):
                out[r][start + i] = v

    else:
        return None

    return out


def solve_gravity_down(grid_input) -> Optional[Any]:
    inp = _to_raw(grid_input)

    if inp is None:
        return None

    out = _gravity(inp, direction="down", bg=0)

    if out is None:
        return None

    return _wrap_grid(out)


def solve_gravity_up(grid_input) -> Optional[Any]:
    inp = _to_raw(grid_input)

    if inp is None:
        return None

    out = _gravity(inp, direction="up", bg=0)

    if out is None:
        return None

    return _wrap_grid(out)


def solve_gravity_left(grid_input) -> Optional[Any]:
    inp = _to_raw(grid_input)

    if inp is None:
        return None

    out = _gravity(inp, direction="left", bg=0)

    if out is None:
        return None

    return _wrap_grid(out)


def solve_gravity_right(grid_input) -> Optional[Any]:
    inp = _to_raw(grid_input)

    if inp is None:
        return None

    out = _gravity(inp, direction="right", bg=0)

    if out is None:
        return None

    return _wrap_grid(out)


def _generate_gravity_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for direction in ("down", "up", "left", "right"):
            def _make(direction=direction, bg=bg) -> Program:
                def _program(g: RawGrid) -> Optional[RawGrid]:
                    return _gravity(g, direction=direction, bg=bg)
                return _program

            programs.append((
                f"constructive_gravity_{direction}_bg{bg}",
                _make(),
                95,
                {"family": "gravity", "direction": direction, "bg": bg},
                "gravity",
            ))

    return programs


# ============================================================
# FAMILY 6: PERIODIC COMPLETION
# ============================================================

def _complete_periodic_same_shape(
    grid: RawGrid,
    pr: int,
    pc: int,
    bg: int = 0,
    mode: str = "fill_bg_only",
) -> Optional[RawGrid]:
    h, w = _dims(grid)

    if pr <= 0 or pc <= 0:
        return None

    buckets: Dict[Tuple[int, int], Counter] = {}

    for r in range(h):
        for c in range(w):
            v = int(grid[r][c])

            if v == int(bg):
                continue

            key = (r % pr, c % pc)
            buckets.setdefault(key, Counter())
            buckets[key][v] += 1

    if not buckets:
        return None

    pattern: Dict[Tuple[int, int], int] = {}

    for key, cnt in buckets.items():
        most = cnt.most_common()

        if not most:
            continue

        if len(most) > 1 and most[0][1] == most[1][1]:
            return None

        pattern[key] = most[0][0]

    out = _clone(grid)
    changed = False

    for r in range(h):
        for c in range(w):
            key = (r % pr, c % pc)

            if key not in pattern:
                continue

            if mode == "fill_bg_only":
                if int(out[r][c]) == int(bg):
                    if out[r][c] != pattern[key]:
                        out[r][c] = pattern[key]
                        changed = True
            elif mode == "overwrite_all":
                if out[r][c] != pattern[key]:
                    out[r][c] = pattern[key]
                    changed = True
            else:
                return None

    return out if changed else _clone(grid)


def _generate_periodic_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for pr in range(1, 7):
            for pc in range(1, 7):
                for mode in ("fill_bg_only", "overwrite_all"):
                    def _make(pr=pr, pc=pc, bg=bg, mode=mode) -> Program:
                        def _program(g: RawGrid) -> Optional[RawGrid]:
                            return _complete_periodic_same_shape(g, pr, pc, bg=bg, mode=mode)
                        return _program

                    programs.append((
                        f"constructive_periodic_pr{pr}_pc{pc}_{mode}_bg{bg}",
                        _make(),
                        70,
                        {"family": "periodic_completion", "period": [pr, pc], "mode": mode, "bg": bg},
                        "periodic_completion",
                    ))

    return programs


# ============================================================
# FAMILY 7: DILATION / LOCAL EXPANSION
# ============================================================

def _dilate_once(
    grid: RawGrid,
    bg: int = 0,
    kind: str = "4",
    mode: str = "unique_neighbor",
) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _clone(grid)
    changed = False

    for r in range(h):
        for c in range(w):
            if int(grid[r][c]) != int(bg):
                continue

            neigh = _get_neighbors(grid, r, c, kind)
            non_bg = [v for v in neigh if int(v) != int(bg)]

            if not non_bg:
                continue

            fill = None

            if mode == "unique_neighbor":
                uniq = sorted(set(non_bg))
                if len(uniq) == 1:
                    fill = uniq[0]

            elif mode == "majority_neighbor":
                fill = Counter(non_bg).most_common(1)[0][0]

            if fill is None:
                continue

            out[r][c] = int(fill)
            changed = True

    return out if changed else _clone(grid)


def _generate_dilation_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for kind in ("4", "8"):
            for mode in ("unique_neighbor", "majority_neighbor"):
                def _make(bg=bg, kind=kind, mode=mode) -> Program:
                    def _program(g: RawGrid) -> Optional[RawGrid]:
                        return _dilate_once(g, bg=bg, kind=kind, mode=mode)
                    return _program

                programs.append((
                    f"constructive_dilate_{mode}_kind{kind}_bg{bg}",
                    _make(),
                    65,
                    {"family": "dilation", "mode": mode, "kind": kind, "bg": bg},
                    "dilation",
                ))

    return programs


# ============================================================
# FAMILY 8: BBOX FILL / OUTLINE
# ============================================================

def _bbox_for_color(grid: RawGrid, color: int) -> Optional[Tuple[int, int, int, int]]:
    h, w = _dims(grid)
    cells = []

    for r in range(h):
        for c in range(w):
            if int(grid[r][c]) == int(color):
                cells.append((r, c))

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]

    return min(rs), min(cs), max(rs), max(cs)


def _fill_bbox_per_color(
    grid: RawGrid,
    bg: int = 0,
    mode: str = "solid",
) -> Optional[RawGrid]:
    out = _clone(grid)
    changed = False
    colors = sorted(_colors(grid) - {int(bg)})

    for color in colors:
        bbox = _bbox_for_color(grid, color)

        if bbox is None:
            continue

        r1, c1, r2, c2 = bbox

        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                if mode == "outline":
                    if not (r == r1 or r == r2 or c == c1 or c == c2):
                        continue

                if int(out[r][c]) == int(bg):
                    out[r][c] = int(color)
                    changed = True

    return out if changed else _clone(grid)


def _generate_bbox_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for mode in ("solid", "outline"):
            def _make(bg=bg, mode=mode) -> Program:
                def _program(g: RawGrid) -> Optional[RawGrid]:
                    return _fill_bbox_per_color(g, bg=bg, mode=mode)
                return _program

            programs.append((
                f"constructive_bbox_{mode}_bg{bg}",
                _make(),
                60,
                {"family": "bbox_fill", "mode": mode, "bg": bg},
                "bbox_fill",
            ))

    return programs


# ============================================================
# PROGRAM GENERATION
# ============================================================

def _generate_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
    families: Optional[Set[str]] = None,
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)

    def allow(family: str) -> bool:
        return families is None or family in families

    if allow("pixel_outlier"):
        programs.extend(_generate_outlier_programs(train_inputs, train_outputs, test_inputs, bg_candidates))

    if allow("diagonal_fill"):
        programs.extend(_generate_diagonal_programs(train_inputs, train_outputs, test_inputs, bg_candidates))

    if allow("row_col_pattern"):
        programs.extend(_generate_row_col_programs(train_inputs, train_outputs, bg_candidates))

    if allow("fill_enclosed"):
        programs.extend(_generate_enclosed_programs(train_inputs, train_outputs, test_inputs, bg_candidates))

    if allow("gravity"):
        programs.extend(_generate_gravity_programs(bg_candidates))

    if allow("periodic_completion"):
        programs.extend(_generate_periodic_programs(bg_candidates))

    if allow("dilation"):
        programs.extend(_generate_dilation_programs(bg_candidates))

    if allow("bbox_fill"):
        programs.extend(_generate_bbox_programs(bg_candidates))

    return programs


# ============================================================
# MAIN SOLVER
# ============================================================

def _solve_constructive_filtered(
    task: dict,
    families: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    grids = _extract_task_grids(task)

    if grids is None:
        return None

    train_inputs, train_outputs, test_inputs = grids

    # Constructive solvers are mostly same-shape.
    # Some could theoretically change shape, but this file intentionally avoids that.
    if not _same_shape_train(train_inputs, train_outputs):
        return None

    programs = _generate_programs(
        train_inputs,
        train_outputs,
        test_inputs,
        families=families,
    )

    if not programs:
        return None

    valid_candidates = []

    for name, program, priority, meta, family in programs:
        train_preds = _validate_program_exact(
            train_inputs,
            train_outputs,
            program,
            require_changed=True,
        )

        if train_preds is None:
            continue

        test_preds = _predict_test(test_inputs, program)

        if test_preds is None:
            continue

        valid_candidates.append((
            priority,
            name,
            meta,
            train_preds,
            test_preds,
        ))

    if not valid_candidates:
        return None

    valid_candidates.sort(key=lambda x: x[0], reverse=True)

    priority, name, meta, train_predictions, test_predictions = valid_candidates[0]

    return _build_result(
        train_predictions=train_predictions,
        test_predictions=test_predictions,
        engine_mode=name,
        meta=meta,
    )


def solve_constructive_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families=None)


def solve_constructive(task: dict) -> Optional[Dict[str, Any]]:
    return solve_constructive_task(task)


def solve(task: dict) -> Optional[Dict[str, Any]]:
    return solve_constructive_task(task)


# ============================================================
# FAMILY-SPECIFIC TASK SOLVERS
# ============================================================

def solve_pixel_outlier_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families={"pixel_outlier"})


def solve_diagonal_fill_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families={"diagonal_fill"})


def solve_row_col_pattern_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families={"row_col_pattern"})


def solve_fill_enclosed_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families={"fill_enclosed"})


def solve_gravity_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families={"gravity"})


def solve_periodic_completion_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families={"periodic_completion"})


def solve_dilation_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families={"dilation"})


def solve_bbox_fill_task(task: dict) -> Optional[Dict[str, Any]]:
    return _solve_constructive_filtered(task, families={"bbox_fill"})


# ============================================================
# LEGACY WRAPPER COMPATIBILITY
# ============================================================

def _wrap_dynamic(fn):
    """
    Backward-compatible wrapper.

    En la versión anterior, algunos solvers devolvían List[Grid].
    Ahora los solvers task ya devuelven dict validado, así que este wrapper
    solo normaliza si recibe una lista antigua.
    """
    def wrapped(task):
        result = fn(task)

        if result is None:
            return None

        if isinstance(result, dict):
            return result

        if isinstance(result, list):
            train = task.get("train", [])
            train_preds = []

            for ex in train:
                train_preds.append(_to_raw(ex.get("output")))

            return {
                "train_predictions": train_preds,
                "test_predictions": result,
                "engine_mode": fn.__name__,
                "solver_mode": fn.__name__,
                "train_score": 1.0,
            }

        return None

    wrapped.__name__ = getattr(fn, "__name__", "wrapped_constructive_solver")
    wrapped.__qualname__ = getattr(fn, "__qualname__", wrapped.__name__)
    return wrapped


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    # main
    "solve_constructive_task",
    "solve_constructive",
    "solve",

    # family-specific dynamic solvers
    "solve_pixel_outlier_task",
    "solve_diagonal_fill_task",
    "solve_row_col_pattern_task",
    "solve_fill_enclosed_task",
    "solve_gravity_task",
    "solve_periodic_completion_task",
    "solve_dilation_task",
    "solve_bbox_fill_task",

    # single-grid helpers
    "solve_pixel_outlier",
    "solve_fill_enclosed",
    "solve_gravity_down",
    "solve_gravity_up",
    "solve_gravity_left",
    "solve_gravity_right",

    # legacy helpers
    "_find_outlier_rule",
    "_find_diagonal_rule",
    "_find_row_col_pattern",
    "_wrap_dynamic",
]