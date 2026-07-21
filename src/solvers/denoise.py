# src/solvers/denoise.py
"""
ANDES REASONER - Denoise Solver Pro

Solver para tareas ARC de limpieza / reparación local.

Cubre:
- singleton non-bg recolor por mayoría vecinal
- singleton non-bg remove to background
- small component recolor/remove
- rare color cleanup
- background holes fill
- local majority filter
- 4-neighbor / 8-neighbor context
- background no-cero
- validación estricta en train

Compatibilidad:
- solve_remove_single_pixel_noise(grid_input)
- solve_denoise_singleton_task(task)
- solve_denoise_task(task)
- solve(task)
"""

from __future__ import annotations

from typing import Optional, List, Tuple, Dict, Any, Callable, Set
from collections import Counter, defaultdict

try:
    from src.io import Grid
except Exception:
    Grid = None


RawGrid = List[List[int]]
Program = Callable[[RawGrid], Optional[RawGrid]]
NamedProgram = Tuple[str, Program, int, Dict[str, Any]]


# ============================================================
# NORMALIZATION / BASIC UTILS
# ============================================================

def _to_raw(grid_input: Any) -> Optional[RawGrid]:
    if grid_input is None:
        return None

    if hasattr(grid_input, "grid"):
        grid_input = grid_input.grid

    if hasattr(grid_input, "tolist"):
        try:
            grid_input = grid_input.tolist()
        except Exception:
            pass

    if not isinstance(grid_input, list) or not grid_input:
        return None

    out: RawGrid = []

    for row in grid_input:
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
            out.append([int(x) for x in row])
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


def _wrap(grid: RawGrid):
    if Grid is not None:
        try:
            return Grid(grid=grid)
        except Exception:
            pass
    return grid


def _valid_grid(grid: Any) -> bool:
    g = _to_raw(grid)
    return (
        isinstance(g, list)
        and len(g) > 0
        and isinstance(g[0], list)
        and len(g[0]) > 0
        and all(isinstance(row, list) and len(row) == len(g[0]) for row in g)
    )


def _dims(grid: RawGrid) -> Tuple[int, int]:
    return len(grid), len(grid[0]) if grid and grid[0] else 0


def _copy_grid(grid: RawGrid) -> RawGrid:
    return [row[:] for row in grid]


def _make_canvas(h: int, w: int, fill: int = 0) -> RawGrid:
    return [[int(fill) for _ in range(w)] for _ in range(h)]


def _colors(grid: RawGrid) -> Set[int]:
    return set(int(v) for row in grid for v in row)


def _detect_background(grid: RawGrid) -> int:
    cnt = Counter()

    for row in grid:
        for v in row:
            cnt[int(v)] += 1

    return cnt.most_common(1)[0][0] if cnt else 0


def _background_candidates(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
) -> List[int]:
    vals = [0]

    for g in train_inputs + train_outputs + test_inputs:
        vals.append(_detect_background(g))

    return list(dict.fromkeys(vals))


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
    return all(_dims(inp) == _dims(out) for inp, out in zip(train_inputs, train_outputs))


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


def _neighbors_coords(r: int, c: int, h: int, w: int, kind: str = "4"):
    for dr, dc in _neighbor_dirs(kind):
        nr, nc = r + dr, c + dc

        if 0 <= nr < h and 0 <= nc < w:
            yield nr, nc


def _neighbors4(r: int, c: int, h: int, w: int):
    yield from _neighbors_coords(r, c, h, w, kind="4")


def _neighbor_values(grid: RawGrid, r: int, c: int, kind: str = "4") -> List[int]:
    h, w = _dims(grid)
    return [int(grid[nr][nc]) for nr, nc in _neighbors_coords(r, c, h, w, kind)]


def _majority_value(values: List[int], allow_tie: bool = False) -> Optional[int]:
    if not values:
        return None

    cnt = Counter(values)
    most = cnt.most_common()

    if not most:
        return None

    if not allow_tie and len(most) > 1 and most[0][1] == most[1][1]:
        return None

    return int(most[0][0])


# ============================================================
# COMPONENTS
# ============================================================

def _component_cells(
    grid: RawGrid,
    start_r: int,
    start_c: int,
    visited: List[List[bool]],
) -> List[Tuple[int, int]]:
    h, w = _dims(grid)
    color = int(grid[start_r][start_c])
    stack = [(start_r, start_c)]
    visited[start_r][start_c] = True
    comp = []

    while stack:
        r, c = stack.pop()
        comp.append((r, c))

        for nr, nc in _neighbors4(r, c, h, w):
            if not visited[nr][nc] and int(grid[nr][nc]) == color:
                visited[nr][nc] = True
                stack.append((nr, nc))

    return comp


def _find_components(
    grid: RawGrid,
    include_bg: bool = False,
    bg: int = 0,
) -> List[Dict[str, Any]]:
    h, w = _dims(grid)
    visited = [[False] * w for _ in range(h)]
    comps: List[Dict[str, Any]] = []

    for r in range(h):
        for c in range(w):
            if visited[r][c]:
                continue

            color = int(grid[r][c])

            if color == int(bg) and not include_bg:
                visited[r][c] = True
                continue

            cells = _component_cells(grid, r, c, visited)

            touches_edge = any(
                rr == 0 or rr == h - 1 or cc == 0 or cc == w - 1
                for rr, cc in cells
            )

            rs = [rr for rr, _ in cells]
            cs = [cc for _, cc in cells]

            comps.append({
                "color": color,
                "cells": cells,
                "size": len(cells),
                "touches_edge": touches_edge,
                "bbox": (min(rs), min(cs), max(rs), max(cs)),
            })

    return comps


def _find_singleton_components(grid: RawGrid, bg: int = 0) -> List[Tuple[int, int, int]]:
    """
    Backward-compatible helper.

    Devuelve lista de (r, c, color) para componentes non-bg de tamaño 1.
    """
    comps = _find_components(grid, include_bg=False, bg=bg)
    out = []

    for comp in comps:
        if int(comp["size"]) == 1:
            r, c = comp["cells"][0]
            out.append((r, c, int(comp["color"])))

    return out


def _component_border_values(
    grid: RawGrid,
    cells: List[Tuple[int, int]],
    kind: str = "4",
) -> List[int]:
    h, w = _dims(grid)
    cell_set = set(cells)
    vals = []

    for r, c in cells:
        for nr, nc in _neighbors_coords(r, c, h, w, kind):
            if (nr, nc) not in cell_set:
                vals.append(int(grid[nr][nc]))

    return vals


# ============================================================
# STATIC ORIGINAL HELPERS
# ============================================================

def _majority_neighbor_color(grid: RawGrid, r: int, c: int, kind: str = "4") -> Optional[int]:
    vals = _neighbor_values(grid, r, c, kind)
    vals = [v for v in vals if v != int(grid[r][c])]

    if not vals:
        return None

    return _majority_value(vals, allow_tie=False)


def solve_remove_single_pixel_noise(grid_input) -> Optional[Any]:
    """
    Solver estático:
    si existe exactamente un componente singleton non-bg y su vecindad sugiere
    un color dominante, lo recolorea.
    """
    grid = _to_raw(grid_input)

    if grid is None:
        return None

    singletons = _find_singleton_components(grid, bg=0)

    if len(singletons) != 1:
        return None

    r, c, color = singletons[0]
    new_color = _majority_neighbor_color(grid, r, c, kind="4")

    if new_color is None or new_color == color:
        return None

    out = _copy_grid(grid)
    out[r][c] = new_color

    return _wrap(out)


# ============================================================
# DENOISE PRIMITIVES
# ============================================================

def _recolor_small_components(
    grid: RawGrid,
    bg: int = 0,
    max_size: int = 1,
    kind: str = "4",
    target_mode: str = "border_majority",
    fixed_color: Optional[int] = None,
    include_bg: bool = False,
    only_color: Optional[int] = None,
    require_enclosed_bg: bool = False,
    min_border_count: int = 1,
) -> Optional[RawGrid]:
    """
    Recolors/removes small components.

    target_mode:
    - border_majority: component -> majority color around it
    - background: component -> bg
    - fixed: component -> fixed_color
    """
    comps = _find_components(grid, include_bg=include_bg, bg=bg)
    out = _copy_grid(grid)
    changed = False

    for comp in comps:
        color = int(comp["color"])
        size = int(comp["size"])

        if only_color is not None and color != int(only_color):
            continue

        if not include_bg and color == int(bg):
            continue

        if include_bg and only_color is None:
            # Avoid changing all bg components accidentally.
            if color != int(bg):
                continue

        if size > max_size:
            continue

        if require_enclosed_bg and color == int(bg) and bool(comp["touches_edge"]):
            continue

        cells = comp["cells"]

        if target_mode == "background":
            new_color = int(bg)

        elif target_mode == "fixed":
            if fixed_color is None:
                return None
            new_color = int(fixed_color)

        elif target_mode == "border_majority":
            border_vals = _component_border_values(grid, cells, kind=kind)

            if color == int(bg):
                border_vals = [v for v in border_vals if v != int(bg)]
            else:
                border_vals = [v for v in border_vals if v != color]

            if len(border_vals) < min_border_count:
                continue

            new_color = _majority_value(border_vals, allow_tie=False)

            if new_color is None:
                continue

        else:
            return None

        if new_color == color:
            continue

        for r, c in cells:
            out[r][c] = int(new_color)
            changed = True

    return out if changed else _copy_grid(grid)


def _local_majority_filter(
    grid: RawGrid,
    bg: int = 0,
    kind: str = "4",
    min_count: int = 2,
    only_bg: bool = False,
    only_non_bg: bool = False,
    ignore_bg_neighbors: bool = False,
) -> Optional[RawGrid]:
    h, w = _dims(grid)
    out = _copy_grid(grid)
    changed = False

    for r in range(h):
        for c in range(w):
            val = int(grid[r][c])

            if only_bg and val != int(bg):
                continue

            if only_non_bg and val == int(bg):
                continue

            neigh = _neighbor_values(grid, r, c, kind)

            if ignore_bg_neighbors:
                neigh = [v for v in neigh if v != int(bg)]

            if not neigh:
                continue

            cnt = Counter(neigh)
            most = cnt.most_common()

            if not most:
                continue

            majority, n = most[0]

            if n < min_count:
                continue

            if len(most) > 1 and most[0][1] == most[1][1]:
                continue

            if int(majority) != val:
                out[r][c] = int(majority)
                changed = True

    return out if changed else _copy_grid(grid)


def _cleanup_rare_colors(
    grid: RawGrid,
    bg: int = 0,
    max_count: int = 1,
    target_mode: str = "background",
    kind: str = "4",
) -> Optional[RawGrid]:
    """
    Replace globally rare colors.

    target_mode:
    - background
    - neighbor_majority
    """
    counts = Counter(int(v) for row in grid for v in row)
    rare = {c for c, n in counts.items() if n <= max_count and c != int(bg)}

    if not rare:
        return _copy_grid(grid)

    h, w = _dims(grid)
    out = _copy_grid(grid)
    changed = False

    for r in range(h):
        for c in range(w):
            val = int(grid[r][c])

            if val not in rare:
                continue

            if target_mode == "background":
                new_color = int(bg)

            elif target_mode == "neighbor_majority":
                neigh = _neighbor_values(grid, r, c, kind)
                neigh = [v for v in neigh if v != val]
                new_color = _majority_value(neigh, allow_tie=False)

                if new_color is None:
                    continue

            else:
                return None

            if new_color != val:
                out[r][c] = int(new_color)
                changed = True

    return out if changed else _copy_grid(grid)


def _fill_singleton_bg_holes(
    grid: RawGrid,
    bg: int = 0,
    kind: str = "4",
    min_count: int = 2,
) -> Optional[RawGrid]:
    return _local_majority_filter(
        grid,
        bg=bg,
        kind=kind,
        min_count=min_count,
        only_bg=True,
        only_non_bg=False,
        ignore_bg_neighbors=True,
    )


# ============================================================
# LEARNED SINGLETON RULE COMPATIBILITY
# ============================================================

def _infer_singleton_recolor_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    """
    Backward-compatible rule:
    todos los train tienen exactamente 1 singleton non-bg en input,
    y el output solo cambia ese pixel al color mayoritario de la vecindad.
    """
    for pair in train_pairs:
        inp = _to_raw(pair.get("input"))
        out = _to_raw(pair.get("output"))

        if inp is None or out is None:
            return None

        if _dims(inp) != _dims(out):
            return None

        diffs = []

        h, w = _dims(inp)
        for r in range(h):
            for c in range(w):
                if inp[r][c] != out[r][c]:
                    diffs.append((r, c))

        if len(diffs) != 1:
            return None

        singletons = _find_singleton_components(inp, bg=0)

        if len(singletons) != 1:
            return None

        r, c, color = singletons[0]

        if diffs[0] != (r, c):
            return None

        maj = _majority_neighbor_color(inp, r, c, kind="4")

        if maj is None:
            return None

        if int(out[r][c]) != int(maj):
            return None

    return {"mode": "singleton_recolor", "bg": 0, "kind": "4"}


# ============================================================
# PROGRAM GENERATION
# ============================================================

def _generate_singleton_component_programs(
    bg_candidates: List[int],
    all_colors: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for kind in ("4", "8"):
            # Singleton/small component -> border majority.
            for max_size in (1, 2, 3, 4):
                def _make(bg=bg, kind=kind, max_size=max_size) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _recolor_small_components(
                            grid,
                            bg=bg,
                            max_size=max_size,
                            kind=kind,
                            target_mode="border_majority",
                            include_bg=False,
                            min_border_count=1,
                        )
                    return _program

                programs.append((
                    f"denoise_component_border_majority_size{max_size}_kind{kind}_bg{bg}",
                    _make(),
                    110 if max_size == 1 else 95,
                    {
                        "family": "component_denoise",
                        "mode": "border_majority",
                        "max_size": max_size,
                        "kind": kind,
                        "bg": bg,
                    },
                ))

            # Singleton/small component -> background.
            for max_size in (1, 2, 3):
                def _make_remove(bg=bg, max_size=max_size) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _recolor_small_components(
                            grid,
                            bg=bg,
                            max_size=max_size,
                            kind="4",
                            target_mode="background",
                            include_bg=False,
                        )
                    return _program

                programs.append((
                    f"denoise_component_remove_to_bg_size{max_size}_bg{bg}",
                    _make_remove(),
                    90,
                    {
                        "family": "component_denoise",
                        "mode": "remove_to_background",
                        "max_size": max_size,
                        "bg": bg,
                    },
                ))

            # Specific color small component -> border majority/background.
            for color in all_colors:
                if int(color) == int(bg):
                    continue

                def _make_color_majority(bg=bg, kind=kind, color=color) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _recolor_small_components(
                            grid,
                            bg=bg,
                            max_size=3,
                            kind=kind,
                            target_mode="border_majority",
                            include_bg=False,
                            only_color=color,
                        )
                    return _program

                programs.append((
                    f"denoise_color{color}_small_to_border_majority_kind{kind}_bg{bg}",
                    _make_color_majority(),
                    85,
                    {
                        "family": "component_denoise",
                        "mode": "specific_color_to_border_majority",
                        "color": color,
                        "bg": bg,
                        "kind": kind,
                    },
                ))

                def _make_color_bg(bg=bg, color=color) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _recolor_small_components(
                            grid,
                            bg=bg,
                            max_size=3,
                            kind="4",
                            target_mode="background",
                            include_bg=False,
                            only_color=color,
                        )
                    return _program

                programs.append((
                    f"denoise_color{color}_small_to_bg_bg{bg}",
                    _make_color_bg(),
                    80,
                    {
                        "family": "component_denoise",
                        "mode": "specific_color_to_background",
                        "color": color,
                        "bg": bg,
                    },
                ))

    return programs


def _generate_bg_hole_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for kind in ("4", "8"):
            # Small enclosed background components -> border majority.
            for max_size in (1, 2, 3, 4, 6, 9):
                def _make(bg=bg, kind=kind, max_size=max_size) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _recolor_small_components(
                            grid,
                            bg=bg,
                            max_size=max_size,
                            kind=kind,
                            target_mode="border_majority",
                            include_bg=True,
                            only_color=bg,
                            require_enclosed_bg=True,
                            min_border_count=1,
                        )
                    return _program

                programs.append((
                    f"denoise_bg_hole_fill_size{max_size}_kind{kind}_bg{bg}",
                    _make(),
                    100 if max_size == 1 else 90,
                    {
                        "family": "bg_hole_fill",
                        "max_size": max_size,
                        "kind": kind,
                        "bg": bg,
                    },
                ))

            # Pixel-level bg fill by neighbor majority.
            for min_count in (2, 3, 4):
                def _make_pixel(bg=bg, kind=kind, min_count=min_count) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _fill_singleton_bg_holes(
                            grid,
                            bg=bg,
                            kind=kind,
                            min_count=min_count,
                        )
                    return _program

                programs.append((
                    f"denoise_bg_pixel_neighbor_fill_min{min_count}_kind{kind}_bg{bg}",
                    _make_pixel(),
                    95,
                    {
                        "family": "bg_hole_fill",
                        "mode": "pixel_neighbor_majority",
                        "min_count": min_count,
                        "kind": kind,
                        "bg": bg,
                    },
                ))

    return programs


def _generate_local_majority_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for kind in ("4", "8"):
            for min_count in (2, 3, 4, 5):
                # Any pixel changed by local majority.
                def _make_any(bg=bg, kind=kind, min_count=min_count) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _local_majority_filter(
                            grid,
                            bg=bg,
                            kind=kind,
                            min_count=min_count,
                            only_bg=False,
                            only_non_bg=False,
                            ignore_bg_neighbors=False,
                        )
                    return _program

                programs.append((
                    f"denoise_local_majority_any_min{min_count}_kind{kind}_bg{bg}",
                    _make_any(),
                    75,
                    {
                        "family": "local_majority",
                        "mode": "any",
                        "min_count": min_count,
                        "kind": kind,
                        "bg": bg,
                    },
                ))

                # Only non-bg pixels are noise.
                def _make_nonbg(bg=bg, kind=kind, min_count=min_count) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _local_majority_filter(
                            grid,
                            bg=bg,
                            kind=kind,
                            min_count=min_count,
                            only_bg=False,
                            only_non_bg=True,
                            ignore_bg_neighbors=False,
                        )
                    return _program

                programs.append((
                    f"denoise_local_majority_nonbg_min{min_count}_kind{kind}_bg{bg}",
                    _make_nonbg(),
                    80,
                    {
                        "family": "local_majority",
                        "mode": "non_bg_only",
                        "min_count": min_count,
                        "kind": kind,
                        "bg": bg,
                    },
                ))

    return programs


def _generate_rare_color_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for max_count in (1, 2, 3):
            def _make_bg(bg=bg, max_count=max_count) -> Program:
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    return _cleanup_rare_colors(
                        grid,
                        bg=bg,
                        max_count=max_count,
                        target_mode="background",
                        kind="4",
                    )
                return _program

            programs.append((
                f"denoise_rare_colors_to_bg_count{max_count}_bg{bg}",
                _make_bg(),
                70,
                {
                    "family": "rare_color_cleanup",
                    "mode": "to_background",
                    "max_count": max_count,
                    "bg": bg,
                },
            ))

            for kind in ("4", "8"):
                def _make_neighbor(bg=bg, max_count=max_count, kind=kind) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _cleanup_rare_colors(
                            grid,
                            bg=bg,
                            max_count=max_count,
                            target_mode="neighbor_majority",
                            kind=kind,
                        )
                    return _program

                programs.append((
                    f"denoise_rare_colors_to_neighbor_count{max_count}_kind{kind}_bg{bg}",
                    _make_neighbor(),
                    78,
                    {
                        "family": "rare_color_cleanup",
                        "mode": "to_neighbor_majority",
                        "max_count": max_count,
                        "kind": kind,
                        "bg": bg,
                    },
                ))

    return programs


def _generate_diff_learned_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    """
    Generates targeted programs from observed train diffs.

    These remain safe because final validation is exact.
    """
    programs: List[NamedProgram] = []

    if not _same_shape_train(train_inputs, train_outputs):
        return programs

    old_colors = set()
    new_colors = set()
    diff_counts = []

    for inp, out in zip(train_inputs, train_outputs):
        h, w = _dims(inp)
        local_count = 0

        for r in range(h):
            for c in range(w):
                if inp[r][c] != out[r][c]:
                    old_colors.add(int(inp[r][c]))
                    new_colors.add(int(out[r][c]))
                    local_count += 1

        diff_counts.append(local_count)

    if not old_colors or not new_colors:
        return programs

    # If all diffs replace specific old color(s) by one fixed new color.
    if len(new_colors) == 1:
        fixed_new = next(iter(new_colors))

        for bg in bg_candidates:
            for old in old_colors:
                def _make(old=old, fixed_new=fixed_new) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        out = _copy_grid(grid)
                        changed = False
                        h, w = _dims(grid)

                        for r in range(h):
                            for c in range(w):
                                if int(grid[r][c]) == int(old):
                                    out[r][c] = int(fixed_new)
                                    changed = True

                        return out if changed else _copy_grid(grid)

                    return _program

                programs.append((
                    f"denoise_diff_old{old}_to_fixed{fixed_new}",
                    _make(),
                    65,
                    {
                        "family": "diff_learned",
                        "mode": "old_to_fixed",
                        "old_color": old,
                        "new_color": fixed_new,
                    },
                ))

    # If old colors are small components, replace by border majority.
    for bg in bg_candidates:
        for old in old_colors:
            for kind in ("4", "8"):
                def _make(old=old, bg=bg, kind=kind) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        return _recolor_small_components(
                            grid,
                            bg=bg,
                            max_size=4,
                            kind=kind,
                            target_mode="border_majority",
                            include_bg=False,
                            only_color=old,
                        )
                    return _program

                programs.append((
                    f"denoise_diff_color{old}_small_to_border_kind{kind}_bg{bg}",
                    _make(),
                    82,
                    {
                        "family": "diff_learned",
                        "mode": "specific_old_to_border_majority",
                        "old_color": old,
                        "bg": bg,
                        "kind": kind,
                    },
                ))

    return programs


def _generate_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
    families: Optional[Set[str]] = None,
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)
    all_colors = sorted(set().union(*[_colors(g) for g in train_inputs + train_outputs + test_inputs]))

    def allow(family: str) -> bool:
        return families is None or family in families

    if allow("component_denoise"):
        programs.extend(_generate_singleton_component_programs(bg_candidates, all_colors))

    if allow("bg_hole_fill"):
        programs.extend(_generate_bg_hole_programs(bg_candidates))

    if allow("local_majority"):
        programs.extend(_generate_local_majority_programs(bg_candidates))

    if allow("rare_color_cleanup"):
        programs.extend(_generate_rare_color_programs(bg_candidates))

    if allow("diff_learned"):
        programs.extend(_generate_diff_learned_programs(train_inputs, train_outputs, bg_candidates))

    return programs


# ============================================================
# MAIN TASK SOLVER
# ============================================================

def solve_denoise_with_metadata(
    task: dict,
    families: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    grids = _extract_task_grids(task)

    if grids is None:
        return None

    train_inputs, train_outputs, test_inputs = grids

    # Denoise is same-shape.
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

    for name, program, priority, meta in programs:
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


def solve_denoise_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_denoise_with_metadata(task)


def solve(task: dict) -> Optional[Dict[str, Any]]:
    return solve_denoise_task(task)


# ============================================================
# BACKWARD-COMPATIBLE SINGLETON TASK SOLVER
# ============================================================

def solve_denoise_singleton_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Backward-compatible API.

    Retorna solo test_predictions como antes.
    Usa primero la regla clásica singleton, luego el motor denoise filtrado.
    """
    train_pairs = []

    for pair in task.get("train", []):
        inp = _to_raw(pair.get("input"))
        out = _to_raw(pair.get("output"))

        if inp is None or out is None:
            return None

        train_pairs.append({
            "input": inp,
            "output": out,
        })

    rule = _infer_singleton_recolor_rule(train_pairs)

    if rule is not None:
        preds = []

        for pair in task.get("test", []):
            inp = _to_raw(pair.get("input") if isinstance(pair, dict) else pair)

            if inp is None:
                return None

            singletons = _find_singleton_components(inp, bg=0)

            if len(singletons) != 1:
                return None

            r, c, color = singletons[0]
            maj = _majority_neighbor_color(inp, r, c, kind="4")

            if maj is None:
                return None

            out = _copy_grid(inp)
            out[r][c] = int(maj)
            preds.append(out)

        return preds

    result = solve_denoise_with_metadata(
        task,
        families={"component_denoise", "local_majority", "diff_learned"},
    )

    if result is None:
        return None

    return result.get("test_predictions")


def solve_denoise_singleton_with_metadata(task: dict) -> Optional[Dict[str, Any]]:
    """
    Metadata version of singleton solver.
    """
    result = solve_denoise_with_metadata(
        task,
        families={"component_denoise", "local_majority", "diff_learned"},
    )

    if result is None:
        return None

    return result


# ============================================================
# EXTRA FAMILY-SPECIFIC ALIASES
# ============================================================

def solve_denoise_components_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_denoise_with_metadata(task, families={"component_denoise"})


def solve_denoise_holes_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_denoise_with_metadata(task, families={"bg_hole_fill"})


def solve_denoise_majority_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_denoise_with_metadata(task, families={"local_majority"})


def solve_denoise_rare_colors_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_denoise_with_metadata(task, families={"rare_color_cleanup"})


def solve_noise_removal_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_denoise_task(task)


def solve_remove_noise_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_denoise_task(task)


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    # main task solvers
    "solve",
    "solve_denoise_task",
    "solve_denoise_with_metadata",

    # compatibility
    "solve_remove_single_pixel_noise",
    "solve_denoise_singleton_task",
    "solve_denoise_singleton_with_metadata",

    # family aliases
    "solve_denoise_components_task",
    "solve_denoise_holes_task",
    "solve_denoise_majority_task",
    "solve_denoise_rare_colors_task",
    "solve_noise_removal_task",
    "solve_remove_noise_task",

    # old helpers
    "_find_singleton_components",
    "_infer_singleton_recolor_rule",
]