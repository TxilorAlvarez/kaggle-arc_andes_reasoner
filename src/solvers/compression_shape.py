"""
compression_shape.py

ANDES REASONER - Compression Shape Solver Pro

Dynamic train-validated solver for ARC compression tasks.

Covers:
- output shape relation from train:
    - fixed shape
    - constant delta
    - integer ratio
- deterministic row/column selection:
    - start/end/center
    - stride
    - non-background rows/cols
    - non-uniform rows/cols
    - remove separator rows/cols
    - remove duplicate consecutive rows/cols
- crop:
    - content bbox
    - fixed margins / frame removal
- downsample / pooling:
    - top-left block
    - center block
    - bottom-right block
    - majority block
    - non-background majority block
    - min/max color block
    - unique non-background block
- separated grid/table compression:
    - detect full separator rows/cols
    - compress each cell to one color
- exact train validation before predicting tests

Primary API:
    solve_compression_by_shape_task(task) -> Optional[List[Grid]]

Optional metadata API:
    solve_compression_by_shape_with_metadata(task) -> Optional[Dict[str, Any]]
"""

from __future__ import annotations

from typing import Any, List, Tuple, Optional, Callable, Dict
from collections import Counter


Grid = List[List[int]]
Program = Callable[[Grid], Optional[Grid]]
ShapeFn = Callable[[int, int], Tuple[int, int]]
NamedProgram = Tuple[str, Program, int, Dict[str, Any]]


# ============================================================
# NORMALIZATION / BASIC UTILS
# ============================================================

def _raw(g: Any) -> Optional[Grid]:
    if g is None:
        return None

    if hasattr(g, "grid"):
        g = g.grid

    if hasattr(g, "tolist"):
        try:
            g = g.tolist()
        except Exception:
            pass

    if not isinstance(g, list) or not g:
        return None

    out: Grid = []

    for row in g:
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


def _valid_grid(g: Any) -> bool:
    g = _raw(g)
    return (
        isinstance(g, list)
        and len(g) > 0
        and isinstance(g[0], list)
        and len(g[0]) > 0
        and all(isinstance(row, list) and len(row) == len(g[0]) for row in g)
    )


def _shape(g: Any) -> Optional[Tuple[int, int]]:
    g = _raw(g)
    if not g:
        return None
    return len(g), len(g[0]) if g[0] else 0


def _dims(g: Grid) -> Tuple[int, int]:
    return len(g), len(g[0]) if g and g[0] else 0


def _clone(g: Grid) -> Grid:
    return [row[:] for row in g]


def _make_canvas(h: int, w: int, fill: int = 0) -> Grid:
    return [[int(fill) for _ in range(w)] for _ in range(h)]


def _colors(g: Grid) -> set:
    return set(int(c) for row in g for c in row)


def _bg(g: Grid) -> int:
    vals = Counter()
    for row in g:
        for c in row:
            vals[int(c)] += 1
    return vals.most_common(1)[0][0] if vals else 0


def _background_candidates(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    test_inputs: List[Grid],
) -> List[int]:
    vals = [0]

    for g in train_inputs + train_outputs + test_inputs:
        vals.append(_bg(g))

    return list(dict.fromkeys(vals))


def _take(g: Grid, rows: List[int], cols: List[int]) -> Optional[Grid]:
    try:
        h, w = _dims(g)

        if not rows or not cols:
            return None

        if any(r < 0 or r >= h for r in rows):
            return None

        if any(c < 0 or c >= w for c in cols):
            return None

        return [[g[r][c] for c in cols] for r in rows]
    except Exception:
        return None


def _extract_task_grids(task: dict) -> Optional[Tuple[List[Grid], List[Grid], List[Grid]]]:
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_inputs: List[Grid] = []
    train_outputs: List[Grid] = []
    test_inputs: List[Grid] = []

    for ex in train:
        inp = _raw(ex.get("input"))
        out = _raw(ex.get("output"))

        if inp is None or out is None:
            return None

        train_inputs.append(inp)
        train_outputs.append(out)

    for ex in test:
        inp = _raw(ex.get("input") if isinstance(ex, dict) else ex)

        if inp is None:
            return None

        test_inputs.append(inp)

    return train_inputs, train_outputs, test_inputs


# ============================================================
# VALIDATION
# ============================================================

def _program_changed_input(train_inputs: List[Grid], preds: List[Grid]) -> bool:
    for inp, pred in zip(train_inputs, preds):
        if _dims(inp) != _dims(pred):
            return True
        if inp != pred:
            return True
    return False


def _validate_program_exact(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    program: Program,
    require_changed: bool = True,
) -> Optional[List[Grid]]:
    preds: List[Grid] = []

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


def _predict_test(test_inputs: List[Grid], program: Program) -> Optional[List[Grid]]:
    preds: List[Grid] = []

    for inp in test_inputs:
        pred = program(inp)

        if pred is None:
            return None

        if not _valid_grid(pred):
            return None

        preds.append(pred)

    return preds


# ============================================================
# SHAPE RULES
# ============================================================

def _shape_rules_from_grids(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
) -> List[Tuple[str, ShapeFn]]:
    in_shapes = [_dims(g) for g in train_inputs]
    out_shapes = [_dims(g) for g in train_outputs]

    rules: List[Tuple[str, ShapeFn]] = []

    # Fixed output shape.
    if len(set(out_shapes)) == 1:
        oh, ow = out_shapes[0]

        def fixed(h: int, w: int, oh=oh, ow=ow) -> Tuple[int, int]:
            return oh, ow

        rules.append(("fixed", fixed))

    # Constant delta.
    deltas = []
    ok = True

    for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes):
        if oh > ih or ow > iw:
            ok = False
            break
        deltas.append((ih - oh, iw - ow))

    if ok and deltas and len(set(deltas)) == 1:
        dh, dw = deltas[0]

        def delta(h: int, w: int, dh=dh, dw=dw) -> Tuple[int, int]:
            return h - dh, w - dw

        rules.append(("delta", delta))

    # Integer compression ratio.
    ratios = []
    ok = True

    for (ih, iw), (oh, ow) in zip(in_shapes, out_shapes):
        if oh <= 0 or ow <= 0:
            ok = False
            break

        if ih % oh != 0 or iw % ow != 0:
            ok = False
            break

        ratios.append((ih // oh, iw // ow))

    if ok and ratios and len(set(ratios)) == 1:
        rh, rw = ratios[0]

        def ratio(h: int, w: int, rh=rh, rw=rw) -> Tuple[int, int]:
            if rh <= 0 or rw <= 0:
                return -1, -1
            return h // rh, w // rw

        rules.append(("ratio", ratio))

    return rules


def _safe_target_shape(g: Grid, shape_fn: ShapeFn) -> Optional[Tuple[int, int]]:
    h, w = _dims(g)

    try:
        oh, ow = shape_fn(h, w)
    except Exception:
        return None

    if oh <= 0 or ow <= 0:
        return None

    if oh > h or ow > w:
        return None

    return int(oh), int(ow)


# Backward-compatible original helper.
def _shape_rules(train):
    grids = _extract_task_grids({"train": train, "test": [{"input": train[0]["input"]}]}) if train else None
    if grids is None:
        return []
    train_inputs, train_outputs, _ = grids
    return _shape_rules_from_grids(train_inputs, train_outputs)


# ============================================================
# ROW / COLUMN INDEX HELPERS
# ============================================================

def _contiguous_indices(n: int, k: int, mode: str) -> Optional[List[int]]:
    if k <= 0 or k > n:
        return None

    if mode == "start":
        s = 0
    elif mode == "end":
        s = n - k
    elif mode == "center":
        s = (n - k) // 2
    else:
        return None

    return list(range(s, s + k))


def _stride_indices(n: int, k: int, offset: int = 0) -> Optional[List[int]]:
    if k <= 0 or k > n:
        return None

    if offset < 0 or offset >= n:
        return None

    if k == 1:
        return [offset] if offset < n else None

    # Standard block stride.
    if n % k == 0:
        step = n // k
    # Endpoint-inclusive stride.
    elif (n - 1) % (k - 1) == 0:
        step = (n - 1) // (k - 1)
    else:
        return None

    idx = [offset + i * step for i in range(k)]

    if len(idx) == k and idx[-1] < n:
        return idx

    return None


def _non_uniform_rows(g: Grid) -> List[int]:
    return [i for i, row in enumerate(g) if len(set(int(x) for x in row)) > 1]


def _non_uniform_cols(g: Grid) -> List[int]:
    h, w = _dims(g)
    return [c for c in range(w) if len(set(int(g[r][c]) for r in range(h))) > 1]


def _non_bg_rows(g: Grid, bg: Optional[int] = None) -> List[int]:
    if bg is None:
        bg = _bg(g)
    return [i for i, row in enumerate(g) if any(int(x) != int(bg) for x in row)]


def _non_bg_cols(g: Grid, bg: Optional[int] = None) -> List[int]:
    if bg is None:
        bg = _bg(g)
    h, w = _dims(g)
    return [c for c in range(w) if any(int(g[r][c]) != int(bg) for r in range(h))]


def _uniform_rows(g: Grid) -> List[int]:
    return [i for i, row in enumerate(g) if len(set(int(x) for x in row)) == 1]


def _uniform_cols(g: Grid) -> List[int]:
    h, w = _dims(g)
    return [c for c in range(w) if len(set(int(g[r][c]) for r in range(h))) == 1]


def _separator_rows(g: Grid, bg: Optional[int] = None) -> List[int]:
    """
    Separator rows are uniform rows.
    If bg is given, includes both bg and non-bg uniform lines.
    """
    return _uniform_rows(g)


def _separator_cols(g: Grid, bg: Optional[int] = None) -> List[int]:
    return _uniform_cols(g)


def _remove_indices(n: int, remove: List[int]) -> List[int]:
    rem = set(remove)
    return [i for i in range(n) if i not in rem]


def _duplicate_consecutive_rows_removed(g: Grid) -> List[int]:
    rows = []
    prev = None

    for i, row in enumerate(g):
        t = tuple(row)
        if t != prev:
            rows.append(i)
        prev = t

    return rows


def _duplicate_consecutive_cols_removed(g: Grid) -> List[int]:
    h, w = _dims(g)
    cols = []
    prev = None

    for c in range(w):
        col = tuple(g[r][c] for r in range(h))
        if col != prev:
            cols.append(c)
        prev = col

    return cols


def _candidate_indices(g: Grid, oh: int, ow: int, bg: Optional[int] = None):
    h, w = _dims(g)
    row_sets: List[Tuple[str, List[int]]] = []
    col_sets: List[Tuple[str, List[int]]] = []

    # Contiguous crops.
    for mode in ("start", "end", "center"):
        ri = _contiguous_indices(h, oh, mode)
        ci = _contiguous_indices(w, ow, mode)

        if ri is not None:
            row_sets.append((f"rows_{mode}", ri))

        if ci is not None:
            col_sets.append((f"cols_{mode}", ci))

    # Strides with small offsets.
    for off in range(min(6, max(h, w))):
        ri = _stride_indices(h, oh, off)
        ci = _stride_indices(w, ow, off)

        if ri is not None:
            row_sets.append((f"rows_stride_{off}", ri))

        if ci is not None:
            col_sets.append((f"cols_stride_{off}", ci))

    # Feature-driven rows/cols.
    row_feature_fns = [
        ("rows_non_uniform", lambda x: _non_uniform_rows(x)),
        ("rows_non_bg", lambda x: _non_bg_rows(x, bg)),
        ("rows_remove_uniform", lambda x: _remove_indices(_dims(x)[0], _uniform_rows(x))),
        ("rows_remove_separators", lambda x: _remove_indices(_dims(x)[0], _separator_rows(x, bg))),
        ("rows_dedupe_consecutive", _duplicate_consecutive_rows_removed),
    ]

    col_feature_fns = [
        ("cols_non_uniform", lambda x: _non_uniform_cols(x)),
        ("cols_non_bg", lambda x: _non_bg_cols(x, bg)),
        ("cols_remove_uniform", lambda x: _remove_indices(_dims(x)[1], _uniform_cols(x))),
        ("cols_remove_separators", lambda x: _remove_indices(_dims(x)[1], _separator_cols(x, bg))),
        ("cols_dedupe_consecutive", _duplicate_consecutive_cols_removed),
    ]

    for name, fn in row_feature_fns:
        try:
            idx = fn(g)
            if len(idx) == oh:
                row_sets.append((name, idx))
        except Exception:
            pass

    for name, fn in col_feature_fns:
        try:
            idx = fn(g)
            if len(idx) == ow:
                col_sets.append((name, idx))
        except Exception:
            pass

    # De-dup while preserving order.
    row_unique = []
    seen = set()

    for n, idx in row_sets:
        t = tuple(idx)
        if t not in seen:
            seen.add(t)
            row_unique.append((n, idx))

    col_unique = []
    seen = set()

    for n, idx in col_sets:
        t = tuple(idx)
        if t not in seen:
            seen.add(t)
            col_unique.append((n, idx))

    return row_unique, col_unique


# ============================================================
# CROP PROGRAMS
# ============================================================

def _crop_content(g: Grid, bg: int = 0) -> Optional[Grid]:
    h, w = _dims(g)
    cells = []

    for r in range(h):
        for c in range(w):
            if int(g[r][c]) != int(bg):
                cells.append((r, c))

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]

    r1, r2 = min(rs), max(rs)
    c1, c2 = min(cs), max(cs)

    return [row[c1:c2 + 1] for row in g[r1:r2 + 1]]


def _crop_margin(
    g: Grid,
    top: int = 0,
    bottom: int = 0,
    left: int = 0,
    right: int = 0,
) -> Optional[Grid]:
    h, w = _dims(g)

    r1 = top
    r2 = h - bottom
    c1 = left
    c2 = w - right

    if r1 < 0 or c1 < 0:
        return None

    if r2 <= r1 or c2 <= c1:
        return None

    return [row[c1:c2] for row in g[r1:r2]]


def _generate_crop_programs(bg_candidates: List[int]) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        def _make_content(bg=bg) -> Program:
            def _program(g: Grid) -> Optional[Grid]:
                return _crop_content(g, bg)
            return _program

        programs.append((
            f"compression_crop_content_bg{bg}",
            _make_content(),
            90,
            {"bg": bg},
        ))

    for top in range(0, 4):
        for bottom in range(0, 4):
            for left in range(0, 4):
                for right in range(0, 4):
                    if top == bottom == left == right == 0:
                        continue

                    def _make_margin(top=top, bottom=bottom, left=left, right=right) -> Program:
                        def _program(g: Grid) -> Optional[Grid]:
                            return _crop_margin(g, top, bottom, left, right)
                        return _program

                    programs.append((
                        f"compression_crop_margin_t{top}_b{bottom}_l{left}_r{right}",
                        _make_margin(),
                        70,
                        {"margins": [top, bottom, left, right]},
                    ))

    return programs


# ============================================================
# ROW/COL SELECTION PROGRAMS
# ============================================================

def _generate_row_col_selection_programs(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    shape_rules = _shape_rules_from_grids(train_inputs, train_outputs)

    if not shape_rules:
        return programs

    first_in = train_inputs[0]
    first_out = train_outputs[0]

    for bg in bg_candidates:
        for rule_name, shape_fn in shape_rules:
            target = _safe_target_shape(first_in, shape_fn)

            if target is None:
                continue

            oh, ow = target
            row_sets, col_sets = _candidate_indices(first_in, oh, ow, bg=bg)

            for rn, rows in row_sets:
                for cn, cols in col_sets:
                    pred = _take(first_in, rows, cols)

                    if pred != first_out:
                        continue

                    def _make(
                        shape_fn=shape_fn,
                        rn=rn,
                        cn=cn,
                        bg=bg,
                    ) -> Program:
                        def _program(g: Grid) -> Optional[Grid]:
                            target = _safe_target_shape(g, shape_fn)

                            if target is None:
                                return None

                            oh, ow = target
                            row_sets, col_sets = _candidate_indices(g, oh, ow, bg=bg)
                            row_map = dict(row_sets)
                            col_map = dict(col_sets)

                            if rn not in row_map or cn not in col_map:
                                return None

                            return _take(g, row_map[rn], col_map[cn])

                        return _program

                    programs.append((
                        f"compression_rowcol_{rule_name}_{rn}_{cn}_bg{bg}",
                        _make(),
                        100,
                        {
                            "shape_rule": rule_name,
                            "row_rule": rn,
                            "col_rule": cn,
                            "bg": bg,
                        },
                    ))

    return programs


# ============================================================
# BLOCK DOWNSAMPLE / POOLING
# ============================================================

def _block_values(g: Grid, r0: int, r1: int, c0: int, c1: int) -> List[int]:
    vals = []

    for r in range(r0, r1):
        for c in range(c0, c1):
            vals.append(int(g[r][c]))

    return vals


def _aggregate_block(vals: List[int], mode: str, bg: int = 0, block: Optional[Grid] = None) -> Optional[int]:
    if not vals:
        return None

    if mode == "top_left":
        return vals[0]

    if mode == "bottom_right":
        return vals[-1]

    if mode == "center":
        return vals[len(vals) // 2]

    if mode == "majority":
        return Counter(vals).most_common(1)[0][0]

    if mode == "minority":
        return sorted(Counter(vals).items(), key=lambda kv: (kv[1], kv[0]))[0][0]

    if mode == "non_bg_majority":
        nb = [v for v in vals if int(v) != int(bg)]
        if not nb:
            return int(bg)
        return Counter(nb).most_common(1)[0][0]

    if mode == "unique_non_bg":
        nb = [v for v in vals if int(v) != int(bg)]
        uniq = sorted(set(nb))
        if len(uniq) == 1:
            return uniq[0]
        return None

    if mode == "min":
        return min(vals)

    if mode == "max":
        return max(vals)

    return None


def _downsample_blocks(
    g: Grid,
    oh: int,
    ow: int,
    mode: str,
    bg: int = 0,
) -> Optional[Grid]:
    h, w = _dims(g)

    if oh <= 0 or ow <= 0:
        return None

    if h % oh != 0 or w % ow != 0:
        return None

    br = h // oh
    bc = w // ow

    if br <= 0 or bc <= 0:
        return None

    out = _make_canvas(oh, ow, 0)

    for rr in range(oh):
        for cc in range(ow):
            r0 = rr * br
            r1 = (rr + 1) * br
            c0 = cc * bc
            c1 = (cc + 1) * bc
            vals = _block_values(g, r0, r1, c0, c1)
            v = _aggregate_block(vals, mode, bg)

            if v is None:
                return None

            out[rr][cc] = int(v)

    return out


def _generate_downsample_programs(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    shape_rules = _shape_rules_from_grids(train_inputs, train_outputs)

    if not shape_rules:
        return programs

    modes = [
        "top_left",
        "bottom_right",
        "center",
        "majority",
        "minority",
        "non_bg_majority",
        "unique_non_bg",
        "min",
        "max",
    ]

    for bg in bg_candidates:
        for rule_name, shape_fn in shape_rules:
            for mode in modes:

                def _make(shape_fn=shape_fn, mode=mode, bg=bg) -> Program:
                    def _program(g: Grid) -> Optional[Grid]:
                        target = _safe_target_shape(g, shape_fn)

                        if target is None:
                            return None

                        oh, ow = target
                        return _downsample_blocks(g, oh, ow, mode, bg)

                    return _program

                priority = 95 if mode in ("majority", "non_bg_majority", "top_left") else 80

                programs.append((
                    f"compression_downsample_{rule_name}_{mode}_bg{bg}",
                    _make(),
                    priority,
                    {"shape_rule": rule_name, "pool": mode, "bg": bg},
                ))

    return programs


# ============================================================
# SEPARATED GRID / TABLE COMPRESSION
# ============================================================

def _full_color_rows(g: Grid, color: int) -> List[int]:
    return [i for i, row in enumerate(g) if all(int(x) == int(color) for x in row)]


def _full_color_cols(g: Grid, color: int) -> List[int]:
    h, w = _dims(g)
    return [c for c in range(w) if all(int(g[r][c]) == int(color) for r in range(h))]


def _segments_between_separators(n: int, separators: List[int]) -> List[Tuple[int, int]]:
    seps = sorted(set(s for s in separators if 0 <= s < n))
    bounds = [-1] + seps + [n]
    segs = []

    for a, b in zip(bounds, bounds[1:]):
        start = a + 1
        end = b

        if start < end:
            segs.append((start, end))

    return segs


def _compress_separated_grid(
    g: Grid,
    sep_color: int,
    mode: str,
    bg: int = 0,
) -> Optional[Grid]:
    h, w = _dims(g)
    sep_rows = _full_color_rows(g, sep_color)
    sep_cols = _full_color_cols(g, sep_color)

    if not sep_rows and not sep_cols:
        return None

    row_segments = _segments_between_separators(h, sep_rows)
    col_segments = _segments_between_separators(w, sep_cols)

    if not row_segments or not col_segments:
        return None

    out = _make_canvas(len(row_segments), len(col_segments), 0)

    for i, (r0, r1) in enumerate(row_segments):
        for j, (c0, c1) in enumerate(col_segments):
            vals = _block_values(g, r0, r1, c0, c1)
            vals = [v for v in vals if int(v) != int(sep_color)]

            if not vals:
                v = int(bg)
            else:
                v = _aggregate_block(vals, mode, bg)

            if v is None:
                return None

            out[i][j] = int(v)

    return out


def _generate_separated_grid_programs(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    all_colors = set()
    for g in train_inputs + train_outputs:
        all_colors |= _colors(g)

    modes = [
        "majority",
        "non_bg_majority",
        "unique_non_bg",
        "top_left",
        "center",
        "bottom_right",
        "min",
        "max",
    ]

    for bg in bg_candidates:
        for sep_color in sorted(all_colors):
            for mode in modes:

                def _make(sep_color=sep_color, mode=mode, bg=bg) -> Program:
                    def _program(g: Grid) -> Optional[Grid]:
                        return _compress_separated_grid(g, sep_color, mode, bg)
                    return _program

                programs.append((
                    f"compression_separated_grid_sep{sep_color}_{mode}_bg{bg}",
                    _make(),
                    88,
                    {"separator_color": sep_color, "pool": mode, "bg": bg},
                ))

    return programs


# ============================================================
# DUPLICATE ROW/COL COMPRESSION
# ============================================================

def _remove_duplicate_consecutive_rows_grid(g: Grid) -> Optional[Grid]:
    rows = _duplicate_consecutive_rows_removed(g)
    h, w = _dims(g)
    return _take(g, rows, list(range(w)))


def _remove_duplicate_consecutive_cols_grid(g: Grid) -> Optional[Grid]:
    cols = _duplicate_consecutive_cols_removed(g)
    h, w = _dims(g)
    return _take(g, list(range(h)), cols)


def _remove_duplicate_consecutive_rows_cols_grid(g: Grid) -> Optional[Grid]:
    tmp = _remove_duplicate_consecutive_rows_grid(g)
    if tmp is None:
        return None
    return _remove_duplicate_consecutive_cols_grid(tmp)


def _generate_dedupe_programs() -> List[NamedProgram]:
    return [
        (
            "compression_dedupe_consecutive_rows",
            _remove_duplicate_consecutive_rows_grid,
            75,
            {"dedupe": "rows"},
        ),
        (
            "compression_dedupe_consecutive_cols",
            _remove_duplicate_consecutive_cols_grid,
            75,
            {"dedupe": "cols"},
        ),
        (
            "compression_dedupe_consecutive_rows_cols",
            _remove_duplicate_consecutive_rows_cols_grid,
            80,
            {"dedupe": "rows_cols"},
        ),
    ]


# ============================================================
# MAIN PROGRAM GENERATION
# ============================================================

def _generate_programs(
    train_inputs: List[Grid],
    train_outputs: List[Grid],
    test_inputs: List[Grid],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []
    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)

    # 1. Direct crop/frame removal.
    programs.extend(_generate_crop_programs(bg_candidates))

    # 2. Row/column deterministic selectors.
    programs.extend(_generate_row_col_selection_programs(train_inputs, train_outputs, bg_candidates))

    # 3. Downsample/block pooling.
    programs.extend(_generate_downsample_programs(train_inputs, train_outputs, bg_candidates))

    # 4. Grids with separator lines.
    programs.extend(_generate_separated_grid_programs(train_inputs, train_outputs, bg_candidates))

    # 5. Remove duplicated consecutive rows/cols.
    programs.extend(_generate_dedupe_programs())

    return programs


# ============================================================
# MAIN SOLVERS
# ============================================================

def solve_compression_by_shape_with_metadata(task: dict) -> Optional[Dict[str, Any]]:
    grids = _extract_task_grids(task)

    if grids is None:
        return None

    train_inputs, train_outputs, test_inputs = grids

    # This solver is intended for compression / same-or-smaller outputs.
    # Same size allowed for dedupe/separator edge cases, but no expansion.
    for inp, out in zip(train_inputs, train_outputs):
        ih, iw = _dims(inp)
        oh, ow = _dims(out)

        if oh > ih or ow > iw:
            return None

    programs = _generate_programs(train_inputs, train_outputs, test_inputs)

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

    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "engine_mode": name,
        "solver_mode": name,
        "train_score": 1.0,
        **meta,
    }


def solve_compression_by_shape_task(task: dict) -> Optional[List[Grid]]:
    """
    Primary compatibility API.

    Returns only test predictions because the original solver returned List[Grid].
    """
    result = solve_compression_by_shape_with_metadata(task)

    if result is None:
        return None

    return result.get("test_predictions")


# ============================================================
# COMPATIBILITY ALIASES
# ============================================================

def solve_compression_shape_task(task: dict) -> Optional[List[Grid]]:
    return solve_compression_by_shape_task(task)


def solve_compression_task(task: dict) -> Optional[List[Grid]]:
    return solve_compression_by_shape_task(task)


def solve_compression(task: dict) -> Optional[List[Grid]]:
    return solve_compression_by_shape_task(task)


def solve(task: dict) -> Optional[List[Grid]]:
    return solve_compression_by_shape_task(task)


def analyze_compression_shape(task: dict) -> Optional[Dict[str, Any]]:
    return solve_compression_by_shape_with_metadata(task)


__all__ = [
    "solve_compression_by_shape_task",
    "solve_compression_by_shape_with_metadata",
    "solve_compression_shape_task",
    "solve_compression_task",
    "solve_compression",
    "analyze_compression_shape",
    "solve",
]