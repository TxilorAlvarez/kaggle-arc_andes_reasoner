"""
color_rules.py — ANDES REASONER Color Rulers Pro

Motor de reglas de color para ARC.

Objetivo:
- Aprender reglas de color desde train.
- Validar exacto antes de responder.
- Mantener compatibilidad con el sistema existente.

Cubre:
- color mapping exacto global
- color permutation / recolor
- collapse mappings
- transform + color mapping
- crop content + color mapping
- margin/frame crop + color mapping
- foreground/background mask rules
- reglas por frecuencia de color
- selección de color a output 1x1
- background no-cero
- aliases para registry/scheduler

API principal:
    solve_by_color_mapping(task)
    solve_color_permutation_task(task)
    solve_color_rulers_task(task)
    solve(task)

Retorno:
{
    "train_predictions": [...],
    "test_predictions": [...],
    "engine_mode": "...",
    "solver_mode": "...",
    "mapping": {...},
    "train_score": 1.0,
}
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any, Tuple, Callable
from collections import Counter, defaultdict
from itertools import permutations

try:
    from src.io import Grid
except Exception:
    Grid = None

try:
    from src.grid_ops import grid_to_list
except Exception:
    grid_to_list = None


RawGrid = List[List[int]]
Program = Callable[[RawGrid], Optional[RawGrid]]
NamedProgram = Tuple[str, Program, Dict[str, Any], int]


# ============================================================
# NORMALIZATION
# ============================================================

def _to_grid(grid: Any) -> Optional[RawGrid]:
    if grid is None:
        return None

    if hasattr(grid, "grid"):
        grid = grid.grid

    if hasattr(grid, "tolist"):
        try:
            grid = grid.tolist()
        except Exception:
            pass

    if grid_to_list is not None:
        try:
            grid = grid_to_list(grid)
        except Exception:
            pass

    if not isinstance(grid, list) or not grid:
        return None

    out: RawGrid = []

    for row in grid:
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


def _valid_grid(grid: Any) -> bool:
    g = _to_grid(grid)
    return (
        isinstance(g, list)
        and len(g) > 0
        and isinstance(g[0], list)
        and len(g[0]) > 0
        and all(isinstance(row, list) and len(row) == len(g[0]) for row in g)
    )


def _dims(grid: RawGrid) -> Tuple[int, int]:
    return len(grid), len(grid[0]) if grid and grid[0] else 0


def _clone(grid: RawGrid) -> RawGrid:
    return [row[:] for row in grid]


def _make_canvas(h: int, w: int, fill: int = 0) -> RawGrid:
    return [[int(fill) for _ in range(w)] for _ in range(h)]


def _colors(grid: RawGrid) -> set:
    return set(int(v) for row in grid for v in row)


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


def _extract_task_grids(task: dict) -> Optional[Tuple[List[RawGrid], List[RawGrid], List[RawGrid]]]:
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    train_inputs: List[RawGrid] = []
    train_outputs: List[RawGrid] = []
    test_inputs: List[RawGrid] = []

    for ex in train:
        inp = _to_grid(ex.get("input"))
        out = _to_grid(ex.get("output"))

        if inp is None or out is None:
            return None

        train_inputs.append(inp)
        train_outputs.append(out)

    for ex in test:
        if isinstance(ex, dict):
            inp = _to_grid(ex.get("input"))
        else:
            inp = _to_grid(ex)

        if inp is None:
            return None

        test_inputs.append(inp)

    return train_inputs, train_outputs, test_inputs


# ============================================================
# BASIC TRANSFORMS
# ============================================================

def _identity(g: RawGrid) -> RawGrid:
    return _clone(g)


def _mirror_h(g: RawGrid) -> RawGrid:
    return [row[::-1] for row in g]


def _mirror_v(g: RawGrid) -> RawGrid:
    return g[::-1]


def _rot90(g: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*g[::-1])]


def _rot180(g: RawGrid) -> RawGrid:
    return [row[::-1] for row in g[::-1]]


def _rot270(g: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*g)][::-1]


def _transpose(g: RawGrid) -> RawGrid:
    return [list(row) for row in zip(*g)]


def _anti_transpose(g: RawGrid) -> RawGrid:
    return _rot180(_transpose(g))


def _basic_transforms() -> List[Tuple[str, Callable[[RawGrid], RawGrid]]]:
    return [
        ("identity", _identity),
        ("mirror_h", _mirror_h),
        ("mirror_v", _mirror_v),
        ("rot90", _rot90),
        ("rot180", _rot180),
        ("rot270", _rot270),
        ("transpose", _transpose),
        ("anti_transpose", _anti_transpose),
    ]


# ============================================================
# CROP HELPERS
# ============================================================

def _crop_content(grid: RawGrid, bg: int = 0) -> Optional[RawGrid]:
    h, w = _dims(grid)
    cells = []

    for r in range(h):
        for c in range(w):
            if int(grid[r][c]) != int(bg):
                cells.append((r, c))

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]

    r1, r2 = min(rs), max(rs)
    c1, c2 = min(cs), max(cs)

    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def _crop_margin(
    grid: RawGrid,
    top: int = 0,
    bottom: int = 0,
    left: int = 0,
    right: int = 0,
) -> Optional[RawGrid]:
    h, w = _dims(grid)

    r1 = top
    r2 = h - bottom
    c1 = left
    c2 = w - right

    if r1 < 0 or c1 < 0:
        return None

    if r2 <= r1 or c2 <= c1:
        return None

    return [row[c1:c2] for row in grid[r1:r2]]


# ============================================================
# COLOR MAP CORE
# ============================================================

def _same_shape(a: RawGrid, b: RawGrid) -> bool:
    return _dims(a) == _dims(b)


def _is_identity_mapping(mapping: Dict[int, int]) -> bool:
    return bool(mapping) and all(int(k) == int(v) for k, v in mapping.items())


def _is_trivial_mapping(mapping: Dict[int, int]) -> bool:
    if not mapping:
        return True

    if _is_identity_mapping(mapping):
        return True

    if len(mapping) == 1:
        k = next(iter(mapping.keys()))
        v = next(iter(mapping.values()))
        if int(k) == int(v):
            return True

    return False


def _infer_map_from_grids(src: RawGrid, dst: RawGrid) -> Optional[Dict[int, int]]:
    if not _same_shape(src, dst):
        return None

    h, w = _dims(src)
    mapping: Dict[int, int] = {}

    for r in range(h):
        for c in range(w):
            iv = int(src[r][c])
            ov = int(dst[r][c])

            if iv in mapping and mapping[iv] != ov:
                return None

            mapping[iv] = ov

    return mapping


def _infer_global_map_from_sources(
    sources: List[RawGrid],
    targets: List[RawGrid],
    allow_identity: bool = False,
) -> Optional[Dict[int, int]]:
    if len(sources) != len(targets):
        return None

    mapping: Dict[int, int] = {}

    for src, dst in zip(sources, targets):
        local = _infer_map_from_grids(src, dst)

        if local is None:
            return None

        for k, v in local.items():
            k = int(k)
            v = int(v)

            if k in mapping and mapping[k] != v:
                return None

            mapping[k] = v

    if not allow_identity and _is_trivial_mapping(mapping):
        return None

    return mapping


def _apply_mapping(grid: RawGrid, mapping: Dict[int, int], unknown_identity: bool = True) -> RawGrid:
    out: RawGrid = []

    for row in grid:
        new_row = []
        for v in row:
            iv = int(v)
            if iv in mapping:
                new_row.append(int(mapping[iv]))
            elif unknown_identity:
                new_row.append(iv)
            else:
                new_row.append(0)
        out.append(new_row)

    return out


def _mapping_to_meta(mapping: Dict[int, int]) -> Dict[int, int]:
    return {int(k): int(v) for k, v in mapping.items()}


# ============================================================
# BACKWARD-COMPATIBLE PUBLIC HELPERS
# ============================================================

def infer_color_mapping(train_examples: List[dict]) -> Optional[dict]:
    """
    Original API.

    Aprende mapping exacto global input_color -> output_color.
    Requiere mismo shape en todos los train pairs.
    """
    if not train_examples:
        return None

    sources: List[RawGrid] = []
    targets: List[RawGrid] = []

    for ex in train_examples:
        inp = _to_grid(ex.get("input"))
        out = _to_grid(ex.get("output"))

        if inp is None or out is None:
            return None

        if not _same_shape(inp, out):
            return None

        sources.append(inp)
        targets.append(out)

    mapping = _infer_global_map_from_sources(sources, targets, allow_identity=False)

    return mapping if mapping else None


def apply_color_mapping_grid(grid: Any, mapping: dict) -> List[List[int]]:
    """
    Original API.

    Aplica mapping a una grilla. Colores desconocidos quedan iguales.
    """
    g = _to_grid(grid)

    if g is None:
        return [[0]]

    clean_mapping = {int(k): int(v) for k, v in mapping.items()}
    return _apply_mapping(g, clean_mapping, unknown_identity=True)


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
    mapping: Any = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "engine_mode": engine_mode,
        "solver_mode": engine_mode,
        "train_score": 1.0,
    }

    if mapping is not None:
        result["mapping"] = mapping

    if extra:
        result.update(extra)

    return result


# ============================================================
# PROGRAM GENERATORS: EXACT MAPPING
# ============================================================

def _generate_exact_mapping_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    mapping = _infer_global_map_from_sources(
        train_inputs,
        train_outputs,
        allow_identity=False,
    )

    if mapping is None:
        return programs

    def _program(grid: RawGrid, mapping=mapping) -> Optional[RawGrid]:
        return _apply_mapping(grid, mapping, unknown_identity=True)

    programs.append((
        "color_mapping_exact",
        _program,
        {"mapping": _mapping_to_meta(mapping)},
        120,
    ))

    return programs


def _generate_transform_mapping_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for tname, tf in _basic_transforms():
        sources: List[RawGrid] = []
        valid = True

        for inp in train_inputs:
            try:
                sources.append(tf(inp))
            except Exception:
                valid = False
                break

        if not valid:
            continue

        mapping = _infer_global_map_from_sources(
            sources,
            train_outputs,
            allow_identity=(tname != "identity"),
        )

        if mapping is None:
            continue

        def _make(tf=tf, mapping=mapping) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                try:
                    src = tf(grid)
                    return _apply_mapping(src, mapping, unknown_identity=True)
                except Exception:
                    return None
            return _program

        priority = 110 if tname == "identity" else 95

        programs.append((
            f"color_transform_mapping_{tname}",
            _make(),
            {"mapping": _mapping_to_meta(mapping), "transform": tname},
            priority,
        ))

    return programs


# ============================================================
# PROGRAM GENERATORS: CROP + MAPPING
# ============================================================

def _generate_crop_content_mapping_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        for tname, tf in _basic_transforms():
            sources: List[RawGrid] = []
            valid = True

            for inp in train_inputs:
                crop = _crop_content(inp, bg)

                if crop is None:
                    valid = False
                    break

                try:
                    sources.append(tf(crop))
                except Exception:
                    valid = False
                    break

            if not valid:
                continue

            mapping = _infer_global_map_from_sources(
                sources,
                train_outputs,
                allow_identity=True,
            )

            if mapping is None:
                continue

            def _make(bg=bg, tf=tf, mapping=mapping) -> Program:
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    crop = _crop_content(grid, bg)

                    if crop is None:
                        return None

                    try:
                        src = tf(crop)
                        return _apply_mapping(src, mapping, unknown_identity=True)
                    except Exception:
                        return None

                return _program

            programs.append((
                f"color_crop_content_mapping_{tname}_bg{bg}",
                _make(),
                {"mapping": _mapping_to_meta(mapping), "transform": tname, "bg": bg},
                85,
            ))

    return programs


def _generate_margin_crop_mapping_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    margin_values = [0, 1, 2, 3]

    for top in margin_values:
        for bottom in margin_values:
            for left in margin_values:
                for right in margin_values:
                    if top == bottom == left == right == 0:
                        continue

                    sources: List[RawGrid] = []
                    valid = True

                    for inp in train_inputs:
                        crop = _crop_margin(inp, top, bottom, left, right)

                        if crop is None:
                            valid = False
                            break

                        sources.append(crop)

                    if not valid:
                        continue

                    mapping = _infer_global_map_from_sources(
                        sources,
                        train_outputs,
                        allow_identity=True,
                    )

                    if mapping is None:
                        continue

                    def _make(top=top, bottom=bottom, left=left, right=right, mapping=mapping) -> Program:
                        def _program(grid: RawGrid) -> Optional[RawGrid]:
                            crop = _crop_margin(grid, top, bottom, left, right)

                            if crop is None:
                                return None

                            return _apply_mapping(crop, mapping, unknown_identity=True)

                        return _program

                    programs.append((
                        f"color_margin_crop_mapping_t{top}_b{bottom}_l{left}_r{right}",
                        _make(),
                        {
                            "mapping": _mapping_to_meta(mapping),
                            "margins": [top, bottom, left, right],
                        },
                        70,
                    ))

    return programs


# ============================================================
# PROGRAM GENERATORS: PERMUTATION / COLLAPSE
# ============================================================

def _learn_permutation_map(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    max_palette: int = 7,
) -> Optional[Dict[int, int]]:
    if not all(_same_shape(inp, out) for inp, out in zip(train_inputs, train_outputs)):
        return None

    input_colors = set()
    output_colors = set()

    for inp, out in zip(train_inputs, train_outputs):
        input_colors |= _colors(inp)
        output_colors |= _colors(out)

    if not input_colors or not output_colors:
        return None

    if len(input_colors) != len(output_colors):
        return None

    if len(input_colors) > max_palette:
        return None

    in_list = sorted(input_colors)
    out_list = sorted(output_colors)

    best_mapping = None
    best_hits = -1

    for perm in permutations(out_list):
        mapping = {int(i): int(o) for i, o in zip(in_list, perm)}

        if _is_trivial_mapping(mapping):
            continue

        hits = 0
        total = 0

        for inp, out in zip(train_inputs, train_outputs):
            pred = _apply_mapping(inp, mapping, unknown_identity=True)
            h, w = _dims(out)
            for r in range(h):
                for c in range(w):
                    total += 1
                    if pred[r][c] == out[r][c]:
                        hits += 1

        if hits > best_hits:
            best_hits = hits
            best_mapping = mapping

        if total > 0 and hits == total:
            break

    return best_mapping


def _generate_permutation_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    mapping = _learn_permutation_map(train_inputs, train_outputs)

    if mapping is None or _is_trivial_mapping(mapping):
        return programs

    def _program(grid: RawGrid, mapping=mapping) -> Optional[RawGrid]:
        return _apply_mapping(grid, mapping, unknown_identity=True)

    programs.append((
        "color_permutation",
        _program,
        {"mapping": _mapping_to_meta(mapping)},
        100,
    ))

    return programs


def _learn_majority_map(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    min_confidence: float = 0.95,
) -> Optional[Dict[int, int]]:
    if not all(_same_shape(inp, out) for inp, out in zip(train_inputs, train_outputs)):
        return None

    counts: Dict[int, Counter] = defaultdict(Counter)

    for inp, out in zip(train_inputs, train_outputs):
        h, w = _dims(inp)
        for r in range(h):
            for c in range(w):
                counts[int(inp[r][c])][int(out[r][c])] += 1

    mapping: Dict[int, int] = {}

    for k, cnt in counts.items():
        total = sum(cnt.values())
        if total <= 0:
            continue

        v, n = cnt.most_common(1)[0]
        if n / total >= min_confidence:
            mapping[int(k)] = int(v)

    if _is_trivial_mapping(mapping):
        return None

    return mapping


def _generate_collapse_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    mapping = _learn_majority_map(train_inputs, train_outputs, min_confidence=0.95)

    if mapping is None:
        return programs

    in_colors = set()
    out_colors = set()

    for inp, out in zip(train_inputs, train_outputs):
        in_colors |= _colors(inp)
        out_colors |= _colors(out)

    if len(out_colors) > len(in_colors):
        return programs

    def _program(grid: RawGrid, mapping=mapping) -> Optional[RawGrid]:
        return _apply_mapping(grid, mapping, unknown_identity=True)

    programs.append((
        "color_collapse_mapping",
        _program,
        {"mapping": _mapping_to_meta(mapping)},
        90,
    ))

    return programs


# ============================================================
# PROGRAM GENERATORS: MASK / FG-BG
# ============================================================

def _generate_fg_bg_mask_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        if not all(_same_shape(inp, out) for inp, out in zip(train_inputs, train_outputs)):
            continue

        bg_out: Optional[int] = None
        fg_out: Optional[int] = None
        valid = True

        for inp, out in zip(train_inputs, train_outputs):
            h, w = _dims(inp)

            for r in range(h):
                for c in range(w):
                    iv = int(inp[r][c])
                    ov = int(out[r][c])

                    if iv == int(bg):
                        if bg_out is None:
                            bg_out = ov
                        elif bg_out != ov:
                            valid = False
                            break
                    else:
                        if fg_out is None:
                            fg_out = ov
                        elif fg_out != ov:
                            valid = False
                            break

                if not valid:
                    break

            if not valid:
                break

        if not valid or bg_out is None or fg_out is None:
            continue

        if bg_out == bg and fg_out is None:
            continue

        def _make(bg=bg, bg_out=bg_out, fg_out=fg_out) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                h, w = _dims(grid)
                out = _make_canvas(h, w, int(bg_out))

                for r in range(h):
                    for c in range(w):
                        if int(grid[r][c]) != int(bg):
                            out[r][c] = int(fg_out)

                return out

            return _program

        programs.append((
            f"color_fg_bg_mask_bg{bg}_fg{fg_out}_outbg{bg_out}",
            _make(),
            {"bg": bg, "bg_out": bg_out, "fg_out": fg_out},
            80,
        ))

    return programs


def _generate_crop_fg_bg_mask_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    for bg in bg_candidates:
        bg_out: Optional[int] = None
        fg_out: Optional[int] = None
        valid = True

        for inp, out in zip(train_inputs, train_outputs):
            crop = _crop_content(inp, bg)

            if crop is None or not _same_shape(crop, out):
                valid = False
                break

            h, w = _dims(crop)

            for r in range(h):
                for c in range(w):
                    iv = int(crop[r][c])
                    ov = int(out[r][c])

                    if iv == int(bg):
                        if bg_out is None:
                            bg_out = ov
                        elif bg_out != ov:
                            valid = False
                            break
                    else:
                        if fg_out is None:
                            fg_out = ov
                        elif fg_out != ov:
                            valid = False
                            break

                if not valid:
                    break

            if not valid:
                break

        if not valid or bg_out is None or fg_out is None:
            continue

        def _make(bg=bg, bg_out=bg_out, fg_out=fg_out) -> Program:
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                crop = _crop_content(grid, bg)

                if crop is None:
                    return None

                h, w = _dims(crop)
                out = _make_canvas(h, w, int(bg_out))

                for r in range(h):
                    for c in range(w):
                        if int(crop[r][c]) != int(bg):
                            out[r][c] = int(fg_out)

                return out

            return _program

        programs.append((
            f"color_crop_fg_bg_mask_bg{bg}_fg{fg_out}_outbg{bg_out}",
            _make(),
            {"bg": bg, "bg_out": bg_out, "fg_out": fg_out},
            75,
        ))

    return programs


# ============================================================
# PROGRAM GENERATORS: FREQUENCY ROLE RULES
# ============================================================

RoleKey = Tuple[str, int]


def _color_counts(grid: RawGrid) -> Counter:
    cnt = Counter()

    for row in grid:
        for v in row:
            cnt[int(v)] += 1

    return cnt


def _roles_for_colors(grid: RawGrid, mode: str, bg: int = 0) -> Optional[Dict[int, RoleKey]]:
    counts = _color_counts(grid)

    if not counts:
        return None

    roles: Dict[int, RoleKey] = {}

    if mode == "freq_desc":
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for idx, (color, _) in enumerate(ordered):
            roles[int(color)] = ("freq_desc", idx)
        return roles

    if mode == "freq_asc":
        ordered = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
        for idx, (color, _) in enumerate(ordered):
            roles[int(color)] = ("freq_asc", idx)
        return roles

    if mode == "bg_fg":
        for color in counts:
            roles[int(color)] = ("bg_fg", 0 if int(color) == int(bg) else 1)
        return roles

    if mode == "bg_then_freq_desc":
        roles[int(bg)] = ("bg", 0)
        non_bg = [(c, n) for c, n in counts.items() if int(c) != int(bg)]
        ordered = sorted(non_bg, key=lambda kv: (-kv[1], kv[0]))
        for idx, (color, _) in enumerate(ordered):
            roles[int(color)] = ("nonbg_freq_desc", idx)
        return roles

    if mode == "bg_then_freq_asc":
        roles[int(bg)] = ("bg", 0)
        non_bg = [(c, n) for c, n in counts.items() if int(c) != int(bg)]
        ordered = sorted(non_bg, key=lambda kv: (kv[1], kv[0]))
        for idx, (color, _) in enumerate(ordered):
            roles[int(color)] = ("nonbg_freq_asc", idx)
        return roles

    return None


def _learn_role_mapping(
    sources: List[RawGrid],
    targets: List[RawGrid],
    mode: str,
    bg: int,
) -> Optional[Dict[RoleKey, int]]:
    if len(sources) != len(targets):
        return None

    role_mapping: Dict[RoleKey, int] = {}

    for src, dst in zip(sources, targets):
        if not _same_shape(src, dst):
            return None

        roles = _roles_for_colors(src, mode, bg)

        if roles is None:
            return None

        h, w = _dims(src)

        for r in range(h):
            for c in range(w):
                sv = int(src[r][c])
                ov = int(dst[r][c])
                key = roles.get(sv)

                if key is None:
                    return None

                if key in role_mapping and role_mapping[key] != ov:
                    return None

                role_mapping[key] = ov

    return role_mapping if role_mapping else None


def _apply_role_mapping(
    grid: RawGrid,
    role_mapping: Dict[RoleKey, int],
    mode: str,
    bg: int,
) -> Optional[RawGrid]:
    roles = _roles_for_colors(grid, mode, bg)

    if roles is None:
        return None

    h, w = _dims(grid)
    out = _clone(grid)

    for r in range(h):
        for c in range(w):
            sv = int(grid[r][c])
            key = roles.get(sv)

            if key is None:
                return None

            if key in role_mapping:
                out[r][c] = int(role_mapping[key])
            else:
                out[r][c] = sv

    return out


def _role_mapping_meta(role_mapping: Dict[RoleKey, int]) -> Dict[str, int]:
    return {f"{k[0]}:{k[1]}": int(v) for k, v in role_mapping.items()}


def _generate_role_mapping_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    modes = [
        "freq_desc",
        "freq_asc",
        "bg_fg",
        "bg_then_freq_desc",
        "bg_then_freq_asc",
    ]

    for bg in bg_candidates:
        for tname, tf in _basic_transforms():
            sources = []
            valid = True

            for inp in train_inputs:
                try:
                    sources.append(tf(inp))
                except Exception:
                    valid = False
                    break

            if not valid:
                continue

            for mode in modes:
                role_mapping = _learn_role_mapping(sources, train_outputs, mode, bg)

                if role_mapping is None:
                    continue

                def _make(tf=tf, role_mapping=role_mapping, mode=mode, bg=bg) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        try:
                            src = tf(grid)
                        except Exception:
                            return None

                        return _apply_role_mapping(src, role_mapping, mode, bg)

                    return _program

                programs.append((
                    f"color_role_mapping_{mode}_{tname}_bg{bg}",
                    _make(),
                    {
                        "role_mapping": _role_mapping_meta(role_mapping),
                        "role_mode": mode,
                        "transform": tname,
                        "bg": bg,
                    },
                    65,
                ))

    return programs


# ============================================================
# PROGRAM GENERATORS: 1x1 COLOR SELECTION
# ============================================================

def _select_color(grid: RawGrid, selector: str, bg: int = 0) -> Optional[int]:
    counts = _color_counts(grid)

    if not counts:
        return None

    if selector == "background":
        return _detect_background(grid)

    if selector == "most_frequent":
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    if selector == "least_frequent":
        return sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[0][0]

    non_bg = [(c, n) for c, n in counts.items() if int(c) != int(bg)]

    if selector == "most_frequent_non_bg":
        if not non_bg:
            return None
        return sorted(non_bg, key=lambda kv: (-kv[1], kv[0]))[0][0]

    if selector == "least_frequent_non_bg":
        if not non_bg:
            return None
        return sorted(non_bg, key=lambda kv: (kv[1], kv[0]))[0][0]

    if selector == "unique_color":
        uniq = [c for c, n in counts.items() if n == 1]
        return int(uniq[0]) if len(uniq) == 1 else None

    if selector == "unique_non_bg_color":
        uniq = [c for c, n in non_bg if n == 1]
        return int(uniq[0]) if len(uniq) == 1 else None

    return None


def _generate_1x1_color_selection_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg_candidates: List[int],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    if not all(_dims(out) == (1, 1) for out in train_outputs):
        return programs

    selectors = [
        "background",
        "most_frequent",
        "least_frequent",
        "most_frequent_non_bg",
        "least_frequent_non_bg",
        "unique_color",
        "unique_non_bg_color",
    ]

    target_values = [int(out[0][0]) for out in train_outputs]

    for bg in bg_candidates:
        for selector in selectors:
            selected = []
            valid = True

            for inp in train_inputs:
                c = _select_color(inp, selector, bg)

                if c is None:
                    valid = False
                    break

                selected.append(int(c))

            if not valid:
                continue

            # Mode A: output selected color.
            if all(s == t for s, t in zip(selected, target_values)):
                def _make(selector=selector, bg=bg) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        c = _select_color(grid, selector, bg)
                        if c is None:
                            return None
                        return [[int(c)]]
                    return _program

                programs.append((
                    f"color_select_1x1_{selector}_orig_bg{bg}",
                    _make(),
                    {"selector": selector, "mode": "original", "bg": bg},
                    60,
                ))

            # Mode B: fixed output color if all targets same.
            if len(set(target_values)) == 1:
                fixed = target_values[0]

                def _make_fixed(selector=selector, bg=bg, fixed=fixed) -> Program:
                    def _program(grid: RawGrid) -> Optional[RawGrid]:
                        c = _select_color(grid, selector, bg)
                        if c is None:
                            return None
                        return [[int(fixed)]]
                    return _program

                programs.append((
                    f"color_select_1x1_{selector}_fixed{fixed}_bg{bg}",
                    _make_fixed(),
                    {"selector": selector, "mode": "fixed", "fixed": fixed, "bg": bg},
                    50,
                ))

    return programs


# ============================================================
# MAIN PROGRAM GENERATION
# ============================================================

def _generate_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
) -> List[NamedProgram]:
    programs: List[NamedProgram] = []

    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)

    # Direct exact recolor.
    programs.extend(_generate_exact_mapping_programs(train_inputs, train_outputs))

    # Transform + recolor.
    programs.extend(_generate_transform_mapping_programs(train_inputs, train_outputs))

    # Permutation / collapse.
    programs.extend(_generate_permutation_programs(train_inputs, train_outputs))
    programs.extend(_generate_collapse_programs(train_inputs, train_outputs))

    # Crop + recolor.
    programs.extend(_generate_crop_content_mapping_programs(train_inputs, train_outputs, bg_candidates))
    programs.extend(_generate_margin_crop_mapping_programs(train_inputs, train_outputs))

    # FG/BG mask rules.
    programs.extend(_generate_fg_bg_mask_programs(train_inputs, train_outputs, bg_candidates))
    programs.extend(_generate_crop_fg_bg_mask_programs(train_inputs, train_outputs, bg_candidates))

    # Frequency/role-based color rules.
    programs.extend(_generate_role_mapping_programs(train_inputs, train_outputs, bg_candidates))

    # 1x1 color selection.
    programs.extend(_generate_1x1_color_selection_programs(train_inputs, train_outputs, bg_candidates))

    return programs


# ============================================================
# MAIN SOLVERS
# ============================================================

def solve_color_rulers_task(task: dict) -> Optional[Dict[str, Any]]:
    grids = _extract_task_grids(task)

    if grids is None:
        return None

    train_inputs, train_outputs, test_inputs = grids
    programs = _generate_programs(train_inputs, train_outputs, test_inputs)

    if not programs:
        return None

    valid_candidates = []

    for engine_mode, program, meta, priority in programs:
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
            engine_mode,
            meta,
            train_preds,
            test_preds,
        ))

    if not valid_candidates:
        return None

    valid_candidates.sort(key=lambda x: x[0], reverse=True)

    priority, engine_mode, meta, train_predictions, test_predictions = valid_candidates[0]

    mapping = None
    if "mapping" in meta:
        mapping = meta["mapping"]
    elif "role_mapping" in meta:
        mapping = meta["role_mapping"]
    else:
        mapping = meta

    return _build_result(
        train_predictions=train_predictions,
        test_predictions=test_predictions,
        engine_mode=engine_mode,
        mapping=mapping,
        extra=meta,
    )


def solve_by_color_mapping(task: dict) -> Optional[Dict[str, Any]]:
    """
    Compatibilidad con tu API anterior.

    Ahora usa el motor completo color_rulers.
    """
    result = solve_color_rulers_task(task)

    if result is None:
        return None

    return result


def solve_color_permutation_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Compatibilidad con tu API anterior.

    Primero intenta permutation exacta; si no, cae al motor completo.
    """
    grids = _extract_task_grids(task)

    if grids is None:
        return None

    train_inputs, train_outputs, test_inputs = grids

    programs = _generate_permutation_programs(train_inputs, train_outputs)

    for engine_mode, program, meta, priority in programs:
        train_preds = _validate_program_exact(train_inputs, train_outputs, program)

        if train_preds is None:
            continue

        test_preds = _predict_test(test_inputs, program)

        if test_preds is None:
            continue

        return _build_result(
            train_predictions=train_preds,
            test_predictions=test_preds,
            engine_mode=engine_mode,
            mapping=meta.get("mapping"),
            extra=meta,
        )

    return solve_color_rulers_task(task)


# ============================================================
# EXTRA COMPATIBILITY ALIASES
# ============================================================

def solve_color_mapping_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_by_color_mapping(task)


def solve_color_mapping(task: dict) -> Optional[Dict[str, Any]]:
    return solve_by_color_mapping(task)


def solve_color_rule_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_color_rulers_task(task)


def solve_color_rules_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_color_rulers_task(task)


def solve_color_rulers(task: dict) -> Optional[Dict[str, Any]]:
    return solve_color_rulers_task(task)


def solve_recolor_task(task: dict) -> Optional[Dict[str, Any]]:
    return solve_color_rulers_task(task)


def solve_recolor(task: dict) -> Optional[Dict[str, Any]]:
    return solve_color_rulers_task(task)


def solve(task: dict) -> Optional[Dict[str, Any]]:
    return solve_color_rulers_task(task)


__all__ = [
    "infer_color_mapping",
    "apply_color_mapping_grid",

    "solve_by_color_mapping",
    "solve_color_permutation_task",
    "solve_color_mapping_task",
    "solve_color_mapping",

    "solve_color_rulers_task",
    "solve_color_rulers",
    "solve_color_rule_task",
    "solve_color_rules_task",

    "solve_recolor_task",
    "solve_recolor",
    "solve",
]