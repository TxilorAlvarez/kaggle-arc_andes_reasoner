"""
ANDES REASONER - DSL Solvers Bridge Pro v3

Wrapper robusto para src.dsl.search + mini-inductor local.

Objetivo:
- Evitar que el DSL cuelgue el pipeline.
- Validar estrictamente los train pairs antes de devolver solución.
- Aumentar cobertura real con estrategias DSL adicionales cuando infer_dsl_program falla.
- Mantener compatibilidad con:
    - solve_dsl_task
    - inspect_dsl_task
    - solve_dsl_task_soft
    - solve_dsl_aggressive_profiled

Retorno principal:
{
    "train_predictions": [...],
    "test_predictions": [...],
    ...
}

Notas:
- solve_dsl_task devuelve None si no hay solución exacta.
- solve_dsl_aggressive_profiled devuelve {} si no hay solución exacta.
"""

from __future__ import annotations

from typing import Optional, Dict, Any, List, Tuple, Callable
from collections import Counter
import concurrent.futures
import time


try:
    from src.dsl.search import infer_dsl_program, apply_dsl_program
except Exception:
    infer_dsl_program = None
    apply_dsl_program = None

try:
    from src.dsl.search import SearchConfig
except Exception:
    class SearchConfig:
        MIN_PARTIAL_SCORE = 0.75

try:
    from src.grid_ops import grid_to_list
except Exception:
    grid_to_list = None


RawGrid = List[List[int]]
Program = Callable[[RawGrid], Optional[RawGrid]]


# ============================================================
# TIMEOUT CONFIG
# ============================================================

DSL_TIMEOUT_STRICT = 1.5
DSL_TIMEOUT_SOFT = 1.5
DSL_TIMEOUT_AGGRESSIVE = 4.0

# El mini-inductor local es barato; lo dejamos corto para no competir con el scheduler.
LOCAL_MAX_PROGRAMS = 400


def _run_with_timeout(fn, args=(), kwargs=None, timeout=2.0):
    """
    Ejecuta fn(*args) con timeout en segundos.

    Importante:
    No usamos `with ThreadPoolExecutor(...)` porque al salir del context manager
    Python espera a que el thread termine, anulando el timeout práctico.
    """
    if kwargs is None:
        kwargs = {}

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = ex.submit(fn, *args, **kwargs)

    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        try:
            future.cancel()
        except Exception:
            pass
        return None
    except Exception:
        return None
    finally:
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except TypeError:
            ex.shutdown(wait=False)
        except Exception:
            pass


# ============================================================
# GRID NORMALIZATION
# ============================================================

def _to_list(grid: Any) -> Optional[RawGrid]:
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
    g = _to_list(grid)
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


def _detect_background(grid: RawGrid) -> int:
    counts = Counter()

    for row in grid:
        for v in row:
            counts[int(v)] += 1

    return counts.most_common(1)[0][0] if counts else 0


def _grid_equal(a: Any, b: Any) -> bool:
    ga = _to_list(a)
    gb = _to_list(b)

    if ga is None or gb is None:
        return False

    return ga == gb


def _extract_task_grids(task: dict) -> Optional[Tuple[List[RawGrid], List[RawGrid], List[RawGrid]]]:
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

    return train_inputs, train_outputs, test_inputs


def _normalize_prediction_list(preds: Any) -> Optional[List[RawGrid]]:
    if not isinstance(preds, list):
        return None

    out: List[RawGrid] = []

    for p in preds:
        g = _to_list(p)
        if g is None:
            return None
        out.append(g)

    return out


# ============================================================
# RESULT VALIDATION
# ============================================================

def _validate_exact_result(task: dict, result: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(result, dict):
        return None

    train = task.get("train", [])
    test = task.get("test", [])

    train_predictions = _normalize_prediction_list(result.get("train_predictions"))
    test_predictions = _normalize_prediction_list(result.get("test_predictions"))

    if train_predictions is None or test_predictions is None:
        return None

    if len(train_predictions) != len(train):
        return None

    if len(test_predictions) != len(test):
        return None

    for pred, ex in zip(train_predictions, train):
        if not _grid_equal(pred, ex.get("output")):
            return None

    clean = dict(result)
    clean["train_predictions"] = train_predictions
    clean["test_predictions"] = test_predictions

    return clean


def _build_result(
    train_predictions: List[RawGrid],
    test_predictions: List[RawGrid],
    engine_mode: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "engine_mode": engine_mode,
    }

    if extra:
        result.update(extra)

    return result


def _fits_program(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    program: Program,
) -> Optional[List[RawGrid]]:
    preds: List[RawGrid] = []

    for inp, out in zip(train_inputs, train_outputs):
        pred = program(inp)

        if pred is None:
            return None

        if pred != out:
            return None

        preds.append(pred)

    return preds


def _predict_tests(test_inputs: List[RawGrid], program: Program) -> Optional[List[RawGrid]]:
    preds: List[RawGrid] = []

    for inp in test_inputs:
        pred = program(inp)

        if pred is None or not _valid_grid(pred):
            return None

        preds.append(pred)

    return preds


# ============================================================
# SEARCH DSL EXACT
# ============================================================

def _solve_infer_apply_exact(task: dict) -> Optional[Dict[str, Any]]:
    if infer_dsl_program is None or apply_dsl_program is None:
        return None

    try:
        program = infer_dsl_program(task)
    except Exception:
        return None

    if program is None or not isinstance(program, dict):
        return None

    try:
        preds = apply_dsl_program(program, task)
    except Exception:
        return None

    result = _validate_exact_result(task, preds)

    if result is None:
        return None

    result.update({
        "program_name": program.get("name"),
        "cost": program.get("cost"),
        "n_steps": len(program.get("program_ops", [])),
        "engine_mode": "dsl_infer_apply_exact",
    })

    return result


def _solve_task_dsl_exact(task: dict) -> Optional[Dict[str, Any]]:
    try:
        from src.dsl.search import solve_task_dsl
    except Exception:
        return None

    try:
        result = solve_task_dsl(task)
    except Exception:
        return None

    clean = _validate_exact_result(task, result)

    if clean is None:
        return None

    clean.setdefault("engine_mode", "dsl_solve_task_exact")
    return clean


# ============================================================
# PUBLIC STRICT SOLVER
# ============================================================

def solve_dsl_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    DSL solver estricto.

    Solo devuelve solución si reproduce exactamente todos los train pairs.
    """
    def _inner(task):
        result = _solve_infer_apply_exact(task)
        if result is not None:
            return result

        result = _solve_task_dsl_exact(task)
        if result is not None:
            return result

        result = _local_induction_solver(task, engine_prefix="dsl_local_strict")
        if result is not None:
            return result

        return None

    return _run_with_timeout(_inner, args=(task,), timeout=DSL_TIMEOUT_STRICT)


# ============================================================
# INSPECTION
# ============================================================

def inspect_dsl_task(task: dict) -> Optional[Dict[str, Any]]:
    """
    Inspección ligera del programa DSL inferido.
    No predice test.
    """
    def _inner(task):
        if infer_dsl_program is None:
            return None

        try:
            program = infer_dsl_program(task)
        except Exception:
            return None

        if program is None or not isinstance(program, dict):
            return None

        return {
            "program_name": program.get("name"),
            "cost": program.get("cost"),
            "n_steps": len(program.get("program_ops", [])),
            "train_score": program.get("train_score"),
            "partial": program.get("partial", False),
        }

    return _run_with_timeout(_inner, args=(task,), timeout=DSL_TIMEOUT_STRICT)


# ============================================================
# SOFT SOLVER
# ============================================================

def solve_dsl_task_soft(task: dict) -> Optional[Dict[str, Any]]:
    """
    DSL solver flexible.

    Mantiene compatibilidad con tu pipeline de partials, pero:
    - si encuentra solución exacta, la marca como train_passed=True;
    - si solo encuentra parcial, exige SearchConfig.MIN_PARTIAL_SCORE;
    - valida formato de predicciones.
    """
    def _inner(task):
        exact = _solve_infer_apply_exact(task)
        if exact is not None:
            exact.update({
                "train_hits": len(task.get("train", [])),
                "train_total": len(task.get("train", [])),
                "train_score": 1.0,
                "train_passed": True,
                "partial": False,
                "engine_mode": exact.get("engine_mode", "dsl_soft_exact"),
            })
            return exact

        if infer_dsl_program is None or apply_dsl_program is None:
            return None

        try:
            program = infer_dsl_program(task)
        except Exception:
            return None

        if program is None or not isinstance(program, dict):
            return None

        train_score = float(program.get("train_score", 0.0))
        train_correct = int(program.get("train_correct", 0))
        train_total = int(program.get("train_total", len(task.get("train", []))))

        if train_score < float(SearchConfig.MIN_PARTIAL_SCORE):
            return None

        try:
            preds = apply_dsl_program(program, task)
        except Exception:
            return None

        if not isinstance(preds, dict):
            return None

        train_predictions = _normalize_prediction_list(preds.get("train_predictions"))
        test_predictions = _normalize_prediction_list(preds.get("test_predictions"))

        if train_predictions is None or test_predictions is None:
            return None

        if len(train_predictions) != len(task.get("train", [])):
            return None

        if len(test_predictions) != len(task.get("test", [])):
            return None

        passed = True
        for pred, ex in zip(train_predictions, task.get("train", [])):
            if not _grid_equal(pred, ex.get("output")):
                passed = False
                break

        return {
            "train_predictions": train_predictions,
            "test_predictions": test_predictions,
            "train_hits": train_correct,
            "train_total": train_total,
            "train_score": 1.0 if passed else train_score,
            "train_passed": passed,
            "partial": not passed or bool(program.get("partial", False)),
            "program_name": program.get("name"),
            "cost": program.get("cost"),
            "n_steps": len(program.get("program_ops", [])),
            "engine_mode": "dsl_soft_exact" if passed else "dsl_soft_partial",
        }

    return _run_with_timeout(_inner, args=(task,), timeout=DSL_TIMEOUT_SOFT)


# ============================================================
# AGGRESSIVE PROFILED
# ============================================================

def solve_dsl_aggressive_profiled(task):
    """
    DSL agresivo con timeout global.

    Estrategias:
    1. infer_dsl_program + apply_dsl_program exacto
    2. solve_task_dsl exacto
    3. mini-inductor local exacto
    4. resolver tarea transpuesta
    5. resolver con train subsets, pero validando en task completo
    """
    def _inner(task):
        deadline = time.time() + DSL_TIMEOUT_AGGRESSIVE

        if not task.get("train") or not task.get("test"):
            return {}

        # Strategy 1
        if time.time() < deadline:
            result = _solve_infer_apply_exact(task)
            if result is not None:
                result["engine_mode"] = "dsl_aggressive_infer_apply"
                return result

        # Strategy 2
        if time.time() < deadline:
            result = _solve_task_dsl_exact(task)
            if result is not None:
                result["engine_mode"] = "dsl_aggressive_solve_task_dsl"
                return result

        # Strategy 3
        if time.time() < deadline:
            result = _local_induction_solver(
                task,
                engine_prefix="dsl_aggressive_local",
                deadline=deadline,
            )
            if result is not None:
                return result

        # Strategy 4: transpose sandwich
        if time.time() < deadline:
            result = _transpose_sandwich_solver(task, deadline)
            if result is not None:
                return result

        # Strategy 5: subsets. Solo sirve si el DSL generaliza,
        # pero siempre validamos contra el task completo.
        if time.time() < deadline:
            result = _subset_retry_solver(task, deadline)
            if result is not None:
                return result

        return {}

    result = _run_with_timeout(_inner, args=(task,), timeout=DSL_TIMEOUT_AGGRESSIVE)
    return result if isinstance(result, dict) else {}


# ============================================================
# TRANSPOSE STRATEGY
# ============================================================

def _transpose_grid(grid: RawGrid) -> RawGrid:
    if not grid or not grid[0]:
        return grid
    return [list(row) for row in zip(*grid)]


def _transpose_task(task: dict) -> Optional[dict]:
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return None

    t_train = []
    for pair in train:
        inp = _to_list(pair.get("input"))
        out = _to_list(pair.get("output"))

        if inp is None or out is None:
            return None

        t_train.append({
            "input": _transpose_grid(inp),
            "output": _transpose_grid(out),
        })

    t_test = []
    for pair in test:
        inp = _to_list(pair.get("input"))

        if inp is None:
            return None

        t_test.append({
            "input": _transpose_grid(inp),
        })

    return {
        "train": t_train,
        "test": t_test,
    }


def _untranspose_result(original_task: dict, t_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(t_result, dict):
        return None

    t_train_preds = _normalize_prediction_list(t_result.get("train_predictions"))
    t_test_preds = _normalize_prediction_list(t_result.get("test_predictions"))

    if t_train_preds is None or t_test_preds is None:
        return None

    train_predictions = [_transpose_grid(p) for p in t_train_preds]
    test_predictions = [_transpose_grid(p) for p in t_test_preds]

    candidate = {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "engine_mode": "dsl_transpose_sandwich",
        "program": ["transpose", t_result.get("engine_mode", "dsl"), "transpose"],
    }

    return _validate_exact_result(original_task, candidate)


def _transpose_sandwich_solver(task: dict, deadline: float) -> Optional[Dict[str, Any]]:
    if time.time() >= deadline:
        return None

    t_task = _transpose_task(task)

    if t_task is None:
        return None

    result = _solve_infer_apply_exact(t_task)

    if result is None and time.time() < deadline:
        result = _solve_task_dsl_exact(t_task)

    if result is None and time.time() < deadline:
        result = _local_induction_solver(
            t_task,
            engine_prefix="dsl_transposed_local",
            deadline=deadline,
        )

    if result is None:
        return None

    clean = _untranspose_result(task, result)

    if clean is not None:
        clean["engine_mode"] = "dsl_aggressive_transpose_sandwich"

    return clean


def _subset_retry_solver(task: dict, deadline: float) -> Optional[Dict[str, Any]]:
    train = task.get("train", [])
    test = task.get("test", [])

    if len(train) < 3:
        return None

    for drop_idx in range(len(train)):
        if time.time() >= deadline:
            break

        subset = [p for j, p in enumerate(train) if j != drop_idx]
        sub_task = {
            "train": subset,
            "test": test,
        }

        # Intentamos inferir programa en subset, pero lo aplicamos/validamos en task completo.
        if infer_dsl_program is None or apply_dsl_program is None:
            continue

        try:
            program = infer_dsl_program(sub_task)
        except Exception:
            continue

        if program is None or not isinstance(program, dict):
            continue

        try:
            result = apply_dsl_program(program, task)
        except Exception:
            continue

        clean = _validate_exact_result(task, result)

        if clean is not None:
            clean.update({
                "engine_mode": f"dsl_aggressive_subset_drop_{drop_idx}",
                "program_name": program.get("name"),
                "cost": program.get("cost"),
                "n_steps": len(program.get("program_ops", [])),
            })
            return clean

    return None


# ============================================================
# LOCAL MINI DSL INDUCTOR
# ============================================================

def _local_induction_solver(
    task: dict,
    engine_prefix: str = "dsl_local",
    deadline: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    grids = _extract_task_grids(task)

    if grids is None:
        return None

    train_inputs, train_outputs, test_inputs = grids

    programs = _generate_local_programs(train_inputs, train_outputs, test_inputs)

    checked = 0

    for name, program in programs:
        if deadline is not None and time.time() >= deadline:
            return None

        checked += 1
        if checked > LOCAL_MAX_PROGRAMS:
            break

        train_preds = _fits_program(train_inputs, train_outputs, program)

        if train_preds is None:
            continue

        test_preds = _predict_tests(test_inputs, program)

        if test_preds is None:
            continue

        result = _build_result(
            train_predictions=train_preds,
            test_predictions=test_preds,
            engine_mode=f"{engine_prefix}::{name}",
            extra={
                "program_name": name,
                "cost": checked,
                "n_steps": 1,
            },
        )

        clean = _validate_exact_result(task, result)

        if clean is not None:
            return clean

    return None


def _generate_local_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    test_inputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    bg_candidates = _background_candidates(train_inputs, train_outputs, test_inputs)

    programs.extend(_local_transform_recolor_programs(train_inputs, train_outputs))

    for bg in bg_candidates:
        programs.extend(_local_crop_transform_recolor_programs(train_inputs, train_outputs, bg))

    programs.extend(_local_upscale_programs(train_inputs, train_outputs))
    programs.extend(_local_tile_programs(train_inputs, train_outputs))
    programs.extend(_local_fixed_shape_tile_programs(train_inputs, train_outputs))

    for bg in bg_candidates:
        programs.extend(_local_mask_programs(train_inputs, train_outputs, bg))

    programs.extend(_local_constant_output_programs(train_outputs))

    return programs


# ============================================================
# LOCAL PRIMITIVES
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


def _infer_color_map(src_grids: List[RawGrid], dst_grids: List[RawGrid]) -> Optional[Dict[int, int]]:
    mapping: Dict[int, int] = {}

    for src, dst in zip(src_grids, dst_grids):
        hs, ws = _dims(src)
        hd, wd = _dims(dst)

        if hs != hd or ws != wd:
            return None

        for r in range(hs):
            for c in range(ws):
                a = int(src[r][c])
                b = int(dst[r][c])

                if a in mapping and mapping[a] != b:
                    return None

                mapping[a] = b

    return mapping


def _apply_color_map(grid: RawGrid, mapping: Dict[int, int]) -> RawGrid:
    out: RawGrid = []

    for row in grid:
        new_row = []
        for v in row:
            iv = int(v)
            new_row.append(int(mapping.get(iv, iv)))
        out.append(new_row)

    return out


def _repeat_grid(grid: RawGrid, rr: int, cc: int) -> Optional[RawGrid]:
    if rr <= 0 or cc <= 0:
        return None

    out: RawGrid = []

    for _ in range(rr):
        for row in grid:
            new_row: List[int] = []
            for _ in range(cc):
                new_row.extend(row)
            out.append(new_row)

    return out


def _upscale(grid: RawGrid, rr: int, cc: int) -> Optional[RawGrid]:
    if rr <= 0 or cc <= 0:
        return None

    out: RawGrid = []

    for row in grid:
        expanded = []
        for v in row:
            expanded.extend([int(v)] * cc)

        for _ in range(rr):
            out.append(expanded[:])

    return out


def _tile_to_shape(
    tile: RawGrid,
    out_h: int,
    out_w: int,
    off_r: int = 0,
    off_c: int = 0,
) -> Optional[RawGrid]:
    th, tw = _dims(tile)

    if th <= 0 or tw <= 0 or out_h <= 0 or out_w <= 0:
        return None

    out = _make_canvas(out_h, out_w, 0)

    for r in range(out_h):
        for c in range(out_w):
            out[r][c] = tile[(r + off_r) % th][(c + off_c) % tw]

    return out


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
# LOCAL PROGRAM FAMILIES
# ============================================================

def _local_transform_recolor_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    for tname, tf in _basic_transforms():
        transformed: List[RawGrid] = []
        valid = True

        for inp in train_inputs:
            try:
                transformed.append(tf(inp))
            except Exception:
                valid = False
                break

        if not valid:
            continue

        mapping = _infer_color_map(transformed, train_outputs)

        if mapping is None:
            continue

        def _make(tf, mapping):
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                try:
                    return _apply_color_map(tf(grid), mapping)
                except Exception:
                    return None
            return _program

        programs.append((f"transform_recolor_{tname}", _make(tf, mapping)))

    return programs


def _local_crop_transform_recolor_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg: int,
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    for tname, tf in _basic_transforms():
        transformed: List[RawGrid] = []
        valid = True

        for inp in train_inputs:
            crop = _crop_content(inp, bg)

            if crop is None:
                valid = False
                break

            try:
                transformed.append(tf(crop))
            except Exception:
                valid = False
                break

        if not valid:
            continue

        mapping = _infer_color_map(transformed, train_outputs)

        if mapping is None:
            continue

        def _make(tf, mapping, bg):
            def _program(grid: RawGrid) -> Optional[RawGrid]:
                crop = _crop_content(grid, bg)
                if crop is None:
                    return None
                try:
                    return _apply_color_map(tf(crop), mapping)
                except Exception:
                    return None
            return _program

        programs.append((f"crop_transform_recolor_{tname}_bg{bg}", _make(tf, mapping, bg)))

    return programs


def _local_upscale_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []
    ratios: List[Tuple[int, int]] = []

    for inp, out in zip(train_inputs, train_outputs):
        ih, iw = _dims(inp)
        oh, ow = _dims(out)

        if ih <= 0 or iw <= 0:
            return programs

        if oh % ih != 0 or ow % iw != 0:
            return programs

        ratios.append((oh // ih, ow // iw))

    if not ratios or not all(r == ratios[0] for r in ratios):
        return programs

    rr, cc = ratios[0]

    if rr == 1 and cc == 1:
        return programs

    upscaled = []
    for inp in train_inputs:
        up = _upscale(inp, rr, cc)
        if up is None:
            return programs
        upscaled.append(up)

    mapping = _infer_color_map(upscaled, train_outputs)

    if mapping is None:
        return programs

    def _program(grid: RawGrid) -> Optional[RawGrid]:
        up = _upscale(grid, rr, cc)
        if up is None:
            return None
        return _apply_color_map(up, mapping)

    programs.append((f"upscale_recolor_{rr}x{cc}", _program))
    return programs


def _local_tile_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []
    ratios: List[Tuple[int, int]] = []

    for inp, out in zip(train_inputs, train_outputs):
        ih, iw = _dims(inp)
        oh, ow = _dims(out)

        if ih <= 0 or iw <= 0:
            return programs

        if oh % ih != 0 or ow % iw != 0:
            return programs

        ratios.append((oh // ih, ow // iw))

    if not ratios or not all(r == ratios[0] for r in ratios):
        return programs

    rr, cc = ratios[0]

    if rr == 1 and cc == 1:
        return programs

    tiled_train = []

    for inp in train_inputs:
        tiled = _repeat_grid(inp, rr, cc)
        if tiled is None:
            return programs
        tiled_train.append(tiled)

    mapping = _infer_color_map(tiled_train, train_outputs)

    if mapping is None:
        return programs

    def _program(grid: RawGrid) -> Optional[RawGrid]:
        tiled = _repeat_grid(grid, rr, cc)
        if tiled is None:
            return None
        return _apply_color_map(tiled, mapping)

    programs.append((f"tile_recolor_{rr}x{cc}", _program))
    return programs


def _local_fixed_shape_tile_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    if not train_outputs:
        return programs

    shapes = [_dims(out) for out in train_outputs]

    if not all(s == shapes[0] for s in shapes):
        return programs

    out_h, out_w = shapes[0]

    for off_r in range(4):
        for off_c in range(4):
            tiled_train: List[RawGrid] = []
            valid = True

            for inp in train_inputs:
                tiled = _tile_to_shape(inp, out_h, out_w, off_r, off_c)
                if tiled is None:
                    valid = False
                    break
                tiled_train.append(tiled)

            if not valid:
                continue

            mapping = _infer_color_map(tiled_train, train_outputs)

            if mapping is None:
                continue

            def _make(off_r, off_c, mapping):
                def _program(grid: RawGrid) -> Optional[RawGrid]:
                    tiled = _tile_to_shape(grid, out_h, out_w, off_r, off_c)
                    if tiled is None:
                        return None
                    return _apply_color_map(tiled, mapping)
                return _program

            programs.append((
                f"tile_fixed_shape_{out_h}x{out_w}_off{off_r}_{off_c}",
                _make(off_r, off_c, mapping),
            ))

    return programs


def _local_mask_programs(
    train_inputs: List[RawGrid],
    train_outputs: List[RawGrid],
    bg: int,
) -> List[Tuple[str, Program]]:
    programs: List[Tuple[str, Program]] = []

    if not all(_dims(inp) == _dims(out) for inp, out in zip(train_inputs, train_outputs)):
        return programs

    fg_out: Optional[int] = None
    bg_out: Optional[int] = None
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

    if valid and fg_out is not None and bg_out is not None:
        def _program(grid: RawGrid) -> Optional[RawGrid]:
            h, w = _dims(grid)
            out = _make_canvas(h, w, bg_out)

            for r in range(h):
                for c in range(w):
                    if int(grid[r][c]) != int(bg):
                        out[r][c] = int(fg_out)

            return out

        programs.append((f"mask_same_shape_bg{bg}_fg{fg_out}_outbg{bg_out}", _program))

    return programs


def _local_constant_output_programs(
    train_outputs: List[RawGrid],
) -> List[Tuple[str, Program]]:
    if not train_outputs:
        return []

    first = train_outputs[0]

    if not all(out == first for out in train_outputs):
        return []

    const = _clone(first)

    def _program(_: RawGrid) -> Optional[RawGrid]:
        return _clone(const)

    return [("constant_output_safe", _program)]


# ============================================================
# EXTRA ALIASES FOR RUNNER COMPATIBILITY
# ============================================================

def solve_dsl(task: dict) -> Optional[Dict[str, Any]]:
    return solve_dsl_task(task)


def dsl_solver(task: dict) -> Optional[Dict[str, Any]]:
    return solve_dsl_task(task)


def aggressive_dsl_solver(task: dict) -> Dict[str, Any]:
    return solve_dsl_aggressive_profiled(task)


def solve_aggressive_dsl(task: dict) -> Dict[str, Any]:
    return solve_dsl_aggressive_profiled(task)


def solve(task: dict) -> Optional[Dict[str, Any]]:
    return solve_dsl_task(task)


__all__ = [
    "solve_dsl_task",
    "inspect_dsl_task",
    "solve_dsl_task_soft",
    "solve_dsl_aggressive_profiled",
    "solve_dsl",
    "dsl_solver",
    "aggressive_dsl_solver",
    "solve_aggressive_dsl",
    "solve",
]