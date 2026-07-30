"""
src/ensemble/__init__.py

ANDES REASONER ensemble principal.

Flujo recomendado:
1. profile -> routing -> scheduling
2. dynamic solvers especializados
3. static solvers validados contra train
4. composiciones static->static
5. DSL normal/agresivo
6. mejores parciales
7. fallback por familia
8. identity/zero fallback

Correcciones clave:
- _score_dynamic acepta dict y List[Grid].
- DSL ya no corre antes que los solvers especializados.
- attempt_2 usa partial_cache + solvers alternativos + fallback familiar.
- Se evita correr wrappers DSL dentro del bloque dynamic normal.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple, Callable

from src.task_profile import profile_task
from src.family_router import route_families
from src.candidate_scheduler import schedule_candidates
from src.solver_registry import get_solver_name, get_solver_meta
from src.reasoning_engine import ReasoningEngine
from src.task_trace import make_task_trace, append_task_trace

# Phase B/C: Precondition gating
try:
    from src.precondition_gating_layer import filter_all_candidates
    _PRECONDITION_GATING_AVAILABLE = True
except ImportError:
    _PRECONDITION_GATING_AVAILABLE = False


_DSL_AVAILABLE = False
_solve_task_dsl = None
_solve_dsl_aggressive = None
_solve_with_dsl_multi = None

try:
    from src.dsl.search import solve_task_dsl, solve_dsl_aggressive, solve_with_dsl_multi

    _solve_task_dsl = solve_task_dsl
    _solve_dsl_aggressive = solve_dsl_aggressive
    _solve_with_dsl_multi = solve_with_dsl_multi
    _DSL_AVAILABLE = True
except Exception:
    pass


Grid = List[List[int]]


# ============================================================
# PARTIAL ACCEPTANCE POLICY
# ============================================================
# Un solver solo puede ganar attempt_1 como "partial" si:
#  - su frac >= MIN_PARTIAL_FRAC, y
#  - no está en UNRELIABLE_PARTIAL_SOLVERS.
# Si nada cumple, NO se usa partial: se devuelve identity/safe fallback
# y los partials se reservan para attempt_2.
# ============================================================

MIN_PARTIAL_FRAC = float(os.environ.get("ARC_MIN_PARTIAL_FRAC", "0.5"))

UNRELIABLE_PARTIAL_SOLVERS = {
    "solve_grid_overlay_dynamic",
    "induce_and_solve",
    "solve_dsl_task",
    "solve_dsl_task_soft",
    "solve_dsl_aggressive_profiled",
}



# ============================================================
# GRID UTILITIES
# ============================================================

def _raw(grid: Any) -> Optional[Grid]:
    """
    Normaliza Grid, np.array, dict {"grid": ...}, formato submission
    {"attempt_1": ...}, o lista cruda a List[List[int]].
    """
    if grid is None:
        return None

    if isinstance(grid, dict):
        if "attempt_1" in grid:
            grid = grid["attempt_1"]
        elif "grid" in grid:
            grid = grid["grid"]
        elif "output" in grid:
            grid = grid["output"]
        elif "input" in grid:
            grid = grid["input"]
        else:
            return None

    if hasattr(grid, "grid"):
        grid = grid.grid

    if hasattr(grid, "tolist"):
        grid = grid.tolist()

    if isinstance(grid, (list, tuple)):
        try:
            return [[int(c) for c in row] for row in grid]
        except Exception:
            return None

    return None


def _eq(a: Any, b: Any) -> bool:
    a = _raw(a)
    b = _raw(b)

    if a is None or b is None:
        return False

    if len(a) != len(b):
        return False

    if len(a) == 0:
        return False

    if len(a[0]) != len(b[0]):
        return False

    return all(list(ra) == list(rb) for ra, rb in zip(a, b))


def _valid(g: Any) -> bool:
    g = _raw(g)

    if g is None:
        return False

    if not isinstance(g, list) or len(g) == 0:
        return False

    if not isinstance(g[0], list) or len(g[0]) == 0:
        return False

    w = len(g[0])
    if w == 0:
        return False

    for row in g:
        if not isinstance(row, list):
            return False
        if len(row) != w:
            return False

    return True


def _valid_nontrivial(g: Any) -> bool:
    g = _raw(g)

    if not _valid(g):
        return False

    if len(g) == 1 and len(g[0]) == 1:
        return False

    return True


def _solver_name(fn: Callable) -> str:
    try:
        return get_solver_name(fn)
    except Exception:
        return getattr(fn, "__name__", str(fn))


def _test_input(pair: Any) -> Optional[Grid]:
    if isinstance(pair, dict):
        return _raw(pair.get("input"))
    return _raw(pair)


def _is_dsl_name(name: str) -> bool:
    lname = str(name).lower()
    return "dsl" in lname


def _looks_dynamic_solver(name: str) -> bool:
    lname = str(name).lower()

    if lname.endswith("_task"):
        return True

    if "_task_" in lname:
        return True

    if "dynamic" in lname:
        return True

    if "dsl" in lname:
        return True

    if name in {
        "solve_grid_overlay_dynamic",
        "solve_program_synthesis",
        "solve_pixel_diff_rule",
        "rule_learner_solve",
        "solve_mask_ops_task",
        "solve_geometry_task",
    }:
        return True

    return False


def _extract_test_predictions(result: Any, task: dict) -> Optional[List[Grid]]:
    """
    Normaliza salida de solver dinámico.

    Soporta:
    - List[Grid]
    - [{"attempt_1": grid, "attempt_2": grid}, ...]
    - {"test_predictions": List[Grid]}
    - {"predictions": List[Grid]}
    - {"test_preds": List[Grid]}
    - {"solutions": List[Grid]}
    """
    if result is None:
        return None

    n_test = len(task.get("test", []))

    if isinstance(result, dict):
        if "test_predictions" in result:
            preds = result.get("test_predictions")
        elif "predictions" in result:
            preds = result.get("predictions")
        elif "test_preds" in result:
            preds = result.get("test_preds")
        elif "solutions" in result:
            preds = result.get("solutions")
        else:
            return None
    else:
        preds = result

    if not isinstance(preds, (list, tuple)):
        return None

    if len(preds) != n_test:
        return None

    out = []
    for p in preds:
        rp = _raw(p)
        if not _valid(rp):
            return None
        out.append(rp)

    return out or None


# ============================================================
# TRAIN VALIDATION HELPERS
# ============================================================

def _identity_validates_train(task: dict) -> bool:
    for pair in task.get("train", []):
        inp = _raw(pair.get("input"))
        out = _raw(pair.get("output"))

        if inp is None or out is None:
            return False

        if not _eq(inp, out):
            return False

    return True


def _score_dsl(dsl_result: Any, task: dict) -> Tuple[bool, float]:
    """
    Evalúa resultado DSL usando train_predictions.
    """
    if not isinstance(dsl_result, dict):
        return False, 0.0

    train_preds = (
        dsl_result.get("train_predictions")
        or dsl_result.get("train_preds")
        or []
    )

    train_pairs = task.get("train", [])

    if not train_preds or not train_pairs:
        return False, 0.0

    n = min(len(train_preds), len(train_pairs))

    if n == 0:
        return False, 0.0

    correct = sum(
        1 for i in range(n)
        if _eq(_raw(train_preds[i]), _raw(train_pairs[i].get("output")))
    )

    frac = correct / n

    return frac == 1.0, frac


def _dsl_test_preds(dsl_result: Any, task: dict) -> Optional[List[Grid]]:
    """
    Extrae test_predictions de un resultado DSL.
    """
    return _extract_test_predictions(dsl_result, task)


def _score_static(fn: Callable, task: dict) -> Tuple[bool, float]:
    """
    Evalúa solver estático Grid -> Grid contra todos los train.
    """
    train = task.get("train", [])

    if not train:
        return False, 0.0

    correct = 0

    for pair in train:
        inp = _raw(pair.get("input"))
        out = _raw(pair.get("output"))

        if inp is None or out is None:
            continue

        try:
            pred = fn(inp)

            if _eq(pred, out):
                correct += 1

        except Exception:
            pass

    frac = correct / len(train)

    return frac == 1.0, frac


def _apply_static_to_test(fn: Callable, task: dict) -> Optional[List[Grid]]:
    results = []

    for pair in task.get("test", []):
        inp = _test_input(pair)

        if inp is None:
            return None

        try:
            pred = _raw(fn(inp))

            if not _valid(pred):
                return None

            results.append(pred)

        except Exception:
            return None

    return results or None


def _score_dynamic(fn: Callable, task: dict) -> Tuple[bool, float, Optional[List[Grid]]]:
    """
    Evalúa solver dinámico.

    Soporta dos contratos:

    A) Engine solver:
       devuelve dict con:
         - train_predictions
         - test_predictions

    B) Task-level solver clásico:
       valida internamente train y devuelve directamente List[Grid] para test.

    Esto es crítico porque muchos solvers dinámicos del repo devuelven List[Grid],
    no dict.
    """
    try:
        result = fn(task)
    except Exception:
        return False, 0.0, None

    if result is None:
        return False, 0.0, None

    test_preds = _extract_test_predictions(result, task)

    # Caso A: resultado tipo dict.
    if isinstance(result, dict):
        train_preds = (
            result.get("train_predictions")
            or result.get("train_preds")
            or []
        )

        train_pairs = task.get("train", [])

        if train_preds and train_pairs:
            n = min(len(train_preds), len(train_pairs))

            if n == 0:
                return False, 0.0, test_preds

            correct = sum(
                1 for i in range(n)
                if _eq(_raw(train_preds[i]), _raw(train_pairs[i].get("output")))
            )

            frac = correct / n

            if frac < 1.0:
                return False, frac, test_preds

            return True, frac, test_preds

        # Dict sin train_predictions pero con predicciones válidas.
        # Antes se asumía validado internamente. Eso genera falsos positivos
        # en motores amplios como induce_and_solve / DSL wrappers.
        # Ahora solo permitimos ok=True para solvers explícitamente confiables;
        # el resto queda como partial usable para attempt_2/promoción.
        solver_name = _solver_name(fn)
        trusted_internal_validators = {
            "solve_grid_overlay_dynamic",
            "solve_by_color_mapping",
            "rule_learner_solve",
            "solve_mask_rule_task",
            "solve_pixel_diff_rule",
            "solve_compression_by_shape_task",
            "solve_fill_patterns_task",
            "solve_pattern_engine_task",
            "solve_program_synthesis",
            "solve_object_translation_task",
            "solve_object_recolor_correspondence_task",
            "solve_scale_dynamic_task",
            "solve_extract_frame_interior_task",
        }

        if test_preds is not None:
            if solver_name in trusted_internal_validators:
                return True, 1.0, test_preds
            return False, 0.0, test_preds

        return False, 0.0, None

    # Caso B: List[Grid] directo.
    #
    # This is the legacy contract used by the task-level solvers in this
    # repository: a solver returns a list only after it has inferred and
    # verified its rule against the *complete* training set.  Re-running that
    # solver with one training pair at a time changes the induction problem;
    # it rejects valid multi-example rules (and can also validate accidental
    # one-example fits).  Keep the validation boundary at the solver contract.
    if test_preds is not None:
        return True, 1.0, test_preds

    return False, 0.0, None


# ============================================================
# COMPOSITION HELPERS
# ============================================================

def _score_composition(
    f_fn: Callable,
    g_fn: Callable,
    task: dict,
) -> Tuple[bool, float]:
    """
    Evalúa composición f(g(input)) contra train.
    """
    train = task.get("train", [])

    if not train:
        return False, 0.0

    correct = 0

    for pair in train:
        inp = _raw(pair.get("input"))
        out = _raw(pair.get("output"))

        if inp is None or out is None:
            continue

        try:
            intermediate = _raw(g_fn(inp))

            if intermediate is None:
                continue

            pred = f_fn(intermediate)

            if _eq(pred, out):
                correct += 1

        except Exception:
            pass

    frac = correct / len(train)

    return frac == 1.0, frac


def _apply_composition_to_test(
    f_fn: Callable,
    g_fn: Callable,
    task: dict,
) -> Optional[List[Grid]]:
    results = []

    for pair in task.get("test", []):
        inp = _test_input(pair)

        if inp is None:
            return None

        try:
            intermediate = _raw(g_fn(inp))

            if intermediate is None:
                return None

            pred = _raw(f_fn(intermediate))

            if not _valid(pred):
                return None

            results.append(pred)

        except Exception:
            return None

    return results or None


# ============================================================
# FALLBACK HELPERS
# ============================================================

def _crop_to_content(grid: Grid) -> Optional[Grid]:
    if not grid or not grid[0]:
        return None

    rows = len(grid)
    cols = len(grid[0])

    min_r, max_r = rows, -1
    min_c, max_c = cols, -1

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != 0:
                min_r = min(min_r, r)
                max_r = max(max_r, r)
                min_c = min(min_c, c)
                max_c = max(max_c, c)

    if max_r < 0:
        return None

    return [row[min_c:max_c + 1] for row in grid[min_r:max_r + 1]]


def _extract_interior(grid: Grid) -> Optional[Grid]:
    if not grid or len(grid) < 3 or len(grid[0]) < 3:
        return None

    return [row[1:-1] for row in grid[1:-1]]


def _scale_grid(grid: Grid, factor: int) -> Grid:
    result = []

    for row in grid:
        new_row = []

        for v in row:
            new_row.extend([v] * factor)

        for _ in range(factor):
            result.append(list(new_row))

    return result


def _family_aware_fallback(
    task: dict,
    profile: dict,
    routing: dict,
) -> Tuple[Optional[List[Grid]], str]:
    """
    Fallback conservador por familia.
    Solo se usa al final o para attempt_2.
    """
    top_family = routing.get("top_family", "")
    test_inputs = [_test_input(ex) for ex in task.get("test", [])]

    if not test_inputs:
        return None, ""

    # Extraction / Compression
    if top_family in ("compression", "extraction"):
        results = []

        for inp in test_inputs:
            if inp is None:
                results.append(None)
                continue

            cropped = _crop_to_content(inp)

            if cropped and _valid(cropped):
                results.append(cropped)
            else:
                results.append(None)

        if all(r is not None for r in results):
            return results, "fallback_crop_content"

    # Frame
    if top_family == "frame":
        results = []

        for inp in test_inputs:
            if inp is None:
                results.append(None)
                continue

            interior = _extract_interior(inp)

            if interior and _valid(interior):
                results.append(interior)
            else:
                results.append(None)

        if all(r is not None for r in results):
            return results, "fallback_frame_interior"

    # Expansion / Scale
    if top_family in ("expansion", "scale"):
        sf = profile.get("scale_factor")

        if isinstance(sf, int) and 2 <= sf <= 5:
            results = []

            for inp in test_inputs:
                if inp is None:
                    results.append(None)
                    continue

                results.append(_scale_grid(inp, sf))

            if all(r is not None for r in results):
                return results, f"fallback_scale_{sf}x"

    # Mask
    if top_family == "mask":
        results = []

        for inp in test_inputs:
            if inp is None:
                results.append(None)
                continue

            cropped = _crop_to_content(inp)

            if cropped and _valid(cropped):
                results.append(cropped)
            elif _valid(inp):
                results.append(inp)
            else:
                results.append(None)

        if all(r is not None for r in results):
            return results, "fallback_mask_crop"

    # Safe identity-ish families
    if top_family in (
        "color_contextual",
        "shape_preserving",
        "pattern",
        "outlier",
        "object_relation",
        "correspondence",
        "projection",
        "dsl",
    ):
        results = []

        for inp in test_inputs:
            if inp and _valid(inp):
                results.append(inp)
            else:
                results.append(None)

        if all(r is not None for r in results):
            return results, "fallback_identity_family"

    return None, ""


def _pick_two_preferred_cached_candidates(
    partial_cache,
    n_test: int,
) -> List[Tuple[List[Grid], str]]:
    """
    Selecciona hasta 2 candidatos reales distintos desde partial_cache.
    Ordena por evidencia de train (frac) y preferencia de solver.
    """
    if not partial_cache:
        return []

    preferred_bonus = {
        "solve_mask_rule_task": 0.20,
        "solve_by_color_mapping": 0.18,
        "rule_learner_solve": 0.17,
        "solve_pixel_diff_rule": 0.16,
        "solve_compression_by_shape_task": 0.15,
        "solve_fill_patterns_task": 0.14,
        "solve_pattern_engine_task": 0.13,
        "solve_program_synthesis": 0.12,
        "solve_object_translation_task": 0.11,
        "solve_scale_dynamic_task": 0.10,
        "solve_extract_frame_interior_task": 0.09,
        "solve_self_tiling": 0.08,
        "solve_extract_subgrid_task": 0.07,
        "solve_downscale_task": 0.06,
        "solve_connect_horizontal_task": 0.05,
        "solve_majority_panels_task": 0.04,
    }

    usable = []
    for item in partial_cache:
        try:
            if len(item) >= 4:
                preds, name, frac, ptype = item[:4]
            elif len(item) == 3:
                preds, name, frac = item
                ptype = "unknown"
            elif len(item) == 2:
                preds, name = item
                frac = 0.0
                ptype = "unknown"
            else:
                continue
        except Exception:
            continue

        if name in UNRELIABLE_PARTIAL_SOLVERS:
            continue

        if not preds or len(preds) != n_test:
            continue

        if not all(_valid(g) for g in preds):
            continue

        usable.append((preds, name, float(frac), str(ptype)))

    if not usable:
        return []

    usable.sort(
        key=lambda x: (x[2] + preferred_bonus.get(x[1], 0.0), x[2]),
        reverse=True,
    )

    picked = []
    for preds, name, frac, ptype in usable:
        if not picked:
            picked.append((preds, name))
            continue

        prev_preds, _ = picked[0]
        different = any(
            not _eq(preds[i], prev_preds[i])
            for i in range(min(len(preds), len(prev_preds)))
        )
        if different:
            picked.append((preds, name))
            break

    return picked[:2]


def _program_complexity(name: str) -> int:
    """Conservative, deterministic description-length proxy for a solver."""
    label = str(name or "").lower()
    if "|" in label or "composition" in label:
        return 3
    if any(token in label for token in (
        "rotate", "mirror", "flip", "transpose", "scale", "tile",
        "color_mapping", "color_permutation", "structured_color",
    )):
        return 1
    if any(token in label for token in (
        "object_translation", "object_recolor", "object_color", "crop",
        "extract", "mask", "collision", "gravity",
    )):
        return 2
    if any(token in label for token in (
        "constraint", "program", "dsl", "rule_learner", "induce",
    )):
        return 3
    return max(2, int(get_solver_meta(name).get("cost", 3)))


def _profiler_alignment(name: str, profile: Optional[Dict[str, Any]], routing: Optional[Dict[str, Any]]) -> int:
    """Score a solver only for families independently indicated by the task."""
    if not profile:
        return 0
    solver_families = set(get_solver_meta(name).get("families", []))
    profiled_families = set(profile.get("families", []))
    alignment = len(solver_families & profiled_families)
    top_family = (routing or {}).get("top_family")
    if top_family and top_family in solver_families:
        alignment += 2
    return alignment


def _rank_exact_hypotheses(
    candidates: List[Tuple[List[Grid], str]],
    profile: Optional[Dict[str, Any]] = None,
    routing: Optional[Dict[str, Any]] = None,
) -> List[Tuple[List[Grid], str]]:
    """Rank train-exact hypotheses by Occam simplicity, then profiler fit."""
    return sorted(
        candidates,
        key=lambda item: (
            _program_complexity(item[1]),
            -_profiler_alignment(item[1], profile, routing),
            int(get_solver_meta(item[1]).get("cost", 3)),
        ),
    )


def _pick_diverse_exact_candidates(
    candidates: List[Tuple[List[Grid], str]],
    n_test: int,
    profile: Optional[Dict[str, Any]] = None,
    routing: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[List[Grid]], Optional[List[Grid]], Optional[str]]:
    """Choose two different, train-exact programs for ARC's two attempts.

    A single train-consistent hypothesis is frequently ambiguous in ARC.  The
    old runner returned immediately after the first dynamic hit, wasting the
    second prediction on a heuristic fallback.  This helper only accepts valid
    grids emitted by independently train-validated solvers.
    """
    first: Optional[List[Grid]] = None
    first_name: Optional[str] = None
    for predictions, name in _rank_exact_hypotheses(candidates, profile, routing):
        if len(predictions) != n_test or not all(_valid(grid) for grid in predictions):
            continue
        if first is None:
            first, first_name = predictions, name
            continue
        if any(not _eq(predictions[index], first[index]) for index in range(n_test)):
            return first, predictions, first_name
    return first, None, first_name


# ============================================================
# ATTEMPT 2 STRATEGY
# ============================================================

def _find_attempt_2(
    task: dict,
    a1: List[Grid],
    ranked_solvers: list,
    partial_cache: Optional[List[Tuple[List[Grid], str]]] = None,
    max_try: int = 25,
    profile: Optional[Dict[str, Any]] = None,
    routing: Optional[Dict[str, Any]] = None,
) -> List[Grid]:
    """
    Busca attempt_2 diferente de attempt_1.

    Prioridad:
    1. partial_cache ya calculado.
    2. solvers alternativos rankeados.
    3. fallback por familia.
    """
    n_test = len(task.get("test", []))

    # 1. Partial cache
    if partial_cache:
        normalized = []
        for item in partial_cache:
            try:
                if len(item) >= 4:
                    preds, name, frac, ptype = item[:4]
                elif len(item) == 3:
                    preds, name, frac = item
                elif len(item) == 2:
                    preds, name = item
                    frac = 0.0
                else:
                    continue
            except Exception:
                continue

            if preds and len(preds) == n_test:
                normalized.append((preds, name, float(frac)))

        normalized.sort(key=lambda x: x[2], reverse=True)

        for preds, name, frac in normalized:
            if any(
                not _eq(preds[i], a1[i])
                for i in range(min(len(preds), len(a1)))
            ):
                return preds

    # 2. Ranked solvers
    tried = 0

    for item in ranked_solvers:
        if tried >= max_try:
            break

        tried += 1

        explicit_mode = None

        if isinstance(item, tuple):
            if len(item) >= 4:
                _, fn, name, explicit_mode = item[:4]
            elif len(item) >= 3:
                _, fn, name = item[:3]
            elif len(item) >= 2:
                _, fn = item[:2]
                name = _solver_name(fn)
            else:
                continue
        else:
            fn = item
            name = _solver_name(fn)

        try:
            mode = explicit_mode

            if mode not in {"static", "dynamic"}:
                meta = get_solver_meta(name)
                mode = meta.get("mode")

            if mode not in {"static", "dynamic"}:
                mode = "dynamic" if _looks_dynamic_solver(name) else "static"

            preds = None

            if mode == "static":
                ok, frac = _score_static(fn, task)

                # Attempt_2 puede ser algo más laxo, pero no demasiado.
                if ok or frac >= 0.50:
                    preds = _apply_static_to_test(fn, task)

            else:
                ok, frac, dyn_preds = _score_dynamic(fn, task)

                if dyn_preds:
                    preds = dyn_preds

            if preds and len(preds) == n_test:
                if any(
                    not _eq(preds[i], a1[i])
                    for i in range(min(len(preds), len(a1)))
                ):
                    return preds

        except Exception:
            pass

    # 3. Family fallback
    if profile is not None and routing is not None:
        try:
            fb_preds, fb_name = _family_aware_fallback(task, profile, routing)

            if fb_preds and len(fb_preds) == n_test:
                if any(
                    not _eq(fb_preds[i], a1[i])
                    for i in range(min(len(fb_preds), len(a1)))
                ):
                    return fb_preds

        except Exception:
            pass

    return a1


# ============================================================
# OUTPUT FORMAT
# ============================================================

def _fmt(a1: List[Grid], a2: List[Grid], n: int) -> List[Dict]:
    fb = [[0]]
    preds = []

    for i in range(n):
        g1 = (_raw(a1[i]) if a1 and i < len(a1) else None) or fb
        g2 = (_raw(a2[i]) if a2 and i < len(a2) else None) or g1

        preds.append({
            "attempt_1": g1,
            "attempt_2": g2,
        })

    return preds


# ============================================================
# DSL RUNNER
# ============================================================

def _run_dsl_candidates(
    task: dict,
    max_seconds: Optional[float] = None,
) -> Tuple[
    Optional[List[Grid]],
    Optional[str],
    float,
    Optional[List[Grid]],
    Optional[str],
]:
    """
    Ejecuta DSL y devuelve:
      exact_preds, exact_name, best_partial_frac, partial_preds, partial_name
    """
    if not _DSL_AVAILABLE:
        return None, None, 0.0, None, None

    if os.environ.get("ARC_FAST_MODE", "0") == "1":
        return None, None, 0.0, None, None

    deadline = (
        time.monotonic() + max(0.0, float(max_seconds))
        if max_seconds is not None
        else None
    )

    best_partial_preds = None
    best_partial_name = None
    best_partial_frac = 0.0

    dsl_calls = []

    if _solve_task_dsl is not None:
        dsl_calls.append(("dsl", _solve_task_dsl))

    if _solve_with_dsl_multi is not None:
        dsl_calls.append(("dsl_multi", _solve_with_dsl_multi))

    if _solve_dsl_aggressive is not None:
        dsl_calls.append(("dsl_aggressive", _solve_dsl_aggressive))

    for default_name, fn in dsl_calls:
        # The DSL engines enforce their own internal deadlines.  This outer
        # deadline prevents starting another engine after the task budget has
        # already been exhausted.
        if deadline is not None and time.monotonic() >= deadline:
            break
        try:
            result = fn(task)
            ok, frac = _score_dsl(result, task)
            preds = _dsl_test_preds(result, task)

            if ok and preds:
                prog = None
                if isinstance(result, dict):
                    prog = result.get("program")

                if isinstance(prog, list) and prog:
                    name = str(prog[0])
                else:
                    name = default_name

                return preds, name, frac, best_partial_preds, best_partial_name

            if preds and frac > best_partial_frac:
                best_partial_preds = preds
                best_partial_name = default_name
                best_partial_frac = frac

        except Exception:
            pass

    return None, None, best_partial_frac, best_partial_preds, best_partial_name


# ============================================================
# MAIN SOLVE FUNCTION
# ============================================================

def solve_task(
    task: dict,
    solvers: list,
    dynamic_solvers: list,
    solver_stats: dict,
    use_routing: bool = True,
    max_static: int = 90,
    max_dynamic: int = 50,
    max_compositions: int = 500,
    max_seconds: Optional[float] = None,
    max_dsl_seconds: Optional[float] = None,
    enable_trace_logging: bool = False,
    return_meta: bool = False,
) -> Any:
    t0 = time.time()
    deadline = (
        time.monotonic() + max(0.0, float(max_seconds))
        if max_seconds is not None
        else None
    )
    n_test = max(len(task.get("test", [])), 1)

    meta: Dict[str, Any] = {
        "best_solver_name": None,
        "best_type": "fallback",
        "dsl_used": False,
        "elapsed_ms": 0.0,
        "routing_used": False,
        "top_family": None,
        "routed_families": [],
        "profiler_families": [],
        "profiler_subfamilies": [],
        "color_mapping_type": "unknown",
        "scale_factor": None,
        "executed_solvers": [],
        "partial_candidates": [],
        "reasoning_engine_used": False,
        "reasoning_engine_hypotheses": [],
        "reasoning_engine_selected": None,
    }

    partial_cache: List[Tuple[List[Grid], str]] = []

    def _mark_executed(name: str) -> None:
        if name not in meta["executed_solvers"]:
            meta["executed_solvers"].append(name)

    def _budget_exhausted() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def _remaining_seconds() -> Optional[float]:
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    def _ret(preds, mtype, mname, dsl=False):
        meta["best_type"] = mtype
        meta["best_solver_name"] = mname
        meta["dsl_used"] = dsl
        meta["elapsed_ms"] = (time.time() - t0) * 1000

        trace = make_task_trace(
            task_id=str(task.get("id") or task.get("task_id") or "unknown"),
            mode="ensemble",
            elapsed_ms=meta["elapsed_ms"],
            tier_used="reasoning_engine" if meta.get("reasoning_engine_used") else "ensemble_fallback",
            success=True,
            n_test_outputs=len(preds) if isinstance(preds, list) else None,
            selected_family=meta.get("top_family") or "unknown",
            selected_subfamily=mname,
            notes={
                "best_type": mtype,
                "best_solver_name": mname,
                "reasoning_engine_used": bool(meta.get("reasoning_engine_used")),
                "reasoning_engine_hypothesis_count": meta.get("reasoning_engine_hypothesis_count", 0),
                "reasoning_engine_selected": meta.get("reasoning_engine_selected"),
            },
        )
        if enable_trace_logging:
            append_task_trace(trace)
        return (preds, meta) if return_meta else preds

    # ========================================================
    # PASO 0: PROFILE + ROUTE + SCHEDULE
    # ========================================================
    profile: Dict[str, Any] = {}
    routing: Dict[str, Any] = {}
    static_ranked = []
    dynamic_ranked = []
    compositions_ranked = []

    if use_routing:
        try:
            profile = profile_task(task)
            routing = route_families(profile, solver_stats=solver_stats)

            schedule = schedule_candidates(
                static_solvers=solvers,
                dynamic_solvers=dynamic_solvers,
                profile=profile,
                routing=routing,
                solver_stats=solver_stats,
                max_static=max_static,
                max_dynamic=max_dynamic,
                max_compositions=max_compositions,
            )

            static_ranked = schedule.get("static_ranked", [])
            dynamic_ranked = schedule.get("dynamic_ranked", [])
            compositions_ranked = schedule.get("compositions_ranked", [])

            # ====== PHASE C: PRECONDITION GATING ======
            # Filter candidates by solver preconditions
            if _PRECONDITION_GATING_AVAILABLE:
                try:
                    filtered_schedule = {
                        "static_ranked": static_ranked,
                        "dynamic_ranked": dynamic_ranked,
                        "compositions_ranked": compositions_ranked,
                    }
                    filtered_schedule = filter_all_candidates(
                        filtered_schedule,
                        task,
                        family=routing.get("top_family", "unknown"),
                        verbose=False,
                    )
                    static_ranked = filtered_schedule.get("static_ranked", static_ranked)
                    dynamic_ranked = filtered_schedule.get("dynamic_ranked", dynamic_ranked)
                    compositions_ranked = filtered_schedule.get("compositions_ranked", compositions_ranked)
                except Exception:
                    # If gating fails, continue with unfiltered candidates
                    pass

            meta["routing_used"] = True
            meta["top_family"] = routing.get("top_family")
            meta["routed_families"] = profile.get("families", [])
            meta["profiler_families"] = profile.get("families", [])
            meta["profiler_subfamilies"] = profile.get("subfamilies", [])
            meta["color_mapping_type"] = profile.get("color_mapping_type", "unknown")
            meta["scale_factor"] = profile.get("scale_factor")

        except Exception:
            pass

    if not static_ranked:
        static_ranked = [(0.0, fn, _solver_name(fn)) for fn in solvers]

    if not dynamic_ranked:
        dynamic_ranked = [(0.0, fn, _solver_name(fn)) for fn in dynamic_solvers]

    # Separar DSL wrappers de dinámicos normales.
    dynamic_main_ranked = [
        item for item in dynamic_ranked
        if len(item) >= 3 and not _is_dsl_name(item[2])
    ]

    dynamic_dsl_ranked = [
        item for item in dynamic_ranked
        if len(item) >= 3 and _is_dsl_name(item[2])
    ]

    static_ranked_tagged = [
        (score, fn, name, "static")
        for score, fn, name in static_ranked
    ]

    dynamic_main_ranked_tagged = [
        (score, fn, name, "dynamic")
        for score, fn, name in dynamic_main_ranked
    ]

    dynamic_dsl_ranked_tagged = [
        (score, fn, name, "dynamic")
        for score, fn, name in dynamic_dsl_ranked
    ]

    # Para attempt_2: primero candidatos especializados, luego estáticos, DSL al final.
    all_ranked = (
        dynamic_main_ranked_tagged
        + static_ranked_tagged
        + dynamic_dsl_ranked_tagged
    )

    # ========================================================
    # PASO 1: DYNAMIC SOLVERS ESPECIALIZADOS
    # ========================================================
    best_d_preds = None
    best_d_name = None
    best_d_frac = 0.0
    exact_dynamic_candidates: List[Tuple[List[Grid], str]] = []

    for score, fn, name in dynamic_main_ranked[:max_dynamic]:
        if _budget_exhausted():
            break
        _mark_executed(name)

        try:
            ok, frac, test_preds = _score_dynamic(fn, task)
        except Exception:
            continue

        if test_preds is not None and len(test_preds) == len(task.get("test", [])):
            partial_cache.append((test_preds, name, frac, "dynamic"))

            meta["partial_candidates"].append({
                "name": name,
                "type": "dynamic",
                "frac": frac,
            })

        # Guard: broad overlay solver is useful as alternative,
        # but it overgeneralizes and was hijacking attempt_1.
        unsafe_first = {
            "solve_grid_overlay_dynamic",
        }

        if ok and test_preds is not None and name not in unsafe_first:
            # Keep searching for a distinct exact hypothesis.  ARC scores the
            # best of two attempts, so returning at the first hit discards
            # useful diversity on underdetermined training examples.
            if not any(
                all(_eq(test_preds[index], previous[index]) for index in range(n_test))
                for previous, _ in exact_dynamic_candidates
            ):
                exact_dynamic_candidates.append((test_preds, name))

            # Four independent exact programs are enough to fill two attempts
            # while keeping the extra budget bounded on easy tasks.
            if len(exact_dynamic_candidates) >= 4:
                break

        if (
            test_preds is not None
            and frac > best_d_frac
            and name not in UNRELIABLE_PARTIAL_SOLVERS
        ):
            best_d_preds = test_preds
            best_d_name = name
            best_d_frac = frac

    exact_a1, exact_a2, exact_name = _pick_diverse_exact_candidates(
        exact_dynamic_candidates,
        len(task.get("test", [])),
        profile=profile,
        routing=routing,
    )
    if exact_a1 is not None:
        if exact_a2 is None:
            exact_a2 = _find_attempt_2(
                task,
                exact_a1,
                all_ranked,
                partial_cache,
                max_try=12,
                profile=profile,
                routing=routing,
            )
        return _ret(_fmt(exact_a1, exact_a2, n_test), "dynamic", exact_name)

    # ========================================================
    # PASO 2: STATIC SOLVERS VALIDADOS
    # ========================================================
    best_s_preds = None
    best_s_name = None
    best_s_frac = 0.0

    for score, fn, name in static_ranked[:max_static]:
        if _budget_exhausted():
            break
        _mark_executed(name)

        try:
            ok, frac = _score_static(fn, task)
        except Exception:
            continue

        if ok:
            preds = _apply_static_to_test(fn, task)

            if preds:
                a2 = _find_attempt_2(
                    task,
                    preds,
                    all_ranked,
                    partial_cache,
                    max_try=8,
                    profile=profile,
                    routing=routing,
                )

                return _ret(_fmt(preds, a2, n_test), "static", name)

        elif frac > best_s_frac:
            preds = _apply_static_to_test(fn, task)

            if preds:
                best_s_preds = preds
                best_s_name = name
                best_s_frac = frac

                meta["partial_candidates"].append({
                    "name": name,
                    "type": "static",
                    "frac": frac,
                })
                partial_cache.append((preds, name, frac, "static"))

    # ========================================================
    # PASO 3: COMPOSITIONS
    # ========================================================
    best_c_preds = None
    best_c_name = None
    best_c_frac = max(best_s_frac, best_d_frac)

    for comp in compositions_ranked[:max_compositions]:
        if _budget_exhausted():
            break
        comp_score, f_fn, g_fn, f_name, g_name = comp
        comp_name = f"{f_name}|{g_name}"

        _mark_executed(comp_name)

        try:
            ok, frac = _score_composition(f_fn, g_fn, task)
        except Exception:
            continue

        if ok:
            preds = _apply_composition_to_test(f_fn, g_fn, task)

            if preds:
                a2 = _find_attempt_2(
                    task,
                    preds,
                    all_ranked,
                    partial_cache,
                    max_try=15,
                    profile=profile,
                    routing=routing,
                )

                return _ret(_fmt(preds, a2, n_test), "composition", comp_name)

        elif frac > best_c_frac:
            preds = _apply_composition_to_test(f_fn, g_fn, task)

            if preds:
                best_c_preds = preds
                best_c_name = comp_name
                best_c_frac = frac

                meta["partial_candidates"].append({
                    "name": comp_name,
                    "type": "composition",
                    "frac": frac,
                })
                partial_cache.append((preds, comp_name, frac, "composition"))

    # ========================================================
    # PASO 4: DSL
    # ========================================================
    dsl_candidate = None
    dsl_name = None
    dsl_frac = 0.0

    dsl_budget = _remaining_seconds()
    if max_dsl_seconds is not None:
        dsl_budget = min(
            float(max_dsl_seconds),
            dsl_budget if dsl_budget is not None else float(max_dsl_seconds),
        )
    exact_dsl_preds, exact_dsl_name, dsl_frac, dsl_candidate, dsl_name = _run_dsl_candidates(
        task,
        max_seconds=dsl_budget,
    )

    if exact_dsl_preds:
        a2 = _find_attempt_2(
            task,
            exact_dsl_preds,
            all_ranked,
            partial_cache,
            max_try=20,
            profile=profile,
            routing=routing,
        )

        return _ret(_fmt(exact_dsl_preds, a2, n_test), "dsl", exact_dsl_name, dsl=True)

    # Ejecutar wrappers DSL que hayan venido en dynamic_solvers, pero recién ahora.
    if os.environ.get("ARC_FAST_MODE", "0") != "1":
        for score, fn, name in dynamic_dsl_ranked[:10]:
            if _budget_exhausted():
                break
            _mark_executed(name)

            try:
                ok, frac, test_preds = _score_dynamic(fn, task)
            except Exception:
                continue

            if ok and test_preds is not None:
                a2 = _find_attempt_2(
                    task,
                    test_preds,
                    all_ranked,
                    partial_cache,
                    max_try=20,
                    profile=profile,
                    routing=routing,
                )

                return _ret(_fmt(test_preds, a2, n_test), "dsl_dynamic", name, dsl=True)

            if test_preds is not None and frac > dsl_frac:
                dsl_candidate = test_preds
                dsl_name = name
                dsl_frac = frac

                meta["partial_candidates"].append({
                    "name": name,
                    "type": "dsl_partial",
                    "frac": frac,
                })
                partial_cache.append((test_preds, name, frac, "dsl_partial"))

    # ========================================================
    # PASO 5: BEST PARTIAL
    # ========================================================
    candidates = []

    if best_d_preds is not None:
        candidates.append((best_d_preds, best_d_name, best_d_frac, "dynamic_partial"))

    if best_s_preds is not None:
        candidates.append((best_s_preds, best_s_name, best_s_frac, "static_partial"))

    if best_c_preds is not None:
        candidates.append((best_c_preds, best_c_name, best_c_frac, "composition_partial"))

    if dsl_candidate is not None:
        candidates.append((dsl_candidate, dsl_name, dsl_frac, "dsl_partial"))

    valid_candidates = [
        (p, n, f, t)
        for p, n, f, t in candidates
        if p is not None
        and len(p) == len(task.get("test", []))
        and all(_valid(g) for g in p)
        and f >= MIN_PARTIAL_FRAC
        and n not in UNRELIABLE_PARTIAL_SOLVERS
    ]

    # Penalización suave al DSL parcial.
    def _partial_key(item):
        preds, name, frac, mtype = item
        penalty = 0.0

        if "dsl" in str(mtype):
            penalty += 0.10

        if "static" in str(mtype):
            penalty += 0.03

        return frac - penalty

    valid_candidates.sort(key=_partial_key, reverse=True)

    for preds, name, frac, mtype in valid_candidates:
        a2 = _find_attempt_2(
            task,
            preds,
            all_ranked,
            partial_cache,
            max_try=15,
            profile=profile,
            routing=routing,
        )

        return _ret(_fmt(preds, a2, n_test), mtype, name)

    # ========================================================
    # PASO 6: FAMILY-AWARE FALLBACK
    # ========================================================
    # Run the small compositional reasoner before heuristics such as
    # crop/identity.  Those heuristics always return a grid and previously
    # made this exact, train-validated route unreachable for routed tasks.
    try:
        if _budget_exhausted():
            raise TimeoutError("task budget exhausted before reasoning")
        reasoning_engine = ReasoningEngine()
        reasoning_result = reasoning_engine.reason(task)
        hypotheses = reasoning_result.get("hypotheses", [])
        best_h = reasoning_result.get("best_hypothesis", {})
        meta["reasoning_engine_used"] = True
        meta["reasoning_engine_hypotheses"] = hypotheses
        meta["reasoning_engine_selected"] = best_h
        meta["reasoning_engine_hypothesis_count"] = len(hypotheses)
        best_score = float(best_h.get("score", 0.0)) if isinstance(best_h, dict) else 0.0
        meta["reasoning_engine_best_score"] = best_score
        predictions = reasoning_result.get("predictions", [])

        if (
            isinstance(best_h, dict)
            and best_score >= 1.0
            and isinstance(predictions, list)
            and len(predictions) == len(task.get("test", []))
            and all(_valid(prediction) for prediction in predictions)
        ):
            best_name = best_h.get("name", "unknown")
            return _ret(
                _fmt(predictions, predictions, n_test),
                "reasoning",
                f"reasoning_engine:{best_name}",
            )
    except Exception:
        meta["reasoning_engine_used"] = False

    if routing:
        fb_preds, fb_name = _family_aware_fallback(task, profile, routing)
        promoted = _pick_two_preferred_cached_candidates(
            partial_cache, len(task.get("test", []))
        )

        # Política fuerte:
        # si hay candidatos reales de solver, úsarlos como attempt_1/attempt_2
        # antes de caer a fallback.
        if promoted:
            a1_preds, a1_name = promoted[0]
            a2 = None

            if len(promoted) > 1:
                a2 = promoted[1][0]

            if a2 is None and fb_preds and len(fb_preds) == len(task.get("test", [])):
                different = any(
                    not _eq(a1_preds[i], fb_preds[i])
                    for i in range(min(len(a1_preds), len(fb_preds)))
                )
                if different:
                    a2 = fb_preds

            if a2 is None:
                a2 = _find_attempt_2(
                    task,
                    a1_preds,
                    all_ranked,
                    partial_cache,
                    max_try=25,
                    profile=profile,
                    routing=routing,
                )

            return _ret(_fmt(a1_preds, a2, n_test), "promoted_partial", a1_name)

        if fb_name == "fallback_frame_interior":
            fb_preds = None
            fb_name = ""

        if fb_preds and len(fb_preds) == len(task.get("test", [])):
            a2 = _find_attempt_2(
                task,
                fb_preds,
                all_ranked,
                partial_cache,
                max_try=25,
                profile=profile,
                routing=routing,
            )
            return _ret(_fmt(fb_preds, a2, n_test), fb_name, fb_name)

    # ========================================================
    # PASO 7: REASONING ENGINE (último recurso antes de fallback)
    # ========================================================
    try:
        if _budget_exhausted():
            raise TimeoutError("task budget exhausted before reasoning")
        reasoning_engine = ReasoningEngine()
        reasoning_result = reasoning_engine.reason(task)
        hypotheses = reasoning_result.get("hypotheses", [])
        best_h = reasoning_result.get("best_hypothesis", {})
        meta["reasoning_engine_used"] = True
        meta["reasoning_engine_hypotheses"] = hypotheses
        meta["reasoning_engine_selected"] = best_h
        meta["reasoning_engine_hypothesis_count"] = len(hypotheses)
        meta["reasoning_engine_best_score"] = float(best_h.get("score", 0.0)) if isinstance(best_h, dict) else 0.0

        if best_h and isinstance(best_h, dict):
            best_name = best_h.get("name", "identity")
            best_score = float(best_h.get("score", 0.0))
            predictions = reasoning_result.get("predictions", [])
            if predictions and best_score >= 0.5:
                meta["best_solver_name"] = f"reasoning_engine:{best_name}"
                meta["best_type"] = "reasoning"
                meta["elapsed_ms"] = (time.time() - t0) * 1000

                trace = make_task_trace(
                    task_id=str(task.get("id") or task.get("task_id") or "unknown"),
                    mode="ensemble",
                    elapsed_ms=meta["elapsed_ms"],
                    tier_used="reasoning_engine",
                    success=True,
                    n_test_outputs=len(predictions),
                    selected_family="reasoning",
                    selected_subfamily=best_name,
                    notes={
                        "reasoning_engine_used": True,
                        "reasoning_engine_score": best_score,
                        "reasoning_engine_hypothesis_count": len(hypotheses),
                        "reasoning_engine_hypotheses": hypotheses,
                        "reasoning_engine_selected": best_name,
                    },
                )
                if enable_trace_logging:
                    append_task_trace(trace)
                return _ret(
                    _fmt(predictions, predictions, n_test),
                    "reasoning",
                    f"reasoning_engine:{best_name}",
                )
    except Exception:
        meta["reasoning_engine_used"] = False
        meta["reasoning_engine_hypotheses"] = []
        meta["reasoning_engine_selected"] = None
        meta["reasoning_engine_hypothesis_count"] = 0
        meta["reasoning_engine_best_score"] = 0.0

    # ========================================================
    # PASO 8: IDENTITY FALLBACK
    # ========================================================
    if _identity_validates_train(task):
        fb_preds = []

        for ex in task.get("test", []):
            inp = _test_input(ex)

            if inp and _valid(inp):
                fb_preds.append(inp)
            else:
                fb_preds.append([[0]])

        a2 = _find_attempt_2(
            task,
            fb_preds,
            all_ranked,
            partial_cache,
            max_try=25,
            profile=profile,
            routing=routing,
        )
        return _ret(
            _fmt(fb_preds, a2, n_test),
            "fallback_identity",
            "identity_fallback",
        )

    # ========================================================
    # PASO 9: ZERO SHAPE FALLBACK
    # ========================================================
    zero_fb = []

    for pair in task.get("test", []):
        inp = _test_input(pair)

        if inp and len(inp) > 0 and len(inp[0]) > 0:
            zero_fb.append([[0 for _ in row] for row in inp])
        else:
            zero_fb.append([[0]])

    a2 = _find_attempt_2(
        task,
        zero_fb,
        all_ranked,
        partial_cache,
        max_try=25,
        profile=profile,
        routing=routing,
    )
    return _ret(
        _fmt(zero_fb, a2, n_test),
        "fallback_zero_shape",
        "zero_shape_fallback",
    )


__all__ = ["solve_task"]
