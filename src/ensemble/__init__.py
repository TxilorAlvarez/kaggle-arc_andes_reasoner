"""
src/ensemble/__init__.py - v6 ENHANCED

ANDES REASONER ensemble principal.
Conecta: profile -> routing -> scheduling -> ejecucion -> ranking -> fallback inteligente.

Fase 13 changes:
- meta includes routed_families + profiler_families (fixes "unknown" in traces)
- _family_aware_fallback covers all families (was missing expansion, mask, etc.)
- _find_attempt_2 improved: lower threshold for statics, uses partial dynamic cache
- scale-aware fallback for expansion tasks
- _score_dynamic returns preds even for partial matches (better attempt_2)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple, Callable

from src.task_profile import profile_task
from src.family_router import route_families
from src.candidate_scheduler import schedule_candidates
from src.solver_registry import get_solver_name, get_solver_meta

_DSL_AVAILABLE = False
_solve_task_dsl = None

try:
    from src.dsl.search import solve_task_dsl
    _solve_task_dsl = solve_task_dsl
    _DSL_AVAILABLE = True
except Exception:
    pass

Grid = List[List[int]]


# ============================================================
# GRID UTILITIES
# ============================================================

def _raw(grid: Any) -> Optional[Grid]:
    if grid is None:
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
    a, b = _raw(a), _raw(b)
    if a is None or b is None:
        return False
    if len(a) != len(b):
        return False
    return all(list(ra) == list(rb) for ra, rb in zip(a, b))


def _valid(g) -> bool:
    g = _raw(g)
    if g is None or not isinstance(g, list) or len(g) == 0:
        return False
    if not isinstance(g[0], list) or len(g[0]) == 0:
        return False
    return True


def _valid_nontrivial(g) -> bool:
    g = _raw(g)
    if not _valid(g):
        return False
    if len(g) == 1 and len(g[0]) == 1:
        return False
    return True


def _solver_name(fn) -> str:
    return getattr(fn, "__name__", str(fn))


# ============================================================
# TRAIN VALIDATION HELPERS
# ============================================================

def _identity_validates_train(task: dict) -> bool:
    for pair in task.get("train", []):
        inp = _raw(pair.get("input"))
        out = _raw(pair.get("output"))
        if inp is None or out is None or not _eq(inp, out):
            return False
    return True


def _score_dsl(dsl_result: dict, task: dict) -> Tuple[bool, float]:
    if not dsl_result:
        return False, 0.0
    train_preds = dsl_result.get("train_predictions", [])
    train_pairs = task.get("train", [])
    if not train_preds or not train_pairs:
        return False, 0.0
    n = min(len(train_preds), len(train_pairs))
    correct = sum(
        1 for i in range(n)
        if _eq(_raw(train_preds[i]), _raw(train_pairs[i].get("output")))
    )
    frac = correct / n if n else 0.0
    return frac == 1.0, frac


def _dsl_test_preds(dsl_result: dict, task: dict) -> Optional[List[Grid]]:
    if not dsl_result:
        return None
    preds = dsl_result.get("test_predictions", [])
    n_test = len(task.get("test", []))
    if len(preds) != n_test:
        return None
    result = []
    for p in preds:
        p = _raw(p)
        if not _valid_nontrivial(p):
            return None
        result.append(p)
    return result or None


def _score_static(fn: Callable, task: dict) -> Tuple[bool, float]:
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
        inp = _raw(pair.get("input"))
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
    try:
        result = fn(task)
    except Exception:
        return False, 0.0, None

    if not isinstance(result, dict):
        return False, 0.0, None

    train_preds = result.get("train_predictions", [])
    train_pairs = task.get("train", [])
    if not train_preds or not train_pairs:
        return False, 0.0, None

    n = min(len(train_preds), len(train_pairs))
    if n == 0:
        return False, 0.0, None

    correct = sum(
        1 for i in range(n)
        if _eq(_raw(train_preds[i]), _raw(train_pairs[i].get("output")))
    )
    frac = correct / n

    # Extract test predictions even for partial matches (for attempt_2)
    test_preds = result.get("test_predictions", [])
    n_test = len(task.get("test", []))

    extracted = None
    if len(test_preds) == n_test:
        _extracted = []
        all_valid = True
        for p in test_preds:
            p = _raw(p)
            if not _valid(p):
                all_valid = False
                break
            _extracted.append(p)
        if all_valid and _extracted:
            extracted = _extracted

    if frac < 1.0:
        return False, frac, extracted

    return True, frac, extracted


# ============================================================
# COMPOSITION HELPERS
# ============================================================

def _score_composition(f_fn: Callable, g_fn: Callable, task: dict) -> Tuple[bool, float]:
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
            intermediate = g_fn(inp)
            intermediate = _raw(intermediate)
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
    f_fn: Callable, g_fn: Callable, task: dict
) -> Optional[List[Grid]]:
    results = []
    for pair in task.get("test", []):
        inp = _raw(pair.get("input"))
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
    """Scale a grid up by an integer factor."""
    result = []
    for row in grid:
        new_row = []
        for v in row:
            new_row.extend([v] * factor)
        for _ in range(factor):
            result.append(list(new_row))
    return result


def _family_aware_fallback(
    task: dict, profile: dict, routing: dict,
) -> Tuple[Optional[List[Grid]], str]:
    """
    Produce a family-aware fallback prediction.
    Covers ALL known families with best-guess heuristics.
    """
    top_family = routing.get("top_family", "")
    test_inputs = [_raw(ex.get("input")) for ex in task.get("test", [])]

    if not test_inputs:
        return None, ""

    # --- Extraction / Compression: crop to non-zero content ---
    if top_family in ("compression", "extraction"):
        results = []
        for inp in test_inputs:
            if inp is None:
                results.append(None)
                continue
            cropped = _crop_to_content(inp)
            if cropped and _valid_nontrivial(cropped):
                results.append(cropped)
            else:
                results.append(None)
        if all(r is not None for r in results):
            return results, "fallback_crop_content"

    # --- Frame: extract interior ---
    if top_family == "frame":
        results = []
        for inp in test_inputs:
            if inp is None:
                results.append(None)
                continue
            interior = _extract_interior(inp)
            if interior and _valid_nontrivial(interior):
                results.append(interior)
            else:
                results.append(None)
        if all(r is not None for r in results):
            return results, "fallback_frame_interior"

    # --- Expansion / Scale: scale up if factor known ---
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
        results = []
        for inp in test_inputs:
            if inp and _valid_nontrivial(inp):
                results.append(inp)
            else:
                results.append(None)
        if all(r is not None for r in results):
            return results, "fallback_identity_expansion"

    # --- Color contextual / Shape preserving: identity (same shape) ---
    if top_family in ("color_contextual", "shape_preserving"):
        results = []
        for inp in test_inputs:
            if inp and _valid_nontrivial(inp):
                results.append(inp)
            else:
                results.append(None)
        if all(r is not None for r in results):
            return results, "fallback_identity_shape"

    # --- Mask: try crop, then identity ---
    if top_family == "mask":
        results = []
        for inp in test_inputs:
            if inp is None:
                results.append(None)
                continue
            cropped = _crop_to_content(inp)
            if cropped and _valid_nontrivial(cropped):
                results.append(cropped)
            elif _valid_nontrivial(inp):
                results.append(inp)
            else:
                results.append(None)
        if all(r is not None for r in results):
            return results, "fallback_mask_crop"

    # --- Pattern / Outlier / Object relation / Correspondence / Projection / DSL ---
    if top_family in (
        "pattern", "outlier", "object_relation", "correspondence",
        "projection", "dsl",
    ):
        results = []
        for inp in test_inputs:
            if inp and _valid_nontrivial(inp):
                results.append(inp)
            else:
                results.append(None)
        if all(r is not None for r in results):
            return results, "fallback_identity_pattern"

    return None, ""


# ============================================================
# ATTEMPT 2 STRATEGY
# ============================================================

def _find_attempt_2(
    task: dict,
    a1: List[Grid],
    ranked_solvers: list,
    partial_cache: Optional[List[Tuple[List[Grid], str]]] = None,
    max_try: int = 25,
) -> List[Grid]:
    """
    Find a second attempt that differs from attempt_1.
    Uses cached partial results first (cheap), then tries ranked solvers.
    """
    n_test = len(task.get("test", []))

    # First: check cached partial results (already computed, no cost)
    if partial_cache:
        for preds, name in partial_cache:
            if preds and len(preds) == n_test:
                if any(not _eq(preds[i], a1[i]) for i in range(min(len(preds), len(a1)))):
                    return preds

    # Second: try ranked solvers
    tried = 0
    for item in ranked_solvers:
        if tried >= max_try:
            break
        tried += 1

        if isinstance(item, tuple) and len(item) >= 2:
            fn = item[1]
            name = item[2] if len(item) >= 3 else _solver_name(fn)
        else:
            fn = item
            name = _solver_name(fn)

        try:
            solver_meta = get_solver_meta(name)
            mode = solver_meta.get("mode", "static")

            preds = None
            if mode == "static":
                ok, frac = _score_static(fn, task)
                if frac >= 0.3:
                    preds = _apply_static_to_test(fn, task)
            else:
                ok, frac, dyn_preds = _score_dynamic(fn, task)
                if dyn_preds:
                    preds = dyn_preds

            if preds and len(preds) == n_test and any(
                not _eq(preds[i], a1[i])
                for i in range(min(len(preds), len(a1)))
            ):
                return preds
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
        preds.append({"attempt_1": g1, "attempt_2": g2})
    return preds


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
    return_meta: bool = False,
) -> Any:
    t0 = time.time()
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
    }

    # Cache for partial dynamic results (used by attempt_2)
    partial_cache: List[Tuple[List[Grid], str]] = []

    def _ret(preds, mtype, mname, dsl=False):
        meta["best_type"] = mtype
        meta["best_solver_name"] = mname
        meta["dsl_used"] = dsl
        meta["elapsed_ms"] = (time.time() - t0) * 1000
        return (preds, meta) if return_meta else preds

    # ── PASO 0: PROFILE + ROUTE + SCHEDULE ───────────────
    profile = {}
    routing = {}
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
            meta["routing_used"] = True
            meta["top_family"] = routing.get("top_family")
            # Fase 13: include full routing info for trace analysis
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

    all_ranked = static_ranked + dynamic_ranked

    # ── PASO 1: DSL ──────────────────────────────────────
    dsl_candidate = None
    dsl_frac = 0.0
    dsl_name = None

    if _DSL_AVAILABLE and _solve_task_dsl is not None:
        try:
            dsl_result = _solve_task_dsl(task)
            ok, frac = _score_dsl(dsl_result, task)
            if ok:
                a1 = _dsl_test_preds(dsl_result, task)
                if a1:
                    prog = dsl_result.get("program", ["dsl"])
                    pname = prog[0] if prog else "dsl"
                    a2 = _find_attempt_2(task, a1, all_ranked, partial_cache, 15)
                    return _ret(_fmt(a1, a2, n_test), "dsl", pname, dsl=True)
            if frac > dsl_frac:
                a1 = _dsl_test_preds(dsl_result, task)
                if a1:
                    dsl_candidate = a1
                    dsl_frac = frac
                    prog = dsl_result.get("program", ["dsl"])
                    dsl_name = prog[0] if prog else "dsl"
        except Exception:
            pass

    # ── PASO 2: STATIC SOLVERS (ranked) ──────────────────
    best_s_preds = best_s_name = None
    best_s_frac = 0.0

    for score, fn, name in static_ranked[:max_static]:
        try:
            ok, frac = _score_static(fn, task)
        except Exception:
            continue
        if ok:
            preds = _apply_static_to_test(fn, task)
            if preds:
                a2 = _find_attempt_2(task, preds, all_ranked, partial_cache, 20)
                return _ret(_fmt(preds, a2, n_test), "static", name)
        elif frac > best_s_frac:
            preds = _apply_static_to_test(fn, task)
            if preds:
                best_s_preds, best_s_name, best_s_frac = preds, name, frac

    # ── PASO 3: DYNAMIC SOLVERS (ranked) ─────────────────
    best_d_preds = best_d_name = None
    best_d_frac = best_s_frac

    for score, fn, name in dynamic_ranked[:max_dynamic]:
        try:
            ok, frac, test_preds = _score_dynamic(fn, task)
        except Exception:
            continue
        if ok and test_preds is not None:
            a2 = _find_attempt_2(task, test_preds, all_ranked, partial_cache, 15)
            return _ret(_fmt(test_preds, a2, n_test), "dynamic", name)
        elif test_preds is not None and frac > 0:
            # Cache partial results for attempt_2
            partial_cache.append((test_preds, name))
            if frac > best_d_frac:
                best_d_preds, best_d_name, best_d_frac = test_preds, name, frac

    # ── PASO 4: COMPOSITIONS (ranked) ────────────────────
    best_c_preds = best_c_name = None
    best_c_frac = max(best_s_frac, best_d_frac)

    for comp in compositions_ranked[:max_compositions]:
        comp_score, f_fn, g_fn, f_name, g_name = comp
        try:
            ok, frac = _score_composition(f_fn, g_fn, task)
        except Exception:
            continue
        if ok:
            preds = _apply_composition_to_test(f_fn, g_fn, task)
            if preds:
                comp_name = f"{f_name}|{g_name}"
                a2 = _find_attempt_2(task, preds, all_ranked, partial_cache, 10)
                return _ret(_fmt(preds, a2, n_test), "composition", comp_name)
        elif frac > best_c_frac:
            preds = _apply_composition_to_test(f_fn, g_fn, task)
            if preds:
                best_c_preds = preds
                best_c_name = f"{f_name}|{g_name}"
                best_c_frac = frac

    # ── PASO 5: BEST PARTIAL ─────────────────────────────
    candidates = []
    if dsl_candidate is not None:
        candidates.append((dsl_candidate, dsl_name, dsl_frac, "dsl_partial"))
    if best_c_preds is not None:
        candidates.append((best_c_preds, best_c_name, best_c_frac, "composition_partial"))
    if best_d_preds is not None:
        candidates.append((best_d_preds, best_d_name, best_d_frac, "dynamic_partial"))
    if best_s_preds is not None:
        candidates.append((best_s_preds, best_s_name, best_s_frac, "static_partial"))

    valid_candidates = [
        (p, n, f, t) for p, n, f, t in candidates
        if p is not None and len(p) == n_test
        and all(_valid_nontrivial(g) for g in p)
    ]
    valid_candidates.sort(key=lambda x: x[2], reverse=True)

    for preds, name, frac, mtype in valid_candidates:
        # Use partial_cache for attempt_2
        a2 = _find_attempt_2(task, preds, all_ranked, partial_cache, 10)
        return _ret(_fmt(preds, a2, n_test), mtype, name)

    # ── PASO 6: FAMILY-AWARE FALLBACK ────────────────────
    if routing:
        fb_preds, fb_name = _family_aware_fallback(task, profile, routing)
        if fb_preds and len(fb_preds) == n_test:
            return _ret(_fmt(fb_preds, fb_preds, n_test), fb_name, fb_name)

    # ── PASO 7: IDENTITY FALLBACK ────────────────────────
    if _identity_validates_train(task):
        fb_preds = []
        for ex in task.get("test", []):
            inp = _raw(ex.get("input"))
            if inp and _valid_nontrivial(inp):
                fb_preds.append(inp)
            else:
                fb_preds.append([[0]])
        return _ret(_fmt(fb_preds, fb_preds, n_test), "fallback_identity", "identity_fallback")

    # ── PASO 8: ZERO SHAPE FALLBACK ──────────────────────
    zero_fb = []
    for pair in task.get("test", []):
        inp = _raw(pair.get("input"))
        if inp and len(inp) > 0 and len(inp[0]) > 0:
            zero_fb.append([[0 for _ in row] for row in inp])
        else:
            zero_fb.append([[0]])

    return _ret(_fmt(zero_fb, zero_fb, n_test), "fallback_zero_shape", "zero_shape_fallback")


__all__ = ["solve_task"]