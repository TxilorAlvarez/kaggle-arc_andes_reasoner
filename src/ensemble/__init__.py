"""
src/ensemble/__init__.py - v4 FIXED
DSL ahora puede ganar con soluciones parciales
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Tuple

# ── DSL ──────────────────────────────────────────────────────
_DSL_AVAILABLE = False
_solve_task_dsl = None

try:
    from src.dsl.search import solve_task_dsl
    _solve_task_dsl = solve_task_dsl
    _DSL_AVAILABLE = True
except Exception as e:
    print(f"[ensemble] DSL no disponible: {e}")

Grid = List[List[int]]

# ── GRID HELPERS ─────────────────────────────────────────────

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

def _valid(grid: Any) -> bool:
    g = _raw(grid)
    if g is None or len(g) == 0 or len(g[0]) == 0:
        return False
    return g != [[0]]

def _rot90(g: Grid) -> Grid:
    if not g or not g[0]:
        return g
    return [list(row) for row in zip(*g[::-1])]

# ── EVALUAR DSL ──────────────────────────────────────────────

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
        if not _valid(p):
            return None
        result.append(p)
    return result or None

# ── EVALUAR SOLVER ESTÁTICO ──────────────────────────────────

def _score_static(fn, task: dict) -> Tuple[bool, float]:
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

def _apply_static_to_test(fn, task: dict) -> Optional[List[Grid]]:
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

# ── EVALUAR SOLVER DINÁMICO ──────────────────────────────────

def _score_dynamic(fn, task: dict) -> Tuple[bool, float, Optional[List[Grid]]]:
    try:
        result = fn(task)
        if not isinstance(result, dict):
            return _score_static(fn, task) + (None,)
    except Exception:
        return False, 0.0, None
    
    train_preds = result.get("train_predictions", [])
    train_pairs = task.get("train", [])
    if not train_preds or not train_pairs:
        return False, 0.0, None
    
    n = min(len(train_preds), len(train_pairs))
    correct = sum(
        1 for i in range(n)
        if _eq(_raw(train_preds[i]), _raw(train_pairs[i].get("output")))
    )
    frac = correct / n if n else 0.0
    
    if frac < 1.0:
        return False, frac, None
    
    test_preds = result.get("test_predictions", [])
    n_test = len(task.get("test", []))
    if len(test_preds) != n_test:
        return False, frac, None
    
    extracted = []
    for p in test_preds:
        p = _raw(p)
        if not _valid(p):
            return False, frac, None
        extracted.append(p)
    
    return True, 1.0, extracted

def _apply_dynamic_to_test(fn, task: dict) -> Optional[List[Grid]]:
    try:
        result = fn(task)
        if isinstance(result, dict):
            test_preds = result.get("test_predictions", [])
            n_test = len(task.get("test", []))
            if len(test_preds) == n_test:
                extracted = []
                for p in test_preds:
                    p = _raw(p)
                    if not _valid(p):
                        return None
                    extracted.append(p)
                return extracted or None
    except Exception:
        pass
    return _apply_static_to_test(fn, task)

# ── BUSCAR ATTEMPT_2 ─────────────────────────────────────────

def _find_attempt_2(task: dict, a1: List[Grid], solvers: list, max_try: int = 20) -> List[Grid]:
    tried = 0
    for fn in solvers:
        if tried >= max_try:
            break
        tried += 1
        try:
            ok, frac = _score_static(fn, task)
            if not ok and frac < 0.5:
                continue
            preds = _apply_static_to_test(fn, task)
            if preds and any(
                not _eq(preds[i], a1[i])
                for i in range(min(len(preds), len(a1)))
            ):
                return preds
        except Exception:
            pass
    return a1

# ── FORMATEAR OUTPUT ─────────────────────────────────────────

def _fmt(a1: List[Grid], a2: List[Grid], n: int) -> List[Dict]:
    fb = [[0]]
    preds = []
    for i in range(n):
        g1 = (_raw(a1[i]) if a1 and i < len(a1) else None) or fb
        g2 = (_raw(a2[i]) if a2 and i < len(a2) else None) or g1
        preds.append({"attempt_1": g1, "attempt_2": g2})
    return preds

# ── TRANSFORMACIONES PARA COMPOSICIONES ──────────────────────

TRANSFORMS = [
    ("rot90",  lambda g: _rot90(g)),
    ("rot180", lambda g: _rot90(_rot90(g))),
    ("rot270", lambda g: _rot90(_rot90(_rot90(g)))),
    ("flip_h", lambda g: [row[::-1] for row in g]),
    ("flip_v", lambda g: g[::-1]),
    ("transp", lambda g: [list(r) for r in zip(*g)] if g and g[0] else g),
]

# ── SOLVE_TASK PRINCIPAL (REVISADO) ──────────────────────────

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
    
    meta = {
        "best_solver_name": None,
        "best_type": "fallback",
        "dsl_used": False,
        "elapsed_ms": 0.0,
    }
    
    def _ret(preds, mtype, mname, dsl=False):
        meta["best_type"] = mtype
        meta["best_solver_name"] = mname
        meta["dsl_used"] = dsl
        meta["elapsed_ms"] = (time.time() - t0) * 1000
        return (preds, meta) if return_meta else preds
    
    # ── 1. DSL (ahora acepta parciales) ──────────────────────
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
                    a2 = _find_attempt_2(task, a1, solvers, 15)
                    return _ret(_fmt(a1, a2, n_test), "dsl", pname, dsl=True)
            # Guardar parcial si es mejor que nada
            if frac > dsl_frac:
                a1 = _dsl_test_preds(dsl_result, task)
                if a1:
                    dsl_candidate = a1
                    dsl_frac = frac
                    prog = dsl_result.get("program", ["dsl"])
                    dsl_name = prog[0] if prog else "dsl"
        except Exception:
            pass
    
    # ── 2. ESTÁTICOS ─────────────────────────────────────────
    best_s_preds = best_s_name = None
    best_s_frac = 0.0
    
    for fn in solvers[:max_static]:
        name = getattr(fn, "__name__", str(fn))
        try:
            ok, frac = _score_static(fn, task)
        except Exception:
            continue
        if ok:
            preds = _apply_static_to_test(fn, task)
            if preds:
                best_s_preds, best_s_name, best_s_frac = preds, name, 1.0
                break
        elif frac > best_s_frac:
            preds = _apply_static_to_test(fn, task)
            if preds:
                best_s_preds, best_s_name, best_s_frac = preds, name, frac
    
    if best_s_frac == 1.0:
        a2 = _find_attempt_2(task, best_s_preds, solvers, 20)
        return _ret(_fmt(best_s_preds, a2, n_test), "static", best_s_name)
    
    # ── 3. DINÁMICOS ─────────────────────────────────────────
    best_d_preds = best_d_name = None
    best_d_frac = best_s_frac
    
    for fn in dynamic_solvers[:max_dynamic]:
        name = getattr(fn, "__name__", str(fn))
        try:
            ok, frac, test_preds = _score_dynamic(fn, task)
        except Exception:
            continue
        if ok and test_preds is not None:
            best_d_preds, best_d_name, best_d_frac = test_preds, name, 1.0
            break
        elif ok and test_preds is None:
            preds = _apply_dynamic_to_test(fn, task)
            if preds:
                best_d_preds, best_d_name, best_d_frac = preds, name, 1.0
                break
        elif frac > best_d_frac:
            preds = _apply_dynamic_to_test(fn, task)
            if preds:
                best_d_preds, best_d_name, best_d_frac = preds, name, frac
    
    if best_d_frac == 1.0:
        a2 = _find_attempt_2(task, best_d_preds, solvers, 15)
        return _ret(_fmt(best_d_preds, a2, n_test), "dynamic", best_d_name)
    
    # ── 4. MEJOR PARCIAL (INCLUYE DSL) ───────────────────────
    # Ordenar por frac, luego por tipo (dsl primero)
    candidates = []
    if dsl_candidate is not None:
        candidates.append((dsl_candidate, dsl_name, dsl_frac, "dsl_partial"))
    if best_d_preds is not None:
        candidates.append((best_d_preds, best_d_name, best_d_frac, "dynamic_partial"))
    if best_s_preds is not None:
        candidates.append((best_s_preds, best_s_name, best_s_frac, "static_partial"))
    
    # Filtrar y ordenar
    valid_candidates = [(p, n, f, t) for p, n, f, t in candidates 
                       if p is not None and len(p) == n_test]
    valid_candidates.sort(key=lambda x: x[2], reverse=True)  # por frac descendente
    
    for preds, name, frac, mtype in valid_candidates:
        return _ret(_fmt(preds, preds, n_test), mtype, name)
    
    # ── 5. FALLBACK ──────────────────────────────────────────
    fb = [{"attempt_1": [[0]], "attempt_2": [[0]]}] * n_test
    return _ret(fb, "fallback", None)

__all__ = ["solve_task"]