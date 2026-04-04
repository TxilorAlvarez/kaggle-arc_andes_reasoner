"""
src/ensemble.py

Ensemble principal de ANDES REASONER.
Orquesta todos los solvers en pipeline tiered con DSL integrado.
"""

from __future__ import annotations

import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

# ============================================================
# DSL IMPORT (opcional pero prioritario)
# ============================================================

_DSL_AVAILABLE = False
_solve_task_dsl = None
_solve_dsl_aggressive = None

try:
    from src.dsl.search import solve_task_dsl, solve_dsl_aggressive
    _solve_task_dsl = solve_task_dsl
    _solve_dsl_aggressive = solve_dsl_aggressive
    _DSL_AVAILABLE = True
except Exception:
    pass


# ============================================================
# TIPOS
# ============================================================

Grid = List[List[int]]
Prediction = Dict[str, Grid]


# ============================================================
# HELPERS DE GRID
# ============================================================

def _ensure_raw(grid: Any) -> Optional[Grid]:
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


def _same_grid(a: Any, b: Any) -> bool:
    a = _ensure_raw(a)
    b = _ensure_raw(b)
    if a is None or b is None:
        return False
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if list(ra) != list(rb):
            return False
    return True


def _grid_valid(grid: Any) -> bool:
    g = _ensure_raw(grid)
    if g is None or len(g) == 0:
        return False
    if len(g[0]) == 0:
        return False
    if g == [[0]]:
        return False
    return True


# ============================================================
# VALIDACIÓN DE SOLUCIÓN CONTRA TRAIN
# ============================================================

def _validates_on_train(solver_fn, task: dict) -> Tuple[bool, float]:
    """
    Ejecuta solver_fn en cada par de train.
    Retorna (all_correct, fraction_correct).
    """
    train = task.get("train", [])
    if not train:
        return False, 0.0

    correct = 0
    for pair in train:
        inp = _ensure_raw(pair.get("input"))
        out = _ensure_raw(pair.get("output"))
        if inp is None or out is None:
            continue
        try:
            pred = solver_fn(inp)
            if _same_grid(pred, out):
                correct += 1
        except Exception:
            pass

    frac = correct / len(train)
    return frac == 1.0, frac


def _validates_dsl_result(dsl_result: dict, task: dict) -> Tuple[bool, float]:
    """Valida el resultado de un solver DSL contra train."""
    if dsl_result is None:
        return False, 0.0

    train_preds = dsl_result.get("train_predictions", [])
    train_pairs = task.get("train", [])

    if not train_preds or not train_pairs:
        return False, 0.0

    correct = 0
    total = min(len(train_preds), len(train_pairs))
    for i in range(total):
        pred = _ensure_raw(train_preds[i])
        out = _ensure_raw(train_pairs[i].get("output"))
        if _same_grid(pred, out):
            correct += 1

    frac = correct / total if total > 0 else 0.0
    return frac == 1.0, frac


# ============================================================
# APLICAR SOLVER ESTÁTICO A TEST
# ============================================================

def _apply_solver_to_test(solver_fn, task: dict) -> Optional[List[Grid]]:
    """Aplica un solver estático a todos los inputs de test."""
    results = []
    for pair in task.get("test", []):
        inp = _ensure_raw(pair.get("input"))
        if inp is None:
            return None
        try:
            pred = solver_fn(inp)
            pred = _ensure_raw(pred)
            if not _grid_valid(pred):
                return None
            results.append(pred)
        except Exception:
            return None
    return results if results else None


# ============================================================
# APLICAR RESULTADO DSL A TEST
# ============================================================

def _extract_dsl_test_preds(dsl_result: dict, task: dict) -> Optional[List[Grid]]:
    """Extrae predicciones de test de un resultado DSL."""
    if dsl_result is None:
        return None

    test_preds = dsl_result.get("test_predictions", [])
    n_test = len(task.get("test", []))

    if len(test_preds) != n_test:
        return None

    results = []
    for pred in test_preds:
        pred = _ensure_raw(pred)
        if not _grid_valid(pred):
            return None
        results.append(pred)

    return results if results else None


# ============================================================
# FORMATEAR PREDICCIONES FINALES
# ============================================================

def _format_predictions(
    test_grids: Optional[List[Grid]],
    n_test: int,
    fallback: Grid = None,
) -> List[Prediction]:
    """Convierte lista de grids en formato ARC submission."""
    if fallback is None:
        fallback = [[0]]

    if not test_grids or len(test_grids) != n_test:
        return [{"attempt_1": fallback, "attempt_2": fallback}] * n_test

    preds = []
    for g in test_grids:
        g = _ensure_raw(g) or fallback
        preds.append({"attempt_1": g, "attempt_2": g})
    return preds


# ============================================================
# GENERAR ATTEMPT_2 ALTERNATIVO
# ============================================================

def _generate_attempt_2(
    task: dict,
    attempt_1_grids: List[Grid],
    solvers: list,
    solver_stats: dict,
    max_static: int,
    skip_solver_name: Optional[str] = None,
) -> List[Grid]:
    """
    Intenta encontrar una segunda predicción diferente de attempt_1.
    """
    n_test = len(task.get("test", []))
    if n_test == 0:
        return attempt_1_grids

    tried = 0
    for solver_fn in solvers:
        if tried >= max_static:
            break

        name = getattr(solver_fn, "__name__", str(solver_fn))
        if name == skip_solver_name:
            continue

        all_correct, frac = _validates_on_train(solver_fn, task)
        if not all_correct and frac < 0.5:
            tried += 1
            continue

        test_preds = _apply_solver_to_test(solver_fn, task)
        if test_preds is None:
            tried += 1
            continue

        # Verificar que es diferente de attempt_1
        different = any(
            not _same_grid(test_preds[i], attempt_1_grids[i])
            for i in range(min(len(test_preds), len(attempt_1_grids)))
        )
        if different:
            return test_preds

        tried += 1

    return attempt_1_grids


# ============================================================
# CORE SOLVE TASK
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
    """
    Función principal del ensemble.

    Pipeline:
    1. DSL agresivo (si disponible)
    2. Solvers estáticos validados en train
    3. Solvers dinámicos
    4. Composiciones depth-2
    5. Fallback

    Returns:
        Si return_meta=False: List[Prediction]
        Si return_meta=True: Tuple[List[Prediction], dict]
    """
    t_start = time.time()
    n_test = len(task.get("test", []))
    if n_test == 0:
        n_test = 1

    meta = {
        "best_solver_name": None,
        "best_type": None,
        "dsl_used": False,
        "static_tried": 0,
        "dynamic_tried": 0,
        "compositions_tried": 0,
        "elapsed_ms": 0.0,
    }

    fallback_pred = _format_predictions(None, n_test)

    # ─────────────────────────────────────────────
    # FASE 1: DSL AGRESIVO
    # ─────────────────────────────────────────────
    if _DSL_AVAILABLE and _solve_task_dsl is not None:
        try:
            dsl_result = _solve_task_dsl(task)
            if dsl_result is not None:
                ok, frac = _validates_dsl_result(dsl_result, task)
                if ok:
                    test_preds = _extract_dsl_test_preds(dsl_result, task)
                    if test_preds is not None:
                        meta["best_solver_name"] = dsl_result.get(
                            "program", ["dsl_unknown"]
                        )[0]
                        meta["best_type"] = "dsl"
                        meta["dsl_used"] = True
                        meta["elapsed_ms"] = (time.time() - t_start) * 1000

                        # Attempt 2: segundo solver diferente
                        a2 = _generate_attempt_2(
                            task, test_preds, solvers,
                            solver_stats, min(20, max_static),
                            skip_solver_name=meta["best_solver_name"]
                        )

                        preds = []
                        for i in range(n_test):
                            a1 = test_preds[i] if i < len(test_preds) else [[0]]
                            a2g = a2[i] if i < len(a2) else a1
                            preds.append({"attempt_1": a1, "attempt_2": a2g})

                        if return_meta:
                            return preds, meta
                        return preds
        except Exception:
            pass

    # ─────────────────────────────────────────────
    # FASE 2: SOLVERS ESTÁTICOS
    # ─────────────────────────────────────────────
    best_static_name = None
    best_static_preds = None
    best_static_frac = 0.0

    tried_static = 0
    for solver_fn in solvers[:max_static]:
        name = getattr(solver_fn, "__name__", str(solver_fn))
        tried_static += 1

        all_correct, frac = _validates_on_train(solver_fn, task)

        if all_correct:
            test_preds = _apply_solver_to_test(solver_fn, task)
            if test_preds is not None:
                best_static_name = name
                best_static_preds = test_preds
                best_static_frac = 1.0
                break

        elif frac > best_static_frac:
            test_preds = _apply_solver_to_test(solver_fn, task)
            if test_preds is not None:
                best_static_frac = frac
                best_static_preds = test_preds
                best_static_name = name

    meta["static_tried"] = tried_static

    if best_static_frac == 1.0 and best_static_preds is not None:
        meta["best_solver_name"] = best_static_name
        meta["best_type"] = "static"
        meta["elapsed_ms"] = (time.time() - t_start) * 1000

        a2 = _generate_attempt_2(
            task, best_static_preds, solvers,
            solver_stats, min(30, max_static),
            skip_solver_name=best_static_name
        )

        preds = []
        for i in range(n_test):
            a1 = best_static_preds[i] if i < len(best_static_preds) else [[0]]
            a2g = a2[i] if i < len(a2) else a1
            preds.append({"attempt_1": a1, "attempt_2": a2g})

        if return_meta:
            return preds, meta
        return preds

    # ─────────────────────────────────────────────
    # FASE 3: SOLVERS DINÁMICOS
    # ─────────────────────────────────────────────
    best_dynamic_name = None
    best_dynamic_preds = None
    best_dynamic_frac = best_static_frac

    tried_dynamic = 0
    for solver_fn in dynamic_solvers[:max_dynamic]:
        name = getattr(solver_fn, "__name__", str(solver_fn))
        tried_dynamic += 1

        try:
            all_correct, frac = _validates_on_train(solver_fn, task)
        except Exception:
            continue

        if all_correct:
            test_preds = _apply_solver_to_test(solver_fn, task)
            if test_preds is not None:
                best_dynamic_name = name
                best_dynamic_preds = test_preds
                best_dynamic_frac = 1.0
                break

        elif frac > best_dynamic_frac:
            test_preds = _apply_solver_to_test(solver_fn, task)
            if test_preds is not None:
                best_dynamic_frac = frac
                best_dynamic_preds = test_preds
                best_dynamic_name = name

    meta["dynamic_tried"] = tried_dynamic

    if best_dynamic_frac == 1.0 and best_dynamic_preds is not None:
        meta["best_solver_name"] = best_dynamic_name
        meta["best_type"] = "dynamic"
        meta["elapsed_ms"] = (time.time() - t_start) * 1000

        a2 = _generate_attempt_2(
            task, best_dynamic_preds, solvers,
            solver_stats, min(20, max_static),
        )

        preds = []
        for i in range(n_test):
            a1 = best_dynamic_preds[i] if i < len(best_dynamic_preds) else [[0]]
            a2g = a2[i] if i < len(a2) else a1
            preds.append({"attempt_1": a1, "attempt_2": a2g})

        if return_meta:
            return preds, meta
        return preds

    # ─────────────────────────────────────────────
    # FASE 4: COMPOSICIONES DEPTH-2
    # ─────────────────────────────────────────────
    if max_compositions > 0:
        transforms = [
            ("rot90",   lambda g: _rot90(g)),
            ("rot180",  lambda g: _rot90(_rot90(g))),
            ("rot270",  lambda g: _rot90(_rot90(_rot90(g)))),
            ("flip_h",  lambda g: [row[::-1] for row in g]),
            ("flip_v",  lambda g: g[::-1]),
            ("transp",  lambda g: [list(r) for r in zip(*g)]),
        ]

        tried_comp = 0
        best_comp_frac = best_dynamic_frac if best_dynamic_preds else best_static_frac
        best_comp_preds = None
        best_comp_name = None

        for solver_fn in solvers[:min(max_static, 30)]:
            if tried_comp >= max_compositions:
                break
            s_name = getattr(solver_fn, "__name__", str(solver_fn))

            for t_name, t_fn in transforms:
                if tried_comp >= max_compositions:
                    break
                tried_comp += 1

                # Compose: transform → solver
                def composed_forward(inp, sf=solver_fn, tf=t_fn):
                    try:
                        transformed = tf(_ensure_raw(inp))
                        if transformed is None:
                            return None
                        return sf(transformed)
                    except Exception:
                        return None

                # Compose: solver → transform
                def composed_backward(inp, sf=solver_fn, tf=t_fn):
                    try:
                        result = sf(_ensure_raw(inp))
                        if result is None:
                            return None
                        return tf(result)
                    except Exception:
                        return None

                for comp_fn, comp_name in [
                    (composed_forward, f"{t_name}→{s_name}"),
                    (composed_backward, f"{s_name}→{t_name}"),
                ]:
                    all_correct, frac = _validates_on_train(comp_fn, task)
                    if all_correct:
                        test_preds = _apply_solver_to_test(comp_fn, task)
                        if test_preds is not None:
                            meta["best_solver_name"] = comp_name
                            meta["best_type"] = "composition"
                            meta["compositions_tried"] = tried_comp
                            meta["elapsed_ms"] = (time.time() - t_start) * 1000

                            preds = [
                                {"attempt_1": test_preds[i], "attempt_2": test_preds[i]}
                                for i in range(n_test)
                            ]
                            if return_meta:
                                return preds, meta
                            return preds

                    elif frac > best_comp_frac:
                        test_preds = _apply_solver_to_test(comp_fn, task)
                        if test_preds is not None:
                            best_comp_frac = frac
                            best_comp_preds = test_preds
                            best_comp_name = comp_name

        meta["compositions_tried"] = tried_comp

    # ─────────────────────────────────────────────
    # FASE 5: MEJOR PARCIAL DISPONIBLE
    # ─────────────────────────────────────────────
    for candidate_preds, candidate_name, candidate_type in [
        (best_dynamic_preds, best_dynamic_name, "dynamic_partial"),
        (best_static_preds, best_static_name, "static_partial"),
    ]:
        if candidate_preds is not None:
            meta["best_solver_name"] = candidate_name
            meta["best_type"] = candidate_type
            meta["elapsed_ms"] = (time.time() - t_start) * 1000

            preds = []
            for i in range(n_test):
                a1 = candidate_preds[i] if i < len(candidate_preds) else [[0]]
                preds.append({"attempt_1": a1, "attempt_2": a1})

            if return_meta:
                return preds, meta
            return preds

    # ─────────────────────────────────────────────
    # FASE 6: FALLBACK ABSOLUTO
    # ─────────────────────────────────────────────
    meta["best_type"] = "fallback"
    meta["elapsed_ms"] = (time.time() - t_start) * 1000

    if return_meta:
        return fallback_pred, meta
    return fallback_pred


# ============================================================
# TRANSFORMACIONES BÁSICAS INTERNAS
# ============================================================

def _rot90(grid: Grid) -> Grid:
    if not grid or not grid[0]:
        return grid
    return [list(row) for row in zip(*grid[::-1])]