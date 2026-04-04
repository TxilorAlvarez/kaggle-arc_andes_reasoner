#!/usr/bin/env python3
"""
ANDES REASONER - Unified Runner (Meta-Aware Tiered Version)
Diagnóstico reforzado para encontrar errores estructurales reales.
✅ CORREGIDO PARA DSL AGRESIVO v2.0
"""

import os
import sys
import json
import time
import traceback

sys.path.insert(0, "src")

# Importaciones principales
from src.io import load_challenges
from src.ensemble import solve_task
from src.scorers import score_submission
from src.solver_stats import load_solver_stats, save_solver_stats
from src.regression_guard import load_regression_guard
from src.run_config import (
    make_local_research_config,
    make_kaggle_submission_config,
)
from src.solver_setup import build_solver_bundle
from src.task_trace import (
    reset_trace_file,
    append_task_trace,
    make_task_trace,
    extract_prediction_shapes,
    detect_trivial_fallbacks,
    summarize_trace_file,
)
from src.task_profile import profile_task


# ============================================================
# VERIFICACIÓN DEL DSL
# ============================================================

def _verify_dsl():
    """Verifica que el DSL esté disponible y correcto"""
    try:
        from src.dsl.search import (
            solve_with_dsl_multi,
            solve_with_dsl,
            infer_dsl_program_aggressive,
            solve_task_dsl,
        )
        return True, "DSL AGRESIVO v2.0 disponible"
    except ImportError as e:
        return False, f"DSL no disponible: {str(e)}"
    except Exception as e:
        return False, f"Error en DSL: {str(e)}"


# ============================================================
# NORMALIZACIÓN DE TASKS / GRIDS
# ============================================================

def _ensure_grid_raw(grid: any) -> list:
    """Convierte cualquier grid a list[list[int]]"""
    if grid is None:
        return [[0]]

    if hasattr(grid, "grid"):
        grid = grid.grid

    if hasattr(grid, "tolist"):
        grid = grid.tolist()

    if isinstance(grid, (list, tuple)):
        try:
            return [[int(cell) for cell in row] for row in grid]
        except Exception:
            return [[0]]

    return [[0]]


def _make_task_safe(task: dict) -> dict:
    """
    Convierte cualquier task a un diccionario plano seguro.
    Más robusto contra estructuras raras.
    """
    safe = {
        "train": [],
        "test": [],
    }

    if not isinstance(task, dict):
        return safe

    for k, v in task.items():
        if k not in ["train", "test"]:
            safe[k] = v
            continue

        safe[k] = []

        if not isinstance(v, list):
            continue

        for example in v:
            if isinstance(example, dict):
                if "input" not in example:
                    continue

                inp = _ensure_grid_raw(example.get("input"))
                ex = {"input": inp}

                if "output" in example and example.get("output") is not None:
                    ex["output"] = _ensure_grid_raw(example.get("output"))

                safe[k].append(ex)

            else:
                # Caso raro: lista directa usada como input
                inp = _ensure_grid_raw(example)
                safe[k].append({"input": inp})

    return safe


def _grid_shape(grid):
    try:
        h = len(grid)
        w = len(grid[0]) if h > 0 else 0
        return (h, w)
    except Exception:
        return None


def _task_debug_summary(task: dict) -> dict:
    """
    Resumen corto para diagnosticar estructura de tareas rotas.
    """
    summary = {
        "train_len": 0,
        "test_len": 0,
        "train_input_shapes": [],
        "train_output_shapes": [],
        "test_input_shapes": [],
    }

    try:
        train = task.get("train", [])
        test = task.get("test", [])

        summary["train_len"] = len(train) if isinstance(train, list) else -1
        summary["test_len"] = len(test) if isinstance(test, list) else -1

        if isinstance(train, list):
            for ex in train[:3]:
                if isinstance(ex, dict):
                    summary["train_input_shapes"].append(_grid_shape(ex.get("input")))
                    summary["train_output_shapes"].append(_grid_shape(ex.get("output")))

        if isinstance(test, list):
            for ex in test[:3]:
                if isinstance(ex, dict):
                    summary["test_input_shapes"].append(_grid_shape(ex.get("input")))

    except Exception as e:
        summary["summary_error"] = repr(e)

    return summary


# ============================================================
# HEURISTIC: detect strong solutions
# ============================================================

def _looks_strong_solution(task, preds):
    if not preds:
        return False

    test_count = len(task.get("test", []))
    if len(preds) != test_count:
        return False

    for pred in preds:
        if not isinstance(pred, dict):
            return False

        a1 = pred.get("attempt_1")
        a2 = pred.get("attempt_2")

        if a1 == [[0]] and a2 == [[0]]:
            return False

    return True


# ============================================================
# PERFILADO: fuerza búsqueda profunda si hay señal estructural
# ============================================================

def _should_force_deep_search(task):
    """Detecta si la tarea necesita búsqueda agresiva basándose en el perfil."""
    try:
        prof = profile_task(task)
        signals = [
            prof.get("input_has_objects"),
            prof.get("output_has_objects"),
            prof.get("any_correspondence_signal"),
            prof.get("any_translation_signal"),
            prof.get("component_count_change"),
            prof.get("size_change"),
        ]
        return any(signals)
    except Exception:
        return True


# ============================================================
# TIERED SOLVE STRATEGY
# ============================================================

def solve_with_tiers(task, config, solvers, dynamic_solvers, solver_stats):
    """
    Estrategia por tiers que aprovecha el ensemble.
    El ensemble ya intenta DSL agresivo primero internamente.
    """
    safe_task = _make_task_safe(task)
    force_deep = _should_force_deep_search(safe_task)

    # TIER 1
    preds_1, meta_1 = solve_task(
        task=safe_task,
        solvers=solvers,
        dynamic_solvers=dynamic_solvers,
        solver_stats=solver_stats,
        use_routing=config.use_routing,
        max_static=config.max_static,
        max_dynamic=config.max_dynamic,
        max_compositions=config.max_compositions,
        return_meta=True,
    )

    if _looks_strong_solution(safe_task, preds_1) and not force_deep:
        return preds_1, "tier_1", meta_1

    # TIER 2
    if force_deep or len(solvers) > config.max_static:
        preds_2, meta_2 = solve_task(
            task=safe_task,
            solvers=solvers,
            dynamic_solvers=dynamic_solvers,
            solver_stats=solver_stats,
            use_routing=True,
            max_static=min(len(solvers), 40),
            max_dynamic=min(len(dynamic_solvers), 24),
            max_compositions=400,
            return_meta=True,
        )

        if _looks_strong_solution(safe_task, preds_2):
            return preds_2, "tier_2", meta_2

        return preds_2, "tier_2_deep", meta_2

    return preds_1, "tier_1_fallback", meta_1


# ============================================================
# UTILS Y DEBUG
# ============================================================

def print_progress(i, total, t0):
    elapsed = time.time() - t0
    avg = elapsed / max(1, i)
    eta = avg * (total - i)
    print(f"  {i}/{total} | {avg*1000:.1f}ms/task | ETA: {eta:.1f}s")


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


def _print_bundle_debug(bundle):
    print("\n🧩 Solver inventory")
    print("-" * 92)

    dsl_ok, dsl_msg = _verify_dsl()
    if dsl_ok:
        print(f"✅ {dsl_msg}")
    else:
        print(f"⚠️  {dsl_msg}")

    static_names = [getattr(fn, "__name__", str(fn)) for fn in bundle.get("static", [])]
    dynamic_names = [getattr(fn, "__name__", str(fn)) for fn in bundle.get("dynamic", [])]

    from collections import Counter
    static_counts = Counter(static_names)

    print(f"✅ Base static solvers: {len(static_counts)}")

    categories = {
        "geometric": ["rot", "flip", "mirror", "transpose", "scale"],
        "color": ["color", "recolor", "swap", "fill"],
        "object": ["object", "largest", "smallest", "extract"],
        "pattern": ["tile", "pattern", "repeat"],
        "dsl": ["dsl", "program"],
    }

    for cat, keywords in categories.items():
        count = sum(1 for name in static_counts if any(k in name.lower() for k in keywords))
        if count > 0:
            print(f"✅ {cat.capitalize()}: ~{count} solvers")

    print(f"📌 Total static: {len(static_names)}")
    print(f"📌 Total dynamic: {len(dynamic_names)}")

    if dynamic_names:
        print(f"\nDynamic samples:")
        for name in dynamic_names[:5]:
            print(f"  - {name}")


# ============================================================
# CORE RUNNER
# ============================================================

def run_benchmark(config):
    config = config.validate()

    if config.enable_trace_logging:
        reset_trace_file(config.trace_path)

    dsl_ok, dsl_msg = _verify_dsl()
    if not dsl_ok:
        print(f"\n❌ {dsl_msg}")
        print("   Continuando con solvers tradicionales...")
    else:
        print(f"\n✅ {dsl_msg}")

    bundle = build_solver_bundle(config)
    my_solvers = bundle["static"]
    my_dynamic_solvers = bundle["dynamic"]

    _print_bundle_debug(bundle)

    n_static = len(my_solvers)
    n_dynamic = len(my_dynamic_solvers)

    print("\n🚀 ANDES REASONER - Meta-Aware Tiered Runner")
    print("=" * 92)
    print(f"Mode: {config.mode}")
    print(f"Static solvers: {n_static}")
    print(f"Dynamic solvers: {n_dynamic}")
    print(f"Theoretical depth-2: {n_static * (n_static - 1) // 2}")
    print(
        f"Scheduler caps: static={config.max_static}, "
        f"dynamic={config.max_dynamic}, compositions={config.max_compositions}"
    )

    dataset = load_challenges(config.dataset_path)
    total = len(dataset)
    print(f"\nLoaded {total} tasks")

    solver_stats = load_solver_stats() if config.enable_solver_stats else {}
    regression_guard = load_regression_guard() if config.enable_regression_guard else {}
    tracked_regressions = len(regression_guard.get("resolved_tasks", {})) if isinstance(regression_guard, dict) else 0
    print(f"Regression guard tracked tasks: {tracked_regressions}")
    print("Processing...")

    t0 = time.time()
    submission = {}
    success_count = 0
    error_count = 0

    for idx, (task_id, task) in enumerate(dataset.items(), start=1):
        task_start = time.time()
        safe_task = None
        task_prof = None

        try:
            safe_task = _make_task_safe(task)
            task_prof = profile_task(safe_task)
        except Exception as e:
            print(f"⚠️ Error creando safe_task/profile en {task_id}: {e}")
            traceback.print_exc()

        try:
            task_for_run = safe_task if safe_task is not None else _make_task_safe(task)

            preds, tier_used, meta = solve_with_tiers(
                task_for_run,
                config,
                my_solvers,
                my_dynamic_solvers,
                solver_stats,
            )

            submission[task_id] = preds
            success_count += 1

            if config.enable_trace_logging:
                elapsed_ms = (time.time() - task_start) * 1000.0
                a1_shapes, a2_shapes = extract_prediction_shapes(preds)
                fallback_flags = detect_trivial_fallbacks(task_for_run, preds)

                families = task_prof.get("families", []) if isinstance(task_prof, dict) else []
                subfamilies = task_prof.get("subfamilies", []) if isinstance(task_prof, dict) else []

                selected_family = families[0] if families else None
                selected_subfamily = subfamilies[0] if subfamilies else None

                trace = make_task_trace(
                    task_id=task_id,
                    mode=config.mode,
                    elapsed_ms=elapsed_ms,
                    tier_used=tier_used,
                    success=True,
                    n_test_outputs=len(task_for_run.get("test", [])),
                    attempt_1_shapes=a1_shapes,
                    attempt_2_shapes=a2_shapes,
                    used_fallback_attempt_1=fallback_flags["used_fallback_attempt_1"],
                    used_fallback_attempt_2=fallback_flags["used_fallback_attempt_2"],
                    selected_family=selected_family,
                    selected_subfamily=selected_subfamily,
                    notes={
                        "best_solver_name": meta.get("best_solver_name") if isinstance(meta, dict) else None,
                        "best_type": meta.get("best_type") if isinstance(meta, dict) else None,
                        "dsl_active": dsl_ok,
                    },
                )
                append_task_trace(trace, config.trace_path)

        except Exception as e:
            error_count += 1

            debug_summary = _task_debug_summary(safe_task if safe_task is not None else task)
            tb_str = traceback.format_exc()

            print(f"\n❌ Error en tarea {task_id}: {type(e).__name__}: {e}")
            print(f"   Debug summary: {json.dumps(debug_summary, ensure_ascii=False)}")
            print("   Traceback completo:")
            print(tb_str)

            n_test = 0
            try:
                src_task = safe_task if safe_task is not None else task
                n_test = len(src_task.get("test", []))
            except Exception:
                n_test = 1

            submission[task_id] = [{"attempt_1": [[0]], "attempt_2": [[0]]}] * max(1, n_test)

            if config.enable_trace_logging:
                trace = make_task_trace(
                    task_id=task_id,
                    mode=config.mode,
                    elapsed_ms=(time.time() - task_start) * 1000.0,
                    tier_used="error",
                    success=False,
                    error=repr(e),
                    notes={
                        "traceback": tb_str,
                        "debug_summary": debug_summary,
                    },
                )
                append_task_trace(trace, config.trace_path)

        if idx % 200 == 0 or idx == total:
            print_progress(idx, total, t0)

    total_time = time.time() - t0

    save_json(config.output_path, submission)
    print(f"\nSaved: {config.output_path}")

    if config.enable_solver_stats:
        save_solver_stats(solver_stats)
        print("solver_stats saved")

    if config.solutions_path and os.path.exists(config.solutions_path):
        print("\nLocal scoring:")
        score_submission(config.output_path, config.solutions_path)

    print("\nSUMMARY")
    print("-" * 92)
    print(f"Runtime: {total_time:.1f}s")
    print(f"Per task: {total_time/total:.3f}s")
    print(f"Success: {success_count}/{total}")
    print(f"Errors: {error_count}")

    if config.enable_trace_logging:
        trace_summary = summarize_trace_file(config.trace_path)
        print("\nTRACE SUMMARY")
        print("-" * 92)
        print(f"Trace file: {config.trace_path}")
        print(f"Records: {trace_summary.get('n_records', 0)}")
        print(f"Success records: {trace_summary.get('n_success', 0)}")
        print(f"Failed records: {trace_summary.get('n_fail', 0)}")
        if "tier_counts" in trace_summary:
            print(f"Tier counts: {trace_summary['tier_counts']}")

    print("\n✅ Done")


# ============================================================
# CLI & MAIN
# ============================================================

def resolve_config():
    if len(sys.argv) <= 1:
        return make_local_research_config()
    return make_local_research_config()


def main():
    try:
        config = resolve_config()
        run_benchmark(config)
    except Exception as e:
        print(f"\n❌ Error fatal: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()