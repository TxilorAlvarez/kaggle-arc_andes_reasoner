#!/usr/bin/env python3
"""
ANDES REASONER - Unified Runner v6 ENHANCED
Routing + Scheduling + Composiciones + Full trace diagnostics.

Fase 13 changes:
- Traces include routed_families, profiler_families, color_mapping_type, scale_factor
- family_counter uses profiler_families (list) not just top_family (string)
- Auto-detects Kaggle environment
- Summary shows color_mapping and scale distribution
"""

import os
import sys
import json
import time
import traceback
from collections import Counter

sys.path.insert(0, "src")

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


# ============================================================
# DSL VERIFICATION
# ============================================================

def _verify_dsl():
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
# GRID NORMALIZATION
# ============================================================

def _ensure_grid_raw(grid):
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


def _make_task_safe(task):
    safe = {"train": [], "test": []}
    if not isinstance(task, dict):
        return safe

    for k in ["train", "test"]:
        v = task.get(k, [])
        if not isinstance(v, list):
            continue
        for example in v:
            if isinstance(example, dict) and "input" in example:
                inp = _ensure_grid_raw(example.get("input"))
                ex = {"input": inp}
                if "output" in example and example.get("output") is not None:
                    ex["output"] = _ensure_grid_raw(example.get("output"))
                safe[k].append(ex)

    # Preserve other fields
    for k, v in task.items():
        if k not in ["train", "test"]:
            safe[k] = v

    return safe


# ============================================================
# SOLVE WRAPPER — Single pass, routing-aware
# ============================================================

def solve_single_pass(task, config, solvers, dynamic_solvers, solver_stats):
    """
    Single pass using the connected ensemble.
    Ensemble internally does: profile → route → schedule → solve.
    """
    safe_task = _make_task_safe(task)

    preds, meta = solve_task(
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

    return preds, meta


# ============================================================
# BUNDLE DEBUG
# ============================================================

def _print_bundle_debug(bundle):
    print("\n🧩 Solver inventory")
    print("-" * 92)

    dsl_ok, dsl_msg = _verify_dsl()
    print(f"{'✅' if dsl_ok else '⚠️'} {dsl_msg}")

    static_names = [getattr(fn, "__name__", str(fn)) for fn in bundle.get("static", [])]
    dynamic_names = [getattr(fn, "__name__", str(fn)) for fn in bundle.get("dynamic", [])]

    print(f"📌 Total static unique: {len(set(static_names))}")
    print(f"📌 Total dynamic unique: {len(set(dynamic_names))}")
    print(f"📌 Total solvers: {len(set(static_names)) + len(set(dynamic_names))}")

    for line in bundle.get("report_lines", []):
        print(f"  {line}")


# ============================================================
# ENVIRONMENT DETECTION
# ============================================================

def _is_kaggle():
    """Detect if running on Kaggle."""
    return os.path.exists("/kaggle/input") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


# ============================================================
# CORE RUNNER
# ============================================================

def run_benchmark(config):
    config = config.validate()

    if config.enable_trace_logging:
        reset_trace_file(config.trace_path)

    dsl_ok, dsl_msg = _verify_dsl()
    print(f"\n{'✅' if dsl_ok else '❌'} {dsl_msg}")

    bundle = build_solver_bundle(config)
    my_solvers = bundle["static"]
    my_dynamic_solvers = bundle["dynamic"]

    _print_bundle_debug(bundle)

    n_static = len(my_solvers)
    n_dynamic = len(my_dynamic_solvers)

    print("\n🚀 ANDES REASONER - Connected Runner v6")
    print("=" * 92)
    print(f"Mode: {config.mode}")
    print(f"Static solvers: {n_static}")
    print(f"Dynamic solvers: {n_dynamic}")
    print(
        f"Scheduler caps: static={config.max_static}, "
        f"dynamic={config.max_dynamic}, compositions={config.max_compositions}"
    )
    print(f"Routing enabled: {config.use_routing}")

    dataset = load_challenges(config.dataset_path)
    total = len(dataset)
    print(f"\nLoaded {total} tasks")

    solver_stats = load_solver_stats() if config.enable_solver_stats else {}
    regression_guard = (
        load_regression_guard() if config.enable_regression_guard else {}
    )
    tracked_regressions = (
        len(regression_guard.get("resolved_tasks", {}))
        if isinstance(regression_guard, dict)
        else 0
    )
    print(f"Regression guard tracked tasks: {tracked_regressions}")
    print("Processing...")

    t0 = time.time()
    submission = {}
    success_count = 0
    error_count = 0

    # ── Routing statistics ───────────────────────────────
    type_counter = Counter()
    family_counter = Counter()         # counts each family from profiler_families list
    color_mapping_counter = Counter()  # Fase 13: track color mapping types
    routing_used_count = 0

    for idx, (task_id, task) in enumerate(dataset.items(), start=1):
        task_start = time.time()

        try:
            preds, meta = solve_single_pass(
                task, config, my_solvers, my_dynamic_solvers, solver_stats,
            )

            submission[task_id] = preds
            success_count += 1

            # Accumulate statistics
            best_type = meta.get("best_type", "unknown")
            type_counter[best_type] += 1

            # Fase 13 FIX: count ALL profiler families (list), not just top_family
            profiler_families = meta.get("profiler_families", [])
            if profiler_families:
                for fam in profiler_families:
                    family_counter[fam] += 1
            else:
                top_family = meta.get("top_family")
                if top_family:
                    family_counter[top_family] += 1

            # Fase 13: track color mapping distribution
            cmt = meta.get("color_mapping_type", "unknown")
            if cmt and cmt != "unknown":
                color_mapping_counter[cmt] += 1

            if meta.get("routing_used"):
                routing_used_count += 1

            # ── Trace logging ────────────────────────────
            if config.enable_trace_logging:
                try:
                    elapsed_ms = (time.time() - task_start) * 1000.0
                    a1_shapes, a2_shapes = extract_prediction_shapes(preds)
                    fallback_flags = detect_trivial_fallbacks(
                        _make_task_safe(task), preds
                      )
                    trace = make_task_trace(
                        task_id=task_id,
                        mode=config.mode,
                        elapsed_ms=elapsed_ms,
                        tier_used=best_type,
                        success=True,
                        n_test_outputs=len(
                            _make_task_safe(task).get("test", [])
                        ),
                        attempt_1_shapes=a1_shapes,
                        attempt_2_shapes=a2_shapes,
                        used_fallback_attempt_1=fallback_flags.get(
                            "used_fallback_attempt_1"
                        ),
                        used_fallback_attempt_2=fallback_flags.get(
                            "used_fallback_attempt_2"
                        ),
                        selected_family=meta.get("top_family"),
                        selected_subfamily=None,
                        notes={
                            "best_solver_name": meta.get("best_solver_name"),
                            "best_type": best_type,
                            "dsl_active": dsl_ok,
                            "routing_used": meta.get("routing_used"),
                            "routed_families": meta.get("routed_families", []),
                            "profiler_families": meta.get("profiler_families", []),
                            "profiler_subfamilies": meta.get("profiler_subfamilies", []),
                            "color_mapping_type": meta.get("color_mapping_type", "unknown"),
                            "scale_factor": meta.get("scale_factor"),
                            "executed_solvers": meta.get("executed_solvers", []),
                        },
                    )
                    append_task_trace(trace, config.trace_path)
                except Exception as trace_err:
                    pass  # never let trace kill the run

        except Exception as e:
            error_count += 1
            type_counter["error"] += 1

            tb_str = traceback.format_exc()
            print(f"\n❌ Error en tarea {task_id}: {type(e).__name__}: {e}")
            print(tb_str[:500])

            n_test = 1
            try:
                n_test = len(task.get("test", []))
            except Exception:
                pass

            submission[task_id] = [
                {"attempt_1": [[0]], "attempt_2": [[0]]}
            ] * max(1, n_test)

            if config.enable_trace_logging:
                trace = make_task_trace(
                    task_id=task_id,
                    mode=config.mode,
                    elapsed_ms=(time.time() - task_start) * 1000.0,
                    tier_used="error",
                    success=False,
                    error=repr(e),
                )
                append_task_trace(trace, config.trace_path)

        if idx % 200 == 0 or idx == total:
            elapsed = time.time() - t0
            avg = elapsed / max(1, idx)
            eta = avg * (total - idx)
            print(
                f"  {idx}/{total} | {avg*1000:.1f}ms/task | ETA: {eta:.1f}s"
            )

    total_time = time.time() - t0

    save_json(config.output_path, submission)
    print(f"\nSaved: {config.output_path}")

    if config.enable_solver_stats:
        save_solver_stats(solver_stats)
        print("solver_stats saved")

    if config.solutions_path and os.path.exists(config.solutions_path):
        print("\nLocal scoring:")
        score_submission(config.output_path, config.solutions_path)

    # ── DETAILED SUMMARY ─────────────────────────────────
    print("\n" + "=" * 92)
    print("SUMMARY")
    print("=" * 92)
    print(f"Runtime: {total_time:.1f}s ({total_time/60:.1f}m)")
    print(f"Per task: {total_time/total:.3f}s")
    print(f"Success: {success_count}/{total}")
    print(f"Errors: {error_count}")
    print(f"Routing used: {routing_used_count}/{total}")

    print("\n📊 SOLVE TYPE DISTRIBUTION")
    print("-" * 60)
    for stype, count in type_counter.most_common():
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"  {stype:35s} {count:4d} ({pct:5.1f}%) {bar}")

    fallback_count = sum(
        c for t, c in type_counter.items() if "fallback" in t
    )
    non_fallback = total - fallback_count - type_counter.get("error", 0)
    print(f"\n  → Total fallback: {fallback_count}/{total} ({fallback_count/total*100:.1f}%)")
    print(f"  → Real solutions: {non_fallback}/{total} ({non_fallback/total*100:.1f}%)")

    if family_counter:
        print("\n📊 PROFILER FAMILY DISTRIBUTION (tasks classified)")
        print("-" * 60)
        for fam, count in family_counter.most_common(15):
            pct = count / total * 100
            print(f"  {fam:35s} {count:4d} ({pct:5.1f}%)")

    if color_mapping_counter:
        print("\n📊 COLOR MAPPING TYPES DETECTED")
        print("-" * 60)
        for cmt, count in color_mapping_counter.most_common():
            print(f"  {cmt:35s} {count:4d}")

    if config.enable_trace_logging:
        trace_summary = summarize_trace_file(config.trace_path)
        print(f"\nTrace file: {config.trace_path}")
        print(f"Records: {trace_summary.get('n_records', 0)}")

    print("\n✅ Done")


# ============================================================
# UTILS
# ============================================================

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


# ============================================================
# CLI & MAIN
# ============================================================

def resolve_config():
    """Auto-detect environment and return appropriate config."""
    if _is_kaggle():
        print("🏔️  Kaggle environment detected — using submission config")
        return make_kaggle_submission_config()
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