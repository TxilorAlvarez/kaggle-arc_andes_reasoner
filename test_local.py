#!/usr/bin/env python3
"""
ANDES REASONER - Unified Runner (Meta-Aware Tiered Version)

Features:
- Offline compatible
- Kaggle-aligned runner structure
- Tiered search exploitation
- Trace logging per task
- Meta-aware introspection from ensemble.solve_task(return_meta=True)
- Local scoring when solutions are available
"""

import os
import sys
import json
import time
import traceback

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
from src.task_profile import profile_task


# ============================================================
# HEURISTIC: detect weak solution
# ============================================================

def _looks_strong_solution(task, preds):
    """
    Weak heuristic:
    - if attempt_1 equals raw test input => likely weak
    - if both attempts are identical => likely weak
    """
    if not preds:
        return False

    test_cases = task.get("test", [])
    if len(preds) != len(test_cases):
        return False

    for i, test_case in enumerate(test_cases):
        attempt1 = preds[i].get("attempt_1")
        attempt2 = preds[i].get("attempt_2")

        if attempt1 == test_case:
            return False

        if attempt1 == attempt2:
            return False

    return True


# ============================================================
# PROFILE-BASED FORCE-DEEPER
# ============================================================

def _should_force_deeper_search(task):
    """
    Uses task profile to identify structurally difficult tasks
    that deserve deeper search.
    """
    try:
        prof = profile_task(task)
    except Exception:
        return False

    if prof.get("any_dsl_candidate"):
        return True
    if prof.get("any_correspondence_signal"):
        return True
    if prof.get("any_translation_signal"):
        return True
    if prof.get("any_recolor_correspondence_signal"):
        return True
    if prof.get("component_change"):
        return True
    if prof.get("all_output_smaller"):
        return True
    if prof.get("all_output_larger"):
        return True
    if prof.get("any_mask_signal"):
        return True
    if prof.get("any_projection_signal_in_input"):
        return True
    if prof.get("any_projection_signal_in_output"):
        return True

    return False


# ============================================================
# TIERED SOLVE STRATEGY
# ============================================================

def solve_with_tiers(task, config, solvers, dynamic_solvers, solver_stats):
    """
    Tiered solve strategy with metadata propagation.

    Returns:
        preds, tier_used, meta
    """
    force_deep = _should_force_deeper_search(task)

    # -------------------------
    # TIER 1
    # -------------------------
    preds_1, meta_1 = solve_task(
        task=task,
        solvers=solvers,
        dynamic_solvers=dynamic_solvers,
        solver_stats=solver_stats,
        use_routing=config.use_routing,
        max_static=config.max_static,
        max_dynamic=config.max_dynamic,
        max_compositions=config.max_compositions,
        return_meta=True,
    )

    tier1_strong = _looks_strong_solution(task, preds_1)

    if tier1_strong and not force_deep:
        return preds_1, "tier_1", meta_1

    # -------------------------
    # TIER 2
    # -------------------------
    preds_2, meta_2 = solve_task(
        task=task,
        solvers=solvers,
        dynamic_solvers=dynamic_solvers,
        solver_stats=solver_stats,
        use_routing=True,
        max_static=min(len(solvers), max(config.max_static + 25, 40)),
        max_dynamic=min(len(dynamic_solvers), max(config.max_dynamic + 15, 24)),
        max_compositions=max(config.max_compositions * 3, 720),
        return_meta=True,
    )

    tier2_strong = _looks_strong_solution(task, preds_2)

    if tier2_strong and not force_deep:
        return preds_2, "tier_2", meta_2

    # -------------------------
    # TIER 3
    # -------------------------
    preds_3, meta_3 = solve_task(
        task=task,
        solvers=solvers,
        dynamic_solvers=dynamic_solvers,
        solver_stats=solver_stats,
        use_routing=True,
        max_static=len(solvers),
        max_dynamic=len(dynamic_solvers),
        max_compositions=1500,
        return_meta=True,
    )

    return preds_3, "tier_3", meta_3


# ============================================================
# UTILS
# ============================================================

def estimate_depth2_compositions(n_static):
    return n_static * (n_static - 1) if n_static > 1 else 0


def print_progress(i, total, t0):
    elapsed = time.time() - t0
    avg = elapsed / max(1, i)
    eta = avg * (total - i)
    print(f"  {i}/{total} | {avg*1000:.1f}ms/task | ETA: {eta:.1f}s")


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


# ============================================================
# CORE RUNNER
# ============================================================

def run_benchmark(config):
    config = config.validate()

    if config.enable_trace_logging:
        reset_trace_file(config.trace_path)

    bundle = build_solver_bundle(config)
    my_solvers = bundle["static"]
    my_dynamic_solvers = bundle["dynamic"]

    print("\n🧩 Solver inventory")
    print("-" * 92)
    for line in bundle["report_lines"]:
        print(line)

    n_static = len(my_solvers)
    n_dynamic = len(my_dynamic_solvers)

    print("\n🚀 ANDES REASONER - Meta-Aware Tiered Runner")
    print("=" * 92)
    print(f"Mode: {config.mode}")
    print(f"Static solvers: {n_static}")
    print(f"Dynamic solvers: {n_dynamic}")
    print(f"Theoretical depth-2: {estimate_depth2_compositions(n_static)}")
    print(
        f"Scheduler caps (Tier1): "
        f"static={config.max_static}, "
        f"dynamic={config.max_dynamic}, "
        f"compositions={config.max_compositions}"
    )

    dataset = load_challenges(config.dataset_path)
    total = len(dataset)
    print(f"\nLoaded {total} tasks")

    solver_stats = load_solver_stats() if config.enable_solver_stats else {}
    regression_guard = load_regression_guard() if config.enable_regression_guard else {}

    tracked_regressions = 0
    if isinstance(regression_guard, dict):
        tracked_regressions = len(regression_guard.get("resolved_tasks", {}))

    print(f"Regression guard tracked tasks: {tracked_regressions}")
    print("Processing...")

    t0 = time.time()
    submission = {}
    failed_tasks = 0

    for idx, (task_id, task) in enumerate(dataset.items(), start=1):
        task_start = time.time()

        try:
            task_prof = profile_task(task)
        except Exception:
            task_prof = None

        try:
            preds, tier_used, meta = solve_with_tiers(
                task,
                config,
                my_solvers,
                my_dynamic_solvers,
                solver_stats,
            )

            submission[task_id] = preds

            if config.enable_trace_logging:
                elapsed_ms = (time.time() - task_start) * 1000.0
                a1_shapes, a2_shapes = extract_prediction_shapes(preds)
                fallback_flags = detect_trivial_fallbacks(task, preds)

                trace = make_task_trace(
                    task_id=task_id,
                    mode=config.mode,
                    elapsed_ms=elapsed_ms,
                    tier_used=tier_used,
                    success=True,
                    n_test_outputs=len(task.get("test", [])),
                    attempt_1_shapes=a1_shapes,
                    attempt_2_shapes=a2_shapes,
                    used_fallback_attempt_1=fallback_flags["used_fallback_attempt_1"],
                    used_fallback_attempt_2=fallback_flags["used_fallback_attempt_2"],
                    selected_family=(
                        task_prof["families"][0]
                        if task_prof and task_prof.get("families")
                        else None
                    ),
                    selected_subfamily=(
                        task_prof["subfamilies"][0]
                        if task_prof and task_prof.get("subfamilies")
                        else None
                    ),
                    notes={
                        # profile notes
                        "all_same_shape": task_prof.get("all_same_shape") if task_prof else None,
                        "likely_color_only": task_prof.get("likely_color_only") if task_prof else None,
                        "any_correspondence_signal": task_prof.get("any_correspondence_signal") if task_prof else None,
                        "any_dsl_candidate": task_prof.get("any_dsl_candidate") if task_prof else None,

                        # meta from ensemble
                        "best_solver_name": meta.get("best_solver_name") if meta else None,
                        "best_solver_name_2": meta.get("best_solver_name_2") if meta else None,
                        "best_type": meta.get("best_type") if meta else None,
                        "second_solver_name": meta.get("second_solver_name") if meta else None,
                        "second_solver_name_2": meta.get("second_solver_name_2") if meta else None,
                        "second_type": meta.get("second_type") if meta else None,
                        "num_valid_hypotheses": meta.get("num_valid_hypotheses") if meta else None,
                        "num_ranked_hypotheses": meta.get("num_ranked_hypotheses") if meta else None,
                        "force_color_priority": meta.get("force_color_priority") if meta else None,
                        "used_expanded_schedule": meta.get("used_expanded_schedule") if meta else None,
                        "profile_families": meta.get("profile_families") if meta else None,
                        "profile_subfamilies": meta.get("profile_subfamilies") if meta else None,
                        "top_family": meta.get("top_family") if meta else None,
                        "top_subfamily": meta.get("top_subfamily") if meta else None,
                        "top_ranked_solver_names": meta.get("top_ranked_solver_names") if meta else None,
                    },
                )
                append_task_trace(trace, config.trace_path)

        except Exception as e:
            failed_tasks += 1

            submission[task_id] = [
                {
                    "attempt_1": [[0]],
                    "attempt_2": [[0]],
                }
                for _ in task.get("test", [])
            ]

            if config.enable_trace_logging:
                elapsed_ms = (time.time() - task_start) * 1000.0
                trace = make_task_trace(
                    task_id=task_id,
                    mode=config.mode,
                    elapsed_ms=elapsed_ms,
                    tier_used="error",
                    success=False,
                    error=repr(e),
                    n_test_outputs=len(task.get("test", [])),
                    notes={"traceback": traceback.format_exc(limit=3)},
                )
                append_task_trace(trace, config.trace_path)

            print(f"⚠️  Failure in {task_id}: {e}")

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
    print(f"Failed tasks: {failed_tasks}")

    if config.enable_trace_logging:
        trace_summary = summarize_trace_file(config.trace_path)
        print("\nTRACE SUMMARY")
        print("-" * 92)
        print(f"Trace file: {config.trace_path}")
        print(f"Records: {trace_summary['n_records']}")
        print(f"Success records: {trace_summary['n_success']}")
        print(f"Failed records: {trace_summary['n_fail']}")
        print(f"Tier counts: {trace_summary['tier_counts']}")
        print(f"Fallback attempt_1 detected: {trace_summary['fallback_a1']}")
        print(f"Fallback attempt_2 detected: {trace_summary['fallback_a2']}")


# ============================================================
# CLI CONFIG
# ============================================================

def resolve_config():
    if len(sys.argv) <= 1:
        return make_local_research_config()

    mode = sys.argv[1].lower()

    if mode in {"local", "research", "local_research"}:
        return make_local_research_config()

    if mode in {"kaggle", "submission", "kaggle_submission"}:
        return make_kaggle_submission_config(dataset_path="data/train")

    raise ValueError("Use: local | kaggle")


# ============================================================
# MAIN
# ============================================================

def main():
    try:
        config = resolve_config()
        run_benchmark(config)
        print("\n✅ Done")

    except Exception as e:
        print("\n❌ Fatal error:", e)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()