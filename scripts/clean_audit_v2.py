#!/usr/bin/env python
"""
CLEAN AUDIT v2 - Failure reason analysis for critical solvers.

Regenerate winner_loss_audit with only resolvable solvers and trace failure reasons.
"""

import json
import sys
from collections import defaultdict

sys.path.insert(0, '.')

from src.io import load_challenges
from src.solver_registry import resolve_solver_callable, get_solver_mode
from src.ensemble import _score_dynamic, _score_static, _apply_static_to_test
from src.ensemble.solver_instrumentation import infer_failure_reason


def main():
    with open('artifacts/winner_loss_audit.json', 'r', encoding='utf-8') as f:
        audit = json.load(f)

    dataset = load_challenges('data/public_test')

    # Extract task IDs
    task_ids = [t['task_id'] for t in audit['tasks']]

    # Critical solvers to audit
    critical_solvers = [
        'solve_pixel_diff_rule',
        'solve_program_synthesis',
        'solve_mask_rule_task',
        'solve_minimal_tile_task',
        'solve_scale_dynamic_task',
    ]

    # Build clean executed_solvers list (only resolvable)
    resolvable_solvers = []
    for t in audit['tasks']:
        executed = t.get('executed_solvers', [])
        clean_executed = []
        for name in executed:
            if resolve_solver_callable(name) is not None:
                clean_executed.append(name)
        resolvable_solvers.append({
            'task_id': t['task_id'],
            'original_count': len(executed),
            'resolvable_count': len(clean_executed),
            'resolvable': clean_executed,
        })

    # Audit critical solvers for failure reasons
    solver_failure_reasons = defaultdict(lambda: defaultdict(int))
    solver_details = defaultdict(list)

    print(f"✅ Loaded {len(task_ids)} tasks")
    print(f"🔍 Analyzing {len(critical_solvers)} critical solvers...")

    for i, task_id in enumerate(task_ids):
        if i % 10 == 0:
            print(f"  Progress: {i}/{len(task_ids)}")

        task = dataset[task_id]

        for solver_name in critical_solvers:
            fn = resolve_solver_callable(solver_name)
            if fn is None:
                continue

            mode = get_solver_mode(solver_name)

            # Execute solver
            try:
                if mode == 'static':
                    ok, frac = _score_static(fn, task)
                    preds = _apply_static_to_test(fn, task) if ok else None
                else:
                    ok, frac, preds = _score_dynamic(fn, task)
            except Exception as e:
                reason = f"exception_{type(e).__name__}"
                solver_failure_reasons[solver_name][reason] += 1
                solver_details[solver_name].append({
                    "task_id": task_id,
                    "reason": reason,
                    "details": str(e)[:100],
                })
                continue

            # If returned prediction, task solved
            if preds is not None:
                solver_failure_reasons[solver_name]["success_valid_test_preds"] += 1
                continue

            # If no prediction but nonzero train, partial
            if frac and frac > 0:
                solver_failure_reasons[solver_name][f"partial_train_frac_{int(frac*100)}pct"] += 1
                continue

            # Infer failure reason
            reason = infer_failure_reason(solver_name, task)
            solver_failure_reasons[solver_name][reason] += 1
            solver_details[solver_name].append({
                "task_id": task_id,
                "reason": reason,
            })

    # Print summary
    print("\n" + "=" * 70)
    print("FAILURE REASON SUMMARY")
    print("=" * 70)

    for solver_name in critical_solvers:
        print(f"\n{solver_name}:")
        reasons = solver_failure_reasons[solver_name]
        total = sum(reasons.values())
        for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
            pct = 100.0 * count / total if total > 0 else 0
            print(f"  {reason:45s} {count:3d} ({pct:5.1f}%)")

    # Save clean audit
    clean_audit = {
        "generated_timestamp": "2026-06-03",
        "analysis_type": "clean_audit_v2_failure_reasons",
        "critical_solvers": critical_solvers,
        "solver_failure_summary": {
            name: dict(reasons)
            for name, reasons in solver_failure_reasons.items()
        },
        "solver_details": {
            name: details
            for name, details in solver_details.items()
        },
        "resolvable_solvers": resolvable_solvers,
    }

    output_path = "artifacts/clean_audit_v2_failure_reasons.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(clean_audit, f, indent=2)

    print(f"\n✅ Saved clean audit to {output_path}")


if __name__ == '__main__':
    main()
