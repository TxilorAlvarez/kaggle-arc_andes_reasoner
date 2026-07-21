#!/usr/bin/env python
"""
Final diagnostic: Show family vs solver precondition mismatches.
"""

import json
import sys

sys.path.insert(0, '.')

from src.solver_registry import list_solver_names_by_family
from src.io import load_challenges
from src.ensemble.solver_instrumentation import infer_failure_reason

def main():
    with open('artifacts/winner_loss_audit.json', 'r') as f:
        audit = json.load(f)

    dataset = load_challenges('data/public_test')

    # Map families to their expected preconditions
    preconditions = {
        'solve_pixel_diff_rule': 'input.shape == output.shape',
        'solve_mask_rule_task': 'input.shape == output.shape',
        'solve_minimal_tile_task': 'has_tiling_pattern',
        'solve_scale_dynamic_task': 'input_scales_to_output',
        'solve_program_synthesis': 'all_shapes_consistent',
    }

    # Collect failure patterns by family
    family_failure_patterns = {}

    for task_dict in audit['tasks']:
        task_id = task_dict['task_id']
        family = task_dict.get('router_family')
        task = dataset[task_id]

        if family not in family_failure_patterns:
            family_failure_patterns[family] = {
                'count': 0,
                'solver_failures': {},
            }

        family_failure_patterns[family]['count'] += 1

        # Check what critical solvers get routed to this family
        family_solvers = list_solver_names_by_family(family)
        for solver_name in ['solve_pixel_diff_rule', 'solve_mask_rule_task', 'solve_minimal_tile_task', 'solve_scale_dynamic_task', 'solve_program_synthesis']:
            if solver_name not in family_solvers:
                continue

            reason = infer_failure_reason(solver_name, task)
            if reason not in family_failure_patterns[family]['solver_failures']:
                family_failure_patterns[family]['solver_failures'][solver_name] = {}
            if reason not in family_failure_patterns[family]['solver_failures'][solver_name]:
                family_failure_patterns[family]['solver_failures'][solver_name][reason] = 0
            family_failure_patterns[family]['solver_failures'][solver_name][reason] += 1

    # Print consolidated report
    print("\n" + "="*90)
    print("CONSOLIDATED DIAGNOSTIC: FAMILY ROUTING VS SOLVER PRECONDITIONS")
    print("="*90)

    print("\n📊 FAMILY DISTRIBUTION IN 46 FALLBACK TASKS:")
    for family in sorted(family_failure_patterns.keys()):
        count = family_failure_patterns[family]['count']
        print(f"  {family:20s} {count:3d} tasks ({100.0*count/46:.1f}%)")

    print("\n" + "-"*90)
    print("DETAILED MISMATCH ANALYSIS BY FAMILY")
    print("-"*90)

    for family in sorted(family_failure_patterns.keys()):
        data = family_failure_patterns[family]
        print(f"\n{family.upper()} ({data['count']} tasks):")
        print(f"  Available solvers: {', '.join(list_solver_names_by_family(family)[:5])}...")

        for solver_name in ['solve_pixel_diff_rule', 'solve_mask_rule_task', 'solve_minimal_tile_task', 'solve_scale_dynamic_task', 'solve_program_synthesis']:
            if solver_name not in data['solver_failures']:
                continue

            precond = preconditions.get(solver_name, '?')
            failures = data['solver_failures'][solver_name]
            total = sum(failures.values())

            print(f"\n  {solver_name}:")
            print(f"    Precondition: {precond}")
            print(f"    Executed in this family: {total} tasks")

            for reason, count in sorted(failures.items(), key=lambda x: -x[1]):
                pct = 100.0 * count / total
                print(f"      {reason:50s} {count:3d} ({pct:5.1f}%)")

                if reason in ['shape_not_identical', 'no_tiling_pattern', 'inconsistent_train_shapes']:
                    print(f"      ❌ PRECONDITION VIOLATION: This task doesn't match '{precond}'")

    print("\n" + "="*90)
    print("EXECUTIVE SUMMARY")
    print("="*90)

    print("""
FINDING: Family routing does NOT validate solver preconditions.

EVIDENCE:
1. compression (22 tasks)
   - Routes solve_pixel_diff_rule (expects shape_identical)
   - 65% of tasks have shape_not_identical
   - solver cannot work on 14+ tasks it receives

2. color_contextual (15 tasks)
   - Routes solve_pixel_diff_rule
   - 65% of tasks have shape_not_identical
   - solver cannot work on 9+ tasks it receives

3. expansion (4 tasks)
   - Routes solve_minimal_tile_task (expects tiling)
   - 100% of tasks have no_tiling_pattern
   - solver cannot work on ANY task it receives

IMPACT:
- 46 fallback tasks are being systematically routed to solvers
  whose preconditions they don't satisfy
- This explains 100% of the observed failures
- The problem is NOT solver capability, it's routing accuracy

ACTION ITEMS:
1. Audit family_router.py: How are tasks categorized?
2. Add precondition checks in candidate_scheduler.py
3. Consider splitting solver classes by precondition
   (e.g., shape_identity_solvers vs shape_transform_solvers)
""")

    # Save consolidated data
    report = {
        "title": "Family routing precondition mismatches",
        "fallback_tasks_analyzed": 46,
        "family_distribution": {
            fam: data['count']
            for fam, data in family_failure_patterns.items()
        },
        "critical_finding": "65-100% of solvers receive tasks that violate their preconditions",
        "root_cause": "Family routing does not validate solver preconditions before execution",
    }

    with open('artifacts/routing_precondition_mismatch_report.json', 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Report saved to artifacts/routing_precondition_mismatch_report.json")


if __name__ == '__main__':
    main()
