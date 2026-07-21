#!/usr/bin/env python
"""
Generate detailed failure pattern report showing routing issues.
"""

import json
import sys
from collections import defaultdict

sys.path.insert(0, '.')

def main():
    with open('artifacts/clean_audit_v2_failure_reasons.json', 'r') as f:
        audit = json.load(f)

    solver_summary = audit['solver_failure_summary']

    # Analyze patterns
    print("\n" + "="*80)
    print("CRITICAL FINDING: SOLVER PRECONDITION MISMATCHES")
    print("="*80)

    print("\n📌 PATTERN 1: Shape-based solvers routed to wrong tasks")
    print("-" * 80)

    shape_solvers = {
        'solve_pixel_diff_rule': {
            'expects': 'input.shape == output.shape',
            'failure_rate': '65.2% shape_not_identical',
            'implication': 'Router is categorizing shape-transformation tasks as shape-identity tasks'
        },
        'solve_mask_rule_task': {
            'expects': 'input.shape == output.shape',
            'failure_rate': '65.2% shape_not_identical',
            'implication': 'Same misrouting as pixel_diff_rule'
        }
    }

    for solver, info in shape_solvers.items():
        print(f"\n  {solver}")
        print(f"    Expects:       {info['expects']}")
        print(f"    Failure mode:  {info['failure_rate']}")
        print(f"    Root cause:    {info['implication']}")

    print("\n\n📌 PATTERN 2: Program synthesis splits 50/50 on shape consistency")
    print("-" * 80)
    print("""
  solve_program_synthesis:
    50% no_program_found
    50% inconsistent_train_shapes
    
  Root cause analysis:
    - 50% of fallback tasks have input.shape != output.shape
    - Program synthesis cannot synthesize when shapes differ
    - These should be routed to shape-transformation solvers, not synthesis
    - The fact that HALF the tasks fail on shape inconsistency
      suggests the family routing is wrong, not the solver
    """)

    print("\n📌 PATTERN 3: Scale dynamic solver finds scale but content mismatches")
    print("-" * 80)
    print("""
  solve_scale_dynamic_task:
    82.6% valid_scale_found_but_content_mismatch
    
  Root cause analysis:
    - Solver correctly identifies scale factor (e.g., 2x)
    - BUT the content does not replicate/scale consistently
    - This suggests these tasks are NOT pure scaling tasks
    - They may involve transformations + scaling
    - OR the input-output relationship is more complex than scale
    """)

    print("\n📌 PATTERN 4: Minimal tile solver gets no-tiling-pattern")
    print("-" * 80)
    print("""
  solve_minimal_tile_task:
    100% no_tiling_pattern
    
  Root cause analysis:
    - 0/46 tasks have detectable tiling pattern
    - This solver is completely wrong for the fallback task set
    - These tasks should not be routed here AT ALL
    """)

    print("\n" + "="*80)
    print("ROOT CAUSE SUMMARY")
    print("="*80)

    print("""
The 46 fallback tasks are characterized by:

  1. MIXED SHAPE REQUIREMENTS (65-100% failures for shape solvers)
     - 65% have input.shape != output.shape
     - shape-identity solvers (pixel_diff, mask_rule) cannot handle these
     - These need shape-transformation or object-rearrangement solvers

  2. TRANSFORMATION DIVERSITY (50% no_program_found in synthesis)
     - Cannot be described by simple primitive composition
     - Need domain-specific solvers or learned rules

  3. SCALE + TRANSFORMATION COMBOS (82.6% scale + content mismatch)
     - Pure scaling doesn't work
     - Scaling is combined with color/topology transformations
     - Need composite solvers

  4. NO TILING STRUCTURE (100% no_tiling_pattern)
     - These are NOT tiling problems

---

THE REAL ISSUE: FAMILY ROUTING ACCURACY

Rather than improving individual solvers, the bottleneck is:

  Router → Candidate scheduler → Family assignment

These 46 tasks are being sent to solvers whose preconditions they don't meet.

RECOMMENDATION: Before optimizing solvers, audit the routing:
  1. What family was each task assigned?
  2. What solvers were suggested?
  3. Do the task characteristics match the solver preconditions?
""")

    # Save report
    report = {
        "analysis_title": "Failure pattern analysis - precondition mismatches",
        "key_findings": {
            "shape_solvers_misrouted": "65% of tasks routed to shape-identity solvers have shape_not_identical",
            "program_synthesis_splits": "50% of fallback tasks have shape inconsistency, 50% no program found",
            "scale_solver_partial_success": "Scale factor found but content doesn't match in 82.6% of cases",
            "tiling_solver_irrelevant": "100% of fallback tasks don't have tiling pattern",
        },
        "root_cause": "Family routing assigns tasks to solvers whose preconditions don't match",
        "next_action": "Audit family_router.py and candidate_scheduler.py for task categorization accuracy",
    }

    output_path = 'artifacts/failure_pattern_analysis.json'
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Report saved to {output_path}")


if __name__ == '__main__':
    main()
