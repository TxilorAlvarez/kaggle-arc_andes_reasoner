#!/usr/bin/env python3
"""
Example of precondition gating in candidate_scheduler.

This shows what the changes will look like before we apply them to the real code.
"""

# EXAMPLE CHANGE TO candidate_scheduler.py
# ========================================
#
# In the schedule_solvers() or execute_candidates() function,
# after getting candidates for a family, add:
#
#     from src.precondition_checks import check_precondition
#
#     for solver_name in candidates:
#         passes, reason = check_precondition(solver_name, task)
#         if not passes:
#             print(f"  ⚠️ {solver_name}: precondition failure ({reason}), skipping")
#             continue
#         # execute solver as normal

# DEMONSTRATION
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    
    from src.io import load_challenges
    from src.precondition_checks import check_precondition, get_precondition_info
    import json
    
    # Load a few fallback tasks
    with open("artifacts/winner_loss_audit.json") as f:
        audit = json.load(f)
    
    task_ids = [t["task_id"] for t in audit["tasks"][:5]]
    dataset = load_challenges("data/public_test")
    
    print("\n" + "="*80)
    print("PRECONDITION CHECKING DEMONSTRATION")
    print("="*80)
    
    # Test on first 5 fallback tasks
    critical_solvers = [
        "solve_pixel_diff_rule",
        "solve_mask_rule_task",
        "solve_minimal_tile_task",
        "solve_program_synthesis",
        "solve_scale_dynamic_task",
    ]
    
    for task_id in task_ids:
        task = dataset[task_id]
        print(f"\n📋 Task {task_id}:")
        print(f"   Train examples: {len(task.get('train', []))}")
        
        for solver_name in critical_solvers:
            info = get_precondition_info(solver_name)
            if not info:
                continue
            
            passes, reason = check_precondition(solver_name, task)
            status = "✅" if passes else "❌"
            print(f"   {status} {solver_name:40s} ({info['name']:20s})")
            if not passes:
                print(f"      → Reason: {reason}")
    
    print("\n" + "="*80)
    print("Summary: These checks prevent incompatible solvers from running.")
    print("="*80)
