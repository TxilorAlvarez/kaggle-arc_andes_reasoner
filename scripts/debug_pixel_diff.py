"""Debug: probar pixel_diff_rule directamente contra las tasks que debería resolver."""
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.solvers.pixel_diff_rule import solve_pixel_diff_rule
from src.solvers.pixel_diff_rule import (
    _try_neighbor_count_rule,
    _try_line_fill_rule,
    _try_enclosed_rule,
    _try_outlier_replace_rule,
    _extract_diffs,
)

with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    solutions = json.load(f)

# Tasks que sabemos que deberían funcionar
targets = [
    'a699fb00',  # 99% near-miss, line fill between 1s
    '0b17323b',  # 99.1% fallback, 0->2
    '9f5f939b',  # 99.0% fallback, 8->4
    'af726779',  # 99.0% fallback, 3->6
    '37ce87bb',  # 98.5% fallback, 7->5
    'bb52a14b',  # 97.9% fallback, 0->4
    '9f8de559',  # 99.5% fallback, outlier replace
    '1e81d6f9',  # 98.2% fallback, X->0
]

for task_id in targets:
    task = challenges[task_id]
    train = task['train']
    
    print(f"\n{'='*60}")
    print(f"TASK: {task_id}")
    
    # Check basic eligibility
    same_size = all(
        len(ex['input']) == len(ex['output']) and len(ex['input'][0]) == len(ex['output'][0])
        for ex in train
    )
    print(f"  Same size: {same_size}")
    
    if same_size:
        for i, ex in enumerate(train):
            diffs = _extract_diffs(ex['input'], ex['output'])
            total = len(ex['input']) * len(ex['input'][0])
            pct = len(diffs) / total * 100 if total > 0 else 0
            print(f"  Train {i}: {len(diffs)}/{total} diffs ({pct:.1f}%)")
    
    # Try each strategy individually
    print(f"  Trying line_fill...")
    r1 = _try_line_fill_rule(train)
    print(f"    Result: {r1}")
    
    print(f"  Trying neighbor_count...")
    r2 = _try_neighbor_count_rule(train)
    print(f"    Result: {r2}")
    
    print(f"  Trying enclosed...")
    r3 = _try_enclosed_rule(train)
    print(f"    Result: {r3}")
    
    print(f"  Trying outlier_replace...")
    r4 = _try_outlier_replace_rule(train)
    print(f"    Result: {r4}")
    
    # Try full solver
    print(f"  Full solver...")
    try:
        result = solve_pixel_diff_rule(task)
        if result:
            print(f"    ✅ SOLVED! mode={result.get('engine_mode', '?')}")
            # Verify against solution
            if task_id in solutions:
                pred = result['test_predictions'][0]
                expected = solutions[task_id][0]
                if pred == expected:
                    print(f"    ✅✅ CORRECT!")
                else:
                    diffs = []
                    if len(pred) == len(expected) and len(pred[0]) == len(expected[0]):
                        for r in range(len(pred)):
                            for c in range(len(pred[0])):
                                if pred[r][c] != expected[r][c]:
                                    diffs.append((r, c, pred[r][c], expected[r][c]))
                    print(f"    ❌ Wrong. {len(diffs)} pixel diffs")
                    for d in diffs[:5]:
                        print(f"      ({d[0]},{d[1]}): got={d[2]} want={d[3]}")
        else:
            print(f"    ❌ No solution found")
    except Exception as e:
        print(f"    💥 ERROR: {e}")
        import traceback
        traceback.print_exc()
