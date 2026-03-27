import json
import sys
sys.path.insert(0, 'src')
from src.io import load_challenges

with open('submission_fase53.json') as f:
    sub = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    sol = json.load(f)

challenges = load_challenges('data/train')

# Top 10 near-misses
targets = ['9f8de559', '8dab14c2', '18286ef8', 'e4941b18', '0b17323b',
           '9f5f939b', 'af726779', 'c3fa4749', '27a77e38', '97c75046']

for tid in targets:
    if tid not in challenges or tid not in sol or tid not in sub:
        continue
    
    task = challenges[tid]
    truth_list = sol[tid]
    preds = sub[tid]
    
    print(f"\n{'='*60}")
    print(f"TASK: {tid}")
    print(f"{'='*60}")
    
    # Dimensiones de train
    for j, pair in enumerate(task['train']):
        inp = pair['input'].grid if hasattr(pair['input'], 'grid') else pair['input']
        out = pair['output'].grid if hasattr(pair['output'], 'grid') else pair['output']
        in_colors = set(v for row in inp for v in row)
        out_colors = set(v for row in out for v in row)
        print(f"  Train {j}: {len(inp)}x{len(inp[0])} -> {len(out)}x{len(out[0])}")
        print(f"    In colors:  {sorted(in_colors)}")
        print(f"    Out colors: {sorted(out_colors)}")
        
        # Que cambio entre in y out?
        same_size = len(inp) == len(out) and len(inp[0]) == len(out[0])
        if same_size:
            changed = []
            for r in range(len(inp)):
                for c in range(len(inp[0])):
                    if inp[r][c] != out[r][c]:
                        changed.append((r, c, inp[r][c], out[r][c]))
            print(f"    Pixels changed: {len(changed)} of {len(inp)*len(inp[0])}")
            if len(changed) <= 10:
                for r, c, old, new in changed:
                    print(f"      ({r},{c}): {old} -> {new}")
        else:
            print(f"    Size changed!")
    
    # Que predijimos vs verdad
    for i, truth in enumerate(truth_list):
        p1 = preds[i].get('attempt_1', [])
        t_rows = len(truth)
        t_cols = len(truth[0]) if truth else 0
        p_rows = len(p1)
        p_cols = len(p1[0]) if p1 else 0
        
        if t_rows == p_rows and t_cols == p_cols:
            diffs = []
            for r in range(t_rows):
                for c in range(t_cols):
                    if p1[r][c] != truth[r][c]:
                        diffs.append((r, c, p1[r][c], truth[r][c]))
            print(f"\n  Test {i}: {len(diffs)} pixels wrong")
            if len(diffs) <= 15:
                for r, c, got, want in diffs:
                    print(f"    ({r},{c}): predicted {got}, should be {want}")
