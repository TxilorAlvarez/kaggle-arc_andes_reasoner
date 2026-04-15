"""Investigar el patrón exacto de las tasks que fallan."""
import json
from collections import Counter

with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)

# Task 9f8de559: 1 diff por ejemplo, outlier
# Task 0b17323b: 0->2, pocos diffs
# Task 9f5f939b: 8->4, pocos diffs

for task_id in ['9f8de559', '0b17323b', '9f5f939b', 'bb52a14b']:
    task = challenges[task_id]
    print(f"\n{'='*70}")
    print(f"TASK: {task_id}")
    print(f"{'='*70}")
    
    for i, ex in enumerate(task['train']):
        inp = ex['input']
        out = ex['output']
        h, w = len(inp), len(inp[0])
        
        diffs = []
        for r in range(h):
            for c in range(w):
                if inp[r][c] != out[r][c]:
                    diffs.append((r, c, inp[r][c], out[r][c]))
        
        print(f"\n  Train {i} ({h}x{w}), {len(diffs)} diffs:")
        for r, c, old, new in diffs:
            # Vecinos del pixel en el INPUT
            neighbors_4 = []
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < h and 0 <= nc < w:
                    neighbors_4.append(inp[nr][nc])
            
            neighbors_8 = []
            for dr in [-1,0,1]:
                for dc in [-1,0,1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < h and 0 <= nc < w:
                        neighbors_8.append(inp[nr][nc])
            
            n4_counts = dict(Counter(neighbors_4))
            n8_counts = dict(Counter(neighbors_8))
            
            # ¿Es un outlier? (color aparece 1 vez en todo el grid)
            color_freq = Counter()
            for row in inp:
                for v in row:
                    if v != 0:
                        color_freq[v] += 1
            is_unique = color_freq.get(old, 0) == 1
            
            print(f"    ({r},{c}): {old}->{new}  n4={n4_counts}  n8={n8_counts}  unique={is_unique}  freq={color_freq.get(old,0)}")
