"""Debug detallado de las tasks fill_regions más fáciles."""
import json
from collections import Counter

with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    solutions = json.load(f)

# Las más fáciles: pocas diferencias, patrón 0->X
targets = ['0b17323b', '55059096', '44d8ac46', '1e81d6f9', '9f8de559']

for task_id in targets:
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
            # Vecinos 4-connected
            n4 = {}
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < h and 0 <= nc < w:
                    v = inp[nr][nc]
                    n4[v] = n4.get(v, 0) + 1
            
            # Vecinos 8-connected
            n8 = {}
            for dr in [-1,0,1]:
                for dc in [-1,0,1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < h and 0 <= nc < w:
                        v = inp[nr][nc]
                        n8[v] = n8.get(v, 0) + 1

            # ¿Está en la diagonal principal?
            on_diag = (r == c)
            # ¿Está encerrado (enclosed)?
            # Check: ¿todos los vecinos 4-conn son non-zero?
            all_n4_nonzero = all(inp[r+dr][c+dc] != 0 
                                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
                                if 0 <= r+dr < h and 0 <= c+dc < w)
            
            # Líneas: ¿hay un non-zero en la misma fila y columna?
            same_row_nonzero = [inp[r][cc] for cc in range(w) if cc != c and inp[r][cc] != 0]
            same_col_nonzero = [inp[rr][c] for rr in range(h) if rr != r and inp[rr][c] != 0]
            
            print(f"    ({r:2d},{c:2d}): {old}->{new}  n4={n4}  n8={n8}")
            print(f"           diag={on_diag}  enclosed={all_n4_nonzero}  row_has={len(same_row_nonzero)>0}  col_has={len(same_col_nonzero)>0}")
        
        # Show grid compactly
        print(f"  Input:")
        for row in inp:
            print(f"    {''.join(str(v) for v in row)}")
        print(f"  Output:")
        for row in out:
            print(f"    {''.join(str(v) for v in row)}")
