"""Debug específico de 9f5f939b para entender por qué neighbor_count falla."""
import json
from collections import Counter

with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)

task = challenges['9f5f939b']
train = task['train']

# Para cada train, ver los pixels de color 8 que NO cambian
# y contar sus vecinos
for i, ex in enumerate(train):
    inp = ex['input']
    out = ex['output']
    h, w = len(inp), len(inp[0])
    
    changed_8 = []
    unchanged_8 = []
    
    for r in range(h):
        for c in range(w):
            if inp[r][c] == 8:
                n4 = []
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < h and 0 <= nc < w:
                        n4.append(inp[nr][nc])
                
                count_8 = sum(1 for v in n4 if v == 8)
                total_neighbors = len(n4)
                
                if out[r][c] != 8:  # changed
                    changed_8.append((r, c, count_8, total_neighbors))
                else:  # unchanged
                    unchanged_8.append((r, c, count_8, total_neighbors))
    
    print(f"\nTrain {i} ({h}x{w}):")
    print(f"  Changed (8->4): {len(changed_8)}")
    for r, c, c8, tn in changed_8:
        print(f"    ({r},{c}): {c8}/{tn} neighbors are 8")
    
    # Solo mostrar unchanged con 4/4 vecinos = 8 (si existe, es contraejemplo)
    unchanged_all8 = [(r,c,c8,tn) for r,c,c8,tn in unchanged_8 if c8 == tn]
    print(f"  Unchanged with ALL neighbors=8: {len(unchanged_all8)}")
    for r, c, c8, tn in unchanged_all8[:5]:
        print(f"    ({r},{c}): {c8}/{tn}")
    
    unchanged_4of4 = [(r,c,c8,tn) for r,c,c8,tn in unchanged_8 if c8 == 4]
    print(f"  Unchanged with exactly 4 neighbors=8: {len(unchanged_4of4)}")
