"""Inspecciona los top 15 fallbacks cercanos para encontrar patrones comunes."""
import json

with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    solutions = json.load(f)

# Top fallbacks con >97% match
targets = [
    '9f8de559',  # 99.5% mask
    '18286ef8',  # 99.2% color_contextual
    '0b17323b',  # 99.1% color_contextual
    '9f5f939b',  # 99.0% color_contextual
    'af726779',  # 99.0% color_contextual
    '37ce87bb',  # 98.5% color_contextual
    '1e81d6f9',  # 98.2% compression
    '1d61978c',  # 98.0% color_contextual
    'bb52a14b',  # 97.9% compression
    '3d588dc9',  # 97.7% color_contextual
    '11e1fe23',  # 97.6% color_contextual
    '4ff4c9da',  # 97.5% mask
    '776ffc46',  # 97.5% compression
]

for task_id in targets:
    task = challenges[task_id]
    train = task['train']
    
    print(f"\n{'='*80}")
    print(f"TASK: {task_id}")
    print(f"{'='*80}")
    
    # Analizar patrón de cambios en cada ejemplo de train
    same_size = all(
        len(ex['input']) == len(ex['output']) and len(ex['input'][0]) == len(ex['output'][0])
        for ex in train
    )
    print(f"  Same size input/output: {same_size}")
    
    all_changes = []
    for i, ex in enumerate(train):
        inp = ex['input']
        out = ex['output']
        
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            print(f"  Train {i}: SIZE CHANGE {len(inp)}x{len(inp[0])} -> {len(out)}x{len(out[0])}")
            continue
        
        changes = []
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                if inp[r][c] != out[r][c]:
                    changes.append({
                        'r': r, 'c': c,
                        'from': inp[r][c], 'to': out[r][c]
                    })
        
        all_changes.append(changes)
        n_total = len(inp) * len(inp[0])
        
        # Resumir el tipo de cambio
        change_types = {}
        for ch in changes:
            key = f"{ch['from']}->{ch['to']}"
            change_types[key] = change_types.get(key, 0) + 1
        
        print(f"  Train {i}: {len(changes)}/{n_total} changes ({len(changes)/n_total*100:.1f}%)")
        for ct, count in sorted(change_types.items(), key=lambda x: -x[1]):
            print(f"    {ct}: {count}x")
    
    # ¿Patrón consistente? (mismos tipos de cambio en todos los trains)
    if all_changes and same_size:
        type_sets = []
        for changes in all_changes:
            types = set()
            for ch in changes:
                types.add(f"{ch['from']}->{ch['to']}")
            type_sets.append(types)
        
        common_types = type_sets[0]
        for ts in type_sets[1:]:
            common_types = common_types & ts
        
        if common_types:
            print(f"  >>> PATRÓN CONSISTENTE: {common_types}")
        else:
            all_types = set()
            for ts in type_sets:
                all_types |= ts
            print(f"  >>> Sin patrón fijo. Todos los cambios: {all_types}")
