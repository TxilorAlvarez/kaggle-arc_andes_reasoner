"""Inspecciona las top near-misses para entender qué falla."""
import json

with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    solutions = json.load(f)
with open('submission_fase12.json') as f:
    submission = json.load(f)

# Tasks a inspeccionar (top near-misses + top fallbacks cercanos)
inspect_ids = [
    # Near-misses (solver real, casi acierta)
    'a699fb00',  # 99.0% dynamic
    '05f2a901',  # 93.6% dynamic
    '48d8fb45',  # 88.9% static_partial
    # Top fallbacks (identity_shape, >98% match)
    '9f8de559',  # 99.5% fallback_mask_crop
    '18286ef8',  # 99.2% fallback_identity_shape
    '0b17323b',  # 99.1% fallback_identity_shape
    '9f5f939b',  # 99.0% fallback_identity_shape
    'af726779',  # 99.0% fallback_identity_shape
]

for task_id in inspect_ids:
    if task_id not in challenges or task_id not in solutions:
        continue
    
    task = challenges[task_id]
    sol = solutions[task_id][0]
    pred = submission[task_id][0]['attempt_1']
    
    print(f"\n{'='*80}")
    print(f"TASK: {task_id}")
    print(f"{'='*80}")
    
    # Mostrar dimensiones
    for i, ex in enumerate(task['train']):
        inp = ex['input']
        out = ex['output']
        print(f"  Train {i}: input={len(inp)}x{len(inp[0])}  output={len(out)}x{len(out[0])}")
    
    test_inp = task['test'][0]['input']
    print(f"  Test:    input={len(test_inp)}x{len(test_inp[0])}  expected={len(sol)}x{len(sol[0])}  pred={len(pred)}x{len(pred[0])}")
    
    # Encontrar diferencias entre pred y expected
    if len(pred) == len(sol) and len(pred[0]) == len(sol[0]):
        diffs = []
        total = len(sol) * len(sol[0])
        for r in range(len(sol)):
            for c in range(len(sol[0])):
                if pred[r][c] != sol[r][c]:
                    diffs.append((r, c, pred[r][c], sol[r][c]))
        
        print(f"  Diferencias: {len(diffs)}/{total} pixels ({len(diffs)/total*100:.1f}%)")
        if len(diffs) <= 20:
            print(f"  Detalle de cada diferencia:")
            for r, c, got, want in diffs:
                print(f"    ({r},{c}): pred={got} expected={want}")
        else:
            print(f"  Primeras 15 diferencias:")
            for r, c, got, want in diffs[:15]:
                print(f"    ({r},{c}): pred={got} expected={want}")
            # Patrón: ¿todos los errores son el mismo tipo de cambio?
            changes = {}
            for r, c, got, want in diffs:
                key = f"{got}->{want}"
                changes[key] = changes.get(key, 0) + 1
            print(f"  Patrón de cambios:")
            for change, count in sorted(changes.items(), key=lambda x: -x[1]):
                print(f"    {change}: {count} veces")
    
    # Mostrar colores usados en train
    for i, ex in enumerate(task['train']):
        inp_colors = set()
        out_colors = set()
        for row in ex['input']:
            inp_colors.update(row)
        for row in ex['output']:
            out_colors.update(row)
        added = out_colors - inp_colors
        removed = inp_colors - out_colors
        changes_str = ""
        if added:
            changes_str += f" +colors{added}"
        if removed:
            changes_str += f" -colors{removed}"
        if not added and not removed:
            changes_str = " same colors"
        print(f"  Train {i} colors: in={sorted(inp_colors)} out={sorted(out_colors)}{changes_str}")
