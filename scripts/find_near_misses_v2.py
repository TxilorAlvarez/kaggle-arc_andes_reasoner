"""
Encuentra tasks donde un solver PRODUCE algo (no fallback)
pero no acierta, y mide qué tan cerca estuvo.
"""
import json
import sys
import os

def grids_equal(a, b):
    if a is None or b is None:
        return False
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return False
        if ra != rb:
            return False
    return True

def pixel_match_pct(pred, expected):
    if pred is None or expected is None:
        return 0.0
    if len(pred) != len(expected):
        return -1.0
    total = 0
    correct = 0
    for rp, re in zip(pred, expected):
        if len(rp) != len(re):
            return -1.0
        for vp, ve in zip(rp, re):
            total += 1
            if vp == ve:
                correct += 1
    return (correct / total * 100) if total > 0 else 0.0

def shape_match(pred, expected):
    if pred is None or expected is None:
        return False
    if len(pred) != len(expected):
        return False
    return all(len(rp) == len(re) for rp, re in zip(pred, expected))

def get_shape_str(grid):
    if grid is None:
        return "None"
    if not grid:
        return "0x0"
    return f"{len(grid)}x{len(grid[0]) if grid[0] else 0}"

# Cargar datos
print("Cargando datos...")
with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    solutions = json.load(f)

# Cargar traces
traces = {}
with open('src/artifacts/task_traces.jsonl') as f:
    for line in f:
        rec = json.loads(line)
        traces[rec['task_id']] = rec

# Cargar submission
with open('submission_fase12.json') as f:
    submission = json.load(f)

print(f"Tasks: {len(challenges)}, Solutions: {len(solutions)}, Submission: {len(submission)}")

# Analizar
near_misses = []
shape_mismatches = []
correct = []
wrong_fallbacks_close = []

for task_id in challenges:
    if task_id not in solutions or task_id not in submission:
        continue
    
    # Extraer predicción: submission[id] = [{"attempt_1": grid, "attempt_2": grid}]
    sub_entry = submission[task_id]
    if isinstance(sub_entry, list) and len(sub_entry) > 0:
        attempts = sub_entry[0]
        if isinstance(attempts, dict):
            pred = attempts.get('attempt_1', None)
        elif isinstance(attempts, list):
            pred = attempts
        else:
            pred = None
    else:
        pred = None
    
    # Extraer solución esperada
    sol_entry = solutions[task_id]
    if isinstance(sol_entry, list) and len(sol_entry) > 0:
        expected = sol_entry[0]
    else:
        expected = None
    
    if pred is None or expected is None:
        continue
    
    trace = traces.get(task_id, {})
    tier = trace.get('tier_used', 'unknown')
    family = trace.get('selected_family', 'unknown')
    
    is_correct = grids_equal(pred, expected)
    is_fallback = 'fallback' in tier
    
    if is_correct:
        correct.append(task_id)
        continue
    
    pct = pixel_match_pct(pred, expected)
    same_shape = shape_match(pred, expected)
    
    entry = {
        'task_id': task_id,
        'tier': tier,
        'family': family,
        'match_pct': round(pct, 1),
        'same_shape': same_shape,
        'pred_shape': get_shape_str(pred),
        'expected_shape': get_shape_str(expected),
    }
    
    if not is_fallback and pct >= 0:
        near_misses.append(entry)
    elif not is_fallback and pct < 0:
        shape_mismatches.append(entry)
    elif is_fallback and same_shape and pct >= 50:
        wrong_fallbacks_close.append(entry)

# Ordenar
near_misses.sort(key=lambda x: x['match_pct'], reverse=True)
shape_mismatches.sort(key=lambda x: x['task_id'])
wrong_fallbacks_close.sort(key=lambda x: x['match_pct'], reverse=True)

print(f"\n✅ Correctas: {len(correct)}")

print(f"\n{'='*80}")
print(f"🎯 NEAR MISSES: Solver real, forma correcta, pixels parciales ({len(near_misses)})")
print(f"{'='*80}")
for nm in near_misses[:30]:
    print(f"  {nm['task_id']}  {nm['tier']:30s}  match={nm['match_pct']:5.1f}%  family={nm['family']}")

print(f"\n{'='*80}")
print(f"📐 SHAPE MISMATCHES: Solver real, forma incorrecta ({len(shape_mismatches)})")
print(f"{'='*80}")
for sm in shape_mismatches[:20]:
    print(f"  {sm['task_id']}  {sm['tier']:30s}  pred={sm['pred_shape']}  exp={sm['expected_shape']}  family={sm['family']}")

print(f"\n{'='*80}")
print(f"🔍 FALLBACKS CERCANOS: Fallback con >50% pixel match ({len(wrong_fallbacks_close)})")
print(f"{'='*80}")
for fb in wrong_fallbacks_close[:30]:
    print(f"  {fb['task_id']}  {fb['tier']:30s}  match={fb['match_pct']:5.1f}%  family={fb['family']}")

print(f"\n{'='*80}")
print(f"📊 TASKS NO RESUELTAS POR FAMILIA")
print(f"{'='*80}")
family_counts = {}
for task_id in challenges:
    if task_id in correct:
        continue
    trace = traces.get(task_id, {})
    fam = trace.get('selected_family', 'unknown')
    family_counts[fam] = family_counts.get(fam, 0) + 1

for fam, count in sorted(family_counts.items(), key=lambda x: -x[1]):
    print(f"  {fam:25s}  {count:4d} tasks sin resolver")

# Resumen por tier de las incorrectas
print(f"\n{'='*80}")
print(f"📊 DISTRIBUCIÓN POR TIER (solo incorrectas)")
print(f"{'='*80}")
tier_counts = {}
for entry in near_misses + shape_mismatches + wrong_fallbacks_close:
    t = entry['tier']
    tier_counts[t] = tier_counts.get(t, 0) + 1
# Agregar fallbacks que no están en las listas anteriores
for task_id in challenges:
    if task_id in correct:
        continue
    trace = traces.get(task_id, {})
    t = trace.get('tier_used', 'unknown')
    if t not in tier_counts:
        tier_counts[t] = 0
    tier_counts[t] = tier_counts.get(t, 0)

for t, count in sorted(tier_counts.items(), key=lambda x: -x[1]):
    if count > 0:
        print(f"  {t:35s}  {count:4d}")
