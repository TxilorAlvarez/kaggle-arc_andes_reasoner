"""
Clasifica las 349 tasks con fallback >50% match por tipo de transformación.
Esto nos dice qué estrategias agregar a pixel_diff_rule y qué templates DSL crear.
"""
import json
from collections import Counter

with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    solutions = json.load(f)
with open('submission_fase12.json') as f:
    submission = json.load(f)
with open('src/artifacts/task_traces.jsonl') as f:
    traces = {}
    for line in f:
        rec = json.loads(line)
        traces[rec['task_id']] = rec

def get_pred(task_id):
    sub = submission[task_id]
    if isinstance(sub, list) and sub:
        att = sub[0]
        if isinstance(att, dict):
            return att.get('attempt_1')
    return None

def pixel_match(pred, exp):
    if not pred or not exp or len(pred) != len(exp):
        return -1
    total = correct = 0
    for rp, re in zip(pred, exp):
        if len(rp) != len(re):
            return -1
        for vp, ve in zip(rp, re):
            total += 1
            if vp == ve:
                correct += 1
    return correct / total * 100 if total else 0

# Clasificar cada task por patrón
categories = {
    'same_size_few_pixel_change': [],    # input=output size, <15% pixels change
    'same_size_color_remap': [],          # input=output size, colors systematically remapped
    'same_size_fill_regions': [],         # input=output size, 0s become non-zero
    'same_size_complex': [],              # input=output size, >15% change
    'output_smaller_crop': [],            # output is subgrid of input
    'output_smaller_extract': [],         # output smaller, not obvious crop
    'output_larger_tile': [],             # output larger, possibly tiled
    'output_larger_expand': [],           # output larger, other
    'size_change_other': [],              # other size changes
}

for task_id in challenges:
    if task_id not in solutions:
        continue
    
    trace = traces.get(task_id, {})
    tier = trace.get('tier_used', '')
    if 'fallback' not in tier:
        continue
    
    pred = get_pred(task_id)
    exp = solutions[task_id][0]
    pct = pixel_match(pred, exp)
    if pct < 50:
        continue
    
    task = challenges[task_id]
    train = task['train']
    
    # Analyze train examples
    same_size = all(
        len(ex['input']) == len(ex['output']) and len(ex['input'][0]) == len(ex['output'][0])
        for ex in train
    )
    
    if same_size:
        # Count changes
        total_pixels = 0
        changed_pixels = 0
        change_types = Counter()  # from->to
        fill_count = 0  # 0->nonzero
        
        for ex in train:
            inp, out = ex['input'], ex['output']
            for r in range(len(inp)):
                for c in range(len(inp[0])):
                    total_pixels += 1
                    if inp[r][c] != out[r][c]:
                        changed_pixels += 1
                        change_types[f"{inp[r][c]}->{out[r][c]}"] += 1
                        if inp[r][c] == 0 and out[r][c] != 0:
                            fill_count += 1
        
        change_pct = changed_pixels / total_pixels * 100 if total_pixels else 0
        
        # Is it mostly filling 0s?
        all_from_zero = all(k.startswith('0->') for k in change_types)
        all_to_same = len(set(k.split('->')[1] for k in change_types)) == 1
        
        # Is it color remapping? (A->B consistently)
        is_remap = len(change_types) <= 3 and change_pct > 5
        
        if change_pct <= 15:
            if fill_count == changed_pixels and fill_count > 0:
                categories['same_size_fill_regions'].append(
                    (task_id, round(pct, 1), round(change_pct, 1), dict(change_types))
                )
            else:
                categories['same_size_few_pixel_change'].append(
                    (task_id, round(pct, 1), round(change_pct, 1), dict(change_types))
                )
        elif is_remap:
            categories['same_size_color_remap'].append(
                (task_id, round(pct, 1), round(change_pct, 1), dict(change_types))
            )
        else:
            categories['same_size_complex'].append(
                (task_id, round(pct, 1), round(change_pct, 1), dict(change_types))
            )
    else:
        # Different sizes
        inp_sizes = [(len(ex['input']), len(ex['input'][0])) for ex in train]
        out_sizes = [(len(ex['output']), len(ex['output'][0])) for ex in train]
        
        all_smaller = all(oh*ow < ih*iw for (ih,iw),(oh,ow) in zip(inp_sizes, out_sizes))
        all_larger = all(oh*ow > ih*iw for (ih,iw),(oh,ow) in zip(inp_sizes, out_sizes))
        
        # Check if output is exact multiple
        ratios = set()
        for (ih,iw),(oh,ow) in zip(inp_sizes, out_sizes):
            if ih > 0 and iw > 0:
                ratios.add((round(oh/ih,2), round(ow/iw,2)))
        
        if all_smaller:
            categories['output_smaller_crop'].append(
                (task_id, round(pct,1), inp_sizes[0], out_sizes[0])
            )
        elif all_larger:
            if len(ratios) == 1:
                categories['output_larger_tile'].append(
                    (task_id, round(pct,1), inp_sizes[0], out_sizes[0], list(ratios)[0])
                )
            else:
                categories['output_larger_expand'].append(
                    (task_id, round(pct,1), inp_sizes[0], out_sizes[0])
                )
        else:
            categories['size_change_other'].append(
                (task_id, round(pct,1), inp_sizes[0], out_sizes[0])
            )

# Print results
for cat_name, items in categories.items():
    print(f"\n{'='*80}")
    print(f"📊 {cat_name}: {len(items)} tasks")
    print(f"{'='*80}")
    
    items.sort(key=lambda x: x[1], reverse=True)
    for item in items[:15]:
        if len(item) == 4 and isinstance(item[3], dict):
            task_id, pct, change_pct, changes = item
            top_changes = sorted(changes.items(), key=lambda x: -x[1])[:3]
            changes_str = ', '.join(f'{k}:{v}x' for k,v in top_changes)
            print(f"  {task_id}  match={pct:5.1f}%  change={change_pct:4.1f}%  [{changes_str}]")
        else:
            print(f"  {item}")

print(f"\n{'='*80}")
print(f"📊 RESUMEN")
print(f"{'='*80}")
for cat_name, items in categories.items():
    if items:
        print(f"  {cat_name:35s}  {len(items):4d} tasks")
total = sum(len(v) for v in categories.values())
print(f"  {'TOTAL':35s}  {total:4d} tasks")
