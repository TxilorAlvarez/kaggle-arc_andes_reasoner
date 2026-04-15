"""
Para cada near-miss, muestra qué solver la generó y el train completo
para entender la regla visual.
"""
import json

with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)
with open('data/train/arc-agi_training_solutions.json') as f:
    solutions = json.load(f)
with open('src/artifacts/task_traces.jsonl') as f:
    traces = {}
    for line in f:
        rec = json.loads(line)
        traces[rec['task_id']] = rec

# Las 3 near-misses con solver real (no fallback)
targets = ['a699fb00', '05f2a901', '48d8fb45']

for task_id in targets:
    task = challenges[task_id]
    trace = traces.get(task_id, {})
    notes = trace.get('notes', '')
    
    print(f"\n{'='*80}")
    print(f"TASK: {task_id}")
    print(f"Tier: {trace.get('tier_used', '?')}")
    print(f"Family: {trace.get('selected_family', '?')}")
    print(f"Notes: {notes}")
    print(f"{'='*80}")
    
    # Mostrar cada ejemplo de train con grids pequeñas
    for i, ex in enumerate(task['train']):
        inp = ex['input']
        out = ex['output']
        print(f"\n  --- Train {i} ---")
        print(f"  Input ({len(inp)}x{len(inp[0])}):")
        for row in inp:
            print(f"    {row}")
        print(f"  Output ({len(out)}x{len(out[0])}):")
        for row in out:
            print(f"    {row}")
        
        # Mostrar diferencias input vs output
        if len(inp) == len(out) and len(inp[0]) == len(out[0]):
            diffs = []
            for r in range(len(inp)):
                for c in range(len(inp[0])):
                    if inp[r][c] != out[r][c]:
                        diffs.append((r, c, inp[r][c], out[r][c]))
            if diffs:
                print(f"  Changes ({len(diffs)}):")
                for r, c, old, new in diffs:
                    print(f"    ({r},{c}): {old} -> {new}")
    
    # Test input
    test_inp = task['test'][0]['input']
    expected = solutions[task_id][0]
    print(f"\n  --- Test ---")
    print(f"  Input ({len(test_inp)}x{len(test_inp[0])}):")
    for row in test_inp:
        print(f"    {row}")
    print(f"  Expected ({len(expected)}x{len(expected[0])}):")
    for row in expected:
        print(f"    {row}")
