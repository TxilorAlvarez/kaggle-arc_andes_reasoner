# Crear este script temporal: scripts/find_near_misses.py

import json
import numpy as np

# Cargar traces
traces = []
with open('src/artifacts/task_traces.jsonl') as f:
    for line in f:
        traces.append(json.loads(line))

# Cargar solutions
with open('data/train/arc-agi_training_solutions.json') as f:
    solutions = json.load(f)

# Cargar challenges
with open('data/train/arc-agi_training_challenges.json') as f:
    challenges = json.load(f)

# Buscar tasks donde un solver PRODUJO algo (no fallback) pero fue INCORRECTO
near_misses = []
for trace in traces:
    task_id = trace.get('task_id', '')
    solver_type = trace.get('solver_type', '')
    
    # Solo nos interesan las que SÍ tuvieron solver pero fallaron
    if 'fallback' not in solver_type and task_id in solutions:
        expected = solutions[task_id][0]  # primera solución del test
        predicted = trace.get('output', None)
        
        if predicted is not None and predicted != expected:
            # Calcular qué tan cerca estuvo
            exp_arr = np.array(expected)
            pred_arr = np.array(predicted) if len(predicted) == len(expected) else None
            
            if pred_arr is not None and exp_arr.shape == pred_arr.shape:
                match_pct = np.mean(exp_arr == pred_arr) * 100
                near_misses.append({
                    'task_id': task_id,
                    'solver': solver_type,
                    'match_pct': round(match_pct, 1),
                    'shape_expected': exp_arr.shape,
                    'shape_predicted': pred_arr.shape
                })

# Ordenar por cercanía (mayor match% primero)
near_misses.sort(key=lambda x: x['match_pct'], reverse=True)

print(f"\n=== TOP 20 NEAR MISSES ===")
for nm in near_misses[:20]:
    print(f"  {nm['task_id']}  solver={nm['solver']}  match={nm['match_pct']}%")