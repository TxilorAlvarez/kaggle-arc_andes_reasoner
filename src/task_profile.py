# src/task_profile.py
"""
Task Profiler: clasifica cada tarea ANTES de intentar resolver.
Esto permite enrutar a familias de solvers específicos.
"""

from src.grid_ops import grid_to_list


def profile_task(task: dict) -> dict:
    """
    Analiza una tarea y retorna un diccionario de features.
    """
    train = task['train']

    profiles = []
    for pair in train:
        inp = grid_to_list(pair['input'])
        out = grid_to_list(pair['output'])
        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = len(out), len(out[0])

        # Colores
        colors_in = set(inp[r][c] for r in range(h_in) for c in range(w_in))
        colors_out = set(out[r][c] for r in range(h_out) for c in range(w_out))

        profiles.append({
            'same_shape': h_in == h_out and w_in == w_out,
            'output_smaller': h_out < h_in or w_out < w_in,
            'output_larger': h_out > h_in or w_out > w_in,
            'h_ratio': h_out / h_in if h_in > 0 else 0,
            'w_ratio': w_out / w_in if w_in > 0 else 0,
            'h_divisible': h_out % h_in == 0 if h_in > 0 else False,
            'w_divisible': w_out % w_in == 0 if w_in > 0 else False,
            'n_colors_in': len(colors_in),
            'n_colors_out': len(colors_out),
            'same_colors': colors_in == colors_out,
            'new_colors_in_output': len(colors_out - colors_in),
            'lost_colors': len(colors_in - colors_out),
        })

    # Agregar sobre todos los train pairs
    result = {
        'n_train': len(train),
        'all_same_shape': all(p['same_shape'] for p in profiles),
        'all_output_smaller': all(p['output_smaller'] for p in profiles),
        'all_output_larger': all(p['output_larger'] for p in profiles),
        'all_same_colors': all(p['same_colors'] for p in profiles),
        'consistent_h_ratio': len(set(p['h_ratio'] for p in profiles)) == 1,
        'consistent_w_ratio': len(set(p['w_ratio'] for p in profiles)) == 1,
        'h_ratio': profiles[0]['h_ratio'] if profiles else 0,
        'w_ratio': profiles[0]['w_ratio'] if profiles else 0,
    }

    # Clasificación por familia
    families = []
    if result['all_same_shape'] and result['all_same_colors']:
        families.append('color_transform')
    if result['all_same_shape'] and not result['all_same_colors']:
        families.append('color_change')
    if result['all_output_smaller']:
        families.append('extraction')
    if result['all_output_larger']:
        families.append('expansion')
    if result['consistent_h_ratio'] and result['h_ratio'] == 0.5:
        families.append('overlay_halves')

    result['families'] = families
    return result