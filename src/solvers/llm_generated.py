"""
Solvers generados por LLM Offline (Verificados manualmente).
Cada función resuelve una FAMILIA de tareas, no solo una tarea específica.
"""
from src.io import Grid
from src.grid_ops import grid_to_list, grid_size

# --- SOLVER FAMILIA 1: Mosaico Espejado Alternado ---
def solve_alternating_tile(grid: Grid) -> Grid:
    """Input NxN -> Output 3Nx3N con filas alternas espejadas."""
    g = grid_to_list(grid)
    h, w = grid_size(grid)
    
    out = []
    for block_row in range(3):
        for r in range(h):
            row = []
            for block_col in range(3):
                if (block_row + block_col) % 2 == 0:
                    row.extend(g[r])
                else:
                    row.extend(g[r][::-1])
            out.append(row)
    return Grid(grid=out)

# --- SOLVER FAMILIA 2: Auto-Convolución (Kronecker) ---
def solve_self_tiling(grid: Grid) -> Grid:
    """Cada celda no-cero se reemplaza por copia del grid. Cero -> bloque de ceros."""
    g = grid_to_list(grid)
    h, w = grid_size(grid)
    
    out = []
    for r in range(h):
        for sub_r in range(h):
            row = []
            for c in range(w):
                if g[r][c] != 0:
                    row.extend(g[sub_r])
                else:
                    row.extend([0] * w)
            out.append(row)
    return Grid(grid=out)

# --- SOLVER FAMILIA 3: Recolorear por Indicador + Eliminar Indicador ---
def solve_recolor_by_indicator(task: dict) -> list:
    """
    Detecta objeto grande (color 8) e indicador (color 1).
    Cuenta pixeles del indicador para determinar color de reemplazo.
    Elimina el indicador del output.
    """
    from src.objects import find_objects
    
    def _solve_single(train_examples, test_input):
        g = grid_to_list(test_input)
        h, w = grid_size(test_input)
        
        # Aprender el mapeo de los ejemplos de train
        color_map = {}
        for ex in train_examples:
            inp = grid_to_list(ex['input'])
            outp = grid_to_list(ex['output'])
            ih, iw = len(inp), len(inp[0])
            
            # Encontrar qué color reemplazó al 8
            for r in range(ih):
                for c in range(iw):
                    if inp[r][c] == 8 and outp[r][c] != 0:
                        replacement_color = outp[r][c]
                        break
                else:
                    continue
                break
            
            # Contar pixeles de color 1 en el input
            count_1 = sum(1 for row in inp for val in row if val == 1)
            color_map[count_1] = replacement_color
        
        # Aplicar al test
        count_1_test = sum(1 for row in g for val in row if val == 1)
        
        if count_1_test in color_map:
            new_color = color_map[count_1_test]
        else:
            # Fallback: usar el color más común en el mapeo
            new_color = list(color_map.values())[0] if color_map else 2
        
        out = []
        for r in range(h):
            row = []
            for c in range(w):
                if g[r][c] == 8:
                    row.append(new_color)
                elif g[r][c] == 1:
                    row.append(0)
                else:
                    row.append(g[r][c])
            out.append(row)
        return out
    
    results = []
    for test_input in task['test']:
        results.append(_solve_single(task['train'], test_input))
    return results

# Lista de solvers para el ensemble
llm_solvers_list = [
    solve_alternating_tile,
    solve_self_tiling,
]