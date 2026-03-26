from typing import List, Dict
from src.io import Grid
from src.grid_ops import grid_to_list, grid_size
from src.objects import find_objects

class SemanticPerceiver:
    """Convierte grids en descripciones completas para el LLM."""
    
    def __init__(self, bg_color=0):
        self.bg_color = bg_color

    def _grid_to_str(self, grid: Grid) -> str:
        """Convierte grid a string legible."""
        g = grid_to_list(grid)
        return "\n".join(["  " + str(row) for row in g])

    def _analyze_grid(self, grid: Grid, name: str) -> str:
        g = grid_to_list(grid)
        h, w = grid_size(grid)
        
        colores = {}
        for row in g:
            for val in row:
                colores[val] = colores.get(val, 0) + 1
                
        objetos = find_objects(grid, self.bg_color)
        
        desc = f"- {name}: Matriz {h}x{w}\n"
        desc += f"  Datos:\n{self._grid_to_str(grid)}\n"
        
        colores_activos = {k: v for k, v in sorted(colores.items()) if k != self.bg_color}
        if colores_activos:
            desc += f"  Colores (sin fondo): {colores_activos}\n"
            
        if objetos:
            desc += f"  Objetos detectados: {len(objetos)}\n"
            for i, obj in enumerate(objetos[:5]):
                desc += f"    Obj{i+1}: color={obj['color']}, pixels={len(obj['pixels'])}, bbox={obj['bbox']}\n"
            
        return desc

    def generar_prompt_para_llm(self, task: dict, task_id: str) -> str:
        prompt = f"### ARC TASK: {task_id}\n"
        prompt += "Escribe `def solve(grid):` que transforme Input→Output.\n\n"
        
        for i, ex in enumerate(task['train']):
            prompt += f"## Ejemplo {i+1}:\n"
            prompt += self._analyze_grid(ex['input'], "INPUT")
            prompt += self._analyze_grid(ex['output'], "OUTPUT")
            
            in_h, in_w = grid_size(ex['input'])
            out_h, out_w = grid_size(ex['output'])
            if (in_h, in_w) != (out_h, out_w):
                prompt += f"  [CAMBIO TAMAÑO: {in_h}x{in_w} → {out_h}x{out_w}]\n"
            prompt += "\n"
            
        prompt += "## Test Input:\n"
        for i, test_inp in enumerate(task['test']):
            prompt += self._analyze_grid(test_inp, f"TEST_INPUT_{i+1}")
        
        return prompt