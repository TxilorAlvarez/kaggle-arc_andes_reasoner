from typing import List, Dict
from src.io import Grid
from src.grid_ops import grid_to_list, grid_size
from src.objects import find_objects

class SemanticPerceiver:
    """Capa 1: Convierte grids en descripciones verbales estructuradas para el LLM."""
    
    def __init__(self, bg_color=0):
        self.bg_color = bg_color

    def _analyze_grid(self, grid: Grid, name: str) -> str:
        g = grid_to_list(grid)
        h, w = grid_size(grid)
        
        # Análisis de color
        colores = {}
        for row in g:
            for val in row:
                colores[val] = colores.get(val, 0) + 1
                
        # Análisis de objetos
        objetos = find_objects(grid, self.bg_color)
        
        desc = f"- {name}: Matriz de {h}x{w}.\n"
        
        # Describir fondo y colores
        colores_activos = {k: v for k, v in colores.items() if k != self.bg_color}
        if colores_activos:
            desc += f"  Colores presentes (excluyendo fondo {self.bg_color}): {list(colores_activos.keys())}.\n"
        else:
            desc += f"  Matriz vacía (solo fondo).\n"
            
        # Describir topología (Objetos)
        if objetos:
            desc += f"  Topología: Se detectaron {len(objetos)} objetos aislados.\n"
            # Detallar el objeto más grande
            largest = max(objetos, key=lambda o: len(o['pixels']))
            desc += f"  Objeto principal: Color {largest['color']}, tamaño {len(largest['pixels'])} píxeles, Bounding Box: {largest['bbox']}.\n"
            
        return desc

    def generar_prompt_para_llm(self, task: dict, task_id: str) -> str:
        """Genera el prompt estilo Outlier para Few-Shot."""
        
        prompt = f"### ARC TASK ID: {task_id}\n"
        prompt += "Objetivo: Escribir una función Python `def solve(grid):` que transforme el Input en el Output.\n\n"
        
        prompt += "## EJEMPLOS DE ENTRENAMIENTO:\n"
        for i, ex in enumerate(task['train']):
            prompt += f"Ejemplo {i+1}:\n"
            prompt += self._analyze_grid(ex['input'], "INPUT")
            prompt += self._analyze_grid(ex['output'], "OUTPUT")
            
            # Pista relacional
            in_h, in_w = grid_size(ex['input'])
            out_h, out_w = grid_size(ex['output'])
            if (in_h, in_w) != (out_h, out_w):
                prompt += f"  [!] CAMBIO DE DIMENSIÓN: El output cambió de {in_h}x{in_w} a {out_h}x{out_w}.\n"
            prompt += "\n"
            
        prompt += "## INSTRUCCIONES PARA EL LLM:\n"
        prompt += "1. Analiza los cambios entre INPUT y OUTPUT en los ejemplos.\n"
        prompt += "2. Usa las funciones disponibles: `find_objects(grid)`, `solve_crop(grid)`, etc.\n"
        prompt += "3. Genera SOLO el código Python de la función `def solve_custom_task(grid):`\n"
        
        return prompt