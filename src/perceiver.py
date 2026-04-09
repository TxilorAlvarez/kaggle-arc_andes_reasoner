from typing import Dict, Any, List

from src.io import Grid
from src.grid_ops import grid_to_list, grid_size
from src.objects import find_objects


class SemanticPerceiver:
    """
    Convierte grids ARC en descripciones estructuradas y legibles
    para prompting o inspección semántica.
    """

    def __init__(self, bg_color: int = 0):
        self.bg_color = bg_color

    def _grid_to_str(self, grid: Grid) -> str:
        """Convierte una grilla a string multilínea legible."""
        g = grid_to_list(grid)
        if not g:
            return "  []"
        return "\n".join("  " + str(row) for row in g)

    def _color_histogram(self, g: List[List[int]]) -> Dict[int, int]:
        hist: Dict[int, int] = {}
        for row in g:
            for val in row:
                hist[val] = hist.get(val, 0) + 1
        return hist

    def _analyze_grid(self, grid: Grid, name: str) -> str:
        """
        Describe:
        - tamaño
        - contenido
        - histograma de colores
        - objetos detectados
        """
        g = grid_to_list(grid)
        h, w = grid_size(grid)

        desc = f"- {name}: Matriz {h}x{w}\n"
        desc += f"  Datos:\n{self._grid_to_str(grid)}\n"

        if not g:
            desc += "  Grilla vacía o inválida\n"
            return desc

        colores = self._color_histogram(g)
        colores_activos = {k: v for k, v in sorted(colores.items()) if k != self.bg_color}
        colores_totales = dict(sorted(colores.items()))

        desc += f"  Colores (todos): {colores_totales}\n"
        if colores_activos:
            desc += f"  Colores (sin fondo): {colores_activos}\n"

        objetos = find_objects(grid, self.bg_color)
        desc += f"  Objetos detectados: {len(objetos)}\n"

        for i, obj in enumerate(objetos[:8]):
            desc += (
                f"    Obj{i+1}: "
                f"color={obj['color']}, "
                f"area={obj['area']}, "
                f"bbox={obj['bbox']}, "
                f"size={obj['height']}x{obj['width']}\n"
            )

        if len(objetos) > 8:
            desc += f"    ... {len(objetos) - 8} objetos más\n"

        return desc

    def generar_prompt_para_llm(self, task: dict, task_id: str) -> str:
        """
        Genera prompt detallado para un LLM a partir de una tarea ARC.
        Soporta:
        - train: [{'input': Grid, 'output': Grid}]
        - test: [{'input': Grid}] o lista directa de Grid
        """
        prompt = f"### ARC TASK: {task_id}\n"
        prompt += "Escribe `def solve(grid):` que transforme Input→Output.\n\n"

        train_examples = task.get("train", [])
        test_examples = task.get("test", [])

        for i, ex in enumerate(train_examples):
            if not isinstance(ex, dict):
                continue

            inp = ex.get("input")
            out = ex.get("output")

            prompt += f"## Ejemplo {i + 1}:\n"
            prompt += self._analyze_grid(inp, "INPUT")
            prompt += self._analyze_grid(out, "OUTPUT")

            in_h, in_w = grid_size(inp)
            out_h, out_w = grid_size(out)

            if (in_h, in_w) != (out_h, out_w):
                prompt += f"  [CAMBIO TAMAÑO: {in_h}x{in_w} → {out_h}x{out_w}]\n"
            else:
                prompt += f"  [MISMO TAMAÑO: {in_h}x{in_w}]\n"

            prompt += "\n"

        prompt += "## Test Input:\n"
        for i, test_item in enumerate(test_examples):
            if isinstance(test_item, dict):
                test_inp = test_item.get("input")
            else:
                test_inp = test_item
            prompt += self._analyze_grid(test_inp, f"TEST_INPUT_{i + 1}")

        return prompt