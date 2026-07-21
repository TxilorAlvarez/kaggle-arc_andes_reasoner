"""
grid_objects.py — Parser objeto-relacional para ARC-AGI-2
ANDES REASONER — Núcleo de percepción estructurada

Convierte una grilla cruda en una representación rica de objetos y relaciones.
Compatible con el pipeline existente (no rompe nada).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Set, Optional, Any
from collections import defaultdict
import numpy as np


# ─────────────────────────────────────────────────────────────
# TIPOS BASE
# ─────────────────────────────────────────────────────────────

Grid = List[List[int]]
Cell = Tuple[int, int]  # (row, col)

# Colores especiales
BG_COLOR   = 0   # negro = fondo por defecto
NULL_COLOR = -1  # sin color


# ─────────────────────────────────────────────────────────────
# OBJETO ARC
# ─────────────────────────────────────────────────────────────

@dataclass
class ARCObject:
    """
    Un objeto en la grilla ARC.
    Puede ser un componente conexo, un panel, una región, etc.
    """
    object_id: int
    color: int                          # color dominante
    cells: List[Cell]                   # lista de (row, col)

    # Propiedades geométricas (calculadas)
    min_row: int = 0
    max_row: int = 0
    min_col: int = 0
    max_col: int = 0
    area: int = 0
    bbox_area: int = 0
    perimeter: int = 0
    is_rectangle: bool = False
    is_square: bool = False
    touching_border: bool = False
    
    # Propiedades de color
    color_histogram: Dict[int, int] = field(default_factory=dict)
    is_monochromatic: bool = True
    
    # Propiedades de simetría
    sym_h: bool = False   # simetría horizontal
    sym_v: bool = False   # simetría vertical
    sym_d: bool = False   # simetría diagonal principal
    sym_a: bool = False   # simetría diagonal anti
    
    # Propiedades de estructura
    has_holes: bool = False
    hole_cells: List[Cell] = field(default_factory=list)
    interior_cells: List[Cell] = field(default_factory=list)
    
    # Metadata
    tags: Set[str] = field(default_factory=set)
    
    @property
    def height(self) -> int:
        return self.max_row - self.min_row + 1
    
    @property
    def width(self) -> int:
        return self.max_col - self.min_col + 1
    
    @property
    def centroid(self) -> Tuple[float, float]:
        if not self.cells:
            return (0.0, 0.0)
        rows = [r for r, c in self.cells]
        cols = [c for r, c in self.cells]
        return (sum(rows) / len(rows), sum(cols) / len(cols))
    
    def to_local_grid(self) -> Grid:
        """Exporta el objeto en coordenadas locales (bounding box)."""
        h, w = self.height, self.width
        grid = [[0] * w for _ in range(h)]
        cells_set = set(self.cells)
        for r in range(h):
            for c in range(w):
                gr, gc = r + self.min_row, c + self.min_col
                if (gr, gc) in cells_set:
                    grid[r][c] = self.color
        return grid
    
    def __repr__(self):
        return (f"ARCObject(id={self.object_id}, color={self.color}, "
                f"area={self.area}, bbox=({self.min_row},{self.min_col})"
                f"-({self.max_row},{self.max_col}), tags={self.tags})")


# ─────────────────────────────────────────────────────────────
# RELACIONES ENTRE OBJETOS
# ─────────────────────────────────────────────────────────────

@dataclass
class ObjectRelation:
    obj_a: int           # object_id
    obj_b: int           # object_id
    relation_type: str   # left_of, above, inside, touching, etc.
    value: Any = None    # valor adicional (distancia, etc.)


# ─────────────────────────────────────────────────────────────
# ESCENA COMPLETA
# ─────────────────────────────────────────────────────────────

@dataclass
class GridScene:
    """
    Representación completa de una grilla ARC.
    Contiene objetos, relaciones y features globales.
    """
    grid: Grid
    height: int
    width: int
    background_color: int
    objects: List[ARCObject]
    relations: List[ObjectRelation]
    
    # Features globales
    unique_colors: List[int] = field(default_factory=list)
    color_counts: Dict[int, int] = field(default_factory=dict)
    has_symmetry_h: bool = False
    has_symmetry_v: bool = False
    has_symmetry_d: bool = False
    
    # Índices para acceso rápido
    _obj_by_id: Dict[int, ARCObject] = field(default_factory=dict, repr=False)
    _obj_by_color: Dict[int, List[ARCObject]] = field(default_factory=dict, repr=False)
    
    def __post_init__(self):
        self._obj_by_id = {o.object_id: o for o in self.objects}
        self._obj_by_color = defaultdict(list)
        for o in self.objects:
            self._obj_by_color[o.color].append(o)
    
    def get_object(self, obj_id: int) -> Optional[ARCObject]:
        return self._obj_by_id.get(obj_id)
    
    def objects_by_color(self, color: int) -> List[ARCObject]:
        return self._obj_by_color.get(color, [])
    
    def largest_object(self, exclude_bg=True) -> Optional[ARCObject]:
        objs = [o for o in self.objects 
                if not (exclude_bg and o.color == self.background_color)]
        if not objs:
            return None
        return max(objs, key=lambda o: o.area)
    
    def smallest_object(self, exclude_bg=True) -> Optional[ARCObject]:
        objs = [o for o in self.objects 
                if not (exclude_bg and o.color == self.background_color)]
        if not objs:
            return None
        return min(objs, key=lambda o: o.area)
    
    def objects_sorted_by_size(self, exclude_bg=True, reverse=True) -> List[ARCObject]:
        objs = [o for o in self.objects 
                if not (exclude_bg and o.color == self.background_color)]
        return sorted(objs, key=lambda o: o.area, reverse=reverse)
    
    def objects_touching_border(self) -> List[ARCObject]:
        return [o for o in self.objects if o.touching_border]
    
    def objects_not_touching_border(self) -> List[ARCObject]:
        return [o for o in self.objects if not o.touching_border]
    
    def non_background_objects(self) -> List[ARCObject]:
        return [o for o in self.objects if o.color != self.background_color]


# ─────────────────────────────────────────────────────────────
# PARSER PRINCIPAL
# ─────────────────────────────────────────────────────────────

class GridParser:
    """
    Convierte una grilla cruda en un GridScene completo.
    
    Uso:
        parser = GridParser()
        scene  = parser.parse(grid)
    """
    
    def __init__(self, connectivity: int = 4):
        """
        connectivity: 4 = Von Neumann, 8 = Moore
        """
        self.connectivity = connectivity
        self._neighbors_4 = [(-1,0),(1,0),(0,-1),(0,1)]
        self._neighbors_8 = [(-1,-1),(-1,0),(-1,1),
                              (0,-1),         (0,1),
                              (1,-1), (1,0),  (1,1)]
    
    def parse(self, grid: Grid, connectivity: int = None) -> GridScene:
        """Parse completo de una grilla."""
        if not grid or not grid[0]:
            return self._empty_scene(grid)
        
        conn = connectivity if connectivity is not None else self.connectivity
        
        H = len(grid)
        W = len(grid[0])
        np_grid = np.array(grid, dtype=np.int32)
        
        # 1. Background
        bg_color = self._detect_background(np_grid, H, W)
        
        # 2. Color stats
        unique_colors, color_counts = self._color_stats(np_grid)
        
        # 3. Componentes conexos
        objects = self._extract_connected_components(
            np_grid, H, W, bg_color, conn
        )
        
        # 4. Enriquecer objetos
        for obj in objects:
            self._enrich_object(obj, np_grid, H, W, bg_color)
        
        # 5. Relaciones
        relations = self._compute_relations(objects, H, W)
        
        # 6. Features globales
        sym_h = self._check_global_symmetry_h(np_grid, H, W)
        sym_v = self._check_global_symmetry_v(np_grid, H, W)
        sym_d = self._check_global_symmetry_d(np_grid, H, W)
        
        scene = GridScene(
            grid=grid,
            height=H,
            width=W,
            background_color=bg_color,
            objects=objects,
            relations=relations,
            unique_colors=unique_colors,
            color_counts=dict(color_counts),
            has_symmetry_h=sym_h,
            has_symmetry_v=sym_v,
            has_symmetry_d=sym_d,
        )
        return scene
    
    # ── Detección de background ────────────────────────────────────────────
    
    def _detect_background(self, grid: np.ndarray, H: int, W: int) -> int:
        """
        Color de fondo: el más frecuente. 
        Desempate: preferir 0 (negro).
        """
        counts = defaultdict(int)
        for r in range(H):
            for c in range(W):
                counts[int(grid[r, c])] += 1
        
        if not counts:
            return 0
        
        max_count = max(counts.values())
        candidates = [color for color, cnt in counts.items() 
                      if cnt == max_count]
        
        if 0 in candidates:
            return 0
        return min(candidates)
    
    # ── Color stats ────────────────────────────────────────────────────────
    
    def _color_stats(self, grid: np.ndarray):
        unique, counts = np.unique(grid, return_counts=True)
        color_counts   = dict(zip(unique.tolist(), counts.tolist()))
        unique_colors  = sorted(color_counts.keys())
        return unique_colors, color_counts
    
    # ── Componentes conexos ────────────────────────────────────────────────
    
    def _extract_connected_components(
        self, grid: np.ndarray, H: int, W: int,
        bg_color: int, connectivity: int
    ) -> List[ARCObject]:
        
        visited  = np.zeros((H, W), dtype=bool)
        objects  = []
        obj_id   = 0
        
        neighbors = (self._neighbors_4 if connectivity == 4 
                     else self._neighbors_8)
        
        # Primero extraer componentes de no-background
        for start_r in range(H):
            for start_c in range(W):
                if visited[start_r, start_c]:
                    continue
                color = int(grid[start_r, start_c])
                if color == bg_color:
                    visited[start_r, start_c] = True
                    continue
                
                # BFS
                cells = []
                queue = [(start_r, start_c)]
                visited[start_r, start_c] = True
                
                while queue:
                    r, c = queue.pop(0)
                    cells.append((r, c))
                    for dr, dc in neighbors:
                        nr, nc = r + dr, c + dc
                        if (0 <= nr < H and 0 <= nc < W
                                and not visited[nr, nc]
                                and int(grid[nr, nc]) == color):
                            visited[nr, nc] = True
                            queue.append((nr, nc))
                
                if cells:
                    obj = ARCObject(
                        object_id=obj_id,
                        color=color,
                        cells=cells,
                    )
                    objects.append(obj)
                    obj_id += 1
        
        # También agregar componente de background como objeto especial
        bg_cells = []
        for r in range(H):
            for c in range(W):
                if int(grid[r, c]) == bg_color:
                    bg_cells.append((r, c))
        
        if bg_cells:
            bg_obj = ARCObject(
                object_id=obj_id,
                color=bg_color,
                cells=bg_cells,
            )
            bg_obj.tags.add('background')
            objects.append(bg_obj)
        
        return objects
    
    # ── Enriquecimiento de objetos ─────────────────────────────────────────
    
    def _enrich_object(
        self, obj: ARCObject, grid: np.ndarray,
        H: int, W: int, bg_color: int
    ):
        if not obj.cells:
            return
        
        rows = [r for r, c in obj.cells]
        cols = [c for r, c in obj.cells]
        
        obj.min_row = min(rows)
        obj.max_row = max(rows)
        obj.min_col = min(cols)
        obj.max_col = max(cols)
        obj.area    = len(obj.cells)
        obj.bbox_area = obj.height * obj.width
        
        # Histograma de color
        hist = defaultdict(int)
        for r, c in obj.cells:
            hist[int(grid[r, c])] += 1
        obj.color_histogram = dict(hist)
        obj.is_monochromatic = len(hist) == 1
        
        # Rectángulo / cuadrado
        cells_set = set(obj.cells)
        expected = {(r, c)
                    for r in range(obj.min_row, obj.max_row + 1)
                    for c in range(obj.min_col, obj.max_col + 1)}
        obj.is_rectangle = (cells_set == expected)
        obj.is_square    = obj.is_rectangle and (obj.height == obj.width)
        
        # Toca borde
        obj.touching_border = (
            obj.min_row == 0 or obj.max_row == H - 1 or
            obj.min_col == 0 or obj.max_col == W - 1
        )
        
        # Perímetro
        obj.perimeter = self._compute_perimeter(cells_set)
        
        # Huecos (interior que no es parte del objeto)
        if obj.is_rectangle:
            interior = expected - cells_set
            obj.has_holes     = len(interior) > 0
            obj.hole_cells    = list(interior)
            obj.interior_cells = obj.hole_cells
        else:
            holes = self._find_holes(obj, grid, H, W, bg_color)
            obj.has_holes     = len(holes) > 0
            obj.hole_cells    = holes
            obj.interior_cells = holes
        
        # Simetrías locales
        local = obj.to_local_grid()
        obj.sym_h = self._check_grid_sym_h(local)
        obj.sym_v = self._check_grid_sym_v(local)
        
        # Tags automáticos
        if 'background' not in obj.tags:
            if obj.is_square:   obj.tags.add('square')
            if obj.is_rectangle: obj.tags.add('rectangle')
            if obj.has_holes:   obj.tags.add('has_holes')
            if obj.touching_border: obj.tags.add('border')
            if obj.area == 1:   obj.tags.add('pixel')
            if obj.sym_h:       obj.tags.add('sym_h')
            if obj.sym_v:       obj.tags.add('sym_v')
    
    def _compute_perimeter(self, cells_set: Set[Cell]) -> int:
        """Perímetro = celdas de borde (con vecino exterior)."""
        count = 0
        for r, c in cells_set:
            for dr, dc in self._neighbors_4:
                if (r + dr, c + dc) not in cells_set:
                    count += 1
        return count
    
    def _find_holes(
        self, obj: ARCObject, grid: np.ndarray,
        H: int, W: int, bg_color: int
    ) -> List[Cell]:
        """
        Encuentra celdas de background que están completamente
        rodeadas por el objeto (flood fill desde bordes).
        """
        cells_set = set(obj.cells)
        
        # Flood fill de fondo desde esquinas del bounding box
        expanded_r0 = max(0, obj.min_row - 1)
        expanded_r1 = min(H - 1, obj.max_row + 1)
        expanded_c0 = max(0, obj.min_col - 1)
        expanded_c1 = min(W - 1, obj.max_col + 1)
        
        # Celdas candidatas a hueco: dentro del bbox y no parte del objeto
        candidate_holes = set()
        for r in range(obj.min_row, obj.max_row + 1):
            for c in range(obj.min_col, obj.max_col + 1):
                if (r, c) not in cells_set:
                    candidate_holes.add((r, c))
        
        if not candidate_holes:
            return []
        
        # BFS desde los bordes del bbox expandido
        reachable_from_outside = set()
        queue = []
        visited_ff = set()
        
        for r in range(expanded_r0, expanded_r1 + 1):
            for c in [expanded_c0, expanded_c1]:
                if (r, c) not in cells_set and (r, c) not in visited_ff:
                    queue.append((r, c))
                    visited_ff.add((r, c))
        for c in range(expanded_c0, expanded_c1 + 1):
            for r in [expanded_r0, expanded_r1]:
                if (r, c) not in cells_set and (r, c) not in visited_ff:
                    queue.append((r, c))
                    visited_ff.add((r, c))
        
        while queue:
            r, c = queue.pop(0)
            reachable_from_outside.add((r, c))
            for dr, dc in self._neighbors_4:
                nr, nc = r + dr, c + dc
                if (expanded_r0 <= nr <= expanded_r1 and
                        expanded_c0 <= nc <= expanded_c1 and
                        (nr, nc) not in cells_set and
                        (nr, nc) not in visited_ff):
                    visited_ff.add((nr, nc))
                    queue.append((nr, nc))
        
        holes = [cell for cell in candidate_holes 
                 if cell not in reachable_from_outside]
        return holes
    
    # ── Relaciones entre objetos ───────────────────────────────────────────
    
    def _compute_relations(
        self, objects: List[ARCObject], H: int, W: int
    ) -> List[ObjectRelation]:
        
        relations = []
        non_bg_objs = [o for o in objects if 'background' not in o.tags]
        
        for i, obj_a in enumerate(non_bg_objs):
            for j, obj_b in enumerate(non_bg_objs):
                if i >= j:
                    continue
                
                # Posición relativa
                ca = obj_a.centroid
                cb = obj_b.centroid
                
                if ca[0] < cb[0] - 0.5:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'above'))
                elif ca[0] > cb[0] + 0.5:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'below'))
                
                if ca[1] < cb[1] - 0.5:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'left_of'))
                elif ca[1] > cb[1] + 0.5:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'right_of'))
                
                # Alineación
                if abs(ca[0] - cb[0]) < 0.5:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'row_aligned'))
                if abs(ca[1] - cb[1]) < 0.5:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'col_aligned'))
                
                # Mismo tamaño / color / forma
                if obj_a.area == obj_b.area:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'same_size'))
                if obj_a.color == obj_b.color:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'same_color'))
                if (obj_a.height == obj_b.height and obj_a.width == obj_b.width):
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'same_bbox'))
                
                # Touching (vecindad 1 pixel)
                cells_a = set(obj_a.cells)
                cells_b = set(obj_b.cells)
                touching = any(
                    (r + dr, c + dc) in cells_b
                    for r, c in cells_a
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
                )
                if touching:
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'touching'))
                
                # Containment
                if cells_b.issubset(
                    {(r, c) 
                     for r in range(obj_a.min_row, obj_a.max_row + 1)
                     for c in range(obj_a.min_col, obj_a.max_col + 1)}
                ):
                    relations.append(ObjectRelation(obj_a.object_id, obj_b.object_id, 'contains'))
        
        return relations
    
    # ── Simetrías globales ─────────────────────────────────────────────────
    
    def _check_global_symmetry_h(self, grid: np.ndarray, H: int, W: int) -> bool:
        return bool(np.array_equal(grid, np.flipud(grid)))
    
    def _check_global_symmetry_v(self, grid: np.ndarray, H: int, W: int) -> bool:
        return bool(np.array_equal(grid, np.fliplr(grid)))
    
    def _check_global_symmetry_d(self, grid: np.ndarray, H: int, W: int) -> bool:
        if H != W:
            return False
        return bool(np.array_equal(grid, grid.T))
    
    def _check_grid_sym_h(self, grid: Grid) -> bool:
        arr = np.array(grid)
        return bool(np.array_equal(arr, np.flipud(arr)))
    
    def _check_grid_sym_v(self, grid: Grid) -> bool:
        arr = np.array(grid)
        return bool(np.array_equal(arr, np.fliplr(arr)))
    
    # ── Escena vacía ──────────────────────────────────────────────────────
    
    def _empty_scene(self, grid: Grid) -> GridScene:
        return GridScene(
            grid=grid or [],
            height=len(grid),
            width=len(grid[0]) if grid else 0,
            background_color=0,
            objects=[],
            relations=[],
        )


# ─────────────────────────────────────────────────────────────
# UTILIDADES DE RENDERIZADO
# ─────────────────────────────────────────────────────────────

def render_objects_on_grid(
    objects: List[ARCObject],
    H: int, W: int,
    bg_color: int = 0
) -> Grid:
    """Renderiza una lista de objetos sobre una grilla vacía."""
    grid = [[bg_color] * W for _ in range(H)]
    for obj in objects:
        for r, c in obj.cells:
            if 0 <= r < H and 0 <= c < W:
                grid[r][c] = obj.color
    return grid


def translate_object(obj: ARCObject, dr: int, dc: int, H: int, W: int) -> ARCObject:
    """Retorna una copia del objeto trasladado."""
    new_cells = [
        (r + dr, c + dc) for r, c in obj.cells
        if 0 <= r + dr < H and 0 <= c + dc < W
    ]
    import copy
    new_obj = copy.deepcopy(obj)
    new_obj.cells = new_cells
    if new_cells:
        rows = [r for r, c in new_cells]
        cols = [c for r, c in new_cells]
        new_obj.min_row = min(rows)
        new_obj.max_row = max(rows)
        new_obj.min_col = min(cols)
        new_obj.max_col = max(cols)
    return new_obj


def recolor_object(obj: ARCObject, new_color: int) -> ARCObject:
    """Retorna una copia del objeto con nuevo color."""
    import copy
    new_obj = copy.deepcopy(obj)
    new_obj.color = new_color
    new_obj.color_histogram = {new_color: obj.area}
    return new_obj


def flip_object_h(obj: ARCObject) -> ARCObject:
    """Flip horizontal (espejo izquierda-derecha)."""
    import copy
    if not obj.cells:
        return copy.deepcopy(obj)
    mid_c = (obj.min_col + obj.max_col)
    new_obj = copy.deepcopy(obj)
    new_obj.cells = [(r, mid_c - (c - obj.min_col)) for r, c in obj.cells]
    return new_obj


def flip_object_v(obj: ARCObject) -> ARCObject:
    """Flip vertical (espejo arriba-abajo)."""
    import copy
    if not obj.cells:
        return copy.deepcopy(obj)
    mid_r = (obj.min_row + obj.max_row)
    new_obj = copy.deepcopy(obj)
    new_obj.cells = [(mid_r - (r - obj.min_row), c) for r, c in obj.cells]
    return new_obj


def grid_to_numpy(grid: Grid) -> np.ndarray:
    return np.array(grid, dtype=np.int32)


def numpy_to_grid(arr: np.ndarray) -> Grid:
    return arr.tolist()


# ─────────────────────────────────────────────────────────────
# SINGLETON PARSER
# ─────────────────────────────────────────────────────────────

_PARSER_4  = GridParser(connectivity=4)
_PARSER_8  = GridParser(connectivity=8)


def parse_grid(grid: Grid, connectivity: int = 4) -> GridScene:
    """
    Punto de entrada principal.
    
    Uso:
        from src.core.grid_objects import parse_grid
        scene = parse_grid(grid)
    """
    parser = _PARSER_4 if connectivity == 4 else _PARSER_8
    return parser.parse(grid)


def parse_example(example: dict, connectivity: int = 4) -> Tuple[GridScene, GridScene]:
    """
    Parsea un par input/output de training.
    
    Uso:
        in_scene, out_scene = parse_example(pair)
    """
    in_scene  = parse_grid(example['input'], connectivity)
    out_key   = 'output' if 'output' in example else 'input'
    out_scene = parse_grid(example[out_key], connectivity)
    return in_scene, out_scene


# ─────────────────────────────────────────────────────────────
# TEST RÁPIDO
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Grilla de prueba: un cuadrado rojo con hueco negro en el centro
    test_grid = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 2, 2, 2, 2, 2, 0],
        [0, 2, 0, 0, 0, 2, 0],
        [0, 2, 0, 3, 0, 2, 0],
        [0, 2, 0, 0, 0, 2, 0],
        [0, 2, 2, 2, 2, 2, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    
    scene = parse_grid(test_grid)
    
    print(f"Grid: {scene.height}×{scene.width}")
    print(f"Background color: {scene.background_color}")
    print(f"Unique colors: {scene.unique_colors}")
    print(f"Objects found: {len(scene.objects)}")
    print()
    
    for obj in scene.objects:
        print(f"  {obj}")
    
    print(f"\nRelaciones:")
    for rel in scene.relations:
        print(f"  obj_{rel.obj_a} {rel.relation_type} obj_{rel.obj_b}")
    
    print(f"\nSimetrías globales: H={scene.has_symmetry_h}, V={scene.has_symmetry_v}")
