"""
src/dsl_ops.py

Typed DSL operations para ARC.
Versión extendida con transformaciones estructurales.
Fase 15 – Object Transform Foundations.
"""

from typing import List, Tuple, Dict, Any, Optional

from src.dsl.types import DSLOperation
from src.object_correspondence import extract_objects


# ============================================================
# DSL TYPE LABELS
# ============================================================

GRID = "grid"
MASK = "mask"
OBJECT = "object"
OBJECTS = "objects"
COLOR = "color"
POINT = "point"
BBOX = "bbox"
SCALAR = "scalar"


Grid = List[List[int]]
Mask = List[List[bool]]


# ============================================================
# Helpers
# ============================================================

def _make_zero_grid(h: int, w: int) -> Grid:
    return [[0 for _ in range(w)] for _ in range(h)]


def _mask_false(h: int, w: int) -> Mask:
    return [[False for _ in range(w)] for _ in range(h)]


def _grid_shape(grid: Grid) -> Tuple[int, int]:
    if not grid:
        return 0, 0
    return len(grid), len(grid[0])


# ============================================================
# Object Operations
# ============================================================

def op_extract_objects(grid: Grid):
    return extract_objects(grid)


def op_select_largest(objects: List[Dict[str, Any]]):
    if not objects:
        return None
    return max(objects, key=lambda o: o.get("size", 0))


def op_select_smallest(objects: List[Dict[str, Any]]):
    if not objects:
        return None
    return min(objects, key=lambda o: o.get("size", 0))


def op_select_unique_color(objects: List[Dict[str, Any]]):
    if not objects:
        return None

    counts = {}
    for obj in objects:
        color = obj.get("color")
        counts[color] = counts.get(color, 0) + 1

    unique = [obj for obj in objects if counts.get(obj.get("color")) == 1]
    if len(unique) != 1:
        return None

    return unique[0]


def op_bbox_of_object(obj: Dict[str, Any]):
    if obj is None:
        return None
    return obj.get("bbox")


def op_crop_bbox(grid: Grid, bbox: Tuple[int, int, int, int]):
    if bbox is None:
        return None
    r1, c1, r2, c2 = bbox
    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def op_render_object(obj: Dict[str, Any]):
    if obj is None:
        return None

    r1, c1, r2, c2 = obj["bbox"]
    h, w = r2 - r1 + 1, c2 - c1 + 1

    out = _make_zero_grid(h, w)

    for r, c in obj["cells"]:
        out[r - r1][c - c1] = obj["color"]

    return out


# ============================================================
# 🔥 NEW: Structural Transformations
# ============================================================

def op_translate_to_origin(obj: Dict[str, Any]):
    """
    Normaliza objeto trasladándolo a (0,0).
    Muy útil para shape reasoning.
    """
    if obj is None:
        return None

    r1, c1, r2, c2 = obj["bbox"]
    h = r2 - r1 + 1
    w = c2 - c1 + 1

    out = _make_zero_grid(h, w)

    for r, c in obj["cells"]:
        out[r - r1][c - c1] = obj["color"]

    return out


def op_duplicate_object_right(obj: Dict[str, Any]):
    """
    Duplica objeto a la derecha usando su propio ancho.
    """
    if obj is None:
        return None

    r1, c1, r2, c2 = obj["bbox"]
    height = r2 - r1 + 1
    width = c2 - c1 + 1

    h = r2 + 1
    w = c2 + width + 1

    out = _make_zero_grid(h, w)

    # original
    for r, c in obj["cells"]:
        out[r][c] = obj["color"]

    # duplicated shifted right
    for r, c in obj["cells"]:
        nc = c + width
        out[r][nc] = obj["color"]

    return out


def op_duplicate_object_down(obj: Dict[str, Any]):
    """
    Duplica objeto hacia abajo usando su propio alto.
    """
    if obj is None:
        return None

    r1, c1, r2, c2 = obj["bbox"]
    height = r2 - r1 + 1
    width = c2 - c1 + 1

    h = r2 + height + 1
    w = c2 + 1

    out = _make_zero_grid(h, w)

    # original
    for r, c in obj["cells"]:
        out[r][c] = obj["color"]

    # duplicated shifted down
    for r, c in obj["cells"]:
        nr = r + height
        out[nr][c] = obj["color"]

    return out


# ============================================================
# Mask Operations
# ============================================================

def op_nonzero_mask(grid: Grid):
    h, w = _grid_shape(grid)
    mask = _mask_false(h, w)

    for r in range(h):
        for c in range(w):
            mask[r][c] = grid[r][c] != 0

    return mask


def op_mask_bbox(mask: Mask):
    if not mask or not mask[0]:
        return None

    cells = [
        (r, c)
        for r in range(len(mask))
        for c in range(len(mask[0]))
        if mask[r][c]
    ]

    if not cells:
        return None

    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]

    return min(rs), min(cs), max(rs), max(cs)


def op_crop_mask(grid: Grid, mask: Mask):
    bbox = op_mask_bbox(mask)
    if bbox is None:
        return None
    return op_crop_bbox(grid, bbox)


# ============================================================
# DSL OP REGISTRY
# ============================================================

DSL_OPS = [

    # Object perception
    DSLOperation(
        name="extract_objects",
        input_types=[GRID],
        output_type=OBJECTS,
        fn=op_extract_objects,
        cost=1,
        tags=["objects", "perception"],
    ),

    # Selection
    DSLOperation(
        name="select_largest",
        input_types=[OBJECTS],
        output_type=OBJECT,
        fn=op_select_largest,
        cost=1,
        tags=["objects", "selection"],
    ),
    DSLOperation(
        name="select_smallest",
        input_types=[OBJECTS],
        output_type=OBJECT,
        fn=op_select_smallest,
        cost=1,
        tags=["objects", "selection"],
    ),
    DSLOperation(
        name="select_unique_color",
        input_types=[OBJECTS],
        output_type=OBJECT,
        fn=op_select_unique_color,
        cost=1,
        tags=["objects", "selection"],
    ),

    # Geometry
    DSLOperation(
        name="bbox_of_object",
        input_types=[OBJECT],
        output_type=BBOX,
        fn=op_bbox_of_object,
        cost=1,
        tags=["geometry", "bbox"],
    ),
    DSLOperation(
        name="crop_bbox",
        input_types=[GRID, BBOX],
        output_type=GRID,
        fn=op_crop_bbox,
        cost=1,
        tags=["crop", "geometry"],
    ),

    # Rendering
    DSLOperation(
        name="render_object",
        input_types=[OBJECT],
        output_type=GRID,
        fn=op_render_object,
        cost=1,
        tags=["render", "objects"],
    ),

    # 🔥 Structural transforms
    DSLOperation(
        name="translate_to_origin",
        input_types=[OBJECT],
        output_type=GRID,
        fn=op_translate_to_origin,
        cost=2,
        tags=["objects", "geometry"],
    ),
    DSLOperation(
        name="duplicate_object_right",
        input_types=[OBJECT],
        output_type=GRID,
        fn=op_duplicate_object_right,
        cost=3,
        tags=["objects", "pattern"],
    ),
    DSLOperation(
        name="duplicate_object_down",
        input_types=[OBJECT],
        output_type=GRID,
        fn=op_duplicate_object_down,
        cost=3,
        tags=["objects", "pattern"],
    ),

    # Mask ops
    DSLOperation(
        name="nonzero_mask",
        input_types=[GRID],
        output_type=MASK,
        fn=op_nonzero_mask,
        cost=1,
        tags=["mask"],
    ),
    DSLOperation(
        name="crop_mask",
        input_types=[GRID, MASK],
        output_type=GRID,
        fn=op_crop_mask,
        cost=1,
        tags=["mask", "crop"],
    ),
]