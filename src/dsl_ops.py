"""
src/dsl_ops.py

Typed DSL operations para ARC.
Versión alineada con la estructura real del repo.
"""

from typing import List, Tuple, Dict, Any

from src.dsl.types import DSLOperation
from src.object_correspondence import extract_objects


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


def _make_zero_grid(h: int, w: int) -> Grid:
    return [[0 for _ in range(w)] for _ in range(h)]


def _mask_false(h: int, w: int) -> Mask:
    return [[False for _ in range(w)] for _ in range(h)]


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


def op_nonzero_mask(grid: Grid):
    h, w = len(grid), len(grid[0]) if grid else 0
    mask = _mask_false(h, w)
    for r in range(h):
        for c in range(w):
            mask[r][c] = grid[r][c] != 0
    return mask


def op_mask_bbox(mask: Mask):
    if not mask or not mask[0]:
        return None

    cells = [(r, c) for r in range(len(mask)) for c in range(len(mask[0])) if mask[r][c]]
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


DSL_OPS = [
    DSLOperation(
        name="extract_objects",
        input_types=[GRID],
        output_type=OBJECTS,
        fn=op_extract_objects,
        cost=1,
        tags=["objects", "perception"],
    ),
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
    DSLOperation(
        name="render_object",
        input_types=[OBJECT],
        output_type=GRID,
        fn=op_render_object,
        cost=1,
        tags=["render", "objects"],
    ),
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
