# src/dsl_ops.py
"""
Fase 12: Typed DSL operations.

Objetivo:
definir un conjunto pequeño pero útil de operaciones tipadas
para razonamiento composicional sobre grids, objetos y máscaras.
"""

from typing import List, Tuple, Optional, Dict, Any

from src.dsl_types import ( # type: ignore
    GRID, MASK, OBJECT, OBJECTS, COLOR, POINT, BBOX, SCALAR,
    DSLValue, DSLOperation
)
from src.object_correspondence import extract_objects


Grid = List[List[int]]
Mask = List[List[bool]]


def _make_zero_grid(h: int, w: int) -> Grid:
    return [[0 for _ in range(w)] for _ in range(h)]


def _mask_false(h: int, w: int) -> Mask:
    return [[False for _ in range(w)] for _ in range(h)]


def op_extract_objects(grid: Grid):
    return extract_objects(grid)


def op_select_largest(objects: List[Dict]):
    if not objects:
        return None
    return max(objects, key=lambda o: o["size"])


def op_select_smallest(objects: List[Dict]):
    if not objects:
        return None
    return min(objects, key=lambda o: o["size"])


def op_select_unique_color(objects: List[Dict]):
    if not objects:
        return None
    counts = {}
    for obj in objects:
        counts[obj["color"]] = counts.get(obj["color"], 0) + 1
    unique = [obj for obj in objects if counts[obj["color"]] == 1]
    if len(unique) != 1:
        return None
    return unique[0]


def op_bbox_of_object(obj: Dict):
    if obj is None:
        return None
    return obj["bbox"]


def op_crop_bbox(grid: Grid, bbox: Tuple[int, int, int, int]):
    if bbox is None:
        return None
    r1, c1, r2, c2 = bbox
    return [row[c1:c2 + 1] for row in grid[r1:r2 + 1]]


def op_render_object(obj: Dict):
    if obj is None:
        return None
    r1, c1, r2, c2 = obj["bbox"]
    h, w = r2 - r1 + 1, c2 - c1 + 1
    out = _make_zero_grid(h, w)
    for r, c in obj["cells"]:
        out[r - r1][c - c1] = obj["color"]
    return out


def op_translate_object(obj: Dict, delta: Tuple[int, int], canvas_shape: Tuple[int, int]):
    if obj is None or delta is None or canvas_shape is None:
        return None

    dx, dy = delta
    h, w = canvas_shape
    out = _make_zero_grid(h, w)

    for r, c in obj["cells"]:
        nr, nc = r + dx, c + dy
        if 0 <= nr < h and 0 <= nc < w:
            out[nr][nc] = obj["color"]
        else:
            return None

    return out


def op_nonzero_mask(grid: Grid):
    h, w = len(grid), len(grid[0])
    mask = _mask_false(h, w)
    for r in range(h):
        for c in range(w):
            mask[r][c] = grid[r][c] != 0
    return mask


def op_color_mask(grid: Grid, color: int):
    h, w = len(grid), len(grid[0])
    mask = _mask_false(h, w)
    for r in range(h):
        for c in range(w):
            mask[r][c] = grid[r][c] == color
    return mask


def op_fill_mask(grid: Grid, mask: Mask, color: int):
    if grid is None or mask is None:
        return None
    h, w = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    for r in range(h):
        for c in range(w):
            if mask[r][c]:
                out[r][c] = color
    return out


def op_mask_bbox(mask: Mask):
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


def op_union_masks(mask_a: Mask, mask_b: Mask):
    if mask_a is None or mask_b is None:
        return None
    h, w = len(mask_a), len(mask_a[0])
    return [[mask_a[r][c] or mask_b[r][c] for c in range(w)] for r in range(h)]


def op_intersect_masks(mask_a: Mask, mask_b: Mask):
    if mask_a is None or mask_b is None:
        return None
    h, w = len(mask_a), len(mask_a[0])
    return [[mask_a[r][c] and mask_b[r][c] for c in range(w)] for r in range(h)]


def op_count_objects(objects: List[Dict]):
    return len(objects) if objects is not None else None


def op_grid_shape(grid: Grid):
    return (len(grid), len(grid[0])) if grid else None


DSL_OPS = [
    DSLOperation(
        name="extract_objects",
        input_types=[GRID],
        output_type=OBJECTS,
        fn=op_extract_objects,
        cost=1,
        tags=["objects", "perception"]
    ),
    DSLOperation(
        name="select_largest",
        input_types=[OBJECTS],
        output_type=OBJECT,
        fn=op_select_largest,
        cost=1,
        tags=["objects", "selection"]
    ),
    DSLOperation(
        name="select_smallest",
        input_types=[OBJECTS],
        output_type=OBJECT,
        fn=op_select_smallest,
        cost=1,
        tags=["objects", "selection"]
    ),
    DSLOperation(
        name="select_unique_color",
        input_types=[OBJECTS],
        output_type=OBJECT,
        fn=op_select_unique_color,
        cost=1,
        tags=["objects", "selection"]
    ),
    DSLOperation(
        name="bbox_of_object",
        input_types=[OBJECT],
        output_type=BBOX,
        fn=op_bbox_of_object,
        cost=1,
        tags=["geometry", "bbox"]
    ),
    DSLOperation(
        name="crop_bbox",
        input_types=[GRID, BBOX],
        output_type=GRID,
        fn=op_crop_bbox,
        cost=1,
        tags=["crop", "geometry"]
    ),
    DSLOperation(
        name="render_object",
        input_types=[OBJECT],
        output_type=GRID,
        fn=op_render_object,
        cost=1,
        tags=["render", "objects"]
    ),
    DSLOperation(
        name="nonzero_mask",
        input_types=[GRID],
        output_type=MASK,
        fn=op_nonzero_mask,
        cost=1,
        tags=["mask"]
    ),
    DSLOperation(
        name="color_mask",
        input_types=[GRID, COLOR],
        output_type=MASK,
        fn=op_color_mask,
        cost=1,
        tags=["mask", "color"]
    ),
    DSLOperation(
        name="fill_mask",
        input_types=[GRID, MASK, COLOR],
        output_type=GRID,
        fn=op_fill_mask,
        cost=1,
        tags=["mask", "fill"]
    ),
    DSLOperation(
        name="mask_bbox",
        input_types=[MASK],
        output_type=BBOX,
        fn=op_mask_bbox,
        cost=1,
        tags=["mask", "bbox"]
    ),
    DSLOperation(
        name="crop_mask",
        input_types=[GRID, MASK],
        output_type=GRID,
        fn=op_crop_mask,
        cost=1,
        tags=["mask", "crop"]
    ),
    DSLOperation(
        name="union_masks",
        input_types=[MASK, MASK],
        output_type=MASK,
        fn=op_union_masks,
        cost=1,
        tags=["mask", "boolean"]
    ),
    DSLOperation(
        name="intersect_masks",
        input_types=[MASK, MASK],
        output_type=MASK,
        fn=op_intersect_masks,
        cost=1,
        tags=["mask", "boolean"]
    ),
    DSLOperation(
        name="count_objects",
        input_types=[OBJECTS],
        output_type=SCALAR,
        fn=op_count_objects,
        cost=1,
        tags=["count"]
    ),
    DSLOperation(
        name="grid_shape",
        input_types=[GRID],
        output_type=POINT,
        fn=op_grid_shape,
        cost=1,
        tags=["shape"]
    ),
]