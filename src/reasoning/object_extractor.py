"""Color-agnostic scene parsing for ARC grids.

The extractor never assigns semantic meaning to a numeric color.  It infers a
background per grid, segments components with both 4- and 8-connectivity, and
returns immutable geometric descriptors that can be compared across examples.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Grid = List[List[int]]
Cell = Tuple[int, int]


def as_grid(value: Any) -> Grid:
    """Normalize ARC JSON lists, numpy arrays, and the repository Grid wrapper."""
    if hasattr(value, "grid"):
        value = value.grid
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or not value:
        return []
    result: Grid = []
    width: Optional[int] = None
    for row in value:
        if not isinstance(row, (list, tuple)):
            return []
        normalized = [int(cell) for cell in row]
        if width is None:
            width = len(normalized)
        if width == 0 or len(normalized) != width:
            return []
        result.append(normalized)
    return result


def infer_background(grid: Grid) -> int:
    """Use the modal color; ties are deterministic and do not privilege zero."""
    counts = Counter(cell for row in grid for cell in row)
    if not counts:
        return 0
    max_count = max(counts.values())
    return min(color for color, count in counts.items() if count == max_count)


def _neighbors(row: int, col: int, height: int, width: int, connectivity: int) -> Iterable[Cell]:
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
    if connectivity == 8:
        directions += ((-1, -1), (-1, 1), (1, -1), (1, 1))
    for dr, dc in directions:
        nr, nc = row + dr, col + dc
        if 0 <= nr < height and 0 <= nc < width:
            yield nr, nc


def _symmetry(cells: Sequence[Cell], bbox: Tuple[int, int, int, int]) -> Tuple[bool, bool, bool, bool]:
    r0, c0, r1, c1 = bbox
    normalized = {(r - r0, c - c0) for r, c in cells}
    height, width = r1 - r0 + 1, c1 - c0 + 1
    horizontal = {(height - 1 - r, c) for r, c in normalized} == normalized
    vertical = {(r, width - 1 - c) for r, c in normalized} == normalized
    diagonal = height == width and {(c, r) for r, c in normalized} == normalized
    anti_diagonal = height == width and {
        (width - 1 - c, height - 1 - r) for r, c in normalized
    } == normalized
    return horizontal, vertical, diagonal, anti_diagonal


@dataclass(frozen=True)
class ARCObject:
    cells: Tuple[Cell, ...]
    color: int
    connectivity: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    size: int
    height: int
    width: int
    shape: Tuple[Cell, ...]
    orientation: str
    symmetric_horizontal: bool
    symmetric_vertical: bool
    symmetric_diagonal: bool
    symmetric_anti_diagonal: bool

    @property
    def anchor(self) -> Cell:
        return self.bbox[0], self.bbox[1]

    def translated(self, dr: int, dc: int) -> Tuple[Cell, ...]:
        return tuple((row + dr, col + dc) for row, col in self.cells)


@dataclass(frozen=True)
class SceneGraph:
    grid: Grid
    background: int
    objects4: Tuple[ARCObject, ...]
    objects8: Tuple[ARCObject, ...]
    row_period: Optional[int]
    col_period: Optional[int]
    palette: Tuple[int, ...]

    @property
    def height(self) -> int:
        return len(self.grid)

    @property
    def width(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    def objects(self, connectivity: int = 4) -> Tuple[ARCObject, ...]:
        return self.objects8 if connectivity == 8 else self.objects4


def _component_objects(grid: Grid, background: int, connectivity: int) -> Tuple[ARCObject, ...]:
    height, width = len(grid), len(grid[0]) if grid else 0
    visited: set[Cell] = set()
    objects: List[ARCObject] = []
    for row in range(height):
        for col in range(width):
            if (row, col) in visited or grid[row][col] == background:
                continue
            color = grid[row][col]
            stack = [(row, col)]
            visited.add((row, col))
            cells: List[Cell] = []
            while stack:
                current_row, current_col = stack.pop()
                cells.append((current_row, current_col))
                for nr, nc in _neighbors(current_row, current_col, height, width, connectivity):
                    if (nr, nc) not in visited and grid[nr][nc] == color:
                        visited.add((nr, nc))
                        stack.append((nr, nc))
            cells.sort()
            r0 = min(r for r, _ in cells)
            r1 = max(r for r, _ in cells)
            c0 = min(c for _, c in cells)
            c1 = max(c for _, c in cells)
            bbox = (r0, c0, r1, c1)
            shape = tuple((r - r0, c - c0) for r, c in cells)
            object_height, object_width = r1 - r0 + 1, c1 - c0 + 1
            if object_height > object_width:
                orientation = "vertical"
            elif object_width > object_height:
                orientation = "horizontal"
            elif object_height == 1:
                orientation = "point"
            else:
                orientation = "square"
            h_sym, v_sym, d_sym, a_sym = _symmetry(cells, bbox)
            objects.append(ARCObject(
                cells=tuple(cells),
                color=color,
                connectivity=connectivity,
                bbox=bbox,
                centroid=(
                    sum(r for r, _ in cells) / len(cells),
                    sum(c for _, c in cells) / len(cells),
                ),
                size=len(cells),
                height=object_height,
                width=object_width,
                shape=shape,
                orientation=orientation,
                symmetric_horizontal=h_sym,
                symmetric_vertical=v_sym,
                symmetric_diagonal=d_sym,
                symmetric_anti_diagonal=a_sym,
            ))
    return tuple(objects)


def _period(sequence: Sequence[Sequence[int]]) -> Optional[int]:
    length = len(sequence)
    for period in range(1, length):
        if length % period == 0 and all(sequence[index] == sequence[index % period] for index in range(length)):
            return period
    return None


def repeated_grid_periods(grid: Grid) -> Tuple[Optional[int], Optional[int]]:
    """Return row/column repetition periods when the full grid tiles exactly."""
    if not grid:
        return None, None
    row_period = _period(grid)
    columns = tuple(tuple(grid[row][col] for row in range(len(grid))) for col in range(len(grid[0])))
    col_period = _period(columns)
    return row_period, col_period


def extract_scene(value: Any, background: Optional[int] = None) -> SceneGraph:
    grid = as_grid(value)
    inferred_background = infer_background(grid) if background is None else int(background)
    row_period, col_period = repeated_grid_periods(grid)
    return SceneGraph(
        grid=grid,
        background=inferred_background,
        objects4=_component_objects(grid, inferred_background, 4),
        objects8=_component_objects(grid, inferred_background, 8),
        row_period=row_period,
        col_period=col_period,
        palette=tuple(sorted({cell for row in grid for cell in row})),
    )
