"""Strict constraint-based program synthesis for ARC tasks.

Every program is inferred from all training examples and is admitted only when
its rendered output matches every training cell exactly.  The public entrypoint
uses the same task contract as the existing dynamic solvers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .object_extractor import ARCObject, Grid, SceneGraph, as_grid, extract_scene, infer_background

Apply = Callable[[Grid], Grid]
Cell = Tuple[int, int]


def _same_grid(left: Grid, right: Grid) -> bool:
    return left == right


def _rotate90(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid[::-1])] if grid else []


def _rotate180(grid: Grid) -> Grid:
    return [list(reversed(row)) for row in reversed(grid)]


def _rotate270(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid)][::-1] if grid else []


def _flip_horizontal(grid: Grid) -> Grid:
    return [list(reversed(row)) for row in grid]


def _flip_vertical(grid: Grid) -> Grid:
    return [list(row) for row in reversed(grid)]


def _transpose(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid)] if grid else []


def _anti_transpose(grid: Grid) -> Grid:
    return _rotate180(_transpose(grid))


GEOMETRIC_OPERATIONS: Tuple[Tuple[str, Apply], ...] = (
    ("identity", lambda grid: [list(row) for row in grid]),
    ("rotate_90", _rotate90),
    ("rotate_180", _rotate180),
    ("rotate_270", _rotate270),
    ("flip_horizontal", _flip_horizontal),
    ("flip_vertical", _flip_vertical),
    ("transpose", _transpose),
    ("anti_transpose", _anti_transpose),
)


@dataclass(frozen=True)
class Program:
    name: str
    complexity: int
    apply: Apply
    parameters: Dict[str, Any]

    def predict(self, grid: Any) -> Grid:
        return self.apply(as_grid(grid))


def _valid_grid(grid: Grid) -> bool:
    return bool(grid and grid[0] and all(len(row) == len(grid[0]) for row in grid))


def _selector(objects: Sequence[ARCObject], name: str) -> Optional[ARCObject]:
    if not objects:
        return None
    if name == "largest":
        return max(objects, key=lambda obj: (obj.size, -obj.bbox[0], -obj.bbox[1]))
    if name == "smallest":
        return min(objects, key=lambda obj: (obj.size, obj.bbox[0], obj.bbox[1]))
    if name == "topmost":
        return min(objects, key=lambda obj: (obj.bbox[0], obj.bbox[1], -obj.size))
    if name == "bottommost":
        return max(objects, key=lambda obj: (obj.bbox[2], -obj.bbox[1], obj.size))
    if name == "leftmost":
        return min(objects, key=lambda obj: (obj.bbox[1], obj.bbox[0], -obj.size))
    if name == "rightmost":
        return max(objects, key=lambda obj: (obj.bbox[3], -obj.bbox[0], obj.size))
    return None


def _render_object_motion(grid: Grid, obj: ARCObject, dr: int, dc: int, preserve_source: bool) -> Grid:
    background = infer_background(grid)
    result = [list(row) for row in grid]
    if not preserve_source:
        for row, col in obj.cells:
            result[row][col] = background
    for row, col in obj.cells:
        target_row, target_col = row + dr, col + dc
        if not (0 <= target_row < len(grid) and 0 <= target_col < len(grid[0])):
            return []
        result[target_row][target_col] = obj.color
    return result


def _move_until_collision(grid: Grid, obj: ARCObject, dr: int, dc: int) -> Grid:
    background = infer_background(grid)
    height, width = len(grid), len(grid[0])
    result = [list(row) for row in grid]
    for row, col in obj.cells:
        result[row][col] = background
    current = set(obj.cells)
    while True:
        shifted = {(row + dr, col + dc) for row, col in current}
        if any(row < 0 or row >= height or col < 0 or col >= width for row, col in shifted):
            break
        if any(result[row][col] != background for row, col in shifted):
            break
        current = shifted
    for row, col in current:
        result[row][col] = obj.color
    return result


class ConstraintProgramSynthesizer:
    """Enumerates small symbolic programs and enforces exact train agreement."""

    def __init__(self, max_translation: int = 30) -> None:
        self.max_translation = max_translation

    def _examples(self, task: Dict[str, Any]) -> Optional[List[Tuple[Grid, Grid]]]:
        examples: List[Tuple[Grid, Grid]] = []
        for pair in task.get("train", []):
            if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
                return None
            source, target = as_grid(pair["input"]), as_grid(pair["output"])
            if not _valid_grid(source) or not _valid_grid(target):
                return None
            examples.append((source, target))
        return examples or None

    @staticmethod
    def _accept(program: Program, examples: Sequence[Tuple[Grid, Grid]]) -> bool:
        try:
            return all(_same_grid(program.predict(source), target) for source, target in examples)
        except Exception:
            return False

    def _geometric_candidates(self, examples: Sequence[Tuple[Grid, Grid]]) -> Iterable[Program]:
        for name, operation in GEOMETRIC_OPERATIONS:
            yield Program(name=name, complexity=1, apply=operation, parameters={})

    def _color_mapping_candidates(self, examples: Sequence[Tuple[Grid, Grid]]) -> Iterable[Program]:
        mapping: Dict[int, int] = {}
        for source, target in examples:
            if len(source) != len(target) or len(source[0]) != len(target[0]):
                return
            for row in range(len(source)):
                for col in range(len(source[0])):
                    before, after = source[row][col], target[row][col]
                    if before in mapping and mapping[before] != after:
                        return
                    mapping[before] = after
        if not mapping or all(before == after for before, after in mapping.items()):
            return
        yield Program(
            name="global_color_mapping",
            complexity=2,
            apply=lambda grid, mapping=mapping: [[mapping.get(cell, cell) for cell in row] for row in grid],
            parameters={"mapping": dict(mapping)},
        )

    @staticmethod
    def _translation_deltas(source: ARCObject, target_scene: SceneGraph) -> set[Tuple[int, int]]:
        """Derive possible offsets from shape-preserving object correspondences.

        This replaces the former O(grid_area²) blind enumeration.  A candidate
        offset must be observed in every training example before it is tried.
        """
        deltas: set[Tuple[int, int]] = set()
        for target in target_scene.objects4:
            if target.shape != source.shape or target.color != source.color:
                continue
            deltas.add((target.anchor[0] - source.anchor[0], target.anchor[1] - source.anchor[1]))
        return deltas

    def _translation_candidates(self, examples: Sequence[Tuple[Grid, Grid]]) -> Iterable[Program]:
        selectors = ("largest", "smallest", "topmost", "bottommost", "leftmost", "rightmost")
        for selector in selectors:
            common_deltas: Optional[set[Tuple[int, int]]] = None
            for source, target in examples:
                selected = _selector(extract_scene(source).objects4, selector)
                if selected is None:
                    common_deltas = set()
                    break
                deltas = self._translation_deltas(selected, extract_scene(target))
                common_deltas = deltas if common_deltas is None else common_deltas & deltas
            for dr, dc in sorted(common_deltas or set()):
                if dr == 0 and dc == 0:
                    continue
                for preserve_source in (False, True):
                    def apply(grid: Grid, selector=selector, dr=dr, dc=dc, preserve_source=preserve_source) -> Grid:
                        obj = _selector(extract_scene(grid).objects4, selector)
                        return [] if obj is None else _render_object_motion(grid, obj, dr, dc, preserve_source)
                    yield Program(
                        name="object_translate_copy" if preserve_source else "object_translate",
                        complexity=3,
                        apply=apply,
                        parameters={"selector": selector, "delta": (dr, dc), "preserve_source": preserve_source},
                    )

    def _object_selection_candidates(self, examples: Sequence[Tuple[Grid, Grid]]) -> Iterable[Program]:
        """Programs for exact object extraction, deletion, and recoloring."""
        selectors = ("largest", "smallest", "topmost", "bottommost", "leftmost", "rightmost")
        for selector in selectors:
            def selected(grid: Grid, selector=selector) -> Optional[ARCObject]:
                return _selector(extract_scene(grid).objects4, selector)

            def keep_canvas(grid: Grid, selector=selector) -> Grid:
                scene = extract_scene(grid)
                obj = _selector(scene.objects4, selector)
                if obj is None:
                    return []
                result = [[scene.background for _ in row] for row in grid]
                for row, col in obj.cells:
                    result[row][col] = obj.color
                return result

            def delete_selected(grid: Grid, selector=selector) -> Grid:
                scene = extract_scene(grid)
                obj = _selector(scene.objects4, selector)
                if obj is None:
                    return []
                result = [list(row) for row in grid]
                for row, col in obj.cells:
                    result[row][col] = scene.background
                return result

            def crop_selected(grid: Grid, selector=selector) -> Grid:
                scene = extract_scene(grid)
                obj = _selector(scene.objects4, selector)
                if obj is None:
                    return []
                r0, c0, r1, c1 = obj.bbox
                return [row[c0:c1 + 1] for row in grid[r0:r1 + 1]]

            yield Program("keep_selected_object", 2, keep_canvas, {"selector": selector})
            yield Program("delete_selected_object", 2, delete_selected, {"selector": selector})
            yield Program("crop_selected_object", 2, crop_selected, {"selector": selector})

            recolor: Optional[int] = None
            compatible = True
            for source, target in examples:
                obj = selected(source)
                if obj is None or len(source) != len(target) or len(source[0]) != len(target[0]):
                    compatible = False
                    break
                candidate_colors = {target[row][col] for row, col in obj.cells}
                if len(candidate_colors) != 1:
                    compatible = False
                    break
                candidate = next(iter(candidate_colors))
                unchanged_elsewhere = all(
                    source[row][col] == target[row][col]
                    for row in range(len(source)) for col in range(len(source[0]))
                    if (row, col) not in obj.cells
                )
                if not unchanged_elsewhere:
                    compatible = False
                    break
                if recolor is None:
                    recolor = candidate
                elif recolor != candidate:
                    compatible = False
                    break
            if compatible and recolor is not None:
                def recolor_selected(grid: Grid, selector=selector, recolor=recolor) -> Grid:
                    obj = _selector(extract_scene(grid).objects4, selector)
                    if obj is None:
                        return []
                    result = [list(row) for row in grid]
                    for row, col in obj.cells:
                        result[row][col] = recolor
                    return result
                yield Program(
                    "recolor_selected_object",
                    3,
                    recolor_selected,
                    {"selector": selector, "color": recolor},
                )

    def _collision_candidates(self, examples: Sequence[Tuple[Grid, Grid]]) -> Iterable[Program]:
        selectors = ("largest", "smallest", "topmost", "bottommost", "leftmost", "rightmost")
        directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
        for selector in selectors:
            for dr, dc in directions:
                def apply(grid: Grid, selector=selector, dr=dr, dc=dc) -> Grid:
                    obj = _selector(extract_scene(grid).objects4, selector)
                    return [] if obj is None else _move_until_collision(grid, obj, dr, dc)
                yield Program(
                    name="move_until_collision",
                    complexity=4,
                    apply=apply,
                    parameters={"selector": selector, "direction": (dr, dc)},
                )

    def _boolean_candidates(self, examples: Sequence[Tuple[Grid, Grid]]) -> Iterable[Program]:
        common_colors: Optional[set[int]] = None
        for source, _ in examples:
            colors = {cell for row in source for cell in row}
            common_colors = colors if common_colors is None else common_colors & colors
        if not common_colors or len(common_colors) < 2:
            return
        first_target = examples[0][1]
        output_background = infer_background(first_target)
        output_colors = {cell for row in first_target for cell in row if cell != output_background}
        if len(output_colors) != 1:
            return
        output_color = next(iter(output_colors))
        colors = sorted(common_colors)
        for index, left_color in enumerate(colors):
            for right_color in colors[index + 1:]:
                for operation_name, predicate in (
                    ("xor", lambda left, right: left ^ right),
                    ("and", lambda left, right: left and right),
                    ("or", lambda left, right: left or right),
                ):
                    def apply(grid: Grid, left_color=left_color, right_color=right_color, predicate=predicate, output_color=output_color, output_background=output_background) -> Grid:
                        return [[
                            output_color if predicate(cell == left_color, cell == right_color) else output_background
                            for cell in row
                        ] for row in grid]
                    yield Program(
                        name=f"boolean_{operation_name}",
                        complexity=3,
                        apply=apply,
                        parameters={"left_color": left_color, "right_color": right_color, "output_color": output_color},
                    )

    def candidate_programs(self, task: Dict[str, Any]) -> List[Program]:
        examples = self._examples(task)
        if examples is None:
            return []
        generators = (
            self._geometric_candidates,
            self._color_mapping_candidates,
            self._object_selection_candidates,
            self._translation_candidates,
            self._collision_candidates,
            self._boolean_candidates,
        )
        accepted: List[Program] = []
        signatures: set[Tuple[str, Tuple[Tuple[str, str], ...]]] = set()
        for generator in generators:
            for candidate in generator(examples):
                signature = (candidate.name, tuple(sorted((key, repr(value)) for key, value in candidate.parameters.items())))
                if signature in signatures or not self._accept(candidate, examples):
                    continue
                signatures.add(signature)
                accepted.append(candidate)
        accepted.sort(key=lambda program: (program.complexity, program.name, repr(program.parameters)))
        return accepted

    def solve(self, task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        examples = self._examples(task)
        if examples is None:
            return None
        programs = self.candidate_programs(task)
        if not programs:
            return None
        program = programs[0]
        test_predictions: List[Grid] = []
        for pair in task.get("test", []):
            if not isinstance(pair, dict) or "input" not in pair:
                return None
            prediction = program.predict(pair["input"])
            if not _valid_grid(prediction):
                return None
            test_predictions.append(prediction)
        if not test_predictions:
            return None
        return {
            "train_predictions": [program.predict(source) for source, _ in examples],
            "test_predictions": test_predictions,
            "program": {"name": program.name, "parameters": program.parameters},
            "candidate_count": len(programs),
            "train_score": 1.0,
        }


def solve_constraint_program_synthesis_task(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Named dynamic-solver entrypoint for ``src.solver_setup``."""
    return ConstraintProgramSynthesizer().solve(task)


# Kept as a concise import-friendly alias for standalone use.
solve_task = solve_constraint_program_synthesis_task
