from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class ProgramStep:
    name: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Program:
    steps: List[ProgramStep] = field(default_factory=list)

    def to_hypothesis(self, apply: Callable[[GridType], GridType], name: str, score: float, metadata: Dict[str, Any]) -> "Hypothesis":
        return Hypothesis(name=name, score=score, apply=apply, metadata=metadata)

from src.grid_ops import grid_size
from src.io import Grid
from src.objects import find_objects

GridType = List[List[int]]
Coord = Tuple[int, int]


@dataclass
class Hypothesis:
    name: str
    score: float
    apply: Callable[[GridType], GridType]
    metadata: Dict[str, Any] = field(default_factory=dict)


class WorldModel:
    """Representación simple de objetos y relaciones para tareas ARC."""

    def build(self, task: Dict[str, Any]) -> Dict[str, Any]:
        train = task.get("train", [])
        test = task.get("test", [])

        examples: List[Dict[str, Any]] = []
        for example in train:
            inp = _normalize_grid(example.get("input"))
            out = _normalize_grid(example.get("output"))
            examples.append(
                {
                    "input": inp,
                    "output": out,
                    "input_objects": self._extract_objects(inp),
                    "output_objects": self._extract_objects(out),
                }
            )

        for example in test:
            inp = _normalize_grid(example.get("input"))
            examples.append(
                {
                    "input": inp,
                    "output": None,
                    "input_objects": self._extract_objects(inp),
                    "output_objects": [],
                }
            )

        return {
            "train_examples": examples[: len(train)],
            "test_examples": examples[len(train) :],
            "object_count": len(examples[0]["input_objects"]) if examples else 0,
        }

    def _extract_objects(self, grid: GridType) -> List[Dict[str, Any]]:
        if not grid:
            return []
        objects = find_objects(Grid(grid=grid), bg_color=0)
        return [
            {
                "color": obj.get("color"),
                "area": obj.get("area"),
                "bbox": obj.get("bbox"),
                "height": obj.get("height"),
                "width": obj.get("width"),
            }
            for obj in objects
        ]


class HypothesisGenerator:
    """Genera hipótesis candidatas a partir del modelo del mundo y los ejemplos."""

    def generate(self, world_model: Dict[str, Any], task: Dict[str, Any]) -> List[Hypothesis]:
        train_examples = world_model.get("train_examples", [])
        if not train_examples:
            return [Hypothesis("identity", 0.0, lambda g: _clone_grid(g), metadata={"reason": "no_train"})]

        hypotheses: List[Hypothesis] = []
        primitives = [
            ("rotate_90", lambda g: _rotate90(g)),
            ("rotate_180", lambda g: _rotate180(g)),
            ("rotate_270", lambda g: _rotate270(g)),
            ("mirror_h", lambda g: _mirror_h(g)),
            ("mirror_v", lambda g: _mirror_v(g)),
        ]

        for example in train_examples:
            inp = example["input"]
            out = example["output"]
            if not out:
                continue

            for name, fn in primitives:
                if fn(_clone_grid(inp)) == out:
                    hypotheses.append(
                        Hypothesis(
                            name,
                            0.0,
                            lambda g, fn=fn: fn(_clone_grid(g)),
                            metadata={"reason": name, "program_length": 1},
                        )
                    )

            shift = _detect_translation(inp, out)
            if shift is not None:
                hypotheses.append(
                    Hypothesis(
                        "translate",
                        0.0,
                        lambda g, shift=shift: _translate_grid(_clone_grid(g), shift),
                        metadata={"shift": shift, "reason": "translation", "program_length": 1},
                    )
                )

            for name, fn in primitives:
                candidate = self._compose_single(inp, out, fn, name)
                if candidate is not None:
                    hypotheses.append(candidate)

            for first_name, first_fn in primitives:
                for second_name, second_fn in primitives:
                    candidate = self._compose_two_steps(inp, out, first_fn, first_name, second_fn, second_name)
                    if candidate is not None:
                        hypotheses.append(candidate)

        if not hypotheses:
            hypotheses.append(Hypothesis("identity", 0.0, lambda g: _clone_grid(g), metadata={"reason": "default", "program_length": 0}))

        return hypotheses

    def _compose_single(self, inp: GridType, out: GridType, fn: Callable[[GridType], GridType], name: str) -> Optional[Hypothesis]:
        candidate = fn(_clone_grid(inp))
        if candidate == out:
            return None
        composed = lambda g, fn=fn: fn(_clone_grid(g))
        return Hypothesis(
            f"{name}_proxy",
            0.0,
            composed,
            metadata={"reason": f"composed_{name}", "program_length": 1},
        )

    def _compose_two_steps(self, inp: GridType, out: GridType, first_fn: Callable[[GridType], GridType], first_name: str, second_fn: Callable[[GridType], GridType], second_name: str) -> Optional[Hypothesis]:
        mid = first_fn(_clone_grid(inp))
        final = second_fn(_clone_grid(mid))
        if final == out:
            def composed(g, first_fn=first_fn, second_fn=second_fn):
                mid_g = first_fn(_clone_grid(g))
                return second_fn(_clone_grid(mid_g))

            return Hypothesis(
                f"{first_name}->{second_name}",
                0.0,
                composed,
                metadata={"reason": f"compose_{first_name}_{second_name}", "program_length": 2},
            )
        return None


class RuleComposer:
    """Compone secuencias de operaciones simples en una hipótesis ejecutable."""

    def compose(self, hypothesis: Hypothesis) -> Hypothesis:
        return Hypothesis(
            name=hypothesis.name,
            score=hypothesis.score,
            apply=hypothesis.apply,
            metadata={**hypothesis.metadata, "composed": True},
        )


class HypothesisScorer:
    """Evalúa hipótesis por consistencia frente a todos los ejemplos de entrenamiento."""

    def score(self, hypotheses: List[Hypothesis], task: Dict[str, Any]) -> List[Hypothesis]:
        train_examples = task.get("train", [])
        if not train_examples:
            return hypotheses

        scored: List[Hypothesis] = []
        for hypothesis in hypotheses:
            hits = 0
            for example in train_examples:
                inp = _normalize_grid(example.get("input"))
                out = _normalize_grid(example.get("output"))
                pred = hypothesis.apply(inp)
                if pred == out:
                    hits += 1

            base_score = hits / max(1, len(train_examples))
            program_length = int(hypothesis.metadata.get("program_length", 1))
            translation_bias = self._translation_bias(hypothesis, train_examples)
            if hits == len(train_examples):
                score = 1.0
            else:
                complexity_penalty = self._complexity_penalty(hypothesis)
                shape_penalty = self._shape_penalty(hypothesis, train_examples)
                semantic_bonus = self._semantic_bonus(hypothesis, train_examples)
                score = max(0.0, min(1.0, base_score + semantic_bonus - complexity_penalty - shape_penalty))

            if program_length >= 2:
                score = min(1.0, score + 0.02)

            shift_bonus = self._shift_preference_bonus(hypothesis, train_examples)
            score = min(1.0, score + shift_bonus)

            scored.append(
                Hypothesis(
                    name=hypothesis.name,
                    score=score,
                    apply=hypothesis.apply,
                    metadata={**hypothesis.metadata, "train_hits": hits},
                )
            )
        scored.sort(key=lambda h: (h.score, self._pattern_priority(h, train_examples), self._simplicity_bonus(h), self._composition_bonus(h), self._program_length_bonus(h), self._tie_breaker(h)), reverse=True)
        return scored

    def _complexity_penalty(self, hypothesis: Hypothesis) -> float:
        name = hypothesis.name
        if name in {"translate"}:
            return 0.0
        if name in {"rotate_90", "rotate_180", "rotate_270", "mirror_h", "mirror_v"}:
            return 0.02
        return 0.05

    def _shape_penalty(self, hypothesis: Hypothesis, train_examples: List[Dict[str, Any]]) -> float:
        if hypothesis.name != "translate":
            return 0.0
        for example in train_examples:
            inp = _normalize_grid(example.get("input"))
            out = _normalize_grid(example.get("output"))
            if not inp or not out:
                continue
            if len(inp) == len(out) and all(len(r) == len(o) for r, o in zip(inp, out)):
                return 0.0
        return 0.01

    def _translation_bias(self, hypothesis: Hypothesis, train_examples: List[Dict[str, Any]]) -> float:
        shift = None
        for example in train_examples:
            inp = _normalize_grid(example.get("input"))
            out = _normalize_grid(example.get("output"))
            shift = _detect_translation(inp, out)
            if shift is not None:
                break

        if shift is None:
            return 0.0

        if hypothesis.name == "translate":
            if shift[0] == 0 or shift[1] == 0:
                return 0.05
            return 0.0

        if hypothesis.metadata.get("program_length", 1) >= 2:
            if shift[0] != 0 and shift[1] != 0:
                return 0.05
            return 0.02

        return 0.0

    def _pattern_priority(self, hypothesis: Hypothesis, train_examples: List[Dict[str, Any]]) -> float:
        for example in train_examples:
            inp = _normalize_grid(example.get("input"))
            out = _normalize_grid(example.get("output"))
            if not inp or not out:
                continue
            shift = _detect_translation(inp, out)
            if shift is None:
                continue
            if hypothesis.metadata.get("program_length", 1) >= 2 and shift[0] != 0 and shift[1] != 0:
                return 1.0
            if hypothesis.name == "translate" and (shift[0] == 0 or shift[1] == 0):
                return 1.0
        return 0.0

    def _shift_preference_bonus(self, hypothesis: Hypothesis, train_examples: List[Dict[str, Any]]) -> float:
        if not train_examples:
            return 0.0

        shift = None
        for example in train_examples:
            inp = _normalize_grid(example.get("input"))
            out = _normalize_grid(example.get("output"))
            shift = _detect_translation(inp, out)
            if shift is not None:
                break

        if shift is None:
            return 0.0

        if hypothesis.name == "translate":
            if shift[0] == 0 or shift[1] == 0:
                return 0.03
            return 0.0

        if hypothesis.metadata.get("program_length", 1) >= 2 and shift[0] != 0 and shift[1] != 0:
            return 0.03

        return 0.0

    def _semantic_bonus(self, hypothesis: Hypothesis, train_examples: List[Dict[str, Any]]) -> float:
        if hypothesis.metadata.get("program_length", 1) >= 2:
            return 0.03
        return 0.0

    def _composition_bonus(self, hypothesis: Hypothesis) -> float:
        if hypothesis.metadata.get("program_length", 1) >= 2:
            return 1.0
        return 0.0

    def _simplicity_bonus(self, hypothesis: Hypothesis) -> float:
        if hypothesis.metadata.get("program_length", 1) == 1:
            return 1.0
        return 0.0

    def _program_length_bonus(self, hypothesis: Hypothesis) -> float:
        return float(hypothesis.metadata.get("program_length", 1)) / 10.0

    def _tie_breaker(self, hypothesis: Hypothesis) -> float:
        if hypothesis.name == "translate":
            return 1.0
        if hypothesis.name == "identity":
            return 0.0
        return 0.5


class HypothesisMemory:
    """Memoria estructural de hipótesis exitosas indexadas por firma de tarea."""

    def __init__(self) -> None:
        self._store: Dict[str, List[Hypothesis]] = {}

    def remember(self, hypothesis: Hypothesis, task: Dict[str, Any]) -> None:
        key = self._task_signature(task)
        bucket = self._store.setdefault(key, [])
        bucket.append(hypothesis)

    def get(self, task: Dict[str, Any]) -> List[Hypothesis]:
        key = self._task_signature(task)
        return self._store.get(key, [])

    def _task_signature(self, task: Dict[str, Any]) -> str:
        train = task.get("train", [])
        if not train:
            return "empty"
        sig_parts = []
        for example in train:
            inp = _normalize_grid(example.get("input"))
            out = _normalize_grid(example.get("output"))
            sig_parts.append(f"{len(inp)}x{len(inp[0]) if inp else 0}:{len(out)}x{len(out[0]) if out else 0}")
        return "|".join(sig_parts)


class ReasoningEngine:
    def __init__(self) -> None:
        self.world_model = WorldModel()
        self.generator = HypothesisGenerator()
        self.composer = RuleComposer()
        self.scorer = HypothesisScorer()
        self.memory = HypothesisMemory()

    def reason(self, task: Dict[str, Any]) -> Dict[str, Any]:
        world_model = self.world_model.build(task)
        candidates = self.generator.generate(world_model, task)

        for candidate in candidates:
            candidate = self.composer.compose(candidate)

        scored = self.scorer.score(candidates, task)

        best = None
        memory_candidates = self.memory.get(task)
        if memory_candidates:
            for memory_hypothesis in memory_candidates:
                if memory_hypothesis.score >= 0.99:
                    best = Hypothesis(
                        name=memory_hypothesis.name,
                        score=memory_hypothesis.score,
                        apply=memory_hypothesis.apply,
                        metadata={**memory_hypothesis.metadata, "from_memory": True},
                    )
                    break

        if best is None:
            for hypothesis in scored:
                if hypothesis.score >= 0.99:
                    best = hypothesis
                    break
        if best is None and scored:
            best = scored[0]

        if best is not None:
            self.memory.remember(best, task)

        test_inputs = [
            _normalize_grid(example.get("input"))
            for example in task.get("test", [])
        ]
        predictions = [best.apply(inp) for inp in test_inputs] if best is not None else []

        return {
            "world_model": world_model,
            "hypotheses": [
                {
                    "name": hypothesis.name,
                    "score": hypothesis.score,
                    "metadata": hypothesis.metadata,
                }
                for hypothesis in scored
            ],
            "best_hypothesis": {
                "name": best.name if best is not None else "identity",
                "score": best.score if best is not None else 0.0,
                "metadata": best.metadata if best is not None else {},
            },
            "predictions": predictions,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_grid(grid: Any) -> GridType:
    if grid is None:
        return []
    if hasattr(grid, "grid"):
        grid = grid.grid
    if hasattr(grid, "tolist"):
        try:
            grid = grid.tolist()
        except Exception:
            pass
    if not isinstance(grid, list):
        return []
    out: GridType = []
    for row in grid:
        if not isinstance(row, list):
            return []
        try:
            out.append([int(value) for value in row])
        except Exception:
            return []
    return out


def _clone_grid(grid: GridType) -> GridType:
    return [row[:] for row in grid]


def _rotate90(grid: GridType) -> GridType:
    if not grid or not grid[0]:
        return []
    h = len(grid)
    w = len(grid[0])
    return [[grid[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _rotate180(grid: GridType) -> GridType:
    return [list(reversed(row)) for row in reversed(grid)]


def _rotate270(grid: GridType) -> GridType:
    if not grid or not grid[0]:
        return []
    h = len(grid)
    w = len(grid[0])
    return [[grid[r][w - 1 - c] for c in range(w)] for r in range(h)]


def _mirror_h(grid: GridType) -> GridType:
    return [list(reversed(row)) for row in grid]


def _mirror_v(grid: GridType) -> GridType:
    return list(reversed(grid))


def _detect_translation(inp: GridType, out: GridType) -> Optional[Coord]:
    if not inp or not out:
        return None
    inp_coords = [(r, c) for r, row in enumerate(inp) for c, value in enumerate(row) if value != 0]
    out_coords = [(r, c) for r, row in enumerate(out) for c, value in enumerate(row) if value != 0]
    if not inp_coords or len(inp_coords) != len(out_coords):
        return None
    if not out_coords:
        return (0, 0)

    shifts = []
    for (r1, c1), (r2, c2) in zip(sorted(inp_coords), sorted(out_coords)):
        shifts.append((r2 - r1, c2 - c1))

    if len(set(shifts)) == 1:
        return shifts[0]
    return None


def _translate_grid(grid: GridType, shift: Coord) -> GridType:
    if not grid or not grid[0]:
        return []
    h, w = len(grid), len(grid[0])
    out = [[0 for _ in range(w)] for _ in range(h)]
    dr, dc = shift
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            if value == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                out[nr][nc] = value
    return out
