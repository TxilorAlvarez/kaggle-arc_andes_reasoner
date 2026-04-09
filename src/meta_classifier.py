from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Set, Tuple, Optional, Callable, Literal, Dict, Any
import importlib
import json
import os


SizeRelation = Literal["same", "scale_2x", "scale_n", "crop", "expand", "variable"]
PaletteRelation = Literal["identical", "mapped", "reduced", "expanded", "inverted"]
SymmetryType = Optional[Literal["h", "v", "d", "r90", "none"]]
ConsistencyType = Literal["identical", "progressive", "categorical"]


@dataclass
class TaskSignature:
    """
    Firma estructurada de una tarea ARC para enrutar familias de transformación.
    Idealmente esta estructura la llena tu perceiver/task_profile.
    """

    # Dimensionales
    input_sizes: Set[Tuple[int, int]]
    output_sizes: Set[Tuple[int, int]]
    size_relation: SizeRelation

    # Objetal
    n_objects_per_train: List[int]
    object_size_variance: float
    color_palette_in: Set[int]
    color_palette_out: Set[int]
    palette_relation: PaletteRelation

    # Estructural
    has_symmetry: SymmetryType
    has_tiling_pattern: bool
    has_containment: bool

    # Temporal
    consistency_type: ConsistencyType

    # Features opcionales útiles para aprendizaje posterior
    grid_area_in_mean: float = 0.0
    grid_area_out_mean: float = 0.0
    color_count_in: int = 0
    color_count_out: int = 0

    def object_count_mean(self) -> float:
        if not self.n_objects_per_train:
            return 0.0
        return sum(self.n_objects_per_train) / len(self.n_objects_per_train)

    def object_count_is_constant(self) -> bool:
        if not self.n_objects_per_train:
            return False
        return len(set(self.n_objects_per_train)) == 1


@dataclass(order=True)
class FamilyScore:
    """
    Resultado de clasificación de una familia.
    """
    score: float
    family_name: str = field(compare=False)
    candidates: List[str] = field(default_factory=list, compare=False)
    reasons: List[str] = field(default_factory=list, compare=False)


class MetaClassifier:
    """
    Clasificador heurístico + adaptativo para priorizar familias de transformación.

    Objetivo:
    - reemplazar búsqueda ciega por búsqueda dirigida
    - producir top familias candidatas
    - devolver lista ordenada de solvers relevantes
    - aceptar feedback posterior desde failure_clusters / traces
    """

    DEFAULT_STATS_PATH = "artifacts/meta_classifier_stats.json"

    TRANSFORMATION_FAMILIES: Dict[str, Dict[str, Any]] = {
        "geometry_pure": {
            "signature": {
                "size_relation": "same",
                "palette_relation": "identical",
                "has_symmetry": "any",
            },
            "candidates": [
                "solve_rotate_90",
                "solve_rotate_180",
                "solve_mirror_h",
                "solve_mirror_v",
            ],
        },
        "scale_up": {
            "signature": {
                "size_relation": "scale_2x",
                "palette_relation": "identical",
            },
            "candidates": [
                "solve_scale_2x",
                "solve_tile_2x2",
                "solve_self_tiling",
            ],
        },
        "color_remap": {
            "signature": {
                "size_relation": "same",
                "palette_relation": "mapped",
                "n_objects_per_train": "constant",
            },
            "candidates": [
                "solve_by_color_mapping",
                "solve_recolor_by_indicator",
            ],
        },
        "object_extraction": {
            "signature": {
                "size_relation": "crop",
                "n_objects_per_train": ">0",
                "object_size_variance": "high",
            },
            "candidates": [
                "solve_largest_object",
                "solve_crop",
                "solve_by_dominant_color",
            ],
        },
        "pattern_completion": {
            "signature": {
                "size_relation": "expand",
                "has_tiling_pattern": True,
            },
            "candidates": [
                "solve_tile_3x3",
                "solve_alternating_tile",
                "solve_self_tiling",
            ],
        },
        "frame_fill": {
            "signature": {
                "size_relation": "same",
                "has_containment": True,
                "consistency_type": "identical",
            },
            "candidates": [
                "solve_frame_fill",
                "solve_inside_outside",
                "solve_fill_interior",
            ],
        },
        "object_rearrangement": {
            "signature": {
                "palette_relation": "identical",
                "n_objects_per_train": ">0",
                "consistency_type": "categorical",
            },
            "candidates": [
                "solve_object_move_recolor_correspondence_task",
                "solve_object_rearrangement",
                "solve_object_correspondence",
            ],
        },
        "compression": {
            "signature": {
                "size_relation": "crop",
            },
            "candidates": [
                "solve_crop",
                "solve_compress",
                "solve_extract_shape",
            ],
        },
    }

    def __init__(
        self,
        stats_path: Optional[str] = None,
        solver_modules: Optional[List[str]] = None,
    ) -> None:
        self.stats_path = stats_path or self.DEFAULT_STATS_PATH
        self.solver_modules = solver_modules or [
            "src.solvers",
            "solvers",
        ]
        self.family_stats = self._load_stats()

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def classify(self, signature: TaskSignature, top_k: int = 3) -> List[FamilyScore]:
        """
        Retorna familias candidatas ordenadas por score.
        """
        scores: List[FamilyScore] = []

        for family_name, family_def in self.TRANSFORMATION_FAMILIES.items():
            base_score, reasons = self._match_score(signature, family_def["signature"])
            historical_boost = self._historical_adjustment(family_name)
            final_score = min(1.0, base_score * historical_boost)

            if final_score > 0.15:
                scores.append(
                    FamilyScore(
                        score=final_score,
                        family_name=family_name,
                        candidates=list(family_def["candidates"]),
                        reasons=reasons,
                    )
                )

        scores.sort(reverse=True)
        return scores[:top_k]

    def generate_program_space(
        self,
        task: Any,
        top_families: List[FamilyScore],
        include_compositions: bool = True,
    ) -> List[Callable]:
        """
        Genera lista de callables de solver priorizados.
        """
        candidates: List[Callable] = []
        seen_names: Set[str] = set()

        for family in top_families:
            for solver_name in family.candidates:
                if solver_name in seen_names:
                    continue
                solver_fn = self._load_solver(solver_name)
                if solver_fn is not None:
                    candidates.append(solver_fn)
                    seen_names.add(solver_name)

            if include_compositions and family.family_name in {"color_remap", "object_extraction"}:
                for composed in self._compose_intra_family(family.candidates):
                    composed_name = getattr(composed, "__name__", repr(composed))
                    if composed_name not in seen_names:
                        candidates.append(composed)
                        seen_names.add(composed_name)

        if not candidates:
            fallback_names = self._all_solver_names()
            for solver_fn in self._fallback_composition(fallback_names, depth=2):
                candidates.append(solver_fn)

        return candidates

    def rank_solver_names(self, signature: TaskSignature, top_k_families: int = 3) -> List[str]:
        """
        Devuelve nombres de solvers ordenados según clasificación de familias.
        Útil para family_router.py / solver_priority.py.
        """
        ranked_names: List[str] = []
        seen: Set[str] = set()

        for family in self.classify(signature, top_k=top_k_families):
            for solver_name in family.candidates:
                if solver_name not in seen:
                    ranked_names.append(solver_name)
                    seen.add(solver_name)

        return ranked_names

    def update_from_result(
        self,
        signature: TaskSignature,
        selected_family: Optional[str],
        success: bool,
        best_solver_name: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> None:
        """
        Actualiza estadísticas simples por familia.
        Este método debería llamarse desde tu runner o desde failure_clusters.py.
        """
        if not selected_family:
            return

        family_entry = self.family_stats.setdefault(
            selected_family,
            {
                "attempts": 0,
                "successes": 0,
                "failures": 0,
                "best_solvers": {},
                "last_task_id": None,
            },
        )

        family_entry["attempts"] += 1
        if success:
            family_entry["successes"] += 1
        else:
            family_entry["failures"] += 1

        if best_solver_name:
            family_entry["best_solvers"][best_solver_name] = (
                family_entry["best_solvers"].get(best_solver_name, 0) + 1
            )

        if task_id is not None:
            family_entry["last_task_id"] = task_id

        self._save_stats()

    def update_from_trace_record(self, record: Dict[str, Any]) -> None:
        """
        Pensado para integrarse con task_traces.jsonl o failure_clusters.py.
        """
        selected_family = record.get("selected_family")
        notes = record.get("notes", {}) or {}
        best_solver_name = notes.get("best_solver_name")

        # Ojo: en tu trace "success": true significa "la tarea se procesó sin error",
        # no necesariamente que se resolvió correctamente.
        # Si luego agregas score o exact_match, cambia esto.
        success = bool(best_solver_name and notes.get("best_type") != "fallback")

        family_entry = self.family_stats.setdefault(
            selected_family or "unknown",
            {
                "attempts": 0,
                "successes": 0,
                "failures": 0,
                "best_solvers": {},
                "last_task_id": None,
            },
        )

        family_entry["attempts"] += 1
        if success:
            family_entry["successes"] += 1
        else:
            family_entry["failures"] += 1

        if best_solver_name:
            family_entry["best_solvers"][best_solver_name] = (
                family_entry["best_solvers"].get(best_solver_name, 0) + 1
            )

        task_id = record.get("task_id")
        if task_id is not None:
            family_entry["last_task_id"] = task_id

        self._save_stats()

    # ------------------------------------------------------------------
    # Matching heurístico
    # ------------------------------------------------------------------

    def _match_score(
        self,
        signature: TaskSignature,
        expected_signature: Dict[str, Any],
    ) -> Tuple[float, List[str]]:
        """
        Devuelve (score, razones) en rango [0, 1].
        """
        points = 0.0
        max_points = 0.0
        reasons: List[str] = []

        for key, expected in expected_signature.items():
            max_points += 1.0
            actual = getattr(signature, key, None)

            matched = self._feature_matches(key, actual, expected, signature)
            if matched:
                points += 1.0
                reasons.append(f"{key}={actual!r} coincide con {expected!r}")
            else:
                reasons.append(f"{key}={actual!r} no coincide con {expected!r}")

        if max_points == 0:
            return 0.0, reasons

        raw_score = points / max_points

        # Ajustes heurísticos finos
        raw_score += self._soft_bonus(signature, expected_signature)
        raw_score = min(1.0, raw_score)

        return raw_score, reasons

    def _feature_matches(
        self,
        key: str,
        actual: Any,
        expected: Any,
        signature: TaskSignature,
    ) -> bool:
        if expected == "any":
            if key == "has_symmetry":
                return actual is not None and actual != "none"
            return actual is not None

        if key == "n_objects_per_train":
            if expected == "constant":
                return signature.object_count_is_constant()
            if expected == ">0":
                return signature.object_count_mean() > 0

        if key == "object_size_variance":
            if expected == "high":
                return actual >= 0.20
            if expected == "low":
                return actual < 0.20

        return actual == expected

    def _soft_bonus(self, signature: TaskSignature, expected_signature: Dict[str, Any]) -> float:
        bonus = 0.0

        family_size_relation = expected_signature.get("size_relation")
        if family_size_relation == "same" and signature.input_sizes == signature.output_sizes:
            bonus += 0.05

        if expected_signature.get("palette_relation") == "mapped":
            if signature.color_count_in == signature.color_count_out and signature.color_count_in > 0:
                bonus += 0.05

        if expected_signature.get("has_tiling_pattern") is True and signature.has_tiling_pattern:
            bonus += 0.10

        if expected_signature.get("has_containment") is True and signature.has_containment:
            bonus += 0.10

        return bonus

    def _historical_adjustment(self, family_name: str) -> float:
        """
        Multiplicador suave basado en histórico.
        No debe destruir la heurística base.
        """
        stats = self.family_stats.get(family_name)
        if not stats:
            return 1.0

        attempts = max(1, int(stats.get("attempts", 0)))
        successes = int(stats.get("successes", 0))
        rate = successes / attempts

        # rango aprox [0.85, 1.15]
        return 0.85 + 0.30 * rate

    # ------------------------------------------------------------------
    # Carga de solvers
    # ------------------------------------------------------------------

    def _load_solver(self, solver_name: str) -> Optional[Callable]:
        """
        Resuelve un solver por nombre desde módulos configurados.
        """
        for module_name in self.solver_modules:
            try:
                module = importlib.import_module(module_name)
                if hasattr(module, solver_name):
                    solver_fn = getattr(module, solver_name)
                    if callable(solver_fn):
                        return solver_fn
            except Exception:
                continue
        return None

    def _all_solver_names(self) -> List[str]:
        names: List[str] = []
        seen: Set[str] = set()

        for family_def in self.TRANSFORMATION_FAMILIES.values():
            for solver_name in family_def.get("candidates", []):
                if solver_name not in seen:
                    seen.add(solver_name)
                    names.append(solver_name)

        return names

    def _compose_intra_family(self, solver_names: List[str]) -> List[Callable]:
        """
        Crea composiciones simples solver_a -> solver_b.
        Conservador para no explotar combinatoriamente.
        """
        composed: List[Callable] = []

        loaded = []
        for name in solver_names:
            fn = self._load_solver(name)
            if fn is not None:
                loaded.append((name, fn))

        for i, (name_a, fn_a) in enumerate(loaded):
            for j, (name_b, fn_b) in enumerate(loaded):
                if i == j:
                    continue

                def _composed(task, a=fn_a, b=fn_b):
                    intermediate = a(task)
                    if intermediate is None:
                        return None
                    return b(intermediate)

                _composed.__name__ = f"{name_a}__then__{name_b}"
                composed.append(_composed)

        return composed

    def _fallback_composition(self, solver_names: List[str], depth: int = 2) -> List[Callable]:
        """
        Fallback muy conservador.
        Si depth != 2, por ahora devuelve solo solvers individuales.
        """
        loaded: List[Callable] = []
        for name in solver_names:
            fn = self._load_solver(name)
            if fn is not None:
                loaded.append(fn)

        if depth != 2:
            return loaded

        fallback: List[Callable] = list(loaded)

        max_pairs = min(20, len(loaded))
        for i in range(max_pairs):
            for j in range(max_pairs):
                if i == j:
                    continue

                fn_a = loaded[i]
                fn_b = loaded[j]
                name_a = getattr(fn_a, "__name__", f"solver_{i}")
                name_b = getattr(fn_b, "__name__", f"solver_{j}")

                def _composed(task, a=fn_a, b=fn_b):
                    intermediate = a(task)
                    if intermediate is None:
                        return None
                    return b(intermediate)

                _composed.__name__ = f"{name_a}__then__{name_b}"
                fallback.append(_composed)

        return fallback

    # ------------------------------------------------------------------
    # Persistencia
    # ------------------------------------------------------------------

    def _load_stats(self) -> Dict[str, Any]:
        if not os.path.exists(self.stats_path):
            return {}

        try:
            with open(self.stats_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
                return {}
        except Exception:
            return {}

    def _save_stats(self) -> None:
        os.makedirs(os.path.dirname(self.stats_path) or ".", exist_ok=True)
        with open(self.stats_path, "w", encoding="utf-8") as f:
            json.dump(self.family_stats, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Utilidad para failure_clusters.py
    # ------------------------------------------------------------------

    def summarize_family_performance(self) -> Dict[str, Dict[str, Any]]:
        """
        Resumen listo para consumir por failure_clusters.py o reportes.
        """
        summary: Dict[str, Dict[str, Any]] = {}

        for family_name, stats in self.family_stats.items():
            attempts = int(stats.get("attempts", 0))
            successes = int(stats.get("successes", 0))
            failures = int(stats.get("failures", 0))
            success_rate = (successes / attempts) if attempts > 0 else 0.0

            best_solvers = stats.get("best_solvers", {})
            best_solver_ranked = sorted(
                best_solvers.items(),
                key=lambda kv: kv[1],
                reverse=True,
            )

            summary[family_name] = {
                "attempts": attempts,
                "successes": successes,
                "failures": failures,
                "success_rate": success_rate,
                "top_solvers": best_solver_ranked[:5],
                "last_task_id": stats.get("last_task_id"),
            }

        return summary