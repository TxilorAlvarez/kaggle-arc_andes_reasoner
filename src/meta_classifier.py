from dataclasses import dataclass
from typing import List, Set, Tuple, Optional, Callable, Literal
from solvers import *

@dataclass
class TaskSignature:
    """
    Lo que tu perceiver YA detecta, pero estructurado para decisión.
    """
    # Dimensionales
    input_sizes: Set[Tuple[int, int]]      # {(3,3), (6,6)} si hay múltiples train
    output_sizes: Set[Tuple[int, int]]
    size_relation: Literal["same", "scale_2x", "scale_n", "crop", "expand", "variable"]
    
    # Objetal
    n_objects_per_train: List[int]         # [2, 2, 2] = consistencia
    object_size_variance: float            # ¿objetos idénticos o diferentes?
    color_palette_in: Set[int]
    color_palette_out: Set[int]
    palette_relation: Literal["identical", "mapped", "reduced", "expanded", "inverted"]
    
    # Estructural
    has_symmetry: Optional[Literal["h", "v", "d", "r90", "none"]]
    has_tiling_pattern: bool               # repetición espacial evidente
    has_containment: bool                  # objetos dentro de otros
    
    # Temporal (across train pairs)
    consistency_type: Literal["identical", "progressive", "categorical"]

class MetaClassifier:
    """
    Reemplaza la búsqueda exhaustiva por búsqueda dirigida.
    Entrenado/few-shot desde las 18 tareas que YA resuelves.
    """
    
    # Reglas inducidas manualmente (estilo ARC priors de Chollet)
    TRANSFORMATION_FAMILIES = {
        "geometry_pure": {
            "signature": {"size_relation": "same", "palette_relation": "identical", "has_symmetry": "any"},
            "candidates": ["solve_rotate_90", "solve_rotate_180", "solve_mirror_h", "solve_mirror_v"]
        },
        "scale_up": {
            "signature": {"size_relation": "scale_2x", "palette_relation": "identical"},
            "candidates": ["solve_scale_2x", "solve_tile_2x2", "solve_self_tiling"]
        },
        "color_remap": {
            "signature": {"size_relation": "same", "palette_relation": "mapped", "n_objects_per_train": "constant"},
            "candidates": ["solve_by_color_mapping", "solve_recolor_by_indicator"]
        },
        "object_extraction": {
            "signature": {"size_relation": "crop", "n_objects_per_train": ">0", "object_size_variance": "high"},
            "candidates": ["solve_largest_object", "solve_crop", "solve_by_dominant_color"]
        },
        "pattern_completion": {
            "signature": {"size_relation": "expand", "has_tiling_pattern": True},
            "candidates": ["solve_tile_3x3", "solve_alternating_tile", "solve_self_tiling"]
        },
        # ... 15 familias más, incluyendo "constructive" para los 350 resize fails
    }
    
    def classify(self, signature: TaskSignature) -> List[str]:
        """Retorna lista ordenada de familias candidatas."""
        scores = []
        for family_name, family_def in self.TRANSFORMATION_FAMILIES.items():
            score = self._match_score(signature, family_def["signature"])
            if score > 0.5:
                scores.append((score, family_name, family_def["candidates"]))
        
        return sorted(scores, reverse=True)[:3]  # Top-3 familias
    
    def generate_program_space(self, task, top_families: List) -> List[Callable]:
        """
        Genera solo las hipótesis relevantes, no 169 ciegas.
        """
        candidates = []
        for _, family_name, solvers in top_families:
            # Primitivas simples de la familia
            for solver_name in solvers:
                candidates.append(self._load_solver(solver_name))
            
            # Composiciones INTRA-familia (más baratas, más inteligentes)
            if family_name in ["color_remap", "object_extraction"]:
                candidates.extend(self._compose_intra_family(solvers))
        
        # Fallback: composiciones cross-familia si intra-familia falla
        if not candidates:
            candidates = self._fallback_composition(all_solvers, depth=2)
        
        return candidates