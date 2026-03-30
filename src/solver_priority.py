# src/solver_priority.py
"""
Fase 10: Solver Priority

Dado el routing por familias, ordena la ejecución de dinámicos
según prioridad de familia.

Entrada:
- routed_families: lista ordenada de nombres de familia
- family_solver_pairs: lista de tuplas (family_name, solver_fn)

Salida:
- lista de solver_fn ordenados
"""

from typing import List, Tuple, Callable


def prioritize_dynamic_solvers(
    routed_families: List[str],
    family_solver_pairs: List[Tuple[str, Callable]]
) -> List[Callable]:
    """
    Ordena solvers dinámicos según prioridad de familias.

    Ejemplo:
        routed_families = ["base", "color", "frame", "geometry"]
        family_solver_pairs = [
            ("geometry", solve_scale_dynamic_task),
            ("color", solve_color_permutation_task),
            ("frame", solve_extract_frame_interior_task),
        ]

    Resultado:
        [solve_color_permutation_task,
         solve_extract_frame_interior_task,
         solve_scale_dynamic_task]
    """
    family_rank = {family: idx for idx, family in enumerate(routed_families)}
    default_rank = len(routed_families) + 100

    ordered_pairs = sorted(
        family_solver_pairs,
        key=lambda pair: family_rank.get(pair[0], default_rank)
    )

    return [solver_fn for _, solver_fn in ordered_pairs]