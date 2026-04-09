"""
src/synthesis/search_space.py

Define el espacio de búsqueda guiado por perfil.
"""

from typing import List, Callable, Dict, Any
from src.dsl_ops import DSL_OPS


def allowed_operations(profile: Dict[str, Any]) -> List:
    """
    Filtra primitivas según perfil.
    """

    allowed = []

    for op in DSL_OPS:

        # Perfil guía selección
        if profile.get("component_change") and "objects" in op.tags:
            allowed.append(op)

        elif profile.get("all_output_smaller") and "crop" in op.tags:
            allowed.append(op)

        elif profile.get("dominant_color_change") and "color" in op.tags:
            allowed.append(op)

        elif profile.get("any_mask_signal") and "mask" in op.tags:
            allowed.append(op)

        # fallback: permitir básicas
        elif not profile:
            allowed.append(op)

    # Si nada fue permitido por perfil, permitir todas básicas
    if not allowed:
        allowed = DSL_OPS[:]

    return allowed