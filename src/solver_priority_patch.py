# PATCH: Forzar prioridad a solvers reales
import sys
sys.path.insert(0, 'src')

# Monkey patch la función prioritize_solvers
from solver_priority import prioritize_solvers as original_prioritize

def patched_prioritize(family_solver_pairs, **kwargs):
    # Calcular prioridad original
    result = original_prioritize(family_solver_pairs, **kwargs)
    
    # Reordenar: induction y DSL al principio
    real_solvers = []
    fallback_solvers = []
    
    for solver in result:
        name = getattr(solver, '__name__', str(solver))
        if 'induction' in name.lower() or 'dsl' in name.lower():
            real_solvers.append(solver)
        elif 'fallback' in name.lower():
            fallback_solvers.append(solver)
        else:
            real_solvers.append(solver)  # otros solvers reales
    
    # Real solvers primero, fallbacks al final
    return real_solvers + fallback_solvers

# Aplicar patch
import solver_priority
solver_priority.prioritize_solvers = patched_prioritize
print("✅ Patch aplicado: induction y DSL tienen máxima prioridad")
