"""
Boost real solvers priority - Aumentar peso de solvers reales
"""
import sys
sys.path.insert(0,'src')

def boost_real_solvers():
    import solver_priority
    original = solver_priority.prioritize_solvers
    
    def boosted_prioritize(family_solver_pairs, **kwargs):
        result = original(family_solver_pairs, **kwargs)
        # Reordenar: solvers reales (no fallback) primero
        real = []
        fallback = []
        for solver in result:
            name = getattr(solver, '__name__', str(solver))
            if 'fallback' in name.lower() or 'identity' in name.lower() or 'crop' in name.lower():
                fallback.append(solver)
            else:
                real.append(solver)
        return real + fallback
    
    solver_priority.prioritize_solvers = boosted_prioritize
    print("✅ Boost aplicado: solvers reales tienen máxima prioridad")

boost_real_solvers()
