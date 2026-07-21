# OVERRIDE: Forzar alta prioridad a solvers reales
SOLVER_PRIORITY_OVERRIDE = {
    'induction': 100,
    'dsl': 100,
    'object_relation': 90,
    'pattern_engine': 90,
    'compression': 85,
    'geometry': 85,
    'dynamic_': 80,
    'static_': 60,
    'fallback_': 10,
}
# Priority override system
SOLVER_PRIORITY_HINTS = {
    'induction_exact': 1000,
    'dsl_solver': 1000,
    'dynamic_induction': 950,
    'dynamic_dsl': 950,
    'object_relation_solver': 800,
    'pattern_engine': 750,
    'compression_shape': 700,
    'geometry': 650,
    'mask_ops': 600,
    'static_': 100,
    'fallback_': 1,
}

def apply_priority_override(solver_name, base_priority=500):
    for key, priority in SOLVER_PRIORITY_HINTS.items():
        if key in solver_name:
            return priority
    return base_priority
