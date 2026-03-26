#!/usr/bin/env python3
"""
ANDES REASONER - Fase 5.2b: Ensemble completo + Color Mapping arreglado
Txilor Alvarez — ARC Prize 2026
"""
import json
import time
from typing import List, Callable, Optional, Dict, Any, Tuple

from src.io import load_challenges, Grid
from src.scorers import score_submission

# Solvers estáticos
from src.solvers.identity import identity_solver
from src.solvers.crop import solve_crop
from src.solvers.symmetry import solve_mirror_h, solve_mirror_v
from src.solvers.object_transform import solve_largest_object
from src.solvers.tiling import solve_tile_2x2, solve_tile_3x3
from src.solvers.geometry import solve_rotate_90, solve_rotate_180, solve_rotate_270, solve_scale_2x

# Solver dinámico de color
from src.solvers.color_rules import solve_by_color_mapping, infer_color_mapping, apply_color_mapping

# Solvers LLM
try:
    from src.solvers.llm_generated import solve_alternating_tile, solve_self_tiling, solve_recolor_by_indicator
    LLM_SOLVERS = [solve_alternating_tile, solve_self_tiling]
except ImportError as e:
    print(f"⚠️  LLM solvers: {e}")
    LLM_SOLVERS = []

# Solvers constructivos
try:
    from src.solvers.construction import solve_fill_enclosed, solve_largest_as_frame
    CONSTRUCTIVE_SOLVERS = [solve_fill_enclosed, solve_largest_as_frame]
except ImportError:
    CONSTRUCTIVE_SOLVERS = []


# ============== SOLVERS ESTÁTICOS ==============

ALL_STATIC_SOLVERS: List[Callable] = [
    solve_largest_object,
    solve_crop,
    solve_mirror_h,
    solve_mirror_v,
    solve_rotate_90,
    solve_tile_2x2,
    solve_scale_2x,
    solve_tile_3x3,
    solve_rotate_180,
    solve_rotate_270,
    *LLM_SOLVERS,
    *CONSTRUCTIVE_SOLVERS,
    identity_solver,
]

MAX_SOLVERS_PER_TASK = 15


# ============== UTILIDADES ==============

def _to_raw(x) -> List[List[int]]:
    """Extrae List[List[int]] de Grid o lista cruda."""
    if hasattr(x, 'grid'):
        return x.grid
    return x


# ============== VERIFICACIÓN ==============

def verify_static_solver(solver: Callable, train_pairs: List[Dict]) -> Tuple[bool, str]:
    """Verifica solver estático (Grid -> Grid) contra todos los train pairs."""
    for pair in train_pairs:
        inp_raw = _to_raw(pair['input'])
        expected_raw = _to_raw(pair['output'])

        try:
            result = solver(Grid(grid=inp_raw))
        except Exception as e:
            return (False, f"Exception: {e}")

        if result is None:
            return (False, "Returned None")

        result_raw = _to_raw(result)
        if result_raw != expected_raw:
            r_h = len(result_raw)
            r_w = len(result_raw[0]) if result_raw else 0
            e_h = len(expected_raw)
            e_w = len(expected_raw[0]) if expected_raw else 0
            return (False, f"Mismatch: {r_h}x{r_w} vs {e_h}x{e_w}")

    return (True, "Perfect match")


def verify_dynamic_color_mapping(task: Dict) -> Tuple[bool, Optional[List[List[List[int]]]]]:
    """
    Verifica solve_by_color_mapping contra train.
    Retorna (éxito, predicciones_test) si funciona.
    """
    try:
        mapping = infer_color_mapping(task['train'])
        if mapping is None:
            return (False, None)

        # Verificar contra train: pasar objetos tal cual (ya son Grid)
        for pair in task['train']:
            predicted = apply_color_mapping(pair['input'], mapping)
            pred_raw = _to_raw(predicted)
            exp_raw = _to_raw(pair['output'])
            if pred_raw != exp_raw:
                return (False, None)

        # Pasó: generar predicciones para test
        result = solve_by_color_mapping(task)
        if result is None:
            return (False, None)

        # result ya es List[List[List[int]]] (lista de grids crudas)
        return (True, result)
    except Exception:
        return (False, None)


# ============== PIPELINE PRINCIPAL ==============

def solve_single_task(tid: str, task: Dict, verbose: bool = False) -> List[Dict]:
    """
    Resuelve una tarea.
    RETORNA: Lista de dicts, uno por cada test output.
    Cada dict tiene 'attempt_1' y 'attempt_2' (grids crudas).
    """
    train = task['train']

    # Extraer test inputs como listas crudas
    test_raw = task.get('test', [])
    test_inputs = []
    for t in test_raw:
        if hasattr(t, 'grid'):
            test_inputs.append(t.grid)
        elif isinstance(t, dict) and 'input' in t:
            test_inputs.append(_to_raw(t['input']))
        else:
            test_inputs.append(t)

    n_tests = len(test_inputs)
    if verbose:
        print(f"\n  Task {tid}: {len(train)} train, {n_tests} test")

    # ============== BUSCAR SOLVERS VÁLIDOS ==============

    valid_solvers = []  # Lista de (name, list_of_test_predictions)
    t0 = time.time()

    # FASE 1: Solver dinámico de color (históricamente el más exitoso)
    color_ok, color_preds = verify_dynamic_color_mapping(task)
    if color_ok and color_preds:
        valid_solvers.append(("solve_by_color_mapping", color_preds))
        if verbose:
            print(f"    ✅ solve_by_color_mapping")

    # FASE 2: Solvers estáticos
    if len(valid_solvers) < 2:
        for solver in ALL_STATIC_SOLVERS[:MAX_SOLVERS_PER_TASK]:
            name = getattr(solver, '__name__', str(solver))
            ok, meta = verify_static_solver(solver, train)

            if ok:
                # Generar predicciones para test
                preds = []
                all_ok = True
                for ti in test_inputs:
                    try:
                        res = solver(Grid(grid=ti))
                        preds.append(_to_raw(res) if res else ti)
                    except Exception:
                        preds.append(ti)
                        all_ok = False

                if all_ok:
                    valid_solvers.append((name, preds))
                    if verbose:
                        print(f"    ✅ {name}")
                    if len(valid_solvers) >= 2:
                        break
            elif verbose:
                short = str(meta)[:60] if meta else ""
                print(f"    ❌ {name}: {short}")

    t_elapsed = time.time() - t0

    # ============== CONSTRUIR RESULTADO POR TEST OUTPUT ==============

    result = []
    for idx in range(n_tests):
        ti = test_inputs[idx]

        # Attempt 1
        if len(valid_solvers) >= 1:
            name_1 = valid_solvers[0][0]
            a1 = valid_solvers[0][1][idx]
        else:
            name_1 = "identity"
            a1 = ti

        # Attempt 2
        if len(valid_solvers) >= 2:
            name_2 = valid_solvers[1][0]
            a2 = valid_solvers[1][1][idx]
        else:
            # Fallback: crop
            name_2 = "crop_fallback"
            try:
                res = solve_crop(Grid(grid=ti))
                a2 = _to_raw(res) if res else ti
            except Exception:
                a2 = ti

        result.append({"attempt_1": a1, "attempt_2": a2})

    if verbose:
        names = [valid_solvers[j][0] if j < len(valid_solvers) else "fallback"
                 for j in range(2)]
        print(f"    ⏱️  {t_elapsed:.3f}s | {names[0]}, {names[1]}")

    return result


# ============== MAIN ==============

def main():
    print("🚀 ANDES REASONER - FASE 5.2b (Color Mapping Fix)")
    print("=" * 55)

    t0 = time.time()
    challenges = load_challenges("data/train")
    print(f"🔄 {len(challenges)} tasks en {time.time()-t0:.2f}s")

    submission = {}
    times = []
    total = len(challenges)
    found_count = 0

    for i, (tid, task) in enumerate(challenges.items()):
        t0 = time.time()
        task_result = solve_single_task(tid, task, verbose=(i < 3))
        submission[tid] = task_result
        times.append(time.time() - t0)

        # Contar tasks con solver real
        if task_result and len(task_result) > 0:
            first_a1 = task_result[0].get('attempt_1', None)
            test_raw = task.get('test', [])
            if test_raw:
                first_input = test_raw[0].grid if hasattr(test_raw[0], 'grid') else (test_raw[0].get('input') if isinstance(test_raw[0], dict) else test_raw[0])
                if first_a1 is not None and first_a1 != _to_raw(first_input):
                    found_count += 1

        if (i + 1) % 100 == 0 or i == total - 1:
            avg_ms = sum(times[-100:]) / min(len(times[-100:]), 100) * 1000
            print(f"  {i+1}/{total} | {avg_ms:.1f}ms/task | solvers found: ~{found_count}")

    # Guardar
    out_file = "submission_fase52b.json"
    with open(out_file, "w") as f:
        json.dump(submission, f)
    print(f"\n💾 {out_file}")

    # Evaluar
    try:
        score_submission(out_file, "data/train/arc-agi_training_solutions.json")
    except Exception as e:
        print(f"\n⚠️  Eval error: {e}")
        import traceback
        traceback.print_exc()

    print(f"⏱️  Total: {sum(times):.1f}s ({sum(times)/total:.3f}s/task)")


if __name__ == "__main__":
    main()