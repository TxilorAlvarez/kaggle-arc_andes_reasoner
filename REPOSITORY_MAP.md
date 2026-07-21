# ANDES REASONER — mapa de ejecución y limpieza

Este documento separa el código que participa en una entrega de Kaggle de los
experimentos, resultados y copias históricas. Es una guía de mantenimiento, no
un registro de puntuaciones.

## Ruta de producción

La única entrada local es `test_local.py`. En modo `kaggle_submission` usa la
misma ruta de inferencia con `src/run_config.py` y debe producir
`submission.json`.

```
test_local.py
  -> src/solver_setup.py        # registro explícito de solvers
  -> src/ensemble/__init__.py   # profile, route, schedule, validate, format
  -> src/task_profile.py
  -> src/family_router.py
  -> src/candidate_scheduler.py
  -> src/solvers/*.py + src/dsl/search.py + src/induction_engine.py
```

Los módulos cargados explícitamente por `solver_setup.py` son los solvers de
`src/solvers/`; no se debe depender de autodiscovery ni de archivos de backup.

## Datos de Kaggle

- Los challenges/solutions locales bajo `data/` sirven únicamente para
  investigación y scoring local. No son parte del paquete fuente.
- En Kaggle, `ARC_MODE=kaggle_submission` debe recibir la ruta de challenges
  mediante `ARC_DATASET_PATH` y generar exactamente `submission.json`.
- `artifacts/regression_guard.json` no es una fuente de predicciones válida y
  está desactivado en las configuraciones locales y de Kaggle.

## Exclusiones deliberadas de producción

Los siguientes grupos no están conectados a la ruta de ejecución anterior:

- `*.bak`, `*.backup`, `*.pre_*.bak` y `test_local_backup.py`: snapshots
  históricos.
- `_archive/` y `arc_andes_completo.tar.gz`: copias de preservación.
- `artifacts/`, `src/artifacts/task_traces.jsonl`, `debug/`, `*.log` y
  `submission_*.json`: diagnósticos o resultados regenerables.
- `src/scripts/`, `scripts/`, `src/llm/`, `src/neural/`: herramientas de
  investigación; no se importan en el flujo de submission salvo que se
  conecten explícitamente y se prueben en modo offline.
- `src/ensemble/ranker.py`, `src/ensemble/solver_instrumentation.py`,
  `src/rule_learner_v2.py`, `src/solver_priority_{boost,override,patch}.py`,
  `src/solvers/object_color_rule.py` y
  `src/solvers/structured_color_remap.py`: actualmente no están registrados
  por `solver_setup.py`.

## Regla para integrar un solver

Un archivo no se considera parte del "cerebro" hasta que:

1. se registre explícitamente en `src/solver_setup.py`;
2. cumpla el contrato static (`Grid -> Grid`) o dynamic (`task -> resultados`);
3. valide todos los ejemplos de entrenamiento;
4. tenga una prueba de regresión y demuestre mejora en un benchmark limpio;
5. sea compatible con `kaggle_submission` sin red.

Un solver sin esos cinco puntos se mantiene como investigación, no se activa
por defecto ni se elimina por intuición.

## Limpieza propuesta tras el benchmark limpio

Una vez guardado el resultado del benchmark, es seguro retirar los backups
sueltos, logs y submissions locales. Antes de borrar `_archive/` o el tarball
se debe conservar un único snapshot externo verificable. Los archivos
versionados que ya figuran como eliminados en `git status` se revisan aparte:
no deben mezclarse con esta limpieza porque son cambios previos del usuario.
