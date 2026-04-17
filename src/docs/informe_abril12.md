

# INFORME TÉCNICO: ANDES REASONER v2.3
## Estado actual, avances logrados, diagnóstico y roadmap
**Fecha:** 11 de abril de 2025
**Autor:** Equipo ANDES REASONER — Fase de optimización
**Entregado a:** Siguiente ingeniero de continuidad
**Competencia:** ARC Prize 2025 (Kaggle)

---

## 1. RESUMEN EJECUTIVO

| Métrica | Valor al inicio de esta sesión | Valor actual | Cambio |
|---|---|---|---|
| Score local (train set) | 49/1076 (4.55%) | 59/1076 (5.48%) | **+10 (+20.4%)** |
| Score base limpio (sin falsos positivos) | ~48/1076 | 59/1076 | +11 |
| Tasks procesadas | 1000/1000 | 1000/1000 | = |
| Solvers disponibles | 88 (2 fantasma) | 89 (0 fantasma) | +1 real, -2 fantasma |
| Soluciones reales (no fallback) | 77/1000 (7.7%) | 83/1000 (8.3%) | +6 |
| Fallbacks | 923/1000 (92.3%) | 917/1000 (91.7%) | -6 |
| Tiempo por task | ~6.18s | ~6.01s | Optimizado |
| Warnings en inventario | 3 (⚠️) | 0 | **Limpio** |
| pixel_diff_rule solver | No existía | 8 tasks (7 correct, 1 wrong) | **NUEVO** |

**Conclusión:** Se logró un incremento neto de +10 puntos (20.4% mejora relativa) mediante: (a) rehabilitación quirúrgica del object_engine con filtros anti-falso-positivo, (b) creación de un nuevo solver `pixel_diff_rule` con 7 estrategias de detección de patrones locales, (c) corrección de 3 solvers desconectados, y (d) registro correcto en el pipeline de ranking.

---

## 2. ARQUITECTURA DEL SISTEMA (ACTUALIZADA)

### 2.1 Estructura del repositorio

```
arc_andes_reasoner/
├── test_local.py                    ← Entry point principal (benchmark)
├── submission_fase12.json           ← Última submission generada (59/1076)
├── data/
│   ├── train/
│   │   ├── arc-agi_training_challenges.json  (1000 tasks)
│   │   └── arc-agi_training_solutions.json   (1000 solutions)
│   ├── evaluation/
│   └── public_test/
├── artifacts/
│   ├── solver_stats.json            ← Historial de rendimiento
│   ├── task_traces.jsonl            ← Trace por task (1000 registros)
│   └── llm_generation/              ← Logs del generador LLM (legacy)
├── scripts/
│   ├── generate_llm_solvers.py      ← Generador offline LLM
│   ├── find_near_misses_v2.py       ← NUEVO: Analiza predicciones vs soluciones
│   ├── classify_fallback_patterns.py ← NUEVO: Clasifica 345 tasks por patrón
│   ├── inspect_near_misses.py       ← NUEVO: Inspecciona diffs pixel a pixel
│   ├── inspect_solver_detail.py     ← NUEVO: Debug de solvers por task
│   ├── debug_pixel_diff.py          ← NUEVO: Debug del pixel_diff_rule
│   ├── debug_pixel_diff_deep.py     ← NUEVO: Análisis profundo de vecindarios
│   └── debug_fill_tasks.py          ← NUEVO: Debug de tasks fill_regions
├── src/
│   ├── ensemble/
│   │   ├── __init__.py              ← solve_task() orquestador
│   │   └── runner.py                ← Pipeline tiered con scheduling
│   ├── hypothesis_ranker.py         ← Ranking de hipótesis (rank_score)
│   ├── solver_registry.py           ← MODIFICADO: +pixel_diff_rule registrado
│   ├── solver_setup.py              ← MODIFICADO: fixes de conexión
│   ├── solvers/
│   │   ├── pixel_diff_rule.py       ← NUEVO: 7 estrategias (~1000 líneas)
│   │   ├── object_engine.py         ← MODIFICADO: filtros anti-FP
│   │   ├── identity.py              ← RECONECTADO: solve_grid_overlay_dynamic
│   │   ├── grid_panel.py            ← Grid subdivision solver
│   │   ├── tiling_compression.py    ← Tile detection (registrado)
│   │   ├── dsl_solver.py            ← DSL program synthesis
│   │   ├── patterns.py              ← Overlay, connect, swap, repeat
│   │   ├── contextual_color.py      ← Recolor por contexto
│   │   ├── geometry.py              ← Rotate, scale, transpose
│   │   ├── construction.py          ← Fill, gravity, outlier
│   │   ├── llm_generated/           ← Solvers por GPT-4o (legacy)
│   │   └── ... (14 módulos más)
│   ├── dsl/
│   │   ├── search.py                ← Motor de búsqueda DSL
│   │   ├── primitives.py            ← 50+ operaciones
│   │   └── evaluator.py
│   ├── candidate_scheduler.py       ← Bypass DSL incondicional
│   ├── family_router.py             ← Clasificador de familias
│   ├── run_config.py                ← Tiempos optimizados
│   └── ... (10 archivos más de soporte)
└── venv/                            ← Python 3.12
```

### 2.2 Flujo de ejecución (Pipeline completo)

```
test_local.py
    │
    ├─ build_solver_bundle()     → carga 89 solvers (40 static + 49 dynamic)
    ├─ load_challenges()         → 1000 tasks
    │
    └─ POR CADA TASK:
        │
        ├─ task_profile()        → extrae features
        ├─ family_router()       → clasifica en familias
        ├─ candidate_scheduler() → selecciona solvers
        │
        ├─ TIER 1: DSL search
        ├─ TIER 2: Static solvers (max 20)
        ├─ TIER 3: Dynamic solvers (max 45, incluye pixel_diff_rule)
        ├─ TIER 4: Compositions (max 15)
        │
        ├─ RANKING: rank_hypotheses() → selecciona mejor hipótesis
        │   └─ _base_rank_score(): train_quality + family_match + priority + history
        │   └─ FILTRO: solo hypotheses con train_passed=True
        └─ FALLBACK: si nada funciona → heurística
```

---

## 3. AVANCES LOGRADOS EN ESTA SESIÓN

### 3.1 Correcciones arquitectónicas

| Acción | Impacto |
|---|---|
| Rehabilitación de `object_engine` con 4 filtros anti-FP | +4 puntos (49→53). Elimina 38+ falsos positivos |
| Reconexión de `solve_grid_overlay_dynamic` (era `solve_identity`) | +1 static solver funcional |
| Eliminación de 2 solvers fantasma (`solve_alternating_tile`, `solve_self_tiling`) | 0 warnings |
| Fix bloque `if` vacío en `solver_setup.py` | Compilación limpia |

### 3.2 Filtros agregados a `object_engine.py`

| Filtro | Función | Efecto |
|---|---|---|
| `_rules_are_trivial()` | Rechaza reglas donde todas son "identity" o "delete" | Elimina ~15 FP |
| `_all_test_objects_covered()` | Verifica que todos los objetos del test tengan regla | Elimina ~20 FP |
| Output vacío check | Rechaza predicciones completamente vacías | Elimina ~5 FP |
| `objects_consistent` gate | Exige consistencia en cantidad de objetos para estrategias relajadas | Elimina ~3 FP |
| `bg_consistent` gate | Verifica objetos no vacíos en background-aware mode | Elimina edge cases |

### 3.3 Nuevo solver: `pixel_diff_rule.py` (~1000 líneas)

**Concepto:** Para tasks donde input→output tienen la misma forma y difieren en pocos pixels (<20%), aprende una regla local que determina qué pixels cambian.

**7 estrategias implementadas:**

| # | Estrategia | Patrón detectado | Estado |
|---|---|---|---|
| 1 | `neighbor_count` | Pixel cambia si tiene N vecinos de color X | ✅ Funcional |
| 2 | `line_fill` | Rellenar 0s entre dos pixels del mismo color en fila/columna | ✅ Funcional (+2 tasks) |
| 3 | `enclosed` | Pixel rodeado por cierto color cambia | ✅ Funcional |
| 4 | `outlier_replace` | Pixel con color único → reemplazar por vecino más común | ✅ Funcional |
| 5 | `symmetry_fill` | Completar simetría horizontal/vertical/diagonal rellenando 0s | ✅ Funcional (+2 tasks) |
| 6 | `fill_enclosed` | Rellenar regiones de 0 encerradas por bordes no-cero | ✅ Funcional (parcial) |
| 7 | `color_frequency` | Borrar color minoritario o reemplazar color único | ✅ Funcional |

**Resultados:**

| Task ID | Modo | Correcto |
|---|---|---|
| `00d62c1b` | pixel_diff_* | ✅ |
| `3aa6fb7a` | pixel_diff_* | ✅ |
| `a5313dff` | pixel_diff_* | ✅ |
| `a699fb00` | pixel_diff_line_fill | ✅ |
| `bb43febb` | pixel_diff_* | ✅ |
| `e0fb7511` | pixel_diff_* | ✅ |
| `e88171ec` | pixel_diff_* | ❌ (pasa train, falla test) |
| `f0df5ff0` | pixel_diff_* | ✅ |

**Lección clave aprendida:** Los solvers DEBEN retornar `train_predictions` además de `test_predictions` para que `_build_hypothesis()` pueda calcular `train_passed=True`. Sin esto, el ranker ignora completamente la hipótesis.

### 3.4 Registro en solver_registry.py

```python
"solve_pixel_diff_rule": {
    "families": ["color_contextual", "pattern", "outlier", "compression", "mask", "frame"],
    "subfamilies": ["color_inside_outside", "recolor_by_object_or_context", "single_pixel_outlier"],
    "mode": "dynamic",
    "kind": "contextual_color",
    "cost": 2,
    "preserves_shape": True,
    "priority_base": 0.75,
    "composable": False,
},
```

---

## 4. DIAGNÓSTICO HONESTO

### 4.1 Distribución actual de resultados

```
TIPO                         TASKS    %       NOTAS
─────────────────────────────────────────────────────────
fallback_crop_content         343   34.3%     Sin solver → recorta
fallback_identity_shape       301   30.1%     Sin solver → identidad
fallback_frame_interior       102   10.2%     Sin solver → frame
fallback_identity_pattern      91    9.1%     Sin solver → patrón
fallback_mask_crop             35    3.5%     Sin solver → mask
dynamic                        28    2.8%     Solver dinámico (incluye pixel_diff)
dsl                            25    2.5%     DSL sintetizó programa
static_partial                 25    2.5%     Solver estático parcial
fallback_identity_expansion    21    2.1%     Sin solver → expansión
fallback_scale_*               18    1.8%     Sin solver → escala
fallback_zero_shape             5    0.5%     Sin solver → ceros
static                          4    0.4%     Solver estático exacto
dsl_partial                     1    0.1%     DSL parcial
─────────────────────────────────────────────────────────
TOTAL FALLBACK               917   91.7%     ← PROBLEMA PRINCIPAL
TOTAL REAL                    83    8.3%
CORRECTAS                     59    5.48%    ← SCORE FINAL
```

### 4.2 Clasificación de las 345 tasks fallback con >50% pixel match

| Categoría | Tasks | Descripción | Dificultad |
|---|---|---|---|
| `same_size_few_pixel_change` | 103 | Input=Output tamaño, <15% pixels cambian | MEDIA |
| `same_size_color_remap` | 85 | Colores se remapean sistemáticamente | MEDIA-ALTA |
| `same_size_fill_regions` | 61 | Ciertos 0s se rellenan con color | MEDIA |
| `same_size_complex` | 87 | >15% cambio, patrones complejos | ALTA |
| `output_larger_tile` | 6 | Output es múltiplo exacto del input | BAJA |
| `output_smaller_crop` | 2 | Output es sub-grid del input | BAJA |
| `size_change_other` | 1 | Otro cambio de tamaño | ALTA |

### 4.3 Near-misses actuales (solvers que casi aciertan)

| Task | Solver | Match% | Familia |
|---|---|---|---|
| `e88171ec` | pixel_diff_rule | 99.8% | color_contextual |
| `05f2a901` | object_engine | 93.6% | compression |
| `48d8fb45` | solve_largest_object | 88.9% | compression |
| `2a5f8217` | static_partial | 85.2% | color_contextual |
| `9720b24f` | static_partial | 84.6% | color_contextual |

### 4.4 Shape mismatches (solver correcto pero tamaño incorrecto)

| Patrón | Tasks | Ejemplo |
|---|---|---|
| pred=NxM, exp=MxN (transpuesto) | 1 | `253bf280` |
| pred=NxN, exp=2Nx2N (debería escalar x2) | 3 | `a59b95c0`, `ac0a08a4`, `b91ae062` |
| pred=NxN, exp=2.5Nx2.5N | 1 | `ccd554ac` |
| Otros | 11 | Varios |

### 4.5 Tasks NO resueltas por familia

| Familia | Sin resolver | % del total no resuelto |
|---|---|---|
| compression | 359 | 38.1% |
| color_contextual | 309 | 32.8% |
| frame | 104 | 11.0% |
| dsl | 94 | 10.0% |
| expansion | 44 | 4.7% |
| mask | 36 | 3.8% |

---

## 5. SCRIPTS DE DIAGNÓSTICO DISPONIBLES

| Script | Propósito | Cómo ejecutar |
|---|---|---|
| `scripts/find_near_misses_v2.py` | Lista tasks casi resueltas por categoría | `python3 scripts/find_near_misses_v2.py` |
| `scripts/classify_fallback_patterns.py` | Clasifica 345 fallbacks por tipo de transformación | `python3 scripts/classify_fallback_patterns.py` |
| `scripts/inspect_near_misses.py` | Muestra diffs pixel-a-pixel de tasks específicas | `python3 scripts/inspect_near_misses.py` |
| `scripts/inspect_solver_detail.py` | Muestra grids completos + solver usado para una task | `python3 scripts/inspect_solver_detail.py` |
| `scripts/debug_pixel_diff.py` | Prueba pixel_diff_rule contra tasks específicas | `python3 scripts/debug_pixel_diff.py` |
| `scripts/debug_pixel_diff_deep.py` | Muestra vecindario detallado de cada diff | `python3 scripts/debug_pixel_diff_deep.py` |
| `scripts/debug_fill_tasks.py` | Grids completos + análisis de tasks fill_regions | `python3 scripts/debug_fill_tasks.py` |

---

## 6. CONFIGURACIÓN ACTUAL DEL SISTEMA

### 6.1 run_config.py

```python
mode="local_research"
max_seconds_per_task=15.0
max_static=20
max_dynamic=45
max_compositions=15
use_routing=True
enable_deep_search=True
enable_solver_stats=True
enable_regression_guard=True
```

### 6.2 solver_setup.py

```
HABILITADOS:
- 40 static solvers (12 base + 28 de módulos)
- 49 dynamic solvers (incluye pixel_diff_rule, object_engine, DSL, grid_panel,
  tiling_compression, tiling_expansion, contextual_color×6)

DESHABILITADOS:
- solve_alternating_tile → eliminado (función no existía)
- solve_self_tiling → eliminado (función no existía)

NOTAS:
- solve_grid_overlay_dynamic está en identity.py pero registrado correctamente
- object_engine está habilitado con filtros estrictos
- pixel_diff_rule registrado con priority_base=0.75 y familias amplias
```

### 6.3 Cómo correr

```bash
cd /home/jared/Documents/arc_andes_reasoner
source venv/bin/activate

# Benchmark completo
python3 test_local.py

# Diagnóstico de near-misses
python3 scripts/find_near_misses_v2.py

# Clasificación de fallbacks
python3 scripts/classify_fallback_patterns.py

# Subir a Kaggle
kaggle competitions submit -c arc-prize-2025 \
  -f submission_fase12.json \
  -m "v2.3: 59/1076 (5.48%)"
```

---

## 7. ARCHIVOS CLAVE PARA MODIFICAR

| Para... | Editar... |
|---|---|
| Agregar solver nuevo | `src/solvers/nuevo.py` + `src/solver_setup.py` + `src/solver_registry.py` |
| Cambiar qué solvers corren | `src/solver_setup.py` |
| Cambiar scheduling/límites | `src/run_config.py` |
| Cambiar routing | `src/family_router.py` |
| Cambiar ranking | `src/hypothesis_ranker.py` |
| Cambiar DSL | `src/dsl/search.py` + `src/dsl/primitives.py` |
| Ampliar pixel_diff_rule | `src/solvers/pixel_diff_rule.py` (agregar estrategia + registrar en lista) |
| Mejorar prompt LLM | `src/llm/prompts.py` |
| Debug de una task | `scripts/inspect_solver_detail.py` (editar lista `targets`) |

**IMPORTANTE — Lección aprendida:** Todo solver DEBE retornar `train_predictions` en su dict de resultado. Sin esto, `_build_hypothesis()` en `runner.py` calcula `train_passed=False` y el ranker lo descarta.

```python
# Formato correcto de retorno de un solver:
return {
    'train_predictions': [apply_fn(ex['input'], rule) for ex in train],
    'test_predictions': [apply_fn(tex['input'], rule) for tex in test],
    'engine_mode': 'nombre_descriptivo',
}
```

---

## 8. ROADMAP — TAREAS PENDIENTES

### PRIORIDAD 1: Ampliar pixel_diff_rule (estimado +5-15 puntos)

**Estado:** 7 estrategias implementadas, capturan 8 tasks. Hay 164 tasks candidatas (same_size_few_pixel_change + same_size_fill_regions) que el solver debería poder atacar.

**Patrones identificados que faltan:**

| Patrón | Tasks ejemplo | Estrategia necesaria |
|---|---|---|
| Conectar objetos con línea diagonal | `55059096` | Pathfinding entre centroides de objetos |
| Rellenar interior de rectángulos | `44d8ac46` | Mejorar `fill_enclosed` (rectángulos no llegan al borde) |
| Extrapolación diagonal | `0b17323b` | Detectar secuencia posicional y extender |
| Pixel intruso en borde de región | `9f8de559` | Pixel cuyo color no matchea región mayoritaria |
| Borrar pixels aislados | `1e81d6f9` | Detectar pixels sin conexión a su grupo principal |

**Cómo implementar:** Agregar la nueva función `_try_X_rule` + `_apply_X_rule` en `pixel_diff_rule.py` y agregarla a la lista `strategies` dentro de `solve_pixel_diff_rule()`.

### PRIORIDAD 2: Potenciar DSL (estimado +5-10 puntos)

**Estado:** 25 tasks resueltas por DSL. 94 tasks clasificadas como `dsl` sin resolver.

**Primitivas que faltan (agregar en `src/dsl/primitives.py`):**

```python
extract_connected_components(grid, color)  # flood fill por componente
split_grid_by_separator(grid)              # divide por líneas separadoras
count_colors(grid)                         # cuenta colores únicos
apply_per_object(grid, transform_fn)       # transforma cada objeto
sort_objects_by_size(grid)                 # ordena objetos
```

**Templates de búsqueda (agregar en `src/dsl/search.py`):**
- `split → overlay/XOR/AND entre paneles`
- `extract_objects → sort → take_largest/smallest`
- `rotate/flip/transpose`
- Búsqueda bidireccional (output→input)

### PRIORIDAD 3: Solver de color_remap (estimado +5-10 puntos)

**85 tasks** donde colores se remapean sistemáticamente (ej: todo 0→3, o todo 2→8). Necesita un solver que aprenda la función de mapeo de colores y la aplique.

### PRIORIDAD 4: Solver de tiling/expansion (estimado +3-6 puntos)

**6 tasks** con output_larger_tile (output = input repetido NxN). Los solvers `tiling_compression` y `tiling_expansion` están registrados pero no capturan estas tasks. Necesitan debug.

### PRIORIDAD 5: LLM masivo en Kaggle (estimado +20-50 puntos)

Migrar a modelos gratuitos (Gemma 2 27B en Kaggle GPU) para generar solvers para las ~900 tasks que ningún solver manual cubre. Pipeline ya existe en `scripts/generate_llm_solvers.py`, necesita adaptación para `transformers` local en vez de API OpenAI.

---

## 9. ESTIMACIONES REALISTAS DE SCORE

| Escenario | Score estimado | Esfuerzo |
|---|---|---|
| Estado actual sin cambios | 59/1076 (5.48%) | 0 |
| + pixel_diff ampliado (5 estrategias más) | 65-75/1076 (6.0-7.0%) | 3-5 días |
| + DSL con primitivas + templates | 75-90/1076 (7.0-8.4%) | 1 semana |
| + Solver color_remap | 85-100/1076 (7.9-9.3%) | 3-4 días |
| + LLM masivo Kaggle (Gemma 2 27B) | 130-180/1076 (12-17%) | 2 semanas |
| + Multi-model + search + self-correction | 250-350/1076 (23-32%) | 4-6 semanas |

---

## 10. LECCIONES APRENDIDAS (CRÍTICAS PARA EL PRÓXIMO INGENIERO)

### 1. El pipeline exige `train_predictions`
Todo solver debe retornar `train_predictions` en su resultado. Sin esto, el ranker ignora la hipótesis aunque sea correcta. Esto costó horas de debug.

### 2. El `solver_registry.py` determina la visibilidad
Un solver sin registro en `solver_registry.py` usa `DEFAULT_SOLVER_META` con `families: []`. Esto significa que el routing nunca lo prioriza. Siempre registrar con familias relevantes y `priority_base` ≥ 0.70.

### 3. Los filtros anti-falso-positivo valen oro
`object_engine` tenía 43 falsos positivos que inflaban el score aparente. Agregar `_rules_are_trivial()` + `_all_test_objects_covered()` eliminó casi todos sin perder aciertos reales. **Siempre validar cobertura de test antes de retornar.**

### 4. El diagnóstico por near-misses es la herramienta más poderosa
El script `find_near_misses_v2.py` + `classify_fallback_patterns.py` reveló exactamente dónde están las oportunidades. Cada nueva sesión de trabajo debería empezar corriendo estos scripts.

### 5. Los patrones de ARC son más profundos que el vecindario local
Muchas tasks que parecen "simples" (99% match con fallback) tienen reglas que dependen de estructura global (diagonales, objetos, regiones cerradas), no solo de vecinos. Las estrategias puramente locales (neighbor_count) capturan un subconjunto pero no la mayoría.

---

## 11. RESUMEN DE COMMITS

```
v2.1: Rehabilitación object_engine con filtros estrictos (49→53)
v2.2: pixel_diff_rule + fix solvers desconectados (53→57)
v2.3: 3 estrategias nuevas (symmetry_fill, fill_enclosed, color_freq) (57→59)
```

---

*Fin del informe. ANDES REASONER v2.3 está listo para su siguiente fase de desarrollo.*
*El sistema es estable, modular, bien instrumentado y con herramientas de diagnóstico maduras.*
*La ruta más prometedora para el próximo salto es: ampliar pixel_diff_rule + DSL + LLM masivo en Kaggle.*