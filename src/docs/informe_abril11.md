

---

# INFORME TÉCNICO: ANDES REASONER v2.1
## Estado actual, avances logrados, diagnóstico honesto y roadmap para el nuevo ingeniero

**Fecha:** 11 de abril de 2025
**Autor:** Equipo fundador ANDES REASONER
**Entregado a:** Nuevo ingeniero de continuidad
**Competencia:** ARC Prize 2025 (Kaggle)

---

## 1. RESUMEN EJECUTIVO

| Métrica | Valor al inicio | Valor actual | Cambio |
|---|---|---|---|
| Score local (train set) | 47/1076 (4.37%) | 49/1076 (4.55%) | +2 |
| Score base limpio (sin falsos positivos) | ~44/1076 | 48/1076 | +4 |
| Tasks procesadas | 1000/1000 | 1000/1000 | = |
| Solvers disponibles | 88 | 89 | +1 |
| Soluciones reales (no fallback) | 110/1000 (11%) | 113/1000 (11.3%) | +3 |
| Fallbacks | 890/1000 (89%) | 887/1000 (88.7%) | -3 |
| Tiempo por task | ~6.25s | ~5.97s | Optimizado |
| LLM solver generation | No existía | 1/20 (5%) con GPT-4o | NUEVO |
| Pipeline LLM offline | No existía | Funcional con reflection loop | NUEVO |

**Conclusión honesta:** El sistema simbólico puro (solvers manuales + DSL) tiene un techo práctico de ~5-8% en el training set. Se construyó exitosamente un pipeline de generación de solvers con LLM (GPT-4o) que logra ~5-10% de tasa de éxito por tarea con retroalimentación. Para ser competitivo (>30%) se requiere escalar masivamente la generación LLM y/o migrar a modelos gratuitos disponibles en Kaggle.

---

## 2. ARQUITECTURA DEL SISTEMA

### 2.1 Estructura del repositorio

```
arc_andes_reasoner/
├── test_local.py                    ← Entry point principal (benchmark)
├── submission_fase12.json           ← Última submission generada
├── data/
│   ├── train/
│   │   ├── arc-agi_training_challenges.json  (1000 tasks)
│   │   └── arc-agi_training_solutions.json   (1000 solutions)
│   ├── evaluation/
│   └── public_test/
├── artifacts/
│   ├── solver_stats.json            ← Historial de rendimiento
│   ├── task_traces.jsonl            ← Trace por task (1000 registros)
│   └── llm_generation/             ← NUEVO: logs del generador LLM
│       ├── summary.json
│       ├── attempts.json
│       ├── raw/                     ← Respuestas crudas de GPT-4o
│       └── code/                    ← Código generado por intento
├── scripts/
│   └── generate_llm_solvers.py      ← NUEVO: generador offline
├── src/
│   ├── ensemble/
│   │   ├── __init__.py              ← solve_task() orquestador
│   │   ├── runner.py                ← Pipeline tiered con scheduling
│   │   └── ranker.py                ← Ranking de hipótesis
│   ├── llm/                         ← NUEVO: módulo LLM
│   │   ├── __init__.py
│   │   ├── prompts.py               ← Prompt engineering para GPT-4o
│   │   └── validator.py             ← Sandbox + cross-validation
│   ├── solvers/
│   │   ├── object_engine.py         ← 829 líneas (DESHABILITADO)
│   │   ├── grid_panel.py            ← NUEVO: grid subdivision solver
│   │   ├── tiling_compression.py    ← NUEVO: tile detection
│   │   ├── dsl_solver.py            ← DSL program synthesis
│   │   ├── patterns.py              ← Overlay, connect, swap, repeat
│   │   ├── contextual_color.py      ← Recolor por contexto
│   │   ├── geometry.py              ← Rotate, scale, transpose
│   │   ├── construction.py          ← Fill, gravity, outlier
│   │   ├── llm_generated/           ← NUEVO: solvers escritos por GPT-4o
│   │   │   ├── __init__.py          ← Auto-loader dinámico
│   │   │   └── 00576224.py          ← Ejemplo de solver generado
│   │   └── ... (14 módulos más)
│   ├── dsl/
│   │   ├── search.py                ← Motor de búsqueda DSL
│   │   ├── primitives.py            ← 50+ operaciones (3 nuevas añadidas)
│   │   └── evaluator.py
│   ├── candidate_scheduler.py       ← MODIFICADO: bypass DSL incondicional
│   ├── family_router.py             ← Clasificador de familias
│   ├── run_config.py                ← MODIFICADO: tiempos optimizados
│   ├── solver_setup.py              ← MODIFICADO: 89 solvers registrados
│   └── ... (10 archivos más de soporte)
└── venv/                            ← Python 3.12
```

### 2.2 Flujo de ejecución (Pipeline completo)

```
test_local.py
    │
    ├─ build_solver_bundle()     → carga 89 solvers (41 static + 48 dynamic)
    ├─ load_challenges()         → 1000 tasks
    │
    └─ POR CADA TASK:
        │
        ├─ task_profile()        → extrae features
        ├─ family_router()       → clasifica en familias
        ├─ candidate_scheduler() → selecciona solvers (DSL siempre incluido)
        │
        ├─ TIER 1: DSL search (solve_dsl_aggressive_profiled)
        ├─ TIER 2: Static solvers (max 20)
        ├─ TIER 3: Dynamic solvers (max 45, incluye LLM generated)
        ├─ TIER 4: Compositions (max 15 cadenas solver→solver)
        │
        ├─ RANKING: selecciona mejor hipótesis
        └─ FALLBACK: si nada funciona → heurística
```

---

## 3. AVANCES LOGRADOS EN ESTA FASE

### 3.1 Correcciones arquitectónicas

| Acción | Impacto |
|---|---|
| Identificación y aislamiento del "solver mentiroso" (`object_engine`) | Eliminó 43 falsos positivos. Score limpio pasó de ~44 a 48 |
| Configuración de tiempos (`max_seconds_per_task=15.0`) | Permite búsqueda más profunda |
| Habilitación de composiciones (`max_compositions=15`) | Permite encadenamiento de solvers |
| Aumento de dynamic cap (`max_dynamic=45`) | Más solvers compiten por task |
| Bypass DSL en `candidate_scheduler.py` | DSL ahora intenta TODAS las tasks |

### 3.2 Nuevos solvers creados

| Solver | Archivo | Tipo | Tasks resueltas |
|---|---|---|---|
| `solve_grid_panel_task` | `grid_panel.py` | Dynamic | +2 (panel subdivision con XOR/AND/OR) |
| `solve_repeating_tile_compression` | `tiling_compression.py` | Dynamic | Pendiente validación |
| `solve_repeating_tile_expansion` | `tiling_compression.py` | Dynamic | Pendiente validación |
| 3 primitivas DSL nuevas | `dsl/primitives.py` | DSL | Registradas, sin impacto medible aún |

### 3.3 Pipeline LLM offline (NUEVO)

Se construyó desde cero un sistema completo de generación de solvers usando GPT-4o:

| Componente | Archivo | Estado |
|---|---|---|
| Prompt engineering | `src/llm/prompts.py` | Funcional (prompt simple) |
| Validador sandbox | `src/llm/validator.py` | Funcional (syntax + runtime + cross-validation) |
| Generador con reflection loop | `src/scripts/generate_llm_solvers.py` | Funcional v2.1 |
| Auto-loader de solvers | `src/solvers/llm_generated/__init__.py` | Funcional |
| Rate limit backoff | Integrado en generador | Funcional |

**Resultados del generador LLM:**

| Ejecución | Tasks | Retries | Resueltas | Tasa |
|---|---|---|---|---|
| Run 1 (prompt simple, sin loop) | 100 | 1 | 0 | 0% |
| Run 2 (prompt simple, con loop) | 10 | 4 | 1 | 10% |
| Run 3 (prompt simple, con loop) | 30 | 8 | 2 | 6.7% |
| Run 4 (prompt visual, validador estricto) | 20 | 5 | 0 | 0% |
| Run 5 (prompt simple restaurado, validador balanceado) | 20 | 5 | 1 | 5% |

**Conclusión LLM:** El prompt simple con loop de retroalimentación y 4-8 reintentos logra ~5-10% de éxito. El prompt visual empeoró los resultados. El validador necesita un equilibrio entre ser estricto (para no guardar basura) e informativo (para darle señales útiles al modelo).

---

## 4. DIAGNÓSTICO HONESTO

### 4.1 Distribución actual de resultados

```
TIPO                         TASKS    %       NOTAS
─────────────────────────────────────────────────────────
fallback_crop_content         331   33.1%     Sin solver → recorta
fallback_identity_shape       289   28.9%     Sin solver → identidad
fallback_frame_interior        97    9.7%     Sin solver → frame
fallback_identity_pattern      91    9.1%     Sin solver → patrón
dynamic                        57    5.7%     Solver dinámico encontró algo
fallback_mask_crop             34    3.4%     Sin solver → mask
dsl                            25    2.5%     DSL sintetizó programa
static_partial                 24    2.4%     Solver estático parcial
fallback_identity_expansion    21    2.1%     Sin solver → expansión
fallback_scale_2x              12    1.2%     Sin solver → escala
static                          6    0.6%     Solver estático exacto
otros fallbacks                13    1.3%     Varios
─────────────────────────────────────────────────────────
TOTAL FALLBACK               887   88.7%     ← PROBLEMA PRINCIPAL
TOTAL REAL                   113   11.3%
CORRECTAS                     49    4.55%    ← SCORE FINAL
```

### 4.2 Familias detectadas vs. cubiertas

| Familia | Tasks detectadas | Solver disponible | Gap |
|---|---|---|---|
| object_relation | 683 (68.3%) | Parcial (object_engine deshabilitado) | ALTO |
| mask | 629 (62.9%) | 1 solver (mask_rule_task) | ALTO |
| outlier | 599 (59.9%) | 1 solver (pixel_outlier_task) | ALTO |
| compression | 587 (58.7%) | 1 solver nuevo (tiling_compression) | ALTO |
| pattern | 586 (58.6%) | Varios (overlay, connect, swap) | MEDIO |
| frame | 573 (57.3%) | 2 solvers (frame_rules) | MEDIO |
| dsl | 463 (46.3%) | 3 solvers DSL (25 wins) | MEDIO |
| shape_preserving | 357 (35.7%) | Indirecto | ALTO |
| color_contextual | 323 (32.3%) | 6 solvers (Fase 13) | MEDIO |
| projection | 278 (27.8%) | 1 solver (line_projection) | ALTO |
| extraction | 234 (23.4%) | Parcial | MEDIO |
| expansion | 83 (8.3%) | 1 solver nuevo (tiling_expansion) | BAJO |
| scale | 77 (7.7%) | 2 solvers (scale_dynamic, downscale) | BAJO |

### 4.3 Techo del sistema simbólico puro

Basado en la experiencia de esta fase y la literatura de ARC:

| Enfoque | Techo estimado | Referencia |
|---|---|---|
| Solvers manuales puros | 8-12% | Nuestros datos |
| Solvers manuales + DSL potente | 15-25% | Papers ARC 2023 |
| LLM zero-shot (1 intento) | 0-3% | Nuestro Run 1 |
| LLM con reflection loop (5 intentos) | 5-10% | Nuestros Runs 2-5 |
| LLM con reflection + sampling masivo | 20-40% | Ryan Greenblatt 2024 |
| LLM + search + self-correction (estado del arte) | 50-75% | ARC Prize 2024 winners |

---

## 5. TAREAS PENDIENTES PARA EL NUEVO INGENIERO

### PRIORIDAD 1: Escalar la generación LLM sin gastar dinero

**Problema:** GPT-4o cuesta $5-15 USD por cada 100 tareas con reintentos. Para 1000 tareas con 8 reintentos = ~$80-120 USD.

**Solución propuesta: Usar modelos gratuitos en Kaggle.**

Kaggle ofrece acceso gratuito a modelos LLM a través de sus notebooks con GPU:

| Modelo disponible en Kaggle | Cómo acceder | Calidad estimada para ARC |
|---|---|---|
| Gemma 2 27B | `kaggle models google/gemma-2` | Media-Alta |
| Llama 3.1 8B | `kaggle models meta-llama/llama-3.1` | Media |
| Mistral 7B | `kaggle models mistralai/mistral` | Media |
| Phi-3 Medium | `kaggle models microsoft/phi-3` | Media |

**Implementación sugerida:**
1. Crear un notebook de Kaggle con GPU T4 o P100.
2. Cargar el modelo localmente (sin API, sin costo).
3. Adaptar `generate_llm_solvers.py` para usar `transformers` en lugar de `openai`.
4. Generar los 1000 solvers dentro del notebook.
5. Descargar los archivos `.py` generados y ponerlos en `src/solvers/llm_generated/`.

### PRIORIDAD 2: Rehabilitar `object_engine` con validación estricta

El solver `solve_object_mapping_by_color_task` fue deshabilitado porque generaba 43 falsos positivos contra solo 4 aciertos. Sin embargo, cubre la familia más grande del dataset (683 tasks = 68.3%).

**Tarea:** Abrir `src/solvers/object_engine.py`, ir a las estrategias relajadas (intentos 5-9 en la cascada) y exigir que la regla aprendida pase un mínimo de 3 ejemplos de train en lugar de 2. Luego re-habilitarlo en `solver_setup.py`.

### PRIORIDAD 3: Potenciar el DSL

El DSL actual resuelve 25 tasks. Las primitivas están en `src/dsl/primitives.py` (50+ funciones). El motor de búsqueda está en `src/dsl/search.py`.

**Primitivas que faltan y tienen alto impacto:**
- `extract_connected_component(grid, color)` → flood fill por componente
- `count_colors(grid)` → cuenta colores únicos
- `split_grid_by_separator(grid)` → divide por líneas separadoras
- `apply_per_object(grid, transform_fn)` → aplica transformación a cada objeto individualmente
- `sort_objects_by_size(grid)` → ordena objetos por tamaño

**Búsqueda que falta:**
- Bidireccional (empezar desde el output y buscar hacia atrás)
- Type-guided (filtrar combinaciones por tipos compatibles)
- Template-based (probar patrones comunes primero: crop→recolor, split→overlay, etc.)

### PRIORIDAD 4: Mejorar el prompt del LLM

El prompt actual es genérico. Los equipos ganadores usan prompts especializados por familia de tarea:

| Familia | Prompt especializado |
|---|---|
| Grid subdivision | "La imagen está dividida en paneles por líneas de color X..." |
| Object manipulation | "Hay N objetos de colores diferentes. Describe qué le pasa a cada uno..." |
| Pattern completion | "Hay un patrón que se repite. ¿Cuál es el azulejo base?" |
| Symmetry | "¿La imagen tiene simetría horizontal, vertical o rotacional?" |

**Tarea:** Crear un "meta-prompt" que primero clasifique la tarea (usando `task_profile.py`) y luego seleccione el prompt especializado adecuado.

### PRIORIDAD 5: Sampling múltiple (Importance Sampling)

En lugar de generar 1 código por intento, generar 3-5 códigos diferentes con `temperature=0.7` y quedarse con el que pase la validación. Esto multiplica la probabilidad de éxito sin cambiar nada del prompt.

**Implementación:** Modificar `call_llm()` en `generate_llm_solvers.py` para hacer N llamadas paralelas con temperaturas variadas (0.1, 0.3, 0.5, 0.7) y validar cada una.

---

## 6. CONFIGURACIÓN ACTUAL DEL SISTEMA

### 6.1 run_config.py (función activa: `make_local_research_config`)

```python
mode="local_research"
max_seconds_per_task=15.0
max_seconds_per_task_deep=20.0    # (ajustado manualmente, verificar)
max_static=20
max_dynamic=45
max_compositions=15
use_routing=True
enable_deep_search=True
enable_solver_stats=True
enable_regression_guard=True
```

### 6.2 solver_setup.py (estado de solvers)

```
HABILITADOS:
- 41 static solvers (12 base + 2 LLM static + 27 de módulos)
- 48 dynamic solvers (incluyendo grid_panel, DSL, contextual_color)

DESHABILITADOS:
- solve_object_mapping_by_color_task (object_engine) → comentado por falsos positivos
- solve_identity (identity.py) → nombre de función incorrecto

NUEVOS SIN VERIFICAR:
- solve_repeating_tile_compression → archivo creado pero no validado
- solve_repeating_tile_expansion → archivo creado pero no validado
```

### 6.3 Cómo correr el benchmark

```bash
cd /home/jared/Documents/arc_andes_reasoner
source venv/bin/activate
python3 test_local.py
# Output: submission_fase12.json + score + traces
```

### 6.4 Cómo generar solvers con LLM

```bash
export OPENAI_API_KEY="tu-clave"
export ARC_LLM_MAX_TASKS=100
export ARC_LLM_MAX_RETRIES=5
export ARC_LLM_SLEEP=2.0
python3 src/scripts/generate_llm_solvers.py
```

### 6.5 Cómo subir a Kaggle

```bash
kaggle competitions submit -c arc-prize-2025 \
  -f submission_fase12.json \
  -m "descripcion del cambio"
```

---

## 7. ARCHIVOS CLAVE PARA MODIFICAR

| Para... | Editar... |
|---|---|
| Agregar un solver nuevo | `src/solvers/nuevo.py` + `src/solver_setup.py` |
| Cambiar qué solvers corren | `src/solver_setup.py` |
| Cambiar scheduling/límites | `src/run_config.py` |
| Cambiar routing | `src/family_router.py` |
| Cambiar ranking | `src/ensemble/runner.py` |
| Cambiar DSL | `src/dsl/search.py` + `src/dsl/primitives.py` |
| Mejorar prompt LLM | `src/llm/prompts.py` |
| Mejorar validación LLM | `src/llm/validator.py` |
| Cambiar generador LLM | `src/scripts/generate_llm_solvers.py` |

---

## 8. ESTIMACIONES REALISTAS DE SCORE

| Escenario | Score estimado | Esfuerzo |
|---|---|---|
| Estado actual sin cambios | 49/1076 (4.55%) | 0 |
| + Rehabilitar object_engine mejorado | 55-60/1076 (5.1-5.6%) | 2-3 días |
| + DSL con 10 primitivas nuevas | 70-85/1076 (6.5-7.9%) | 1 semana |
| + 1000 tasks generadas con LLM (5% éxito) | 100-120/1076 (9.3-11.1%) | 1 semana + $100 USD |
| + 1000 tasks con LLM mejorado (15% éxito) | 180-220/1076 (16.7-20.4%) | 2 semanas |
| + LLM gratuito en Kaggle + sampling masivo | 250-350/1076 (23-32%) | 3-4 semanas |
| + Multi-model ensemble + search | 400-500/1076 (37-46%) | 6-8 semanas |
| Estado del arte (ARC Prize 2024 winner) | 550-750/1076 (51-70%) | Meses de investigación |

---

## 9. RECOMENDACIONES FINALES

1. **No subestimar el sistema simbólico.** Los 48 puntos base son sólidos y gratuitos. Cada solver manual bien hecho vale su peso en oro porque funciona en el 100% de las ejecuciones sin depender de APIs externas.

2. **No sobreestimar el LLM.** GPT-4o no es mágico para ARC. La tasa de éxito zero-shot es ~0%. Con retroalimentación sube a ~5-10%. Los equipos que llegan al 70% hacen miles de llamadas por tarea con sampling masivo (caro y lento).

3. **El camino más eficiente** es combinar: (a) DSL potente para tareas con reglas simples, (b) solvers manuales para familias bien definidas, y (c) LLM para las tareas que ningún solver cubre. Los tres sistemas se complementan.

4. **Migrar a modelos gratuitos de Kaggle** es la decisión económica correcta. Gemma 2 27B y Llama 3.1 son suficientemente capaces para generar código Python, y al correr localmente en GPU de Kaggle no cuestan nada.

5. **El validador es tu mejor amigo.** Nunca relajes la validación para "subir el número". Un solver que pasa validación pero da respuestas incorrectas es peor que no tener solver, porque ocupa el slot de un solver que sí podría funcionar.

---

*Fin del informe. ANDES REASONER está listo para su siguiente fase de desarrollo.*