

# INFORME TÉCNICO: ANDES REASONER
## Estado actual, diagnóstico y roadmap hacia 80%+

---

## 1. RESUMEN EJECUTIVO

| Métrica | Valor actual |
|---|---|
| **Score local** | 47/1076 = **4.37%** |
| **Tasks procesadas** | 1000/1000 (0 errores) |
| **Soluciones reales (no fallback)** | 110/1000 (11%) |
| **Fallbacks** | 890/1000 (89%) |
| **Precisión de soluciones reales** | 47/110 = **42.7%** |
| **Tiempo total** | ~104 min (~6.25s/task) |
| **Solvers disponibles** | 42 estáticos + 46 dinámicos = 88 total |
| **Competencia permite** | 12 horas (~43s/task disponibles) |

**Conclusión:** El sistema corre correctamente end-to-end, pero el 89% de las tasks caen a fallback (respuestas genéricas que casi nunca aciertan), y de las 110 que sí intentan resolver, solo 47 son correctas.

---

## 2. ARQUITECTURA DEL SISTEMA

### 2.1 Estructura del repositorio

```
arc_andes_reasoner/
├── test_local.py              ← Entry point principal (runner)
├── submission_fase12.json     ← Última submission generada
├── data/
│   ├── train/                 ← 1000 tasks training (challenges + solutions)
│   ├── evaluation/            ← Evaluation set
│   └── public_test/           ← Test set (sin solutions)
├── artifacts/
│   └── solver_stats.json      ← Historial de rendimiento de solvers
├── src/
│   ├── ensemble/
│   │   ├── __init__.py        ← solve_task() — orquestador principal
│   │   ├── runner.py          ← Pipeline tiered con scheduling
│   │   └── ranker.py          ← Ranking de hipótesis
│   ├── solvers/               ← 16 módulos de solvers (~88 funciones)
│   │   ├── object_engine.py   ← Solver estrella (829 líneas)
│   │   ├── dsl_solver.py      ← DSL program synthesis
│   │   ├── patterns.py        ← Overlay, connect, swap, repeat
│   │   ├── contextual_color.py← Recolor por contexto
│   │   ├── geometry.py        ← Rotate, scale, transpose
│   │   ├── construction.py    ← Fill, gravity, outlier
│   │   └── ... (11 más)
│   ├── dsl/
│   │   ├── search.py          ← DSL search engine
│   │   ├── primitives.py      ← Operaciones DSL
│   │   └── evaluator.py       ← Evaluador de programas DSL
│   ├── candidate_scheduler.py ← Selección/priorización de solvers por task
│   ├── family_router.py       ← Clasifica task → familias relevantes
│   ├── solver_priority.py     ← Ordena solvers por señales múltiples
│   ├── solver_registry.py     ← Metadata por solver
│   ├── solver_setup.py        ← Carga centralizada de solvers
│   ├── solver_stats.py        ← Historial empírico
│   ├── task_profile.py        ← Feature extraction por task
│   ├── meta_classifier.py     ← Clasificador de familias por signature
│   ├── object_correspondence.py ← Solvers objeto-a-objeto
│   ├── regression_guard.py    ← Protección contra regresiones
│   ├── scorers.py             ← Scoring local
│   ├── task_trace.py          ← Trace logging por task
│   ├── run_config.py          ← Configuración (local/kaggle)
│   └── io.py                  ← I/O utilities
└── venv/                      ← Python 3.12 virtual environment
```

### 2.2 Flujo de ejecución

```
test_local.py
    │
    ├─ build_solver_bundle()     → carga 88 solvers
    ├─ load_challenges()         → 1000 tasks
    │
    └─ POR CADA TASK:
        │
        ├─ task_profile()        → extrae features (colores, shapes, etc.)
        ├─ family_router()       → clasifica en familias probables
        ├─ candidate_scheduler() → selecciona y ordena solvers
        │
        ├─ TIER 1: DSL search
        │   └─ solve_dsl_aggressive() → program synthesis
        │
        ├─ TIER 2: Static solvers (max 20)
        │   └─ valida contra train → si pasa, genera test prediction
        │
        ├─ TIER 3: Dynamic solvers (max 30)
        │   └─ cada solver recibe task completa, valida internamente
        │
        ├─ TIER 4: Graph/specialist solvers
        │
        ├─ RANKING: selecciona mejor hipótesis
        │   └─ attempt_1 = best, attempt_2 = second best
        │
        └─ FALLBACK: si nada funciona
            └─ heurística (crop, identity, scale, etc.)
```

### 2.3 Conexiones externas

| Componente | Estado |
|---|---|
| **Kaggle CLI** | ✅ v2.0.0 instalado |
| **Kaggle credentials** | ✅ `~/.kaggle/kaggle.json` configurado |
| **Submission format** | ✅ JSON válido, 0 malformed |
| **Dataset local** | ✅ train + evaluation + test |
| **LLM online** | ❌ Deshabilitado (no permitido en submission) |
| **GPU** | ❌ No se usa (pure CPU symbolic) |

---

## 3. DIAGNÓSTICO DETALLADO

### 3.1 Distribución de resultados

```
TIPO                    TASKS    %      SIGNIFICADO
────────────────────────────────────────────────────────────
fallback_crop_content    331   33.1%    No encontró solver → crop
fallback_identity_shape  292   29.2%    No encontró solver → identidad
fallback_frame_interior   97    9.7%    No encontró solver → frame
fallback_identity_pattern 91    9.1%    No encontró solver → patrón
fallback_mask_crop        34    3.4%    No encontró solver → mask
(otros fallbacks)         45    4.5%    Varias heurísticas
────────────────────────────────────────────────────────────
TOTAL FALLBACKS          890   89.0%    ← PROBLEMA PRINCIPAL
────────────────────────────────────────────────────────────
dynamic                   54    5.4%    Solver dinámico encontró algo
dsl                       25    2.5%    DSL sintetizó programa
static_partial            24    2.4%    Solver estático parcial
static                     6    0.6%    Solver estático exacto
dsl_partial                1    0.1%    DSL parcial
────────────────────────────────────────────────────────────
TOTAL REAL               110   11.0%    Intentos reales
CORRECTOS DE ESOS         47    4.37%   ← SCORE FINAL
```

### 3.2 Solvers ganadores (47 correctas)

| Solver | Wins | Wrongs | Precisión |
|---|---|---|---|
| `solve_object_mapping_by_color_task` | 4* | 43 | ~9% |
| `solve_extract_dominant_color_mask` | 3 | 4 | ~43% |
| `solve_extract_frame_interior` | 3 | 1 | 75% |
| `solve_largest_object` | 1 | 3 | 25% |
| DSL (varios) | ~25 | ~1 | ~96% |
| Composiciones (crop→flip, etc.) | ~8 | 0 | 100% |
| Otros estáticos | ~3 | ~12 | ~20% |

*Nota: el conteo exacto de wins de object_mapping necesita recalcularse post-fix.

### 3.3 Problema #1: `solve_object_mapping_by_color_task`

Este solver genera **43 falsos positivos** (más que cualquier otro solver).

**Causa raíz:** Usa 9 estrategias en cascada, donde las más relajadas (color_only, size, bbox_dims, size_bucket) pueden coincidir por casualidad con 2 train examples. La validación es exacta contra train, pero **overfitea** — la regla aprendida no generaliza a test.

**Fix aplicado:** Se requiere mínimo 3 train examples para estrategias relajadas (intentos 5-9). **Resultado:** score se mantuvo en 47 (no bajó, pero tampoco subió aún — el fix evita regresiones futuras).

### 3.4 Problema #2: 890 tasks sin solver

El profiler clasifica las tasks así:

```
object_relation    683 (68.3%)
mask               629 (62.9%)
outlier            599 (59.9%)
compression        587 (58.7%)
pattern            586 (58.6%)
frame              573 (57.3%)
```

Pero **ningún solver cubre la mayoría de estas familias correctamente**. La mayoría de las 890 tasks de fallback pertenecen a categorías que el sistema detecta pero no resuelve.

### 3.5 Problema #3: Tiempo subutilizado

- **Tiempo usado:** ~6.25s/task × 1000 = 104 min
- **Tiempo disponible en Kaggle:** 12 horas = 720 min
- **Margen libre:** ~616 min (85% del budget sin usar)
- **Implicación:** Podríamos hacer búsqueda mucho más profunda

---

## 4. ROADMAP HACIA 80%+

### Fase A: Correcciones inmediatas (4.37% → ~8-10%)
**Esfuerzo: 1-2 días**

| Acción | Impacto estimado |
|---|---|
| A1. Reducir falsos positivos de object_engine | +0-2% (más preciso) |
| A2. Aumentar `max_dynamic` de 30→45 | +1-2% (más solvers corren) |
| A3. Aumentar `max_seconds_per_task` de 6→15s | +1-2% (más búsqueda) |
| A4. Habilitar composiciones (compositions=0→15) | +1-3% (solver A→B) |
| A5. Implementar `executed_solvers` tracking en runner | Diagnóstico |

### Fase B: Nuevos solvers de alto impacto (8% → ~20%)
**Esfuerzo: 1-2 semanas**

| Solver nuevo | Familia target | Tasks estimadas |
|---|---|---|
| B1. Flood fill / connected components | outlier, mask | ~50-80 |
| B2. Pattern repetition detector | pattern, compression | ~40-60 |
| B3. Object counting → output mapping | object_relation | ~30-50 |
| B4. Grid subdivision (split→transform→merge) | frame, pattern | ~40-60 |
| B5. Color histogram rules | color_contextual | ~20-40 |
| B6. Conditional recolor (if neighbor=X then Y) | mask, outlier | ~30-50 |
| B7. Shape completion (symmetry-based) | shape_preserving | ~20-30 |

### Fase C: DSL engine potente (20% → ~40%)
**Esfuerzo: 2-3 semanas**

| Acción | Impacto |
|---|---|
| C1. Expandir primitivas DSL (actualmente limitadas) | +5-10% |
| C2. Búsqueda bidireccional (output→input también) | +3-5% |
| C3. Type-guided search (reducir espacio de búsqueda) | +2-4% |
| C4. DSL con objetos (no solo pixels) | +5-8% |
| C5. Programa synthesis con templates comunes | +3-5% |

### Fase D: Meta-learning y búsqueda inteligente (40% → ~60%)
**Esfuerzo: 3-4 semanas**

| Acción | Impacto |
|---|---|
| D1. Neural router real (no heurístico) | +3-5% |
| D2. Task embedding → solver retrieval | +3-5% |
| D3. Iterative refinement (solver output → re-solve) | +2-4% |
| D4. Ensemble voting (múltiples solvers → majority) | +2-3% |
| D5. Augmented search con time budget allocation | +3-5% |

### Fase E: Técnicas avanzadas (60% → 80%+)
**Esfuerzo: 4-8 semanas**

| Acción | Impacto |
|---|---|
| E1. LLM-generated solvers offline (pre-submission) | +5-10% |
| E2. Abstract reasoning primitives (topology, grouping) | +3-5% |
| E3. Multi-step program synthesis | +3-5% |
| E4. Self-play / curriculum learning on solved tasks | +2-3% |
| E5. Symbolic regression on grid transformations | +2-4% |

---

## 5. PRIORIDADES INMEDIATAS (esta semana)

### Prioridad 1: Error analysis profundo
```bash
# Ya funcional — 1000 traces completas
# Necesitamos: clasificar las 890 fallback tasks por tipo
```

### Prioridad 2: Quick wins de configuración
```python
# En run_config.py → make_local_research_config():
max_dynamic=45,          # era 30
max_compositions=15,     # era 0
max_seconds_per_task=15.0,  # era ~6
```

### Prioridad 3: Nuevo solver — grid subdivision
El patrón más común en ARC que no cubrimos:
- input = grid NxM con separadores
- output = transformación de cada panel

### Prioridad 4: Mejorar DSL
El DSL actual resuelve 25 tasks. Un DSL con más primitivas podría triplicar eso.

---

## 6. CÓMO CORRER EL PROYECTO

### Setup
```bash
cd /home/jared/Documents/arc_andes_reasoner
source venv/bin/activate
pip install -r requirements.txt
```

### Correr benchmark local
```bash
python3 test_local.py
# Output: submission_fase12.json + score + traces
```

### Ver score
```bash
# Se imprime automáticamente al final:
# 🏆 SCORE LOCAL ANDES REASONER: XX/1076 correctas (X.XX%)
```

### Subir a Kaggle
```bash
kaggle competitions submit -c arc-prize-2025 \
  -f submission_fase12.json \
  -m "fase 14 - description"
```

### Analizar traces
```bash
python3 -c "
import json
from collections import Counter
# ... (scripts de análisis en este chat)
"
```

### Archivos clave para modificar
| Para... | Editar... |
|---|---|
| Agregar un solver nuevo | `src/solvers/nuevo.py` + `src/solver_setup.py` |
| Cambiar qué solvers corren | `src/solver_setup.py` |
| Cambiar scheduling/limits | `src/run_config.py` |
| Cambiar routing | `src/family_router.py` |
| Cambiar ranking | `src/ensemble/runner.py` |
| Cambiar DSL | `src/dsl/search.py` + `src/dsl/primitives.py` |

---

## 7. ESTADO GIT

```
Branch: master
Último commit: "Checkpoint: Stable architecture with profiling, DSL, 
               object graph (4.93% baseline)"
Tag: baseline-4.93-heuristic-ensemble

32 archivos modificados sin commit (cambios de Fase 13+)
2 archivos untracked (ensemble/synthesis/, grid_panel.py)
```

**Recomendación:** Hacer commit inmediato del estado actual antes de cambios mayores.

---

## 8. RESUMEN PARA EL NUEVO INGENIERO

> **ANDES REASONER** es un sistema simbólico para ARC-AGI-2 que intenta resolver 1076 grid puzzles mediante una biblioteca de 88 solvers especializados, orquestados por un pipeline de routing → scheduling → ranking.
>
> **Estado actual:** 4.37% (47/1076). El 89% de las tasks caen a fallback porque no hay solver que las cubra. El solver principal (`object_mapping`) tiene 42% de precisión.
>
> **Para llegar a 80%** necesitamos: (1) reducir falsos positivos, (2) agregar ~20-30 solvers nuevos cubriendo familias no resueltas, (3) un DSL mucho más potente, (4) meta-learning para búsqueda inteligente, y (5) técnicas avanzadas como LLM-generated solvers offline.
>
> **La prioridad inmediata** es: aumentar los límites de búsqueda (estamos usando solo 15% del tiempo disponible), agregar composiciones, y crear solvers para las familias más comunes que no cubrimos (grid subdivision, flood fill, pattern repetition).