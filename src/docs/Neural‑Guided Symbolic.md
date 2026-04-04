🧠 VISIÓN: Neural‑Guided Symbolic ANDES
Arquitectura objetivo:

text
                ┌────────────────────────┐
                │   Advanced Profiler    │
                └─────────────┬──────────┘
                              ↓
                ┌────────────────────────┐
                │  Neural Router (light) │
                └─────────────┬──────────┘
                              ↓
          ┌──────────────────────────────────┐
          │   Symbolic Program Synthesizer   │
          │  (DSL + compositional search)    │
          └─────────────┬────────────────────┘
                        ↓
          ┌──────────────────────────────────┐
          │ Neural Hypothesis Scorer (small) │
          └─────────────┬────────────────────┘
                        ↓
                 Final prediction
🔵 Principio Fundamental
La red neuronal nunca genera la solución.

Solo responde preguntas como:

¿Qué familia de transformaciones explorar primero?
¿Qué hipótesis parece más plausible estructuralmente?
¿Cuál programa parcial tiene mejor generalización?
Eso evita:

Overfitting
Memorización
Violación del espíritu ARC
🧱 ROADMAP REAL HACIA 85%
FASE A — Base sólida (15–25%)
Ya la estamos haciendo:

✅ DSL parcial
✅ Mejor routing
✅ Profiling unificado

Meta: 20%+

No necesitamos neural aún.

FASE B — Learned Routing (25–45%)
Aquí entra la primera parte neural.

🎯 Objetivo:
Predecir distribución sobre solver families.

Entrada:
Vector numérico del task_profile.

Salida:
Probabilidad para:

geometry
object_relation
mask
projection
dsl
pattern
color_contextual
etc.
Modelo:
Pequeño MLP (2 capas).
Nada gigante.
100–300 parámetros.

Entrenamiento:
Sobre train set público.
Label = solver que realmente resolvió la tarea.

Eso es completamente legal.

Esto mejora orden de exploración.
Reduce search inútil.
Aumenta profundidad efectiva.

Impacto estimado:
+10–15%.

FASE C — Neural Hypothesis Selector (45–65%)
Aquí se vuelve interesante.

Cuando tienes múltiples programas parciales:

Actualmente eliges por:

train_score
cost
heuristic scoring
Pero ARC requiere generalización.

Necesitas red que estime:

¿Este programa generaliza más allá del train?

Entrada para la red:

train_score
diferencia shape input→output
cambio número de componentes
número pasos del programa
estadísticas estructurales
Salida:
"generalization likelihood"

Eso reduce:

soluciones overfitted a train
programas espurios
Impacto:
+10–15%.

FASE D — Structural Embedding Space (65–80%)
Aquí construimos:

Embedding estructural del grid.

No CNN gigante.
Algo ligero:

Histogramas de color
Component sizes
Symmetry flags
Density metrics
Repetition scores
Pasados por pequeña red.

Eso permite:

comparar tasks
buscar similares
reutilizar programas previos
Aquí nace el verdadero meta-learning.

FASE E — Case Memory + Program Transfer (80–85%)
Guardar:

text
(task_embedding, best_program_structure)
Cuando llega tarea nueva:

Buscar embeddings cercanos
Inicializar búsqueda con esos programas
Eso reduce profundidad necesaria.
Aumenta capacidad de generalización composicional.

Eso es arquitectura cercana a razonamiento humano.

🔬 Lo que NO haremos
❌ Entrenar modelo para predecir grid output directamente
❌ Usar transformer gigante
❌ Convertir esto en visión pura

Eso no escala a 85% en ARC.

🧠 Prioridad inmediata
Antes de entrar en neural:

Tenemos que:

✅ Consolidar DSL parcial
✅ Medir distribución de parciales
✅ Medir por familia qué está funcionando

Porque:

Neural guidance sin base simbólica fuerte = basura elegante.

🎯 Decisión estratégica inmediata
Vamos a dividir en 3 capas claras:

Capa 1 (actual)
Symbolic core

Capa 2 (próxima)
Learned router

Capa 3 (después)
Neural hypothesis scorer

