# INFORME TÉCNICO COMPARATIVO  
## ANDES REASONER — Evolución Fase 6 → Fase 11

**Proyecto:** ANDES REASONER  
**Competencia:** ARC Prize 2026 — ARC-AGI-2  
**Autor:** Txilor Alvarez (Jared)  
**Fecha:** Marzo 2026  
**Versión analizada:** Fase 6 a Fase 11 ajustada

---

## 1. Resumen ejecutivo

Este informe presenta una lectura comparativa formal de la evolución del sistema **ANDES REASONER** desde la **Fase 6** hasta la **Fase 11**, con foco en arquitectura, cobertura de tareas, eficiencia computacional y modelo de aprendizaje neuro-simbólico en tiempo de prueba.

Durante este ciclo, el sistema pasó de una arquitectura basada principalmente en un conjunto de transformaciones estáticas y dinámicas simples, hacia una arquitectura más madura de **síntesis de programas guiada por perfil**, incorporando:

- perfilado estructural de tareas,
- routing por familias de transformación,
- scheduler de candidatos,
- ranking de hipótesis,
- memoria empírica de solvers,
- nuevas familias de razonamiento visual.

El resultado central de esta evolución no es solo el crecimiento en accuracy, sino la mejora estructural del motor de búsqueda, culminando en una Fase 11 que logra **mantener prácticamente el score máximo histórico del proyecto con una reducción masiva del tiempo de ejecución**.

---

## 2. Contexto del problema

ARC-AGI-2 evalúa la capacidad de un sistema para **inferir reglas nuevas a partir de muy pocos ejemplos** y aplicarlas a entradas no vistas. Cada tarea contiene:

- 2 a 5 pares `train` de input→output,
- 1 o más grids `test` sin respuesta,
- grids de tamaño entre 1×1 y 30×30,
- celdas con colores enteros de 0 a 9.

La métrica exige coincidencia **pixel-perfect**.  
Cada salida de test permite dos intentos (`attempt_1`, `attempt_2`), y se cuenta como correcta si cualquiera de los dos coincide exactamente con la verdad de terreno.

Esto hace de ARC un benchmark particularmente exigente para cualquier enfoque basado únicamente en patrones superficiales o entrenamiento estadístico estándar.

---

## 3. Filosofía de diseño de ANDES REASONER

El proyecto adoptó desde sus primeras fases una filosofía de desarrollo explícita:

> **Solo agregar, nunca quitar**

Esto implicó que:
- cada nuevo solver se incorpora sin eliminar los anteriores,
- el score histórico se protege mediante crecimiento acumulativo,
- la arquitectura avanza por expansión y reorganización, no por reemplazo destructivo.

En términos metodológicos, el sistema sigue un enfoque de:

### **Neuro-Symbolic Test-Time Program Synthesis**
Es decir:
- no se entrena una red específica por tarea,
- en tiempo de prueba se generan hipótesis de programa,
- cada hipótesis se valida contra todos los ejemplos train,
- solo las hipótesis consistentes se aplican a test.

---

## 4. Estado base en Fase 6

### 4.1 Arquitectura en Fase 6
La Fase 6 consolidó una base funcional con:

- **16 solvers estáticos**
- **240 composiciones depth-2**
- **2 dinámicos + color_mapping**
- **~259 hipótesis totales**

### 4.2 Resultado en Fase 6
- **24 / 1076 correctas**
- **2.23% accuracy local**
- **37.5s de ejecución total**
- **0.038s/task**

### 4.3 Capacidades disponibles
La Fase 6 incluía ya un conjunto importante de primitivas:

- identity
- crop
- mirror H/V
- largest object
- tile 2×2 y 3×3
- rotaciones
- scale 2×
- color mapping
- fill enclosed
- gravity
- outlier
- diagonal fill

### 4.4 Lectura técnica
Fase 6 validó que:
1. la búsqueda por hipótesis en test-time era viable,
2. las composiciones depth-2 producían ganancia real,
3. los solvers dinámicos podían capturar regularidades no expresables por transforms simples.

Sin embargo, el sistema seguía siendo limitado en:
- discriminación entre tipos de tarea,
- razonamiento por familias,
- selección de estrategia,
- cobertura relacional centrada en objetos.

---

## 5. Evolución intermedia: Fases 7, 9 y 10

---

### 5.1 Fase 7 — Geometry + Scale + Subgrid

#### Cambios principales
- incorporación de geometría dinámica,
- downscale,
- extract subgrid,
- ampliación de transformaciones espaciales.

#### Resultado
- **28 / 1076**
- **2.60%**
- **43.5s**

#### Lectura
Fase 7 mejoró cobertura sin disparar aún el tiempo de ejecución.  
Fue una expansión útil, pero todavía dominada por lógica transformacional relativamente local.

---

### 5.2 Fase 9 — Object-Centric + Patterns

#### Cambios principales
- aumento importante de solvers estáticos,
- integración de familias object-centric,
- patrones visuales más elaborados,
- crecimiento de composiciones.

#### Resultado
- **35 / 1076**
- **3.25%**
- **120.4s**

#### Lectura
Fase 9 representó una mejora clara en cobertura.  
Sin embargo, también marcó el inicio visible del problema de combinatoria: el sistema resolvía más tareas, pero a un costo creciente.

---

### 5.3 Fase 10 — Routing + Frame + Contextual Color

#### Cambios principales
- `task_profile.py`
- routing por familias
- reglas de frame
- contextual color ampliado
- mayor número total de solvers y dinámicos

#### Resultado
- **39 / 1076**
- **3.62%**
- **386.6s**

#### Lectura
Fase 10 alcanzó el mejor accuracy local del proyecto hasta ese momento.  
Pero reveló una limitación crítica:

> la cobertura seguía subiendo, pero el costo computacional estaba creciendo demasiado rápido.

La arquitectura se volvía más capaz, pero menos escalable.

---

## 6. Motivo del salto arquitectónico hacia Fase 11

La motivación de Fase 11 fue explícita:

### Objetivo
**Conservar o aproximar la cobertura de Fase 10, pero con un costo computacional mucho menor.**

Esto no respondía solo a una necesidad de optimización local, sino a un problema estratégico:

- Kaggle impone un máximo de 12 horas,
- el sistema todavía debía crecer en familias de solver,
- una arquitectura con 386s por benchmark completo limitaba seriamente el espacio de expansión futura.

Por tanto, Fase 11 se planteó como una transición desde una búsqueda parcialmente exhaustiva hacia una **búsqueda guiada por estructura**.

---

## 7. Componentes nuevos de Fase 11

Fase 11 introdujo una capa adicional de metarazonamiento sobre el propio proceso de búsqueda.

### 7.1 `task_profile.py`
Extrae señales de la tarea:
- same shape
- output smaller/larger
- palette shift
- frame
- cambios de componentes
- densidad
- bbox
- repetición
- outliers
- subfamilias candidatas

### 7.2 `solver_registry.py`
Centraliza metadata por solver:
- familia
- subfamilia
- tipo
- costo
- preservación de shape
- capacidad composicional

### 7.3 `family_router.py`
Convierte el perfil de tarea en **scores de prioridad por familia**, habilitando una atención selectiva más realista.

### 7.4 `candidate_scheduler.py`
Reduce la búsqueda ciega:
- selecciona estáticos más prometedores,
- prioriza dinámicos,
- poda composiciones improbables.

### 7.5 `hypothesis_ranker.py`
Ordena hipótesis válidas por:
- ajuste al perfil,
- simplicidad,
- costo,
- diversidad,
- historial.

### 7.6 `solver_stats.py`
Agrega memoria empírica ligera:
- tasa de uso,
- tasa de validación,
- tasa de victoria,
- afinidad por familia.

---

## 8. Nuevas familias de solver introducidas en Fase 11

Se añadieron seis nuevas familias funcionales:

### 8.1 `inside_outside`
- identificación de regiones encerradas
- recolor o fill dentro/fuera de contornos

### 8.2 `connect_points`
- conexión de puntos alineados
- líneas horizontales, verticales o diagonales

### 8.3 `denoise`
- detección y corrección de singleton noise
- pixel outlier por contexto vecinal

### 8.4 `line_projection`
- proyección por filas y columnas
- intersección de activaciones estructurales

### 8.5 `object_select_plus`
- selección por criterios:
  - smallest
  - topmost
  - unique color
  - leftmost/rightmost
  - etc.

### 8.6 `minimal_tile`
- extracción de patrón mínimo repetitivo
- razonamiento básico sobre repetición estructural

Estas familias expanden la cobertura hacia problemas más estructurales y menos dependientes de transforms globales simples.

---

## 9. Resultados cuantitativos comparados

| Fase | Correctas | Accuracy | Tiempo total | Tiempo/task | Observación |
|------|-----------|----------|--------------|-------------|-------------|
| Fase 6 | 24/1076 | 2.23% | 37.5s | 0.038s | Base constructiva funcional |
| Fase 7 | 28/1076 | 2.60% | 43.5s | 0.044s | Geometry y expansión moderada |
| Fase 9 | 35/1076 | 3.25% | 120.4s | 0.120s | Object-centric + patterns |
| Fase 10 | 39/1076 | 3.62% | 386.6s | 0.387s | Máximo score histórico, costo alto |
| Fase 11 inicial | 27/1076 | 2.51% | 21.8s | 0.022s | Poda excesiva, recall insuficiente |
| Fase 11 ajustada | 38/1076 | 3.53% | 46.3s | 0.046s | Casi mismo score con gran mejora de eficiencia |

---

## 10. Hallazgo arquitectónico principal

El hallazgo más importante de este ciclo no es meramente el incremento de score desde Fase 6 hasta Fase 11.

El hallazgo principal es el siguiente:

> **Fase 11 ajustada conserva prácticamente toda la cobertura de Fase 10, mientras reduce el tiempo de ejecución de 386.6s a 46.3s.**

Eso implica:

- pérdida mínima de cobertura:
  - **39 → 38 tareas**
- mejora extrema en costo computacional:
  - **386.6s → 46.3s**
  - aproximadamente **8.35× más rápido**

### Interpretación técnica
Esto demuestra que la incorporación de:
- profiling,
- routing,
- scheduling,
- ranking,
- memoria ligera,

no fue solo una reorganización de código, sino una **mejora estructural real del motor de búsqueda**.

---

## 11. Lectura del aprendizaje del sistema

ANDES REASONER no aprende mediante gradient descent clásico ni ajuste paramétrico task-specific.  
Su aprendizaje ocurre de manera **arquitectónica y operacional**, en varios niveles.

### 11.1 Memoria semántica
Representada por la biblioteca de solvers:
- transforms geométricos,
- reglas de color,
- selección de objetos,
- frame logic,
- proyección,
- denoise,
- patterns.

### 11.2 Atención selectiva
Representada por:
- `task_profile.py`
- `family_router.py`

El sistema aprende a asignar prioridad a familias plausibles.

### 11.3 Control de búsqueda
Representado por:
- `candidate_scheduler.py`

El sistema aprende a no explorar todo el espacio de manera uniforme.

### 11.4 Metaselección
Representada por:
- `hypothesis_ranker.py`

El sistema aprende a elegir hipótesis plausibles, no solo hipótesis válidas.

### 11.5 Memoria de experiencia
Representada por:
- `solver_stats.py`

El sistema acumula evidencia sobre qué solvers funcionan mejor y en qué contextos.

---

## 12. Dificultades aún abiertas

A pesar del progreso, el sistema sigue teniendo limitaciones claras:

### 12.1 Correspondencia entre objetos
Falta una capa más fuerte para relacionar objetos entre input y output.

### 12.2 Razonamiento relacional profundo
Muchas tareas ARC no se resuelven con selección o transformación aislada, sino con relaciones entre múltiples entidades.

### 12.3 Composición tipada
La composición actual aún es relativamente superficial.  
Una mini DSL tipada podría mejorar mucho la generalización.

### 12.4 Scoring de generalización
El ranking actual ya no es trivial, pero todavía no implementa criterios más finos tipo MDL o robustez estructural avanzada.

### 12.5 Redundancia de biblioteca
El crecimiento aditivo introduce riesgo de:
- duplicidad conceptual,
- familias solapadas,
- ruido en el espacio de búsqueda.

---

## 13. Valor de investigación del proyecto

Aunque el accuracy actual aún está lejos de la frontera ganadora final, el proyecto tiene valor técnico y científico por varias razones.

### 13.1 Aporte arquitectónico
La transición desde búsqueda amplia a búsqueda guiada por perfil es una contribución clara al diseño de sistemas ARC-like.

### 13.2 Reproducibilidad
El sistema ya cuenta con:
- repositorio estructurado,
- tooling de evaluación,
- análisis de errores,
- continuidad por fases.

### 13.3 Progreso cuantitativo verificable
La evolución no es solo anecdótica:
- más cobertura que fases previas,
- mejor organización de búsqueda,
- enorme mejora de eficiencia.

### 13.4 Potencial para writeup competitivo
Más allá del score, el proyecto ya puede defender varias dimensiones relevantes para la competencia:
- **Progress**
- **Theory**
- **Completeness**
- **Universality** (parcialmente)
- **Novelty** (dependiendo del marco comparativo final)

---

## 14. Riesgos de competitividad

Los principales riesgos actuales no parecen ser de descalificación formal, sino de competitividad relativa.

### Riesgos
1. accuracy aún insuficiente para zona alta de leaderboard;
2. cobertura relacional todavía limitada;
3. riesgo de crecimiento del sistema por acumulación de heurísticas;
4. posible techo de rendimiento sin una capa más formal de abstracción;
5. dificultad de traducir solvers locales en una teoría más general de razonamiento.

---

## 15. Recomendaciones para la siguiente fase

### Prioridad alta
- crear guardas de regresión para no perder tareas resueltas;
- comparar exactamente Fase 10 vs Fase 11 por task_id;
- medir cobertura por familia de tarea;
- reforzar object correspondence;
- reducir duplicidad entre solvers conceptualmente equivalentes.

### Prioridad media
- introducir una mini DSL tipada;
- mejorar scoring de hipótesis con simplicidad estructural;
- expandir `solver_stats` con afinidad por subfamilia.

### Prioridad estratégica
- construir desde ahora documentación de writeup:
  - decisiones de arquitectura,
  - resultados por fase,
  - análisis de fallos,
  - hipótesis teóricas,
  - justificación del enfoque.

---

## 16. Conclusión general

La evolución de ANDES REASONER desde Fase 6 hasta Fase 11 muestra una transición clara desde un ensemble funcional de transforms y heurísticas hacia una **arquitectura neuro-simbólica guiada por perfil**.

Entre los resultados más relevantes se destacan:

- crecimiento sostenido en cobertura:
  - **24 → 38 tareas resueltas**
- expansión de familias de razonamiento visual,
- introducción de componentes de metacontrol,
- y, sobre todo, una mejora drástica en eficiencia.

La comparación entre Fase 10 y Fase 11 ajustada es especialmente significativa:

> **Fase 11 mantiene prácticamente el máximo score histórico del proyecto con una reducción de tiempo superior a 8×.**

Esto valida la dirección actual del proyecto como una línea seria de investigación en ARC-AGI-2.  
Aunque aún no se trata de un sistema ganador por accuracy, sí constituye una base sólida, modular, reproducible y defendible para fases posteriores.

---

## 17. Estado actual resumido

**Fase estable actual:** Fase 11 ajustada  
**Score local:** 38 / 1076 = 3.53%  
**Tiempo total:** 46.3s  
**Tiempo por tarea:** 0.046s  
**Fortaleza principal:** búsqueda guiada eficiente  
**Debilidad principal:** razonamiento relacional y abstracción profunda  
**Próximo objetivo razonable:** 4.5–5.0% manteniendo runtime controlado

---