# ANDES REASONER
## Neuro-Symbolic Test-Time Program Synthesis for ARC-AGI-2

**Author:** Tailor Alvarez tangarife (Jared)
**Competition:** ARC Prize 2026 — ARC-AGI-2  
**Repository:** ANDES REASONER  
**Status:** Active research system under iterative phase development

---

# 1. Abstract

ANDES REASONER is a neuro-symbolic reasoning system for ARC-AGI-2 built around the principle of **test-time program synthesis**. Rather than relying primarily on memorized statistical mappings, the system generates, validates, ranks, and executes candidate symbolic programs at inference time.

The core thesis of this work is that strong performance on ARC-like tasks requires a computational architecture closer to deliberate reasoning than pattern regression. In ARC, each task presents only a few examples, and success depends on inferring a novel transformation rule and applying it exactly to unseen inputs. This makes the benchmark especially suitable for systems that combine:

- symbolic transformation libraries,
- structural task profiling,
- family-based routing,
- guided hypothesis search,
- object-centric reasoning,
- lightweight empirical memory,
- and typed program composition.

ANDES REASONER evolved from a simple transform-based baseline into a modular guided-search architecture. A major milestone was the transition from partially exhaustive search to **profile-guided search**, which preserved nearly the best historical coverage while dramatically reducing runtime.

This writeup argues that the main contribution of the system is not only its current accuracy, but the architectural path it opens toward scalable ARC reasoning under strict runtime and offline constraints.

---

# 2. Problem Setting

ARC-AGI-2 evaluates the ability of an AI system to solve novel grid transformation tasks from a very small number of examples.

Each task provides:
- 2 to 5 training examples,
- 1 or more test inputs,
- integer-valued color grids,
- exact-match evaluation.

A submission is scored correct only if one of the two predicted outputs exactly matches the hidden ground truth for each test output.

This benchmark is difficult because:
1. tasks are highly diverse,
2. the number of examples is tiny,
3. exact output matching is required,
4. many tasks require relational, object-level, or compositional reasoning,
5. brute-force search grows combinatorially.

---

# 3. Design Philosophy

ANDES REASONER follows four design principles:

## 3.1 Additive growth
The system is developed under a “**only add, never remove**” principle:
- new solver families are added incrementally,
- prior capabilities are preserved whenever possible,
- regression guards track historical solved tasks.

This encourages cumulative capability growth and makes the research process auditable.

## 3.2 Test-time reasoning over task-specific training
The system does not depend on training a separate model per ARC task. Instead:
- candidate programs are proposed at inference time,
- hypotheses are validated against all train pairs,
- only consistent hypotheses are applied to test.

## 3.3 Guided search over blind enumeration
Raw composition spaces grow too quickly. Therefore, the system prioritizes:
- structural profiling,
- family routing,
- candidate scheduling,
- hypothesis ranking,
- empirical solver memory.

## 3.4 Exactness over approximate prediction
ARC rewards only exact answers. Therefore, symbolic transforms and object-level procedures remain central because they naturally support exact, interpretable execution.

---

# 4. Core Thesis

The central hypothesis behind ANDES REASONER is:

> ARC-like intelligence is better modeled as guided symbolic hypothesis generation and validation at test time than as direct input-output regression alone.

Humans often solve ARC tasks by:
1. inspecting structural regularities,
2. proposing possible rules,
3. mentally simulating them,
4. rejecting inconsistent hypotheses,
5. selecting the simplest rule that explains all examples.

ANDES REASONER attempts to formalize this loop computationally.

---

# 5. System Overview

The system consists of the following major layers:

## 5.1 Solver library
A growing library of static and dynamic solvers, including:
- geometric transforms,
- constructive transforms,
- color transforms,
- pattern solvers,
- object-centric solvers,
- frame rules,
- inside/outside reasoning,
- point connection,
- denoising,
- line projection,
- minimal tiling,
- mask operations,
- object correspondence,
- DSL-driven candidates.

## 5.2 Task profiling
`task_profile.py` extracts structural task signals such as:
- shape preservation or change,
- palette change,
- density shifts,
- object count changes,
- framing patterns,
- repetition,
- subgrid structure,
- outlier indicators.

These features guide search before expensive hypothesis generation begins.

## 5.3 Family routing
`family_router.py` maps task profile signals into solver family priorities. This turns a flat search space into a relevance-weighted search agenda.

## 5.4 Candidate scheduling
`candidate_scheduler.py` determines which solvers and compositions should be tried first, balancing:
- family likelihood,
- solver cost,
- shape constraints,
- compositional plausibility.

## 5.5 Hypothesis ranking
`hypothesis_ranker.py` ranks valid hypotheses using:
- profile alignment,
- structural simplicity,
- cost,
- family relevance,
- diversity,
- empirical success priors.

## 5.6 Solver statistics
`solver_stats.py` stores lightweight historical information about:
- invocation counts,
- validation rates,
- win rates,
- family affinity.

This provides a non-parametric memory layer without requiring large-scale gradient training.

---

# 6. Neuro-Symbolic Positioning

ANDES REASONER is neuro-symbolic in a broad architectural sense.

The **symbolic** components include:
- executable transformation programs,
- object extraction,
- masks,
- geometric rules,
- typed compositions,
- exact train-set validation.

The **neural-like** or heuristic-guidance components include:
- task profiling,
- family prioritization,
- learned solver preferences from historical stats,
- ranking mechanisms approximating plausibility judgments.

If local language models are used at all, they must remain strictly offline and serve only as optional guidance or code-generation support under competition constraints.

The main reasoning loop, however, remains symbolic and executable.

---

# 7. Evolution by Phases

## 7.1 Early baseline
Initial phases established a minimal symbolic search engine with:
- a small number of static transforms,
- shallow composition,
- a few dynamic heuristics.

These phases validated that test-time program synthesis was viable on ARC.

## 7.2 Expansion phase
Subsequent phases added:
- geometry,
- scaling,
- subgrid extraction,
- object-centric primitives,
- pattern solvers,
- contextual color logic.

Coverage improved, but runtime increased significantly.

## 7.3 Guided-search transition
A key turning point came with the introduction of:
- task profiling,
- family routing,
- candidate scheduling,
- hypothesis ranking,
- solver statistics.

This reduced blind search and preserved most historical coverage at a fraction of the runtime.

## 7.4 Current phase
The latest architecture extends guided search with:
- DSL-lite composition,
- correspondence reasoning,
- mask operations,
- broader dynamic solver support.

This phase aims to increase relational and compositional coverage while maintaining controlled runtime.

---

# 8. Main Architectural Contribution

The most important contribution of ANDES REASONER is the shift from broad heuristic accumulation toward **structured search control**.

This includes:
- converting tasks into structured profiles,
- routing search by transformation family,
- prioritizing solvers based on context,
- ranking hypotheses by plausibility and diversity,
- preserving exact symbolic execution.

This transition is crucial because ARC performance depends not only on solver inventory, but on the ability to search the right subspace under tight computational budgets.

---

# 9. Why This Matters for ARC

ARC is not merely a visual pattern benchmark. It stresses:
- abstraction,
- novelty,
- rule induction,
- exact compositionality.

A system that simply memorizes frequent mappings is unlikely to generalize. A system that explicitly builds and verifies executable rules is better aligned with the benchmark’s intended notion of intelligence.

ANDES REASONER therefore treats each task as a small scientific inference problem:
- infer latent rule,
- test candidate explanation,
- apply verified explanation.

---

# 10. Accuracy Strategy

The accuracy strategy is based on four pillars:

## 10.1 Broader solver coverage
Expanding the primitive library increases the chance that the target rule is representable.

## 10.2 Better search prioritization
A large solver library is only useful if likely candidates are surfaced early.

## 10.3 Deeper composition when needed
Because the runtime budget in Kaggle is large relative to current local runtime, difficult tasks can receive additional compute through staged fallback search.

## 10.4 Dual-attempt diversity
Since ARC allows two output attempts, the system should maximize useful diversity between `attempt_1` and `attempt_2` rather than submitting near-duplicate hypotheses.

---

# 11. Universality

The system is designed to be more general than a benchmark-specific bag of hacks.

Its underlying ideas can transfer to:
- visual rule induction,
- symbolic planning from sparse examples,
- program synthesis under structural constraints,
- robotic manipulation abstractions,
- grid-world reasoning,
- diagrammatic transformations.

The most transferable principles are:
- profile-guided search,
- exact train-consistency validation,
- object-level abstraction,
- typed symbolic composition.

---

# 12. Progress Contribution

The system contributes progress in two ways:

## 12.1 Empirical progress
Each phase expands measurable capability and maintains a documented trajectory.

## 12.2 Architectural progress
The guided-search transition addresses a major bottleneck in ARC systems: combinatorial explosion.

Even if current accuracy is still far from the final target, the architecture improves the odds of future scaling by making additional solver families computationally sustainable.

---

# 13. Theory

The theoretical framing of ANDES REASONER is based on the idea that intelligence on ARC requires **structured hypothesis search under extreme data scarcity**.

Key theoretical claims:
1. **Few-shot novelty** favors inference-time reasoning over task-specific learning.
2. **Exact-match evaluation** favors executable symbolic programs over approximate outputs.
3. **Combinatorial task diversity** requires modular decomposition into reusable primitives.
4. **Search scalability** requires metacontrol: profiling, routing, scheduling, and ranking.
5. **Generalization** benefits from object-centric and compositional representations.

This makes ARC closer to computational scientific reasoning than to conventional supervised prediction.

---

# 14. Completeness

The project aims for completeness in four senses:
- code completeness: modular solver families and utilities,
- evaluation completeness: local benchmark testing and artifact generation,
- historical completeness: tracked phase progression,
- explanatory completeness: explicit description of why components were added.

Future work will further improve completeness by adding:
- per-task regression guards,
- family-level evaluation breakdowns,
- richer near-miss analysis,
- ablation studies,
- submission-mode reproducibility documentation.

---

# 15. Novelty

The novelty of ANDES REASONER does not primarily come from inventing a single exotic solver. Its novelty lies in the **integration** of several ideas into a coherent ARC reasoning architecture:

- additive capability growth,
- profile-guided search,
- family-based routing,
- task-level dynamic solvers,
- lightweight empirical memory,
- object-centric expansion,
- DSL-oriented program synthesis.

Many ARC systems either:
1. remain small and interpretable but underpowered,
2. or become large collections of heuristics without strong search control.

ANDES REASONER aims for a middle path:
- broad enough to cover diverse task families,
- structured enough to remain scalable,
- explicit enough to remain interpretable.

A second source of novelty is methodological: the project treats runtime efficiency as a first-class research variable, not merely an engineering afterthought. This matters because ARC systems must eventually scale both in capability and in controlled search.

---

# 16. Offline and Competition Compliance

ARC Prize 2026 is a code competition with strict constraints:
- no internet access,
- notebook execution only,
- maximum 12-hour runtime,
- exact submission formatting requirements.

ANDES REASONER is therefore designed to support a strict offline submission mode.

This has several implications:
1. all final inference must run locally inside Kaggle,
2. any optional language-model assistance must be offline and fully packaged,
3. the system must produce a valid `submission.json`,
4. every task ID in the challenge set must be present,
5. exactly two attempts must be returned for every test output.

A core engineering goal of the project is to ensure that research-time experimentation and submission-time execution remain aligned.

---

# 17. Runtime Strategy

One of the most significant findings in the project is that better search control frees a large amount of unused compute budget under the competition runtime limit.

This suggests a staged runtime strategy:

## 17.1 Tier 1: Fast guided search
Run the most likely solver families first using strict scheduling and low-cost validation.

## 17.2 Tier 2: Expanded guided search
If Tier 1 fails, relax scheduling thresholds and allow more expensive dynamic solvers and deeper compositions.

## 17.3 Tier 3: Deep fallback search
If the task remains unresolved, allocate a larger per-task budget to search more remote but still plausible hypotheses.

This staged design makes it possible to preserve strong average speed while using the full notebook budget when needed.

---

# 18. Two-Attempt Strategy

ARC-AGI-2 permits two predictions per test output. This is not merely a formatting detail; it is a strategic opportunity.

The system should not simply output the top two highest-scoring hypotheses if they are nearly identical. Instead, the two attempts should maximize **useful diversity** while remaining consistent with training examples.

Examples of diversity axes include:
- different solver families,
- different compositional explanations,
- different object correspondences,
- different tie-break rules under ambiguity.

This transforms the second attempt from a redundant backup into a structured uncertainty hedge.

---

# 19. Current Limitations

Despite meaningful progress, several limitations remain:

## 19.1 Weak relational depth
Some ARC tasks require multi-object relational reasoning beyond current solver coverage.

## 19.2 Limited typed composition
The current DSL layer remains lightweight. A richer typed DSL could improve both expressivity and pruning.

## 19.3 Ambiguity handling
Some tasks admit multiple train-consistent explanations. The ranking system is improving, but deeper generalization scoring is still needed.

## 19.4 Library redundancy
Additive growth introduces overlap among solvers. Better canonicalization and family hygiene are needed.

## 19.5 Incomplete correspondence modeling
Object correspondence exists but still requires stronger mechanisms for matching object identity, role, and transformation across examples.

---

# 20. Roadmap

The next major steps are:

## 20.1 High priority
- strict Kaggle-offline compliance,
- regression guard infrastructure,
- per-task trace logging,
- diversity-aware attempt generation,
- stronger object correspondence.

## 20.2 Medium priority
- typed mini-DSL,
- better near-miss repair,
- family-level score reporting,
- more rigorous ranking criteria.

## 20.3 Strategic priority
- formal ablation studies,
- clearer universality claims,
- tighter theory section,
- polished final writeup for grand prize judging.

---

# 21. Empirical Development History

The system has evolved through explicit phases, each with measurable changes in:
- solver count,
- composition breadth,
- dynamic reasoning support,
- runtime,
- local benchmark accuracy.

This phased development process is important for two reasons:
1. it provides evidence of cumulative progress,
2. it makes the project legible as research rather than a monolithic final artifact.

A central empirical result from prior phases was that guided search preserved nearly peak historical accuracy while reducing runtime dramatically. This validated the architectural direction and created room for deeper reasoning modules in subsequent phases.

---

# 22. Research Value Beyond Leaderboard Position

Even if the current system is not yet near the benchmark’s ultimate target, it has research value in several dimensions:

- it demonstrates a scalable symbolic-search architecture,
- it documents phase-by-phase reasoning-system growth,
- it provides interpretable mechanisms for hypothesis generation,
- it contributes practical methods for balancing capability and runtime.

This matters because ARC is not only a competition benchmark but also a probe into the structure of generalizable reasoning systems.

---

# 23. Reproducibility

The project is intended to be reproducible through:
- modular source code,
- local evaluation scripts,
- saved artifacts,
- benchmark outputs,
- documented phase transitions,
- solver statistics,
- regression tracking.

Final reproducibility goals include:
- deterministic submission mode,
- documented environment requirements,
- exact instructions for reproducing local benchmarks,
- archived phase-specific results.

---

# 24. Conclusion

ANDES REASONER is a neuro-symbolic ARC system centered on test-time program synthesis, exact train consistency, and guided search.

Its key contribution is the move from broad heuristic accumulation toward a more principled reasoning architecture based on:
- structural task profiling,
- family routing,
- candidate scheduling,
- hypothesis ranking,
- symbolic execution,
- and modular capability growth.

The project’s current results should be understood not only as isolated benchmark numbers, but as evidence that a more scalable ARC reasoning loop is emerging. In particular, the transition to guided search demonstrates that capability growth and runtime control do not need to be in opposition.

The long-term goal is to push this architecture toward stronger relational reasoning, richer compositional synthesis, and more robust generalization under the strict offline constraints of the competition.

ANDES REASONER is therefore both:
1. a practical competition system,
2. and an explicit research program in computational reasoning.

---

# 25. Appendix A — Competition Alignment

This project is explicitly aligned with the six Grand Prize criteria:

## Accuracy
The system emphasizes exact symbolic execution and train-consistent candidate validation.

## Universality
Its mechanisms are transferable to broader grid reasoning and sparse-example program induction settings.

## Progress
It improves the path toward scalable ARC systems by addressing combinatorial search bottlenecks.

## Theory
It is grounded in a clear view of ARC as test-time structured hypothesis search.

## Completeness
It is developed phase-by-phase with modular code, analysis tools, and documented evolution.

## Novelty
It combines guided symbolic search, family routing, and modular program synthesis into a coherent research system.

---

# 26. Appendix B — Planned Artifacts

Planned final artifacts include:
- source code,
- Kaggle submission notebook,
- offline runtime mode,
- benchmark logs,
- ablation tables,
- per-family solver analysis,
- regression guard reports,
- near-miss analysis,
- final solution writeup.

---

# 27. Appendix C — Status Snapshot

**System name:** ANDES REASONER  
**Approach:** Neuro-Symbolic Test-Time Program Synthesis  
**Competition:** ARC Prize 2026 — ARC-AGI-2  
**Execution mode:** Offline-compatible target  
**Strength:** Guided symbolic search under exact validation  
**Main weakness:** Deep relational abstraction and correspondence  
**Current research priority:** Stronger object-centric composition under controlled runtime