# KAGGLE COMPLIANCE GUIDE
## ANDES REASONER — ARC Prize 2026 / ARC-AGI-2

**Project:** ANDES REASONER  
**Competition:** ARC Prize 2026 — ARC-AGI-2  
**Author:** Txilor Alvarez (Jared)  
**Purpose:** Ensure that all final competition submissions satisfy Kaggle code-competition requirements.

---

# 1. Purpose of This Document

This document defines the operational constraints and implementation rules required for ANDES REASONER to remain fully compliant with the ARC Prize 2026 Kaggle competition environment.

The goal is to guarantee that:
- research-time experiments do not accidentally leak into final submission mode,
- all inference remains valid under offline execution,
- the final notebook produces a valid `submission.json`,
- the system stays within runtime and environment restrictions.

This document should be treated as an engineering contract for competition-safe execution.

---

# 2. Official Competition Constraints

Based on the competition rules, the final submission environment must satisfy the following conditions:

## 2.1 Notebook-only submission
Final competition submissions must be made through Kaggle notebooks.

## 2.2 Runtime limit
- CPU notebook: maximum 12 hours
- GPU notebook: maximum 12 hours

## 2.3 No internet access
The notebook must run with internet disabled.

This implies:
- no API calls,
- no downloading assets at runtime,
- no remote model access,
- no external web services,
- no online prompt completion.

## 2.4 Public external data allowed
Freely and publicly available external data may be used only if it is packaged appropriately for offline use in the notebook environment.

## 2.5 Required output file
The final output file must be named:

`submission.json`

## 2.6 Submission schema
For every task ID in the challenge set:
- the task ID must be present in the output,
- every test output must contain exactly:
  - `attempt_1`
  - `attempt_2`

Both attempts must exist even if they are identical fallback outputs.

---

# 3. Core Compliance Principles for ANDES REASONER

ANDES REASONER adopts the following compliance principles.

## 3.1 Offline-first inference
All final inference logic must run locally inside the Kaggle notebook.

## 3.2 No hidden online dependency
Any module that depends on:
- remote APIs,
- internet access,
- cloud inference,
- online embeddings,
- hosted language models,
must be disabled in submission mode.

## 3.3 Reproducible submission mode
The project must expose a clearly defined execution mode for competition-safe inference:
- `local_research`
- `kaggle_submission`

Submission mode must disable any unsafe feature automatically.

## 3.4 Deterministic or controlled behavior
As much as possible, submission mode should avoid unnecessary randomness. If randomness is used, it should be:
- seeded,
- documented,
- reproducible.

---

# 4. Allowed and Disallowed Components

## 4.1 Allowed in submission mode
The following are allowed:
- symbolic solvers implemented in Python,
- local heuristics,
- local search,
- packaged offline assets,
- precomputed statistics stored in repository artifacts,
- local model weights included as Kaggle datasets or notebook assets, if permitted and fully offline.

## 4.2 Disallowed in submission mode
The following are not allowed:
- OpenAI API calls,
- Anthropic API calls,
- any remote LLM API,
- runtime web requests,
- downloading models during execution,
- fetching prompts or code from online sources,
- any hidden dependency on internet connectivity.

---

# 5. LLM Usage Policy

## 5.1 Research-time use
LLMs may be used during local research for:
- brainstorming,
- solver generation,
- prompt experimentation,
- offline code authoring.

## 5.2 Submission-time use
In final Kaggle submission mode, LLM usage is allowed only if:
1. the model runs fully offline inside the notebook,
2. the weights are available locally,
3. runtime stays within Kaggle limits,
4. no internet access is required.

## 5.3 Generated code policy
If a solver was generated ahead of time by an LLM and stored as static Python code in the repository, then that solver is allowed in submission mode, because inference only executes local code.

This distinction is critical:
- **offline pre-generated code is allowed**
- **online runtime generation is not allowed**

---

# 6. Required Project Modes

The project must support at least two execution modes.

## 6.1 `local_research`
Purpose:
- experimentation,
- diagnostics,
- ablations,
- error analysis,
- optional exploratory tooling.

This mode may include unsafe experimental features, but they must be clearly marked.

## 6.2 `kaggle_submission`
Purpose:
- final competition-safe inference.

This mode must enforce:
- no internet usage,
- no API calls,
- strict submission formatting,
- safe runtime behavior,
- offline-compatible modules only.

---

# 7. Module Classification Policy

Each module in the repository should be classified into one of these categories:

## 7.1 Core submission-safe
Modules that are always safe in Kaggle submission mode.

Examples:
- symbolic solver modules,
- task profiling,
- family routing,
- candidate scheduling,
- hypothesis ranking,
- submission formatting,
- local artifacts.

## 7.2 Research-only
Modules that are useful for experimentation but should not run during final submission.

Examples:
- exploratory trainers,
- online prompt generators,
- failure clustering diagnostics,
- visualization-only modules.

## 7.3 Conditional
Modules allowed only under explicit checks.

Examples:
- offline local LLM runners,
- precomputed case libraries,
- generated solver packs,
- optional deep-search modules with budget constraints.

---

# 8. Submission Safety Checklist

Before every Kaggle submission, verify all of the following:

- [ ] Internet is not required at any point.
- [ ] No API client is imported or invoked.
- [ ] Final output filename is `submission.json`.
- [ ] Every task ID from the challenge file is present in output.
- [ ] Every test output contains exactly `attempt_1` and `attempt_2`.
- [ ] Output grids are valid nested integer lists.
- [ ] Runtime is within 12-hour Kaggle limit.
- [ ] Any optional LLM component is fully offline or disabled.
- [ ] Submission mode uses only approved modules.
- [ ] Logs and artifacts do not break notebook execution.
- [ ] Random seeds are fixed if stochasticity exists.

---

# 9. Runtime Budget Strategy

Because current local runtime is far below the 12-hour competition limit, ANDES REASONER may allocate more compute per difficult task in submission mode.

Recommended staged budget:
- fast pass for all tasks,
- medium-depth fallback for unsolved tasks,
- deeper search for structurally promising failures.

However, all such escalation must remain:
- offline,
- bounded,
- deterministic enough for reproducibility.

---

# 10. Traceability Requirements

Submission-safe execution should produce enough traceability for local validation, even if final Kaggle notebooks keep logging lightweight.

Recommended per-task trace fields:
- task_id,
- elapsed time,
- selected family,
- selected solver,
- search tier used,
- number of hypotheses tested,
- whether train consistency was achieved,
- source of attempt_1 and attempt_2.

Traceability helps:
- debug regressions,
- justify design choices,
- support writeup evidence,
- compare phases fairly.

---

# 11. Research vs Submission Separation

The project must clearly separate:
- tools that help develop the system,
- code that is actually executed for competition scoring.

Examples of research-only tools include:
- near-miss mining scripts,
- failure clustering,
- prompt generation,
- external code generation helpers,
- exploratory training utilities.

These tools are valuable, but they must not contaminate final submission mode.

---

# 12. Risk Areas

The main compliance risks for this repository are:

## 12.1 Hidden API dependency
Any leftover LLM or remote inference hook can invalidate a submission.

## 12.2 Unsafe imports
A module that imports online tooling, even if rarely used, can create notebook issues.

## 12.3 Invalid output structure
ARC requires exact formatting. Missing attempts or task IDs can invalidate scoring.

## 12.4 Runtime drift
As the system grows, deeper search may exceed budget unless carefully managed.

## 12.5 Artifact mismatch
Research artifacts must not become required dependencies unless they are shipped safely offline.

---

# 13. Repository-Level Compliance Rules

The following practical rules apply to the repository:

1. Any file with online or API-based logic must be marked clearly.
2. Submission code must not import research-only online utilities.
3. `run_config.py` must control all unsafe features centrally.
4. The final notebook must execute in a fresh offline environment.
5. A local dry-run should simulate Kaggle submission mode before every real submission.

---

# 14. Planned Compliance Actions

The immediate engineering actions are:

- formalize `run_config.py`,
- classify all modules as submission-safe / research-only / conditional,
- audit all LLM-related files,
- add a strict submission-mode runner,
- validate output schema automatically,
- create a pre-submission checklist command.

---

# 15. Final Compliance Objective

The final objective is simple:

> ANDES REASONER must be able to run end-to-end in a Kaggle notebook, without internet, within the time limit, and produce a valid `submission.json` for every task in the benchmark.

This requirement is non-negotiable and takes priority over any experimental feature that cannot be deployed offline.

---

# 16. Status

**Current direction:** moving toward explicit offline-safe execution mode  
**Primary compliance focus:** disable online dependencies and formalize submission-safe runtime  
**Next engineering step:** centralize execution policy through `run_config.py`