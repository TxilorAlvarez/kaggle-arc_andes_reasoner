# Phase C: Precondition Gating Implementation Plan

## Overview

We've identified the root cause: **family routing sends tasks to solvers whose preconditions they don't meet**.

Phase C implements minimal, non-invasive precondition filtering.

## Architecture

### 1. Precondition Registry (`src/precondition_checks.py`)
- Maps solver name → precondition check function
- Simple checks: `_all_same_shape()`, `_has_tiling_pattern()`, `_consistent_shapes()`, etc.
- Returns: `(bool passes, str reason)`

### 2. Gating Layer (`src/precondition_gating_layer.py`)
- `filter_candidates_by_preconditions()`: Filter solver list based on task characteristics
- Can be toggled on/off with `ENABLE_PRECONDITION_GATING = True/False`
- Integrates with instrumentation for logging

### 3. Instrumentation (`src/router_instrumentation.py`)
- Logs which solvers were considered, which were filtered, why
- Output: `artifacts/router_decisions.json`
- No performance impact when disabled

## Integration Points

### Option A: Ensemble Level (Recommended for Phase C)
Insert filtering in `src/ensemble/__init__.py` just before executing solvers:

```python
from src.precondition_gating_layer import filter_all_candidates

# In solve_task() or execute_candidates():
candidates = schedule_candidates(...)  # returns {static_ranked, dynamic_ranked, ...}
candidates_filtered = filter_all_candidates(candidates, task, family)  # Apply gating

# Execute filtered candidates instead of unfiltered
```

### Option B: Candidate Scheduler Level
Insert filtering in `schedule_candidates()` before returning (currently prepared for this).

### Option C: Solver Execution Level  
Insert filtering in `_score_dynamic()` / `_score_static()` wrappers.

## Preconditions Checked

| Solver | Precondition | Reason if Fails |
|--------|---|---|
| `solve_pixel_diff_rule` | `all_same_shape` | `shape_not_identical` |
| `solve_mask_rule_task` | `all_same_shape` | `shape_not_identical` |
| `solve_minimal_tile_task` | `has_tiling_pattern` | `no_tiling_pattern` |
| `solve_program_synthesis` | `consistent_shapes` | `inconsistent_shapes` |
| `solve_crop` | `output_smaller` | `output_not_smaller` |
| And 5+ more... | ... | ... |

## Metrics to Track

**Before (Baseline)**
- Score: ?
- Fallbacks: 46
- Solved: ?
- Runtime: ?

**After (Hypothesis)**
- Score: Higher (better)
- Fallbacks: 31-40 (reduced 20-30%)
- Solved: More (higher)
- Runtime: Similar or slightly faster (fewer solver executions)

**Expected Validation**
If fallback count drops significantly, it confirms routing is the bottleneck.

## Implementation Steps

1. ✅ Create `precondition_checks.py` with validation logic
2. ✅ Create `precondition_gating_layer.py` with filtering wrapper
3. ✅ Create `router_instrumentation.py` for logging decisions
4. ⏳ **Integrate gating into ensemble** (choose Option A/B/C)
5. ⏳ Run baseline test (`test_local.py`)
6. ⏳ Apply gating and re-run
7. ⏳ Compare metrics

## Key Design Principles

1. **Non-invasive**: Gating layer is optional and can be disabled
2. **Orthogonal**: Doesn't modify solver code or core router logic
3. **Observable**: Every decision is logged for audit
4. **Simple preconditions**: Only check obvious, fast heuristics
5. **Fail-safe**: If check fails, solver still runs (no strict blocking)

## Expected Outcomes

✅ **Success Scenario**
- Fallback count drops from 46 to ~30
- Real solution count increases
- Proves routing accuracy is the bottleneck
- Foundation for Phase 2: improve routers for each family

❌ **Failure Scenario**
- Fallback count unchanged
- Preconditions are too loose
- Need more sophisticated precondition checks
- Problem may not be routing, need different approach

## Files Modified/Created

```
src/
  precondition_checks.py           ← NEW (precondition logic)
  router_instrumentation.py        ← NEW (logging)
  precondition_gating_layer.py     ← NEW (filtering wrapper)
  candidate_scheduler.py           ← MODIFIED (import gating layer)
  ensemble/__init__.py             ← TO BE MODIFIED (apply gating)

scripts/
  demonstrate_precondition_gating.py ← NEW (demo script)
  extract_baseline_metrics.py        ← NEW (metrics extraction)

artifacts/
  router_decisions.json            ← NEW (gating audit logs)
```

## Next Command

After preparing all files:
1. Take baseline: `./venv/bin/python test_local.py`
2. Enable gating
3. Re-run: `./venv/bin/python test_local.py`
4. Compare metrics
