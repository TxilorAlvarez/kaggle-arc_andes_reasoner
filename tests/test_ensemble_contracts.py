from src.ensemble import _pick_diverse_exact_candidates, _score_dynamic, solve_task


def test_task_level_list_solver_keeps_its_multi_example_contract():
    """A task-level solver may need all examples to infer a single rule."""
    task = {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[3]], "output": [[4]]},
        ],
        "test": [{"input": [[9]]}],
    }

    def multi_example_solver(candidate_task):
        if len(candidate_task["train"]) != 2:
            return None
        return [[[10]]]

    assert _score_dynamic(multi_example_solver, task) == (True, 1.0, [[[10]]])


def test_reasoning_fallback_uses_submission_format(monkeypatch):
    """The reasoning route must emit two formatted ARC attempts."""
    task = {
        "train": [
            {"input": [[1, 2], [3, 4]], "output": [[3, 1], [4, 2]]},
        ],
        "test": [{"input": [[5, 6], [7, 8]]}],
    }

    # Isolate the fallback route; the DSL can independently solve this toy
    # rotation before the reasoner is reached.
    monkeypatch.setattr("src.ensemble._DSL_AVAILABLE", False)

    predictions, meta = solve_task(
        task=task,
        solvers=[],
        dynamic_solvers=[],
        solver_stats={},
        use_routing=False,
        return_meta=True,
    )

    assert meta["best_type"] == "reasoning"
    assert predictions == [{
        "attempt_1": [[7, 5], [8, 6]],
        "attempt_2": [[7, 5], [8, 6]],
    }]


def test_two_attempt_policy_keeps_a_distinct_exact_hypothesis():
    first, second, name = _pick_diverse_exact_candidates(
        [
            ([[[1, 1]]], "first"),
            ([[[1, 1]]], "duplicate"),
            ([[[2, 2]]], "second"),
        ],
        n_test=1,
    )
    assert name == "first"
    assert first == [[[1, 1]]]
    assert second == [[[2, 2]]]


def test_exact_hypotheses_use_simplicity_then_profiler_alignment():
    first, second, name = _pick_diverse_exact_candidates(
        [
            ([[[1]]], "solve_crop"),
            ([[[2]]], "solve_object_translation_task"),
            ([[[3]]], "solve_constraint_program_synthesis_task"),
        ],
        n_test=1,
        profile={"families": ["object_relation"]},
        routing={"top_family": "object_relation"},
    )
    # Crop and translation have the same proxy complexity.  The object solver
    # wins the tie because it agrees with the profiler; the complex synthesizer
    # remains a distinct reserve hypothesis.
    assert name == "solve_object_translation_task"
    assert first == [[[2]]]
    assert second == [[[1]]]


def test_task_budget_does_not_start_solver_work_after_expiry(monkeypatch):
    """A depleted runner budget must skip optional solver phases."""
    monkeypatch.setattr("src.ensemble._DSL_AVAILABLE", False)
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }

    def must_not_run(_task):
        raise AssertionError("solver was called after the budget expired")

    _predictions, meta = solve_task(
        task=task,
        solvers=[],
        dynamic_solvers=[must_not_run],
        solver_stats={},
        use_routing=False,
        max_seconds=0,
        return_meta=True,
    )

    assert meta["executed_solvers"] == []


def test_ensemble_trace_is_opt_in(monkeypatch):
    calls = []
    monkeypatch.setattr("src.ensemble.append_task_trace", calls.append)
    monkeypatch.setattr("src.ensemble._DSL_AVAILABLE", False)
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }

    def recolor(_grid):
        return [[2]]

    solve_task(
        task=task,
        solvers=[recolor],
        dynamic_solvers=[],
        solver_stats={},
        use_routing=False,
    )

    assert calls == []
