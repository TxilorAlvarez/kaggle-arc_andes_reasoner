from src.ensemble import _score_dynamic, solve_task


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
