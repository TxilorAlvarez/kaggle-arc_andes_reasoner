from src.ensemble import induction_runner


def test_induction_runs_rule_learner_once_and_caps_engine_to_remaining_budget(monkeypatch):
    calls = []
    engine_timeouts = []

    def partial_rule_learner(task, timeout, max_rules):
        calls.append((timeout, max_rules))
        return {
            "train_predictions": [[[0]]],
            "test_predictions": [[[0]]],
            "train_score": 0.6,
            "partial": True,
            "program_name": "partial",
        }

    class NoResultEngine:
        def __init__(self, timeout, **_kwargs):
            engine_timeouts.append(timeout)

        def solve(self, _task):
            return None

    monkeypatch.setattr(induction_runner, "_try_rule_learner", partial_rule_learner)
    monkeypatch.setattr(induction_runner, "InductionEngine", NoResultEngine)

    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    _predictions, meta = induction_runner.run_induction_pipeline(
        task, timeout_total=1.0, use_llm=False
    )

    assert len(calls) == 1
    assert len(engine_timeouts) == 1
    assert 0.0 < engine_timeouts[0] <= 0.65
    assert meta["solve_type"] == "induction_partial"
