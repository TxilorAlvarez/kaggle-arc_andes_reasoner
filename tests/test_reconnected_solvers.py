from src.ensemble import _score_dynamic
from src.solver_setup import build_solver_bundle
from src.run_config import make_local_research_config
from src.solvers.object_color_rule import solve_object_color_rule_task
from src.solvers.structured_color_remap import solve_structured_color_remap


COLOR_TASK = {
    "train": [
        {"input": [[1, 2], [2, 1]], "output": [[2, 1], [1, 2]]},
        {"input": [[1, 1], [2, 2]], "output": [[2, 2], [1, 1]]},
    ],
    "test": [{"input": [[2, 1], [1, 2]]}],
}


def test_reconnected_color_solvers_expose_train_and_test_predictions():
    expected = [[[1, 2], [2, 1]]]
    for solver in (solve_structured_color_remap, solve_object_color_rule_task):
        ok, score, predictions = _score_dynamic(solver, COLOR_TASK)
        assert ok is True
        assert score == 1.0
        assert predictions == expected


def test_reconnected_solvers_are_in_the_production_bundle():
    bundle = build_solver_bundle(make_local_research_config())
    names = {solver.__name__ for solver in bundle["dynamic_solvers"]}
    assert {
        "rule_learner_v2_solve",
        "solve_structured_color_remap",
        "solve_object_color_rule_task",
    } <= names
