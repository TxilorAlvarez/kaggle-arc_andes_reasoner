from src.ensemble import _score_dynamic
from src.reasoning.object_extractor import extract_scene
from src.reasoning.program_synthesizer import ConstraintProgramSynthesizer, solve_task


def test_object_extractor_reports_components_and_invariants():
    scene = extract_scene([
        [0, 2, 0],
        [2, 2, 0],
        [0, 0, 3],
    ])
    assert scene.background == 0
    assert len(scene.objects4) == 2
    triangle = max(scene.objects4, key=lambda obj: obj.size)
    assert triangle.color == 2
    assert triangle.bbox == (0, 0, 1, 1)
    assert triangle.size == 3
    assert triangle.shape == ((0, 1), (1, 0), (1, 1))


def test_synthesizer_accepts_only_exact_geometric_programs():
    task = {
        "train": [
            {"input": [[1, 2], [3, 4]], "output": [[3, 1], [4, 2]]},
            {"input": [[5, 6], [7, 8]], "output": [[7, 5], [8, 6]]},
        ],
        "test": [{"input": [[9, 0], [1, 2]]}],
    }
    result = solve_task(task)
    assert result is not None
    assert result["program"]["name"] == "rotate_90"
    assert result["test_predictions"] == [[[1, 9], [2, 0]]]
    assert _score_dynamic(solve_task, task)[0] is True


def test_synthesizer_rejects_a_rule_that_fails_one_training_example():
    task = {
        "train": [
            {"input": [[1, 2]], "output": [[2, 1]]},
            {"input": [[3, 4]], "output": [[3, 4]]},
        ],
        "test": [{"input": [[5, 6]]}],
    }
    programs = ConstraintProgramSynthesizer().candidate_programs(task)
    assert not any(program.name == "flip_horizontal" for program in programs)


def test_synthesizer_models_motion_until_an_object_collision():
    task = {
        "train": [
            {"input": [[2, 0, 0, 3, 0]], "output": [[0, 0, 2, 3, 0]]},
            {"input": [[2, 0, 3, 0, 0]], "output": [[0, 2, 3, 0, 0]]},
        ],
        "test": [{"input": [[2, 0, 0, 0, 3]]}],
    }
    result = solve_task(task)
    assert result is not None
    assert result["program"]["name"] == "move_until_collision"
    assert result["test_predictions"] == [[[0, 0, 0, 2, 3]]]


def test_synthesizer_extracts_the_consistently_selected_object():
    task = {
        "train": [
            {"input": [[0, 2, 0], [3, 3, 0], [0, 0, 0]], "output": [[3, 3]]},
            {"input": [[4, 0, 0], [0, 5, 5], [0, 0, 0]], "output": [[5, 5]]},
        ],
        "test": [{"input": [[0, 7, 0], [8, 8, 0], [0, 0, 0]]}],
    }
    result = solve_task(task)
    assert result is not None
    assert result["program"]["name"] == "crop_selected_object"
    assert result["test_predictions"] == [[[8, 8]]]
