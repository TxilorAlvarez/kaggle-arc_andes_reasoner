from src.reasoning_engine import ReasoningEngine


def test_reasoning_engine_recovers_rotation():
    task = {
        "train": [
            {
                "input": [[1, 2], [3, 4]],
                "output": [[3, 1], [4, 2]],
            }
        ],
        "test": [{"input": [[5, 6], [7, 8]]}],
    }

    engine = ReasoningEngine()
    result = engine.reason(task)

    hypothesis = result["best_hypothesis"]
    assert hypothesis["name"] == "rotate_90"
    assert hypothesis["score"] >= 0.99
    assert result["predictions"][0] == [[7, 5], [8, 6]]


def test_reasoning_engine_recovers_translation():
    task = {
        "train": [
            {
                "input": [[1, 0], [0, 0]],
                "output": [[0, 1], [0, 0]],
            }
        ],
        "test": [{"input": [[2, 0], [0, 0]]}],
    }

    engine = ReasoningEngine()
    result = engine.reason(task)

    hypothesis = result["best_hypothesis"]
    assert hypothesis["name"] == "translate"
    assert hypothesis["score"] >= 0.99
    assert result["predictions"][0] == [[0, 2], [0, 0]]


def test_reasoning_engine_discovers_two_step_programs():
    task = {
        "train": [
            {
                "input": [[1, 0], [0, 0]],
                "output": [[0, 0], [0, 1]],
            }
        ],
        "test": [{"input": [[2, 0], [0, 0]]}],
    }

    engine = ReasoningEngine()
    result = engine.reason(task)

    hypothesis = result["best_hypothesis"]
    assert hypothesis["metadata"].get("program_length", 1) >= 2
    assert result["predictions"][0] == [[0, 0], [0, 2]]


def test_reasoning_engine_reuses_memory_for_similar_tasks():
    engine = ReasoningEngine()

    first_task = {
        "train": [
            {
                "input": [[1, 2], [3, 4]],
                "output": [[3, 1], [4, 2]],
            }
        ],
        "test": [{"input": [[5, 6], [7, 8]]}],
    }

    first_result = engine.reason(first_task)
    assert first_result["best_hypothesis"]["name"] == "rotate_90"

    second_task = {
        "train": [
            {
                "input": [[9, 10], [11, 12]],
                "output": [[11, 9], [12, 10]],
            }
        ],
        "test": [{"input": [[13, 14], [15, 16]]}],
    }

    second_result = engine.reason(second_task)
    assert second_result["best_hypothesis"]["metadata"].get("from_memory") is True
