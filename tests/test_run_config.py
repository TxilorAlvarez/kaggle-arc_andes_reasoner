import os

from src.run_config import (
    make_kaggle_submission_config,
    make_local_deep_config,
    make_local_fast_config,
    make_local_research_config,
    resolve_config,
)


def test_default_modes_do_not_use_unverified_persisted_solver_stats():
    configs = (
        make_local_research_config(),
        make_local_fast_config(),
        make_local_deep_config(),
        make_kaggle_submission_config(),
    )
    assert all(not config.enable_solver_stats for config in configs)


def test_trace_path_can_be_isolated_for_a_benchmark(monkeypatch, tmp_path):
    trace_path = tmp_path / "traces" / "deep.jsonl"
    monkeypatch.setenv("ARC_MODE", "local_fast")
    monkeypatch.setenv("ARC_TRACE_PATH", str(trace_path))
    monkeypatch.delenv("ARC_DATASET_PATH", raising=False)
    monkeypatch.delenv("ARC_OUTPUT_PATH", raising=False)
    monkeypatch.delenv("ARC_SOLUTIONS_PATH", raising=False)

    config = resolve_config()

    assert config.trace_path == str(trace_path)
    assert os.path.isdir(trace_path.parent)
