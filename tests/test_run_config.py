from src.run_config import (
    make_kaggle_submission_config,
    make_local_deep_config,
    make_local_fast_config,
    make_local_research_config,
)


def test_default_modes_do_not_use_unverified_persisted_solver_stats():
    configs = (
        make_local_research_config(),
        make_local_fast_config(),
        make_local_deep_config(),
        make_kaggle_submission_config(),
    )
    assert all(not config.enable_solver_stats for config in configs)
