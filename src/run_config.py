from dataclasses import dataclass, field
from typing import Optional
import os


@dataclass
class RunConfig:
    # Core mode
    mode: str = "local_research"  # "local_research" | "kaggle_submission"

    # LLM policy
    allow_llm_online: bool = False
    allow_llm_offline: bool = False
    allow_llm_generated_static: bool = True

    # Experimental / research-only modules
    enable_meta_classifier: bool = False
    enable_case_library: bool = False
    enable_failure_clustering: bool = False
    enable_near_miss_mining: bool = False

    # Search behavior
    use_routing: bool = True
    enable_deep_search: bool = True
    enable_trace_logging: bool = True
    enable_solver_stats: bool = True
    enable_regression_guard: bool = True

    # Budgeting
    max_seconds_per_task: float = 2.0
    max_seconds_per_task_deep: float = 15.0

    # Scheduler caps
    max_static: int = 30
    max_dynamic: int = 16
    max_compositions: int = 240

    # Output / I-O
    output_path: str = "submission.json"
    require_strict_submission_format: bool = True
    trace_path: str = "src/artifacts/task_traces.jsonl"

    # Reproducibility
    random_seed: int = 42

    # Dataset / environment
    dataset_path: str = "data/train"
    solutions_path: Optional[str] = "data/train/arc-agi_training_solutions.json"

    def validate(self):
        valid_modes = {"local_research", "kaggle_submission"}
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid mode: {self.mode}. Expected one of {valid_modes}")

        if self.mode == "kaggle_submission":
            # Hard safety overrides
            self.allow_llm_online = False
            self.enable_failure_clustering = False
            self.enable_near_miss_mining = False

        trace_dir = os.path.dirname(self.trace_path)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)

        return self


def make_local_research_config() -> RunConfig:
    return RunConfig(
        mode="local_research",
        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,
        enable_trace_logging=True,
        enable_deep_search=True,
        max_seconds_per_task=2.0,
        max_seconds_per_task_deep=15.0,
        max_static=90,
        max_dynamic=50,
        max_compositions=500,
        use_routing=True,
        output_path="submission_fase12.json",
        dataset_path="data/train",
        solutions_path="data/train/arc-agi_training_solutions.json",
    ).validate()


def make_kaggle_submission_config(dataset_path: str = "/kaggle/input/arc-prize-2026/...") -> RunConfig:
    return RunConfig(
        mode="kaggle_submission",
        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,
        enable_trace_logging=False,
        enable_deep_search=True,
        max_seconds_per_task=8.0,
        max_seconds_per_task_deep=25.0,
        max_static=48,
        max_dynamic=24,
        max_compositions=480,
        output_path="submission.json",
        dataset_path=dataset_path,
        solutions_path=None,
    ).validate()