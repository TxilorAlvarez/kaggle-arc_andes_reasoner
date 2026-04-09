from dataclasses import dataclass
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

    # Budgeting — OPTIMIZED: balance speed vs coverage
    max_seconds_per_task: float = 2.5       # was 2.0 — slightly more time for near-misses
    max_seconds_per_task_deep: float = 5.0  # was 8.0 — reduced, deep search was too slow

    # Scheduler caps — OPTIMIZED based on win analysis
    # Static: only 7 wins from 48 slots → cut aggressively
    # Dynamic: 44 wins from 24 slots → keep reasonable
    # Compositions (scheduler): 0 wins from 220 slots → cut HARD
    max_static: int = 20
    max_dynamic: int = 18
    max_compositions: int = 15  # was 220! Only DSL chains win, not scheduler compositions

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

        if self.max_seconds_per_task <= 0:
            raise ValueError("max_seconds_per_task must be > 0")

        if self.max_seconds_per_task_deep <= 0:
            raise ValueError("max_seconds_per_task_deep must be > 0")

        if self.max_static < 0 or self.max_dynamic < 0 or self.max_compositions < 0:
            raise ValueError("Scheduler caps must be >= 0")

        if self.mode == "kaggle_submission":
            # Hard safety overrides
            self.allow_llm_online = False
            self.allow_llm_offline = False
            self.enable_failure_clustering = False
            self.enable_near_miss_mining = False
            self.enable_trace_logging = False

        trace_dir = os.path.dirname(self.trace_path)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)

        output_dir = os.path.dirname(self.output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        return self


def make_local_research_config() -> RunConfig:
    """
    Config principal de investigación local — OPTIMIZED.
    Based on win analysis: dynamic solvers dominate, compositions waste time.
    Expected runtime: ~2000-2500s (was 8098s)
    """
    return RunConfig(
        mode="local_research",
        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,
        enable_trace_logging=True,
        enable_deep_search=True,
        enable_solver_stats=True,
        enable_regression_guard=True,
        max_seconds_per_task=2.5,
        max_seconds_per_task_deep=5.0,
        max_static=20,
        max_dynamic=30,
        max_compositions=0,
        use_routing=True,
        output_path="submission_fase12.json",
        dataset_path="data/train",
        solutions_path="data/train/arc-agi_training_solutions.json",
    ).validate()


def make_local_fast_config() -> RunConfig:
    """
    Config rápida para iteración y profiling.
    ~3-5 min runtime for quick feedback loops.
    """
    return RunConfig(
        mode="local_research",
        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,
        enable_trace_logging=True,
        enable_deep_search=False,
        enable_solver_stats=True,
        enable_regression_guard=True,
        max_seconds_per_task=1.0,
        max_seconds_per_task_deep=2.0,
        max_static=12,
        max_dynamic=10,
        max_compositions=5,
        use_routing=True,
        output_path="submission_fast.json",
        dataset_path="data/train",
        solutions_path="data/train/arc-agi_training_solutions.json",
    ).validate()


def make_kaggle_submission_config(
    dataset_path: str = "/kaggle/input/arc-prize-2026/arc-agi_test_challenges.json",
) -> RunConfig:
    """
    Config orientada a submission en Kaggle.
    12h limit — use more budget but still prioritize dynamic solvers.
    Compositions kept low since scheduler compositions don't win.
    """
    return RunConfig(
        mode="kaggle_submission",
        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,
        enable_trace_logging=False,
        enable_deep_search=True,
        enable_solver_stats=True,
        enable_regression_guard=False,
        max_seconds_per_task=8.0,       # more generous for kaggle
        max_seconds_per_task_deep=20.0,  # more generous for kaggle
        max_static=20,
        max_dynamic=30,
        max_compositions=5,  
        use_routing=True,
        output_path="submission.json",
        dataset_path=dataset_path,
        solutions_path=None,
    ).validate()