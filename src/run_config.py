# src/run_config.py

from dataclasses import dataclass
from typing import Optional
import os


@dataclass
class RunConfig:
    # ========================================================
    # Core mode
    # ========================================================
    # "local_research" | "local_fast" | "kaggle_submission"
    mode: str = "local_research"

    # ========================================================
    # LLM policy
    # ========================================================
    allow_llm_online: bool = False
    allow_llm_offline: bool = False
    allow_llm_generated_static: bool = True

    # ========================================================
    # Experimental / research-only modules
    # ========================================================
    enable_meta_classifier: bool = False
    enable_case_library: bool = False
    enable_failure_clustering: bool = False
    enable_near_miss_mining: bool = False

    # ========================================================
    # Search / reasoning behavior
    # ========================================================
    use_routing: bool = True
    enable_deep_search: bool = True
    enable_trace_logging: bool = True
    enable_solver_stats: bool = True
    enable_regression_guard: bool = True

    # DSL policy
    # El ensemble ya ejecuta DSL explícitamente.
    # Este flag solo permite agregar un wrapper DSL extra en solver_setup.py.
    enable_dsl_dynamic_wrapper: bool = False

    # Induction / fallback policy
    enable_induction: bool = True
    enable_induction_fallback: bool = True

    # Attempt policy
    enable_attempt_2: bool = True
    prefer_diverse_attempt_2: bool = True

    # ========================================================
    # Budgeting
    # ========================================================
    max_seconds_per_task: float = 15.0
    max_seconds_per_task_deep: float = 15.0

    # Scheduler caps
    max_static: int = 50
    max_dynamic: int = 45
    max_compositions: int = 150

    # Optional hard caps for expensive systems
    max_dsl_seconds: float = 6.0
    max_induction_seconds: float = 8.0

    # ========================================================
    # Output / I-O
    # ========================================================
    output_path: str = "submission.json"
    require_strict_submission_format: bool = True
    trace_path: str = "src/artifacts/task_traces.jsonl"

    # ========================================================
    # Reproducibility
    # ========================================================
    random_seed: int = 42

    # ========================================================
    # Dataset / environment
    # ========================================================
    dataset_path: str = "data/train"
    solutions_path: Optional[str] = "data/train/arc-agi_training_solutions.json"

    # ========================================================
    # Validation / normalization
    # ========================================================

    def validate(self):
        valid_modes = {
            "local_research",
            "local_fast",
            "kaggle_submission",
        }

        if self.mode not in valid_modes:
            raise ValueError(
                f"Invalid mode: {self.mode}. Expected one of {valid_modes}"
            )

        if self.max_seconds_per_task <= 0:
            raise ValueError("max_seconds_per_task must be > 0")

        if self.max_seconds_per_task_deep <= 0:
            raise ValueError("max_seconds_per_task_deep must be > 0")

        if self.max_static < 0 or self.max_dynamic < 0 or self.max_compositions < 0:
            raise ValueError("Scheduler caps must be >= 0")

        if self.max_dsl_seconds <= 0:
            raise ValueError("max_dsl_seconds must be > 0")

        if self.max_induction_seconds <= 0:
            raise ValueError("max_induction_seconds must be > 0")

        # ----------------------------------------------------
        # Kaggle safety overrides
        # ----------------------------------------------------
        if self.mode == "kaggle_submission":
            self.allow_llm_online = False
            self.allow_llm_offline = False

            # Research-only features off
            self.enable_failure_clustering = False
            self.enable_near_miss_mining = False
            self.enable_case_library = False

            # Usually avoid noisy traces in final submission
            self.enable_trace_logging = False

            # Regression guard should not inject old local answers in submission
            self.enable_regression_guard = False

            # No extra DSL wrapper unless explicitly forced elsewhere
            self.enable_dsl_dynamic_wrapper = False

        # ----------------------------------------------------
        # Fast mode env var
        # ----------------------------------------------------
        if self.mode == "local_fast":
            os.environ["ARC_FAST_MODE"] = "1"
        else:
            # Do not force unset if user explicitly set it.
            os.environ.setdefault("ARC_FAST_MODE", "0")

        # ----------------------------------------------------
        # Directories
        # ----------------------------------------------------
        trace_dir = os.path.dirname(self.trace_path)
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)

        output_dir = os.path.dirname(self.output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        return self


# ============================================================
# CONFIG FACTORIES
# ============================================================

def make_local_research_config() -> RunConfig:
    """
    Config principal de investigación local.

    Objetivo:
    - Buena cobertura.
    - DSL activo desde ensemble.
    - Induction activo.
    - Composiciones limitadas porque suelen ser caras.
    """
    return RunConfig(
        mode="local_research",

        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,

        enable_trace_logging=True,
        enable_deep_search=True,
        # Existing persisted solver_stats are not supervised against the
        # challenge solutions by this runner, so they are not trustworthy
        # evidence for routing.  Keep ranking data-free until its collection
        # path is made exact and versioned.
        enable_solver_stats=False,
        # The local solutions file must only score a run; it must never alter
        # its predictions.  Keeping this off makes local metrics comparable to
        # a hidden Kaggle evaluation.
        enable_regression_guard=False,

        enable_dsl_dynamic_wrapper=False,
        enable_induction=True,
        enable_induction_fallback=True,

        max_seconds_per_task=25.0,
        max_seconds_per_task_deep=35.0,

        max_static=45,
        max_dynamic=70,
        max_compositions=25,

        max_dsl_seconds=6.0,
        max_induction_seconds=8.0,

        use_routing=True,

        output_path="submission_v2_patched.json",
        dataset_path="data/train",
        solutions_path="data/train/arc-agi_training_solutions.json",
    ).validate()


def make_local_fast_config() -> RunConfig:
    """
    Config rápida para profiling.

    Objetivo:
    - Correr rápido.
    - Menos solvers.
    - Sin composiciones.
    - DSL/induction reducidos por ARC_FAST_MODE.
    """
    return RunConfig(
        mode="local_fast",

        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,

        enable_trace_logging=True,
        enable_deep_search=False,
        enable_solver_stats=False,
        enable_regression_guard=False,

        enable_dsl_dynamic_wrapper=False,
        enable_induction=False,
        enable_induction_fallback=False,

        max_seconds_per_task=3.0,
        max_seconds_per_task_deep=4.0,

        max_static=39,
        max_dynamic=55,
        max_compositions=0,

        max_dsl_seconds=2.0,
        max_induction_seconds=2.0,

        use_routing=True,

        output_path="submission_fast.json",
        dataset_path="data/train",
        solutions_path="data/train/arc-agi_training_solutions.json",
    ).validate()


def make_local_deep_config() -> RunConfig:
    """
    Config local más agresiva.

    Útil para benchmark largo cuando quieres maximizar cobertura.
    """
    return RunConfig(
        mode="local_research",

        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,

        enable_trace_logging=True,
        enable_deep_search=True,
        enable_solver_stats=False,
        # Keep the deep benchmark honest as well: known local answers are not
        # a valid prediction source for the hidden evaluation set.
        enable_regression_guard=False,

        enable_dsl_dynamic_wrapper=False,
        enable_induction=True,
        enable_induction_fallback=True,

        max_seconds_per_task=15.0,
        max_seconds_per_task_deep=25.0,

        max_static=70,
        max_dynamic=90,
        max_compositions=60,

        max_dsl_seconds=10.0,
        max_induction_seconds=12.0,

        use_routing=True,

        output_path="submission_deep.json",
        dataset_path="data/train",
        solutions_path="data/train/arc-agi_training_solutions.json",
    ).validate()


def make_kaggle_submission_config(
    dataset_path: str = "/kaggle/input/arc-prize-2026/arc-agi_test_challenges.json",
) -> RunConfig:
    """
    Config orientada a submission en Kaggle.

    Seguridad:
    - Sin LLM online.
    - Sin módulos research-only.
    - Sin regression_guard.
    - Submission estricta.
    """
    return RunConfig(
        mode="kaggle_submission",

        allow_llm_online=False,
        allow_llm_offline=False,
        allow_llm_generated_static=True,

        enable_trace_logging=False,
        enable_deep_search=True,
        enable_solver_stats=False,
        enable_regression_guard=False,

        enable_dsl_dynamic_wrapper=False,
        enable_induction=True,
        enable_induction_fallback=True,

        max_seconds_per_task=30.0,
        max_seconds_per_task_deep=45.0,

        max_static=55,
        max_dynamic=90,
        max_compositions=35,

        max_dsl_seconds=12.0,
        max_induction_seconds=15.0,

        use_routing=True,

        output_path="submission.json",
        dataset_path=dataset_path,
        solutions_path=None,
    ).validate()


# ============================================================
# RESOLVERS
# ============================================================

def _is_kaggle_environment() -> bool:
    """
    Detección simple de entorno Kaggle.
    """
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return True

    if os.environ.get("KAGGLE_URL_BASE"):
        return True

    if os.path.exists("/kaggle/input"):
        return True

    return False


def resolve_config() -> RunConfig:
    """
    Resuelve config desde entorno.

    Variables útiles:
      ARC_MODE=local_research | local_fast | local_deep | kaggle_submission
      ARC_DATASET_PATH=...
      ARC_OUTPUT_PATH=...
      ARC_SOLUTIONS_PATH=...
      ARC_TRACE_PATH=...
    """
    mode = os.environ.get("ARC_MODE", "").strip().lower()

    # Kaggle auto-detect
    if not mode and _is_kaggle_environment():
        mode = "kaggle_submission"

    if not mode:
        mode = "local_research"

    if mode in {"fast", "local_fast"}:
        config = make_local_fast_config()

    elif mode in {"deep", "local_deep"}:
        config = make_local_deep_config()

    elif mode in {"kaggle", "submission", "kaggle_submission"}:
        dataset_path = os.environ.get(
            "ARC_DATASET_PATH",
            "/kaggle/input/arc-prize-2026/arc-agi_test_challenges.json",
        )
        config = make_kaggle_submission_config(dataset_path=dataset_path)

    elif mode in {"local", "research", "local_research"}:
        config = make_local_research_config()

    else:
        raise ValueError(
            f"Unknown ARC_MODE={mode!r}. "
            "Use local_research, local_fast, local_deep, or kaggle_submission."
        )

    # Optional env overrides
    dataset_path = os.environ.get("ARC_DATASET_PATH")
    if dataset_path:
        config.dataset_path = dataset_path

    output_path = os.environ.get("ARC_OUTPUT_PATH")
    if output_path:
        config.output_path = output_path

    trace_path = os.environ.get("ARC_TRACE_PATH")
    if trace_path:
        config.trace_path = trace_path

    solutions_path = os.environ.get("ARC_SOLUTIONS_PATH")
    if solutions_path:
        if solutions_path.lower() in {"none", "null", ""}:
            config.solutions_path = None
        else:
            config.solutions_path = solutions_path
    
    if os.environ.get("ARC_DISABLE_REGRESSION_GUARD", "0") == "1":
        config.enable_regression_guard = False

    if os.environ.get("ARC_DISABLE_SOLVER_STATS", "0") == "1":
        config.enable_solver_stats = False

    return config.validate()


def resolve_config_bundle() -> RunConfig:
    """
    Alias de compatibilidad.
    """
    return resolve_config()


def get_default_config() -> RunConfig:
    """
    Alias conveniente.
    """
    return resolve_config()


__all__ = [
    "RunConfig",
    "make_local_research_config",
    "make_local_fast_config",
    "make_local_deep_config",
    "make_kaggle_submission_config",
    "resolve_config",
    "resolve_config_bundle",
    "get_default_config",
]
