"""Configuration and paths for the Streamlit demonstration app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = DEMO_ROOT / "assets"
REPO_URL = "https://github.com/Victor0530/Hybrid-ML-Traffic-Signal-Optimization"

RESULTS_DIR = ASSETS_DIR / "results"
FORECAST_DIR = ASSETS_DIR / "forecast"
REPLAY_DIR = ASSETS_DIR / "replays"
CHECKPOINT_DIR = ASSETS_DIR / "checkpoints"
MODEL_SELECTION_DIR = ASSETS_DIR / "model_selection"

SUMMARY_PATH = RESULTS_DIR / "final_summary.csv"
PAIRED_PATH = RESULTS_DIR / "final_paired.csv"
FORECAST_PREDICTIONS_PATH = FORECAST_DIR / "test_predictions.csv"
FORECAST_FEATURES_PATH = FORECAST_DIR / "test_features_sample.csv"
FORECAST_METRICS_PATH = FORECAST_DIR / "model_metrics.json"
SL_SELECTION_PATH = MODEL_SELECTION_DIR / "sl_validation.csv"
RL_SELECTION_PATH = MODEL_SELECTION_DIR / "rl_validation.csv"
RL_SELECTION_PAIRED_PATH = MODEL_SELECTION_DIR / "rl_validation_paired.csv"
RL_SELECTION_BY_SCENARIO_PATH = MODEL_SELECTION_DIR / "rl_validation_by_scenario.csv"
MANIFEST_PATH = ASSETS_DIR / "MANIFEST.json"

# One persistent 3D signal, identical on every view (DESIGN follow-up: the
# signal is centred under the title and never compacts between views).
SIGNAL_HEIGHT = 580
SIGNAL_COMPACT = False

SUMO_CONFIG = PROJECT_ROOT / "sumo" / "network" / "intersection.sumocfg"
NETWORK_PATH = PROJECT_ROOT / "sumo" / "network" / "intersection.net.xml"

DEMO_SEEDS = (9001, 9002, 9003, 9004)
# The official held-out evaluation now uses 7000–7003.  Seeds 6000–6003 belong
# to the archived pre-redesign result and must also never be used by the demo.
RESERVED_SEEDS = (6000, 6001, 6002, 6003, 7000, 7001, 7002, 7003)
SCENARIOS = ("low", "medium", "high", "uneven", "changing")
DURATIONS = (300, 600)
DEFAULT_SEED = 9001
DEFAULT_SCENARIO = "medium"
DEFAULT_DURATION = 300

# The 3D pole carries the three demo lenses plus Home, Method and Data signs.
# Method and Data are reference pages, so they deliberately do not take a lens
# of their own.
PRIMARY_VIEWS = ("overview", "live", "forecast", "results")
REFERENCE_VIEWS = ("method", "data")
VIEWS = (*PRIMARY_VIEWS, *REFERENCE_VIEWS)
VIEW_LABELS = {
    "overview": "Overview",
    "live": "Live run",
    "forecast": "Forecast",
    "results": "Results",
    "method": "Method",
    "data": "Data & artifacts",
}
VIEW_KEYS = {
    "overview": "0",
    "live": "1",
    "forecast": "2",
    "results": "3",
    "method": "4",
    "data": "5",
}

COLORS = {
    "background": "#0A0E14",
    "surface": "#121923",
    "border": "#1E2A38",
    "text": "#E6EDF3",
    "muted": "#8B98A5",
    "green": "#2BD576",
    "amber": "#F5A623",
    "red": "#FF4D4F",
    "accent": "#22D3EE",
    "fixed": "#6B7280",
    "actuated": "#3B82F6",
    "rl_only": "#2BD576",
    "hybrid": "#F5A623",
}


@dataclass(frozen=True)
class ControllerSpec:
    """How one final controller is built and displayed."""

    key: str
    label: str
    short_label: str
    agent: str | None
    state: str | None
    checkpoint_rel: Path | None
    fallback_rel: Path | None
    fixed_time: bool = False
    predictor_rel: Path | None = None
    fallback_predictor_rel: Path | None = None
    description: str = ""
    subtitle: str = ""
    compact_subtitle: str = ""

    @property
    def one_line_label(self) -> str:
        """Compact selector label: canonical name plus a plain-language gloss."""
        if not self.compact_subtitle:
            return self.label
        return f"{self.label} ({self.compact_subtitle})"

    @property
    def checkpoint_path(self) -> Path | None:
        if self.checkpoint_rel is None:
            return None
        candidate = ASSETS_DIR / self.checkpoint_rel
        if candidate.exists():
            return candidate
        if self.fallback_rel is not None:
            fallback = PROJECT_ROOT / self.fallback_rel
            if fallback.exists():
                return fallback
        return None

    @property
    def predictor_path(self) -> Path | None:
        if self.predictor_rel is None:
            return None
        candidate = ASSETS_DIR / self.predictor_rel
        if candidate.exists():
            return candidate
        if self.fallback_predictor_rel is not None:
            fallback = PROJECT_ROOT / self.fallback_predictor_rel
            if fallback.exists():
                return fallback
        return None

    def available(self) -> bool:
        if self.agent is None or self.key == "actuated":
            return True
        checkpoint = self.checkpoint_path
        if checkpoint is None:
            return False
        if self.key == "hybrid":
            return (checkpoint / "checkpoint.pt").is_file() and (
                checkpoint / "predictor.joblib"
            ).is_file()
        if self.key == "rl_only":
            return (checkpoint / "checkpoint.pt").is_file()
        return True


CONTROLLERS: dict[str, ControllerSpec] = {
    "fixed": ControllerSpec(
        key="fixed",
        label="Fixed time",
        short_label="Fixed",
        agent=None,
        state=None,
        checkpoint_rel=None,
        fallback_rel=None,
        fixed_time=True,
        description="The network's native static 90 s programme.",
    ),
    "actuated": ControllerSpec(
        key="actuated",
        label="Actuated",
        short_label="Actuated",
        agent="actuated",
        state=None,
        checkpoint_rel=None,
        fallback_rel=None,
        description="Gap-out control driven by the served-axis queue.",
    ),
    "rl_only": ControllerSpec(
        key="rl_only",
        label="S0 DQN RL-only",
        short_label="S0 RL-only",
        agent="dqn",
        state="S0",
        checkpoint_rel=Path("checkpoints") / "rl_only",
        fallback_rel=Path("models") / "rl" / "final_rl_only",
        description="DQN over S0: current counts, queues, speeds and phase.",
    ),
    "hybrid": ControllerSpec(
        key="hybrid",
        label="S0P DQN hybrid",
        short_label="S0P hybrid",
        agent="hybrid_dqn_s0_predictions",
        state="S0P",
        checkpoint_rel=Path("checkpoints") / "hybrid_s0_predictions",
        fallback_rel=Path("models")
        / "rl"
        / "hybrid"
        / "hybrid_dqn_s0_predictions"
        / "medium_seed1042",
        predictor_rel=Path("checkpoints")
        / "hybrid_s0_predictions"
        / "predictor.joblib",
        fallback_predictor_rel=Path("models")
        / "rl"
        / "hybrid"
        / "hybrid_dqn_s0_predictions"
        / "medium_seed1042"
        / "predictor.joblib",
        description=(
            "DQN over S0P: current counts, queues, speeds and phase, "
            "plus four 300 s-ahead forecast inputs."
        ),
        subtitle="S0 + four 300 s predictions",
        compact_subtitle="S0 + predictions",
    ),
}
CONTROLLER_ORDER = tuple(CONTROLLERS)

METRIC_LABELS = {
    "mean_travel_time_s": "Travel time",
    "mean_queue_total": "Queue",
    "mean_waiting_total": "Waiting",
    "throughput_veh_per_h": "Throughput",
    "total_reward": "Reward",
}
METRIC_UNITS = {
    "mean_travel_time_s": "s",
    "mean_queue_total": "veh",
    "mean_waiting_total": "s",
    "throughput_veh_per_h": "veh/h",
    "total_reward": "",
}

# Which direction is "better" for each metric; used to mark the best cell in
# the official summary table and to orient paired comparisons.
METRIC_DIRECTION = {
    "mean_travel_time_s": "lower",
    "mean_queue_total": "lower",
    "mean_waiting_total": "lower",
    "throughput_veh_per_h": "higher",
    "total_reward": "higher",
}

# Recorded replay coverage (see demo/record_replays.py and assets/MANIFEST.json):
# every controller on medium at 300 s for seeds 9001-9004, plus 600 s on 9001.
REPLAY_COVERAGE_NOTE = (
    "Recordings cover the medium scenario: 300 s for all four controllers on "
    "seeds 9001–9004, and 600 s on seed 9001."
)


def controller_color(key: str) -> str:
    return COLORS.get(key, COLORS["muted"])


def results_ready() -> bool:
    return SUMMARY_PATH.is_file() and PAIRED_PATH.is_file()


def forecast_ready() -> bool:
    return FORECAST_PREDICTIONS_PATH.is_file() and FORECAST_FEATURES_PATH.is_file()


def model_selection_ready() -> bool:
    return (
        SL_SELECTION_PATH.is_file()
        and RL_SELECTION_PATH.is_file()
        and RL_SELECTION_PAIRED_PATH.is_file()
    )


def live_ready() -> bool:
    return all(spec.available() for spec in CONTROLLERS.values())


def summary_for(key: str):
    """Return a controller spec, raising a helpful error for unknown keys."""
    try:
        return CONTROLLERS[key]
    except KeyError as exc:
        raise ValueError(
            f"Unknown controller {key!r}; choose from {CONTROLLER_ORDER}"
        ) from exc
