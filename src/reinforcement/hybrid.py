"""Hybrid SL + RL agent: DQN over prediction-augmented states (S0P or S1P).

The supervised model was trained on 5 s observations with a 300 s horizon,
while the RL harness makes a decision every 15 s. This wrapper bridges the two
cadences:

1. keep a rolling 300 s history at 5 s resolution, linearly interpolating the
   queue/speed/waiting/occupancy observations between decisions;
2. build the exact F4 feature frame used by the SL pipeline;
3. ask the predictor for one future count per approach;
4. attach those four values to the observation and delegate the decision to a
   normal :class:`~src.reinforcement.dqn.DQNAgent` running in S0P or S1P.

``S1P`` is the renamed original 25-value hybrid state (the old ``S2``); ``S0P``
is the 24-value variant that keeps the raw time-in-phase scalar out of the RL
policy input. The default hybrid state stays S1P so historical checkpoints and
the existing ``hybrid_dqn`` configuration keep loading.

Until a full 300 s history exists the wrapper falls back to persistence
(current counts) so the first minutes of an episode remain well-defined.

Before the first decision the saved predictor is validated: its feature names
must equal the F4 ordering and its metadata must declare a 300 s horizon at
5 s sampling. A mismatched artifact raises ``ValueError`` at load time instead
of silently producing misaligned predictions.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from src.preprocessing.features import DIRECTIONS, build_features, feature_columns
from src.reinforcement.dqn import CHECKPOINT_NAME, DQNAgent
from src.reinforcement.environment import Observation, canonical_state
from src.supervised.predictor import Predictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTOR = (
    PROJECT_ROOT
    / "models"
    / "sl"
    / "F4"
    / "xgboost"
    / "predictor.joblib"
)
SAMPLE_SECONDS = 5
HISTORY_SECONDS = 300
HISTORY_SAMPLES = HISTORY_SECONDS // SAMPLE_SECONDS + 1
FEATURE_SET = "F4"
# The SL target is the vehicle count this many seconds after the observation.
# It must equal `simulation.prediction_horizon` in configs/traffic_scenarios.yaml
# and the `horizon_seconds` metadata written into every saved predictor.
PREDICTION_HORIZON = HISTORY_SECONDS


def _interpolate(
    previous: Observation,
    current: Observation,
    timestamp: float,
) -> Observation:
    """Linearly interpolate the continuous fields at one 5 s timestamp."""
    span = max(current.simulation_time - previous.simulation_time, 1e-9)
    fraction = min(max((timestamp - previous.simulation_time) / span, 0.0), 1.0)

    def blend(left: Sequence[float], right: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            float(a) + (float(b) - float(a)) * fraction
            for a, b in zip(left, right, strict=True)
        )

    counts = blend(previous.counts, current.counts)
    queues = blend(previous.queues, current.queues)
    speeds = blend(previous.speeds, current.speeds)
    waiting = blend(previous.waiting, current.waiting)
    occupancy = blend(
        previous.occupancy or (0.0,) * len(DIRECTIONS),
        current.occupancy or (0.0,) * len(DIRECTIONS),
    )

    # The current phase start is known exactly from time_in_phase. Samples
    # before it belong to the previous phase; samples after it to the current
    # one. This keeps phase one-hot and elapsed-time features causal.
    current_start = current.simulation_time - current.time_in_phase
    if timestamp >= current_start:
        phase = current.phase
        phase_duration = current.phase_duration
        time_in_phase = timestamp - current_start
    else:
        phase = previous.phase
        phase_duration = previous.phase_duration
        time_in_phase = previous.time_in_phase + (
            timestamp - previous.simulation_time
        )

    return Observation(
        simulation_time=float(timestamp),
        phase=int(phase),
        time_in_phase=float(max(time_in_phase, 0.0)),
        phase_duration=float(phase_duration),
        counts=counts,
        queues=queues,
        speeds=speeds,
        waiting=waiting,
        occupancy=occupancy,
    )


def _feature_frame(samples: Sequence[Observation]) -> pd.DataFrame:
    """Build the raw long frame that ``build_features`` expects."""
    rows: list[dict[str, Any]] = []
    for sample in samples:
        occupancy = sample.occupancy or (0.0,) * len(DIRECTIONS)
        for index, direction in enumerate(DIRECTIONS):
            count = float(sample.counts[index])
            rows.append(
                {
                    "run_id": "hybrid",
                    "scenario": "hybrid",
                    "seed": 0,
                    "simulation_time": float(sample.simulation_time),
                    "direction": direction,
                    "vehicle_count": count,
                    "mean_speed": float(sample.speeds[index]),
                    "queue_length": float(sample.queues[index]),
                    "waiting_time": float(sample.waiting[index]),
                    "occupancy": float(occupancy[index]),
                    "traffic_light_phase": int(sample.phase),
                    "phase_duration": float(sample.phase_duration),
                    "time_in_phase": float(sample.time_in_phase),
                    "no_vehicles": int(count == 0.0),
                    "sensor_missing": 0,
                    "departed_count": 0,
                    "arrived_count": 0,
                    "target_vehicle_count": 0.0,
                }
            )
    return pd.DataFrame(rows)


def build_prediction_window(
    samples: Sequence[Observation],
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Return one F4 feature row per direction for the newest timestamp."""
    if not samples:
        raise ValueError("At least one observation is required")
    featured = build_features(_feature_frame(samples))
    newest = featured["simulation_time"].max()
    window = featured.loc[featured["simulation_time"] == newest]
    missing = [name for name in feature_names if name not in window.columns]
    if missing:
        raise ValueError(
            "Hybrid feature frame is missing SL features: " + ", ".join(missing)
        )
    return window.loc[:, ["direction", *feature_names]].reset_index(drop=True)


class HybridDQNAgent(DQNAgent):
    """DQN whose four predictions come from the frozen SL model.

    ``default_state`` preserves the historical S1P (formerly S2) behaviour;
    subclasses select their own state while sharing the predictor and history
    machinery.
    """

    name = "hybrid_dqn"
    default_state = "S1P"
    # Specialised subclasses pin their state; the base hybrid accepts the
    # configured state (falling back to the historical S1P).
    state_override: str | None = None

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        params = dict(config or {})
        requested = (
            self.state_override
            or params.get("state")
            or self.default_state
        )
        params["state"] = canonical_state(str(requested))
        predictor_path = params.get("predictor_path") or DEFAULT_PREDICTOR
        self.predictor_path = Path(predictor_path)
        if not self.predictor_path.is_absolute():
            self.predictor_path = PROJECT_ROOT / self.predictor_path
        if not self.predictor_path.is_file():
            raise FileNotFoundError(
                f"Hybrid agent needs the SL predictor at {self.predictor_path}"
            )
        self.predictor = Predictor.load(self.predictor_path)
        super().__init__(params)
        self._validate_predictor()
        self._samples: list[Observation] = []
        self._last_observation: Observation | None = None
        self.last_predictions: tuple[float, ...] | None = None

    # ------------------------------------------------------------------
    # Harness interface
    # ------------------------------------------------------------------
    def reset(self) -> None:
        super().reset()
        self._samples = []
        self._last_observation = None
        self.last_predictions = None

    def act(self, observation: Observation) -> int:
        self._append_history(observation)
        predictions = self._predict(observation)
        self.last_predictions = predictions
        augmented = replace(observation, predictions=predictions)
        return super().act(augmented)

    def save(self, path: str | Path) -> Path:
        target = super().save(path)
        self.predictor.save(Path(path) / "predictor.joblib")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "HybridDQNAgent":
        target = Path(path)
        if target.is_dir():
            target = target / CHECKPOINT_NAME
        if not target.is_file():
            raise FileNotFoundError(f"No hybrid checkpoint at {target}")
        payload = torch.load(target, map_location="cpu", weights_only=False)
        config = json.loads(str(payload["config"]))
        # Old checkpoints store the legacy ``S2`` name; normalise before the
        # constructor validates the state and builds the 25-value network.
        config["state"] = canonical_state(
            str(config.get("state") or payload.get("state") or cls.default_state)
        )
        local_predictor = target.parent / "predictor.joblib"
        if local_predictor.is_file():
            config["predictor_path"] = str(local_predictor)
        agent = cls(config)
        agent.online.load_state_dict(payload["online"])
        agent.target.load_state_dict(payload["target"])
        agent.optimizer.load_state_dict(payload["optimizer"])
        agent.epsilon = float(payload["epsilon"])
        agent.episodes_seen = int(payload["episodes_seen"])
        agent.updates = int(payload["updates"])
        agent.transitions = int(payload.get("transitions", 0))
        agent._restore_checkpoint_rng(payload)
        return agent

    def config(self) -> dict[str, Any]:
        config = super().config()
        config["predictor_path"] = str(self.predictor_path)
        return config

    # ------------------------------------------------------------------
    # Hybrid internals
    # ------------------------------------------------------------------
    def _validate_predictor(self) -> None:
        """Fail fast if the frozen SL model breaks the runtime contract.

        A predictor trained on a different feature set, a reordered feature
        matrix, a different prediction horizon or a different sampling interval
        would silently feed the DQN numbers that mean something else. The
        hybrid therefore refuses to start unless the artifact declares the
        same contract the wrapper implements.
        """
        expected = tuple(feature_columns(FEATURE_SET))
        actual = tuple(self.predictor.feature_names)
        if actual != expected:
            raise ValueError(
                "Hybrid SL predictor does not match the runtime feature contract: "
                f"expected {FEATURE_SET} ({len(expected)} columns) in canonical "
                f"order, got {len(actual)} columns from {self.predictor_path}. "
                "Re-save the predictor with src.supervised.train."
            )

        metadata = self.predictor.metadata
        declared_set = metadata.get("feature_set")
        if declared_set is not None and str(declared_set) != FEATURE_SET:
            raise ValueError(
                f"Hybrid SL predictor {self.predictor_path} declares "
                f"feature_set={declared_set!r}; the wrapper builds {FEATURE_SET}."
            )

        required = {
            "horizon_seconds": PREDICTION_HORIZON,
            "sample_seconds": SAMPLE_SECONDS,
        }
        for key, expected_value in required.items():
            if key not in metadata:
                raise ValueError(
                    f"Hybrid SL predictor {self.predictor_path} is missing "
                    f"{key!r} metadata, so its {key.replace('_', ' ')} cannot be "
                    "verified. Re-save it with src.supervised.train."
                )
            if int(metadata[key]) != expected_value:
                raise ValueError(
                    f"Hybrid SL predictor {self.predictor_path} declares "
                    f"{key}={metadata[key]!r}; the hybrid requires "
                    f"{expected_value}."
                )

    def _append_history(self, observation: Observation) -> None:
        """Fill the 5 s history between the previous and current decision."""
        previous = self._last_observation
        if previous is None:
            self._samples = [observation]
        else:
            start = previous.simulation_time
            stop = observation.simulation_time
            step = float(SAMPLE_SECONDS)
            timestamp = start + step
            while timestamp < stop - 1e-9:
                self._samples.append(_interpolate(previous, observation, timestamp))
                timestamp += step
            if stop > self._samples[-1].simulation_time + 1e-9:
                self._samples.append(observation)
        self._samples = self._samples[-HISTORY_SAMPLES:]
        self._last_observation = observation

    def _predict(self, observation: Observation) -> tuple[float, ...]:
        """Predict four future counts, or persist current counts while warming up."""
        if len(self._samples) < HISTORY_SAMPLES:
            return tuple(float(value) for value in observation.counts)
        window = build_prediction_window(self._samples, self.predictor.feature_names)
        predicted = self.predictor.predict(window)
        return tuple(
            max(0.0, float(predicted[direction])) for direction in DIRECTIONS
        )

    def prediction_vector(self, observation: Observation) -> np.ndarray:
        """Expose the four-value prediction block for diagnostics and tests."""
        self._append_history(observation)
        return np.asarray(self._predict(observation), dtype=float)


class HybridS0PDQNAgent(HybridDQNAgent):
    """Hybrid DQN in S0P: S0 plus four predictions, no raw time scalar."""

    name = "hybrid_dqn_s0p"
    default_state = "S0P"
    state_override = "S0P"
    double = False


class HybridS0PDoubleDQNAgent(HybridS0PDQNAgent):
    """S0P hybrid with the decoupled Double DQN target."""

    name = "hybrid_double_dqn_s0p"
    double = True


class HybridS1PDoubleDQNAgent(HybridDQNAgent):
    """S1P hybrid (the renamed legacy S2) with the Double DQN target."""

    name = "hybrid_double_dqn_s1p"
    default_state = "S1P"
    state_override = "S1P"
    double = True
