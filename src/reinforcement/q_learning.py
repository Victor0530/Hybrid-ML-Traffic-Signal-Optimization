"""Tabular Q-Learning agent (lane A).

The simplest RL baseline in the lineup (contract_v1 section 8.2): a
discretised state, a Q-table and an epsilon-greedy policy. Every other agent
must beat it.

How it fits the shared harness
------------------------------
``src.reinforcement.train`` only calls ``agent.act(observation)``; it never
passes the reward or the next state back. The agent therefore learns
**online inside ``act``**:

1. discretise the new observation into ``s'``;
2. recompute the step reward from ``s'`` with the same formula and weights as
   the environment, ``-(alpha * total_queue + beta * total_waiting)``;
3. apply the TD update to the previous ``(s, a)``;
4. choose the next action epsilon-greedily and remember ``(s', a')``.

The last transition of each episode has no next call to ``act`` and is
dropped by ``reset``. Episodes end on a time limit (truncation), so no
transition is ever treated as terminal.

Actions are returned as green phase **numbers** (0, 2, 4, 6) because
``TrafficEnvironment.step`` validates phase numbers. ``allowed_phases`` can
restrict the agent to a subset, e.g. ``[0, 4]``: since contract-v2 the
environment runs the protected-left flush on every through-to-through switch,
so the agent only decides "hold or switch axis". When a switch is requested
before ``min_green`` the environment keeps the current green, and the TD
update is credited to that executed action, not the ignored request.

``min_hold`` (seconds, default 0) is an agent-side minimum green: while an
allowed green is younger than ``min_hold`` the agent must keep it, and the TD
target bootstraps from that forced hold rather than from the max over
actions it cannot take. Each axis switch costs 12 s of clearance, and the
tuning sweep (``src.analysis.q_learning_sweep``) found ``min_hold: 30`` to be
the single most effective setting. The reward is unchanged.

State discretisation
--------------------
* queue length binned by ``queue_bins``, either per approach (N, S, E, W;
  ``queue_mode: approach``) or summed per axis (N+S, E+W;
  ``queue_mode: axis``);
* the current signal phase (0-7);
* for ``S1`` only: ``time_in_phase`` binned by ``time_bins``.

``relative`` mode (the selected configuration) uses the axis sums but
orders them as (served axis, waiting axis), replaces the phase by its role
inside its axis (0 through, 1/3 yellow, 2 protected left) and turns the two
actions into hold/switch. A north-south state and its east-west mirror image
share one table entry, so the agent cannot ignore one road; it requires
``allowed_phases: [0, 4]``.

``axis`` mode keeps the table small — six edges (7 levels) give
7**2 * 8 = 392 S0 states, and the eight edges shipped in
``configs/rl_agents.yaml`` (9 levels) give 9**2 * 8 = 648 — so it is
visited densely; ``approach`` mode with 5 levels allows up to
5**4 * 8 = 5,000 S0 states. ``relative`` mode halves the queue
dimension to (served, waiting) and the phase to four axis roles. Only
visited states are stored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.reinforcement.environment import GREEN_PHASES, Observation, load_rl_config
from src.utils.reproducibility import (
    capture_rng_state,
    decode_rng_state,
    encode_rng_state,
    restore_rng_state,
)

CHECKPOINT_NAME = "checkpoint.npz"
SUPPORTED_STATES = ("S0", "S1")
QUEUE_MODES = ("approach", "axis", "relative")
# Through green of each axis; phases 0-3 belong to north-south, 4-7 to east-west.
THROUGH_GREEN = {"NS": 0, "EW": 4}


def axis_of_phase(phase: int) -> str:
    return "NS" if int(phase) < 4 else "EW"


def _validated_bins(name: str, values: Any) -> list[float]:
    """Validate discretisation edges before they reach ``np.digitize``.

    NaNs silently make ``np.digitize`` return an out-of-range level, and
    duplicate or descending edges collapse states or produce a non-monotone
    mapping. Rejecting them at construction keeps a malformed config from
    training a subtly wrong table.
    """
    edges = [float(value) for value in values]
    array = np.asarray(edges, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(array < 0):
        raise ValueError(f"{name} must contain only non-negative values")
    if np.any(np.diff(array) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return edges


DEFAULTS: dict[str, Any] = {
    "state": "S0",
    "learning_rate": 0.1,
    "gamma": 0.95,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay": 0.98,  # multiplicative, applied once per episode
    "queue_mode": "axis",
    "queue_bins": [2, 4, 7, 11, 16, 25],
    "time_bins": [10, 20, 40],
    "allowed_phases": list(GREEN_PHASES),
    "min_hold": 0.0,  # seconds the agent keeps an allowed green before it may switch
    "max_red": 0.0,  # seconds the waiting axis may stay red before a forced switch (0 = off)
    "seed": 42,
}


class QLearningAgent:
    """Epsilon-greedy tabular Q-Learning over a discretised traffic state."""

    name = "q_learning"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        params = dict(DEFAULTS)
        params.update({key: value for key, value in dict(config or {}).items() if value is not None})

        self.state = str(params["state"]).upper()
        if self.state not in SUPPORTED_STATES:
            raise ValueError(
                f"Q-Learning supports states {SUPPORTED_STATES}, got {self.state!r}; "
                "S2 needs SL predictions and belongs to the hybrid stage"
            )
        self.learning_rate = float(params["learning_rate"])
        self.gamma = float(params["gamma"])
        self.epsilon_start = float(params["epsilon_start"])
        self.epsilon_end = float(params["epsilon_end"])
        self.epsilon_decay = float(params["epsilon_decay"])
        self.queue_mode = str(params["queue_mode"]).lower()
        if self.queue_mode not in QUEUE_MODES:
            raise ValueError(f"queue_mode must be one of {QUEUE_MODES}")
        self.queue_bins = _validated_bins("queue_bins", params["queue_bins"])
        self.time_bins = _validated_bins("time_bins", params["time_bins"])
        self.seed = int(params["seed"])
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")

        self.allowed_phases = tuple(int(phase) for phase in params["allowed_phases"])
        if not self.allowed_phases or len(set(self.allowed_phases)) != len(self.allowed_phases):
            raise ValueError("allowed_phases must be a non-empty list without duplicates")
        if any(phase not in GREEN_PHASES for phase in self.allowed_phases):
            raise ValueError(f"allowed_phases must be drawn from {GREEN_PHASES}")
        if self.queue_mode == "relative" and set(self.allowed_phases) != set(THROUGH_GREEN.values()):
            raise ValueError("queue_mode 'relative' uses hold/switch actions and needs allowed_phases [0, 4]")

        # Reward weights and min_green default to the frozen environment
        # contract so the agent optimises exactly the reward the environment
        # reports and knows when the environment ignores a switch.
        contract = load_rl_config()
        reward = contract.get("reward") or {}
        environment = contract.get("environment") or {}
        self.reward_alpha = float(params.get("reward_alpha", reward.get("alpha", 1.0)))
        self.reward_beta = float(params.get("reward_beta", reward.get("beta", 0.1)))
        self.min_green = float(params.get("min_green", environment.get("min_green", 5)))
        self.max_green = float(
            params.get("max_green", environment.get("max_green", 60.0))
        )
        self.min_hold = float(params["min_hold"])
        if self.min_hold < 0:
            raise ValueError("min_hold must be non-negative")
        self.max_red = float(params["max_red"])
        if self.max_red < 0:
            raise ValueError("max_red must be non-negative")
        if self.max_green <= 0:
            raise ValueError("max_green must be positive")

        self.n_actions = len(self.allowed_phases)
        self.q_table: dict[tuple[int, ...], np.ndarray] = {}
        self.epsilon = self.epsilon_start
        self.explore = True
        self.episodes_seen = 0
        self.updates = 0
        self.unseen_greedy_states = 0
        self._rng = np.random.default_rng(self.seed)
        self._previous: tuple[tuple[int, ...], int] | None = None
        self._served_axis: str | None = None
        self._served_since = 0.0

    # ------------------------------------------------------------------
    # Harness interface
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Start an episode: drop the pending transition and decay epsilon."""
        self._previous = None
        self._served_axis = None
        if self.explore and self.episodes_seen > 0:
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.episodes_seen += 1

    def act(self, observation: Observation) -> int:
        """Learn from the previous step, then return a green phase number."""
        self._track_served_axis(observation)
        state = self.discretise(observation)
        forced = self._forced_action(observation)
        if self.explore and self._previous is not None:
            self._update(self._previous, self.reward(observation), state, next_action=forced)

        if forced is not None:
            # Agent-side rule (minimum hold or maximum red): only one action is
            # legal, so no exploration or greedy choice is made.
            action = forced
        else:
            action = self._select_action(state)
        executed = self._executed_action(observation, action)
        # An unrepresentable forced phase has no honest action label; drop the
        # transition instead of storing the requested hold as if it ran.
        self._previous = None if executed is None else (state, executed)
        return self.phase_for(action, observation)

    def phase_for(self, action: int, observation: Observation) -> int:
        """Contract green phase for an action index.

        ``axis``/``approach``: index into ``allowed_phases``. ``relative``:
        0 = hold the served axis, 1 = switch to the other axis, translated to
        the through green of that axis (0 or 4).
        """
        if self.queue_mode != "relative":
            return self.allowed_phases[action]
        served = axis_of_phase(observation.phase)
        target = served if action == 0 else ("EW" if served == "NS" else "NS")
        return THROUGH_GREEN[target]

    def action_for(self, phase: int, observation: Observation) -> int:
        """Inverse of :meth:`phase_for` for an allowed green phase."""
        if self.queue_mode != "relative":
            return self.allowed_phases.index(int(phase))
        return 0 if int(phase) == self.phase_for(0, observation) else 1

    def save(self, path: str | Path) -> Path:
        """Write the Q-table, configuration and RNG state to ``checkpoint.npz``."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / CHECKPOINT_NAME
        keys = sorted(self.q_table)
        width = len(keys[0]) if keys else len(self._state_shape())
        np.savez(
            target,
            states=np.asarray(keys, dtype=np.int64).reshape(len(keys), width),
            values=np.asarray([self.q_table[key] for key in keys], dtype=float).reshape(
                len(keys), self.n_actions
            ),
            config=np.asarray(json.dumps(self.config())),
            epsilon=np.asarray(self.epsilon),
            episodes_seen=np.asarray(self.episodes_seen),
            updates=np.asarray(self.updates),
            # RNG state lets a resumed run reproduce the exploration and
            # tie-breaking sequence. The extra fields are optional on load so
            # checkpoints written before they were added still work.
            rng_state=np.asarray(encode_rng_state(capture_rng_state()) or ""),
            numpy_generator_state=np.asarray(
                json.dumps(self._rng.bit_generator.state, sort_keys=True)
            ),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "QLearningAgent":
        """Restore an agent from a checkpoint file or the directory holding it."""
        target = Path(path)
        if target.is_dir():
            target = target / CHECKPOINT_NAME
        if not target.is_file():
            raise FileNotFoundError(f"No Q-Learning checkpoint at {target}")
        with np.load(target, allow_pickle=False) as data:
            agent = cls(json.loads(str(data["config"])))
            agent.q_table = {
                tuple(int(value) for value in key): np.array(row, dtype=float)
                for key, row in zip(data["states"], data["values"])
            }
            agent.epsilon = float(data["epsilon"])
            agent.episodes_seen = int(data["episodes_seen"])
            agent.updates = int(data["updates"])
            # Old checkpoints have no RNG fields: leave the seed-initialised
            # RNG untouched so their behaviour is unchanged.
            if "rng_state" in data:
                restore_rng_state(decode_rng_state(data["rng_state"]))
            if "numpy_generator_state" in data:
                agent._rng.bit_generator.state = json.loads(
                    str(data["numpy_generator_state"])
                )
        return agent

    # ------------------------------------------------------------------
    # Q-Learning internals
    # ------------------------------------------------------------------
    def config(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "queue_mode": self.queue_mode,
            "queue_bins": self.queue_bins,
            "time_bins": self.time_bins,
            "allowed_phases": list(self.allowed_phases),
            "min_green": self.min_green,
            "min_hold": self.min_hold,
            "max_red": self.max_red,
            "max_green": self.max_green,
            "reward_alpha": self.reward_alpha,
            "reward_beta": self.reward_beta,
            "seed": self.seed,
        }

    def _state_shape(self) -> tuple[int, ...]:
        queue_levels = len(self.queue_bins) + 1
        phase_levels = 4 if self.queue_mode == "relative" else 8
        shape = (queue_levels,) * (4 if self.queue_mode == "approach" else 2) + (phase_levels,)
        if self.state == "S1":
            shape += (len(self.time_bins) + 1,)
        return shape

    def discretise(self, observation: Observation) -> tuple[int, ...]:
        """Map an observation to a hashable tuple of bin indices."""
        queues = np.asarray(observation.queues, dtype=float)
        phase = int(observation.phase)
        if self.queue_mode in ("axis", "relative"):
            # Directions are ordered N, S, E, W: sum each axis.
            queues = np.array([queues[0] + queues[1], queues[2] + queues[3]])
        if self.queue_mode == "relative":
            # Axis-symmetric view: (served axis, waiting axis) and the phase's
            # role inside its axis (0 through, 1/3 yellow, 2 protected left),
            # so mirrored NS/EW situations share one table entry.
            if axis_of_phase(phase) == "EW":
                queues = queues[::-1]
            phase = phase % 4
        queues = np.digitize(queues, self.queue_bins)
        key = tuple(int(level) for level in queues) + (phase,)
        if self.state == "S1":
            key += (int(np.digitize(float(observation.time_in_phase), self.time_bins)),)
        return key

    def reward(self, observation: Observation) -> float:
        """Same reward the environment reports for the step ending here."""
        return -(
            self.reward_alpha * observation.total_queue
            + self.reward_beta * observation.total_waiting
        )

    def q_values(self, state: tuple[int, ...]) -> np.ndarray:
        values = self.q_table.get(state)
        if values is None:
            values = np.zeros(self.n_actions, dtype=float)
            self.q_table[state] = values
        return values

    def _update(
        self,
        previous: tuple[tuple[int, ...], int],
        reward: float,
        next_state: tuple[int, ...],
        next_action: int | None = None,
    ) -> None:
        """TD(0) update; ``next_action`` pins the bootstrap to a forced hold."""
        state, action = previous
        values = self.q_values(state)
        next_values = self.q_values(next_state)
        bootstrap = float(np.max(next_values)) if next_action is None else float(next_values[next_action])
        target = reward + self.gamma * bootstrap
        values[action] += self.learning_rate * (target - values[action])
        self.updates += 1

    def _executed_action(self, observation: Observation, action: int) -> int | None:
        """Index of the action the environment will actually execute.

        The environment ignores a switch requested before ``min_green`` has
        elapsed and keeps the current green, so the kept phase is credited
        instead of the ignored request. At ``max_green`` it instead forces the
        next green in programme order; when that phase is outside
        ``allowed_phases`` (the usual through-green case: 0 -> 2 and
        4 -> 6) no action index describes what ran. ``None`` then asks the
        caller to drop the transition rather than mislabel it as a hold.
        """
        current = int(observation.phase)
        elapsed = float(observation.time_in_phase)
        if current in GREEN_PHASES and elapsed >= self.max_green:
            index = GREEN_PHASES.index(current)
            forced = GREEN_PHASES[(index + 1) % len(GREEN_PHASES)]
            if forced not in self.allowed_phases:
                return None
            return self.action_for(forced, observation)
        if (
            current in self.allowed_phases
            and self.phase_for(action, observation) != current
            and elapsed < self.min_green
        ):
            return self.action_for(current, observation)
        return action

    def _track_served_axis(self, observation: Observation) -> None:
        """Remember when the currently served axis took the right of way.

        Phases 0-3 serve north-south (including its clearance), 4-7
        east-west, so the waiting axis has been red since this time.
        """
        axis = axis_of_phase(observation.phase)
        if axis != self._served_axis:
            self._served_axis = axis
            self._served_since = float(observation.simulation_time)

    def waiting_red_seconds(self, observation: Observation) -> float:
        """Seconds the waiting axis has been red, as seen at decision points."""
        return float(observation.simulation_time) - self._served_since

    def _forced_action(self, observation: Observation) -> int | None:
        """Action imposed by an agent-side rule, or None for a free choice.

        * ``max_red`` (if > 0) wins: once the waiting axis has been red for
          ``max_red`` seconds the agent switches to it, provided the current
          green is past the environment's ``min_green`` (otherwise the
          request would be ignored). Decisions are 15 s apart and a switch
          costs up to 12 s of clearance, so the realised red can exceed
          ``max_red`` by up to about 27 s.
        * ``min_hold``: keep a green younger than ``min_hold``.
        """
        phase = int(observation.phase)
        if phase not in self.allowed_phases:
            return None
        if (
            self.max_red > 0
            and float(observation.time_in_phase) >= self.min_green
            and self.waiting_red_seconds(observation) >= self.max_red
        ):
            other = "EW" if axis_of_phase(phase) == "NS" else "NS"
            target = THROUGH_GREEN[other]
            if target in self.allowed_phases:
                return self.action_for(target, observation)
        if self._must_hold(observation):
            return self.action_for(phase, observation)
        return None

    def _must_hold(self, observation: Observation) -> bool:
        """True while the current allowed green is younger than ``min_hold``.

        ``min_hold`` is an agent-side design parameter (PLAN section 8.7,
        green-duration choices): each axis switch costs 12 s of clearance, so
        forbidding very short greens removes phase chatter without changing
        the contract reward. ``0`` disables it.
        """
        return (
            self.min_hold > 0
            and int(observation.phase) in self.allowed_phases
            and float(observation.time_in_phase) < self.min_hold
        )

    def _select_action(self, state: tuple[int, ...]) -> int:
        if self.explore and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        if not self.explore and state not in self.q_table:
            # Greedy evaluation on a state never visited in training: count it
            # as a diagnostic and do not grow the table.
            self.unseen_greedy_states += 1
            return int(self._rng.integers(self.n_actions))
        values = self.q_values(state)
        best = np.flatnonzero(values == values.max())
        return int(self._rng.choice(best))
