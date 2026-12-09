"""Agent registry shared by the RL training and evaluation entry points.

The project ships tabular Q-Learning, DQN, Double DQN and the hybrid DQN,
registered at the bottom of this module. A new agent is added by writing its
module under ``src/reinforcement/`` and registering a factory here with two
lines::

    from src.reinforcement.agents import register_agent
    from src.reinforcement.my_agent import MyAgent

    register_agent(MyAgent.name, MyAgent)

After that ``python -m src.reinforcement.train --agent my_agent`` and
``python -m src.reinforcement.evaluate --agent my_agent`` work unchanged.

An agent factory is any callable taking one mapping of hyper-parameters and
returning an object with the interface used by the harness:

- ``reset()``                 -- start of an episode
- ``act(observation)``        -- green phase from ``GREEN_PHASES``
- ``save(path)``              -- write a checkpoint, return its path
- ``epsilon`` (optional)      -- reported in the training log; the evaluator
                                 forces it to 0 for greedy runs
- ``explore`` (optional)      -- bool flag; the evaluator forces it to False
- classmethod ``load(path)``  -- used by the evaluator
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

AgentFactory = Callable[[Mapping[str, Any]], Any]

_AGENTS: dict[str, AgentFactory] = {}


def register_agent(name: str, factory: AgentFactory) -> None:
    """Register or replace an agent factory under ``name``."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Agent name must not be empty")
    _AGENTS[key] = factory


def available_agents() -> tuple[str, ...]:
    """Return every registered agent name."""
    return tuple(sorted(_AGENTS))


def make_agent(name: str, config: Mapping[str, Any] | None = None) -> Any:
    """Build an agent by name with its merged configuration block."""
    key = name.strip().lower()
    if key not in _AGENTS:
        raise KeyError(f"Unknown agent {name!r}; choose from {available_agents()}")
    return _AGENTS[key](config or {})


# ---------------------------------------------------------------------------
# Agent registrations
# ---------------------------------------------------------------------------
# Tabular Q-Learning.
from src.reinforcement.q_learning import QLearningAgent  # noqa: E402

# Additional validation comparison: on-policy tabular SARSA.
from src.reinforcement.sarsa import SarsaAgent  # noqa: E402

# Deep Q-Network and Double DQN.
from src.reinforcement.dqn import DQNAgent, DoubleDQNAgent  # noqa: E402

# Hybrid SL + RL controllers over prediction-augmented states (S0P/S1P).
from src.reinforcement.hybrid import (  # noqa: E402
    HybridDQNAgent,
    HybridS0PDoubleDQNAgent,
    HybridS0PDQNAgent,
    HybridS1PDoubleDQNAgent,
)

# Additional validation comparison: REINFORCE policy gradient and longest-queue-first.
from src.reinforcement.reinforce import ReinforceAgent  # noqa: E402
from src.reinforcement.longest_queue_first import LongestQueueFirstAgent  # noqa: E402

# Classical baseline: actuated gap-out controller.
from src.reinforcement.actuated import ActuatedAgent  # noqa: E402

register_agent(QLearningAgent.name, QLearningAgent)
register_agent(SarsaAgent.name, SarsaAgent)
register_agent(ReinforceAgent.name, ReinforceAgent)
register_agent(LongestQueueFirstAgent.name, LongestQueueFirstAgent)
register_agent(ActuatedAgent.name, ActuatedAgent)
register_agent(DQNAgent.name, DQNAgent)
register_agent(DoubleDQNAgent.name, DoubleDQNAgent)
register_agent(HybridDQNAgent.name, HybridDQNAgent)
register_agent(HybridS0PDQNAgent.name, HybridS0PDQNAgent)
# Public name of the final selected hybrid; same S0P DQN class as hybrid_dqn_s0p.
register_agent("hybrid_dqn_s0_predictions", HybridS0PDQNAgent)
register_agent(HybridS0PDoubleDQNAgent.name, HybridS0PDoubleDQNAgent)
register_agent(HybridS1PDoubleDQNAgent.name, HybridS1PDoubleDQNAgent)
