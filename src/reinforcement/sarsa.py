"""Tabular SARSA agent for adaptive traffic signal control.

SARSA is the on-policy counterpart of Q-Learning. The harness only calls
``act(observation)``, so the update happens online inside ``act``: the next
action is selected first, then the previous transition is updated with the
Q-value of that selected action rather than the maximum over all actions.

Keeping the state discretisation, action space, reward and guards identical to
``QLearningAgent`` means the comparison isolates the update rule:

    Q-Learning: Q(s,a) <- Q(s,a) + lr * (r + gamma * max_a' Q(s',a') - Q(s,a))
    SARSA:      Q(s,a) <- Q(s,a) + lr * (r + gamma * Q(s',a') - Q(s,a))

where ``a'`` is the epsilon-greedy action the agent will actually execute in
the next state. Because the environment can refuse a switch during minimum
green, the bootstrap uses ``_executed_action`` so it matches the phase that
really ran.
"""

from __future__ import annotations

from src.reinforcement.environment import Observation
from src.reinforcement.q_learning import QLearningAgent


class SarsaAgent(QLearningAgent):
    """On-policy tabular TD(0) agent sharing Q-Learning's discretisation."""

    name = "sarsa"

    def act(self, observation: Observation) -> int:
        """Choose the next action, update the previous transition, return phase."""
        self._track_served_axis(observation)
        state = self.discretise(observation)
        forced = self._forced_action(observation)

        # SARSA needs the next action before the update. A forced guard action
        # is not sampled, mirroring Q-Learning's guard behaviour.
        action = forced if forced is not None else self._select_action(state)
        executed = self._executed_action(observation, action)

        if executed is None:
            # The max-green rule forced a phase outside the action set, so
            # there is no next action to bootstrap from: drop the pending pair
            # and the new transition instead of inventing an action label.
            self._previous = None
            return self.phase_for(action, observation)

        if self.explore and self._previous is not None:
            self._update(
                self._previous,
                self.reward(observation),
                state,
                next_action=executed,
            )

        self._previous = (state, executed)
        return self.phase_for(action, observation)
