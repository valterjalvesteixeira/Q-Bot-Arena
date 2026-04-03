"""Q-learning agent for Q-Bot Arena."""

from __future__ import annotations

import random

from src.config import (
    ACTION_NAMES,
    DISCOUNT_FACTOR,
    EPSILON,
    EPSILON_DECAY,
    LEARNING_RATE,
    MIN_EPSILON,
)


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy action selection."""

    def __init__(
        self,
        action_size: int,
        state_size: int,
        learning_rate: float = LEARNING_RATE,
        discount_factor: float = DISCOUNT_FACTOR,
        epsilon: float = EPSILON,
        epsilon_decay: float = EPSILON_DECAY,
        min_epsilon: float = MIN_EPSILON,
        random_seed: int | None = None,
    ) -> None:
        self.action_size = action_size
        self.state_size = state_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.random_seed = random_seed
        self.rng = random.Random(self.random_seed)

        self.q_table = [
            [0.0 for _ in range(self.action_size)]
            for _ in range(self.state_size)
        ]

        self.action_names = ACTION_NAMES.copy()

    def _validate_state(self, state: int) -> None:
        """Validate that a state index is inside the Q-table range."""
        if not 0 <= state < self.state_size:
            raise ValueError(
                f"Invalid state index {state}. Expected range: 0 to {self.state_size - 1}."
            )

    def _get_best_actions(self, state: int) -> list[int]:
        """Return all actions tied for the highest Q-value in a state."""
        q_values = self.q_table[state]
        best_value = max(q_values)

        return [
            action_index
            for action_index, value in enumerate(q_values)
            if value == best_value
        ]

    def choose_action(self, state: int, training: bool = True) -> int:
        """Choose an action using an epsilon-greedy policy."""
        self._validate_state(state)

        if training and self.rng.random() < self.epsilon:
            return self.rng.randint(0, self.action_size - 1)

        best_actions = self._get_best_actions(state)
        return self.rng.choice(best_actions)

    def update_q_value(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
    ) -> None:
        """Apply the standard Q-learning update rule."""
        self._validate_state(state)
        self._validate_state(next_state)

        current_q = self.q_table[state][action]
        best_next_q = max(self.q_table[next_state])

        updated_q = current_q + self.learning_rate * (
            reward + self.discount_factor * best_next_q - current_q
        )

        self.q_table[state][action] = updated_q

    def decay_epsilon(self) -> None:
        """Decay exploration rate after each training episode."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)