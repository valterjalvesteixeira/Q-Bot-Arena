"""Grid environment for Q-Bot Arena."""

from __future__ import annotations

import random
from collections import deque

from src.config import (
    ACTIONS,
    EMPTY_REWARD,
    EXIT_REWARD,
    ROBOT_TYPES,
    TRAP_PENALTY,
    TREASURE_EXIT_BONUS,
    TREASURE_REWARD,
)

BONUS_COIN_REWARD = 8


class TreasureGridEnv:
    """Grid-based reinforcement learning environment."""

    def __init__(
        self,
        stochastic_probability: float = 0.0,
        robot_type: str = "wheels",
        rows: int = 10,
        cols: int = 10,
        trap_count: int = 10,
        random_seed: int | None = None,
        enable_bonus_coin: bool = False,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.action_size = len(ACTIONS)
        self.base_state_size = self.rows * self.cols
        self.state_size = self.base_state_size * 4

        if robot_type not in ROBOT_TYPES:
            robot_type = "wheels"

        self.robot_type = robot_type
        self.robot_config = ROBOT_TYPES[self.robot_type]

        self.stochastic_probability = max(0.0, min(1.0, stochastic_probability))
        self.random_seed = random_seed
        self.enable_bonus_coin = enable_bonus_coin
        self.rng = random.Random(self.random_seed)

        self.start_position = (0, 0)
        self.exit_position = (self.rows - 1, self.cols - 1)
        self.treasure_position = (self.rows // 2, self.cols // 2)

        self.trap_count = self._clamp_trap_count(trap_count)
        self.trap_positions = self._generate_valid_traps()
        self.bonus_coin_position = (
            self._generate_bonus_coin_position() if self.enable_bonus_coin else None
        )

        self.max_steps = 40

        self.agent_position = self.start_position
        self.has_treasure = False
        self.has_bonus_coin = False
        self.trap_hit = False
        self.steps_taken = 0
        self.done = False

        self.visit_counts = [
            [0 for _ in range(self.cols)]
            for _ in range(self.rows)
        ]

    def _clamp_trap_count(self, trap_count: int) -> int:
        """Clamp trap count to the maximum feasible number of cells."""
        reserved_cells = 3  # start, treasure, exit
        if self.enable_bonus_coin:
            reserved_cells += 1

        protected_cells = len(self._get_protected_cells())
        max_traps = max(0, self.rows * self.cols - max(reserved_cells, protected_cells))
        return max(0, min(trap_count, max_traps))

    def _is_valid_position(self, row: int, col: int) -> bool:
        """Check whether a cell lies inside the grid."""
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _get_neighbors(self, position: tuple[int, int]) -> list[tuple[int, int]]:
        """Return valid orthogonal neighbors for a given cell."""
        row, col = position
        neighbors: list[tuple[int, int]] = []

        for move_row, move_col in ACTIONS.values():
            next_row = row + move_row
            next_col = col + move_col
            if self._is_valid_position(next_row, next_col):
                neighbors.append((next_row, next_col))

        return neighbors

    def _get_cells_within_manhattan_radius(
        self,
        center: tuple[int, int],
        radius: int,
    ) -> set[tuple[int, int]]:
        """Return valid cells within a Manhattan radius of a center cell."""
        center_row, center_col = center
        cells: set[tuple[int, int]] = set()

        for row in range(self.rows):
            for col in range(self.cols):
                if abs(row - center_row) + abs(col - center_col) <= radius:
                    cells.add((row, col))

        return cells

    def _get_protected_cells(self) -> set[tuple[int, int]]:
        """
        Return cells where traps are not allowed.

        Protection strength adapts to grid size so that small maps remain playable
        without forcing all traps into one distant corner.
        """
        protected = {
            self.start_position,
            self.exit_position,
            self.treasure_position,
        }

        small_map = self.rows <= 8 or self.cols <= 8

        if small_map:
            protected.update(self._get_neighbors(self.start_position))
            protected.update(self._get_neighbors(self.exit_position))
        else:
            protected.update(
                self._get_cells_within_manhattan_radius(self.start_position, 2)
            )
            protected.update(
                self._get_cells_within_manhattan_radius(self.exit_position, 1)
            )

        return protected

    def _get_available_trap_positions(self) -> list[tuple[int, int]]:
        """Return all cells eligible for trap placement."""
        protected_cells = self._get_protected_cells()

        return [
            (row, col)
            for row in range(self.rows)
            for col in range(self.cols)
            if (row, col) not in protected_cells
        ]

    def _has_path(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        blocked_cells: set[tuple[int, int]],
    ) -> bool:
        """Breadth-first search to verify if a path exists."""
        if start == goal:
            return True

        if start in blocked_cells or goal in blocked_cells:
            return False

        queue: deque[tuple[int, int]] = deque([start])
        visited = {start}

        while queue:
            current = queue.popleft()

            for neighbor in self._get_neighbors(current):
                if neighbor in visited or neighbor in blocked_cells:
                    continue

                if neighbor == goal:
                    return True

                visited.add(neighbor)
                queue.append(neighbor)

        return False

    def _count_reachable_cells(
        self,
        start: tuple[int, int],
        blocked_cells: set[tuple[int, int]],
    ) -> int:
        """Count how many free cells are reachable from a start cell."""
        if start in blocked_cells:
            return 0

        queue: deque[tuple[int, int]] = deque([start])
        visited = {start}

        while queue:
            current = queue.popleft()

            for neighbor in self._get_neighbors(current):
                if neighbor in visited or neighbor in blocked_cells:
                    continue

                visited.add(neighbor)
                queue.append(neighbor)

        return len(visited)

    def _count_adjacent_traps(
        self,
        position: tuple[int, int],
        trap_positions: set[tuple[int, int]],
    ) -> int:
        """Count orthogonally adjacent traps for a cell."""
        count = 0
        row, col = position

        for d_row, d_col in ACTIONS.values():
            next_row = row + d_row
            next_col = col + d_col
            neighbor = (next_row, next_col)

            if self._is_valid_position(next_row, next_col) and neighbor in trap_positions:
                count += 1

        return count

    def _has_excessive_trap_clustering(
        self,
        trap_positions: list[tuple[int, int]],
    ) -> bool:
        """
        Reject layouts where traps cluster too heavily in one region.
        """
        trap_set = set(trap_positions)

        for trap in trap_set:
            adjacent_count = self._count_adjacent_traps(trap, trap_set)
            if adjacent_count >= 3:
                return True

        return False

    def _minimum_open_region(self) -> int:
        """Return the minimum reachable free-space region expected from the start."""
        total_cells = self.rows * self.cols

        if total_cells <= 64:
            return 6
        if total_cells <= 100:
            return 8
        return 10

    def _is_valid_trap_layout(self, trap_positions: list[tuple[int, int]]) -> bool:
        """
        Validate whether the trap layout produces a playable and visually fair board.
        """
        if self._has_excessive_trap_clustering(trap_positions):
            return False

        if self.robot_config["can_cross_traps"]:
            return True

        blocked_cells = set(trap_positions)

        has_start_to_exit = self._has_path(
            self.start_position,
            self.exit_position,
            blocked_cells,
        )
        has_start_to_treasure = self._has_path(
            self.start_position,
            self.treasure_position,
            blocked_cells,
        )
        has_treasure_to_exit = self._has_path(
            self.treasure_position,
            self.exit_position,
            blocked_cells,
        )

        reachable_cells = self._count_reachable_cells(
            self.start_position,
            blocked_cells,
        )

        return (
            has_start_to_exit
            and has_start_to_treasure
            and has_treasure_to_exit
            and reachable_cells >= self._minimum_open_region()
        )

    def _sample_spread_traps(
        self,
        available_positions: list[tuple[int, int]],
        trap_count: int,
    ) -> list[tuple[int, int]]:
        """
        Sample traps with a preference for spatial spread.
        """
        if trap_count <= 0 or not available_positions:
            return []

        first_trap = self.rng.choice(available_positions)
        selected = [first_trap]
        remaining = [pos for pos in available_positions if pos != first_trap]

        while len(selected) < trap_count and remaining:
            best_position = None
            best_score = -1

            shuffled_remaining = remaining[:]
            self.rng.shuffle(shuffled_remaining)

            for candidate in shuffled_remaining:
                distance_score = min(
                    abs(candidate[0] - placed[0]) + abs(candidate[1] - placed[1])
                    for placed in selected
                )

                if distance_score > best_score:
                    best_score = distance_score
                    best_position = candidate

            if best_position is None:
                break

            selected.append(best_position)
            remaining.remove(best_position)

        return selected

    def _generate_valid_traps(self, max_attempts: int = 200) -> list[tuple[int, int]]:
        """
        Generate a validated trap layout.

        Repeats generation until the board is playable or falls back to
        a reduced trap count if necessary.
        """
        available_positions = self._get_available_trap_positions()

        if self.trap_count == 0 or not available_positions:
            return []

        trap_count = min(self.trap_count, len(available_positions))

        for _ in range(max_attempts):
            candidate_traps = self._sample_spread_traps(
                available_positions,
                trap_count,
            )
            if self._is_valid_trap_layout(candidate_traps):
                return candidate_traps

        for reduced_trap_count in range(trap_count - 1, -1, -1):
            for _ in range(max_attempts):
                candidate_traps = self._sample_spread_traps(
                    available_positions,
                    reduced_trap_count,
                )
                if self._is_valid_trap_layout(candidate_traps):
                    self.trap_count = reduced_trap_count
                    return candidate_traps

        self.trap_count = 0
        return []

    def _generate_bonus_coin_position(self) -> tuple[int, int] | None:
        """Generate a bonus coin position on a non-reserved, non-trap cell."""
        reserved_positions = {
            self.start_position,
            self.treasure_position,
            self.exit_position,
            *self.trap_positions,
        }

        available_positions = [
            (row, col)
            for row in range(self.rows)
            for col in range(self.cols)
            if (row, col) not in reserved_positions
        ]

        if not available_positions:
            return None

        return self.rng.choice(available_positions)

    def reset(self) -> int:
        """Reset environment state for a new episode."""
        self.agent_position = self.start_position
        self.has_treasure = False
        self.has_bonus_coin = False
        self.trap_hit = False
        self.steps_taken = 0
        self.done = False

        self.visit_counts = [
            [0 for _ in range(self.cols)]
            for _ in range(self.rows)
        ]
        self._register_visit(self.agent_position)

        return self.get_state()

    def get_state(self) -> int:
        """
        Convert current environment state into a flat integer index.

        State includes:
        - agent position
        - whether treasure has been collected
        - whether bonus coin has been collected
        """
        row, col = self.agent_position
        position_state = row * self.cols + col

        state_offset = 0

        if self.has_treasure and not self.has_bonus_coin:
            state_offset = self.base_state_size
        elif not self.has_treasure and self.has_bonus_coin:
            state_offset = self.base_state_size * 2
        elif self.has_treasure and self.has_bonus_coin:
            state_offset = self.base_state_size * 3

        return position_state + state_offset

    def _register_visit(self, position: tuple[int, int]) -> None:
        """Track visit counts for lightweight exploration diagnostics."""
        row, col = position
        self.visit_counts[row][col] += 1

    def _apply_stochastic_action(self, chosen_action: int) -> int:
        """Randomly alter the chosen action based on environment stochasticity."""
        if self.rng.random() < self.stochastic_probability:
            return self.rng.randint(0, self.action_size - 1)
        return chosen_action

    def step(self, action: int) -> tuple[int, float, bool, int]:
        """
        Execute one environment step.

        Returns:
            next_state, reward, done, executed_action
        """
        if self.done:
            return self.get_state(), 0.0, True, action

        executed_action = self._apply_stochastic_action(action)

        move_row, move_col = ACTIONS[executed_action]
        current_row, current_col = self.agent_position

        new_row = current_row + move_row
        new_col = current_col + move_col

        if not self._is_valid_position(new_row, new_col):
            new_row, new_col = current_row, current_col

        self.agent_position = (new_row, new_col)
        self.steps_taken += 1
        self._register_visit(self.agent_position)

        reward = EMPTY_REWARD - self.robot_config["movement_cost"]
        done = False

        if self.agent_position == self.treasure_position and not self.has_treasure:
            self.has_treasure = True
            reward += TREASURE_REWARD
            reward += self.robot_config["treasure_bonus"]

        if (
            self.enable_bonus_coin
            and self.bonus_coin_position is not None
            and self.agent_position == self.bonus_coin_position
            and not self.has_bonus_coin
        ):
            self.has_bonus_coin = True
            reward += BONUS_COIN_REWARD

        if self.agent_position in self.trap_positions:
            if self.robot_config["can_cross_traps"]:
                reward -= self.robot_config["movement_cost"] * (
                    self.robot_config["trap_crossing_cost_multiplier"] - 1.0
                )
            else:
                self.trap_hit = True
                reward += TRAP_PENALTY * self.robot_config["trap_penalty_multiplier"]
                done = True

        if self.agent_position == self.exit_position:
            reward += EXIT_REWARD
            if self.has_treasure:
                reward += TREASURE_EXIT_BONUS
            done = True

        if self.steps_taken >= self.max_steps:
            done = True

        self.done = done
        return self.get_state(), reward, done, executed_action

    def get_episode_summary(self) -> dict:
        """Return a compact summary of the current episode."""
        return {
            "robot_type": self.robot_type,
            "exit_reached": self.agent_position == self.exit_position,
            "treasure_collected": self.has_treasure,
            "bonus_coin_collected": self.has_bonus_coin,
            "trap_hit": self.trap_hit,
            "steps_taken": self.steps_taken,
            "stochastic_percentage": int(self.stochastic_probability * 100),
            "state_size": self.state_size,
            "random_seed": self.random_seed,
            "rows": self.rows,
            "cols": self.cols,
            "trap_count": self.trap_count,
            "bonus_coin_enabled": self.enable_bonus_coin,
            "max_steps": self.max_steps,
        }

    def render(self) -> None:
        """Render the current grid state to the console."""
        print("\n" + "=" * 48)
        print(
            f"Robot: {self.robot_type.upper()} | "
            f"Treasure: {'YES' if self.has_treasure else 'NO'} | "
            f"Coin: {'YES' if self.has_bonus_coin else 'NO'} | "
            f"Steps: {self.steps_taken}/{self.max_steps}"
        )
        print("=" * 48)

        for row in range(self.rows):
            cells = []
            for col in range(self.cols):
                position = (row, col)

                if position == self.agent_position:
                    cells.append(self.robot_config["symbol"])
                elif position == self.start_position:
                    cells.append("S")
                elif position == self.treasure_position and not self.has_treasure:
                    cells.append("T")
                elif (
                    self.enable_bonus_coin
                    and self.bonus_coin_position is not None
                    and position == self.bonus_coin_position
                    and not self.has_bonus_coin
                ):
                    cells.append("C")
                elif position in self.trap_positions:
                    cells.append("X")
                elif position == self.exit_position:
                    cells.append("E")
                else:
                    cells.append(".")

            print(" ".join(cells))

        print("\nLegend: S=Start T=Treasure C=Coin X=Trap E=Exit")

    def render_visit_stats(self) -> None:
        """Render a simple visit heatmap in text form."""
        print("\n=== VISIT HEATMAP ===")
        for row in self.visit_counts:
            print(" ".join(f"{value:02d}" for value in row))