"""Central configuration for Q-Bot Arena."""

DEFAULT_EPISODES = 500
DEFAULT_MAX_STEPS = 50

LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95
EPSILON = 1.0
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05

EMPTY_REWARD = -1
TREASURE_REWARD = 40
EXIT_REWARD = 30
TREASURE_EXIT_BONUS = 15
TRAP_PENALTY = -40

ACTIONS = {
    0: (-1, 0),   # up
    1: (1, 0),    # down
    2: (0, -1),   # left
    3: (0, 1),    # right
}

ACTION_NAMES = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT",
}

ROBOT_TYPES = {
    "wheels": {
        "movement_cost": 1,
        "trap_penalty_multiplier": 1.0,
        "can_cross_traps": False,
        "symbol": "⚙️",
        "treasure_bonus": 0,
    },
    "tracks": {
        "movement_cost": 3,
        "trap_penalty_multiplier": 0.7,
        "can_cross_traps": False,
        "symbol": "🚜",
        "treasure_bonus": 0,
    },
    "legs": {
        "movement_cost": 2,
        "trap_penalty_multiplier": 0.9,
        "can_cross_traps": False,
        "symbol": "🤖",
        "treasure_bonus": 4,
    },
    "jetpack": {
        "movement_cost": 4,
        "trap_penalty_multiplier": 0.0,
        "can_cross_traps": True,
        "trap_crossing_cost_multiplier": 1.2,
        "symbol": "🚀",
        "treasure_bonus": 0,
    },
}