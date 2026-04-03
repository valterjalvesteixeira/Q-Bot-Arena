"""Training and evaluation utilities for Q-Bot Arena."""

from __future__ import annotations

import time

from src.agent import QLearningAgent
from src.environment import TreasureGridEnv


def train(
    env: TreasureGridEnv,
    agent: QLearningAgent,
    episodes: int = 500,
    verbose: bool = True,
    return_first_episode_path: bool = False,
) -> list[float] | tuple[list[float], list[tuple[int, int]]]:
    """
    Train the agent for a given number of episodes.

    Returns:
        - rewards_history
        - optionally the path visited during the first training episode
    """
    rewards_history: list[float] = []
    first_episode_path: list[tuple[int, int]] = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        done = False
        total_reward = 0.0
        episode_path = [env.agent_position]

        while not done:
            action = agent.choose_action(state, training=True)
            next_state, reward, done, _ = env.step(action)

            agent.update_q_value(state, action, reward, next_state)

            state = next_state
            total_reward += reward
            episode_path.append(env.agent_position)

        if episode == 1:
            first_episode_path = episode_path.copy()

        agent.decay_epsilon()
        rewards_history.append(total_reward)

        if verbose and (episode % 50 == 0 or episode == 1 or episode == episodes):
            print(
                f"Episode {episode}/{episodes} | "
                f"Total Reward: {total_reward:.2f} | "
                f"Epsilon: {agent.epsilon:.4f}"
            )

    if return_first_episode_path:
        return rewards_history, first_episode_path

    return rewards_history


def calculate_training_metrics(rewards: list[float]) -> dict:
    """Calculate summary metrics for training quality."""
    if not rewards:
        return {
            "episodes": 0,
            "avg_last_10": 0.0,
            "avg_last_50": 0.0,
            "best_training_reward": 0.0,
            "worst_training_reward": 0.0,
            "reward_delta_last_10_vs_50": 0.0,
        }

    last_10 = rewards[-10:]
    last_50 = rewards[-50:]

    avg_last_10 = sum(last_10) / len(last_10)
    avg_last_50 = sum(last_50) / len(last_50)

    return {
        "episodes": len(rewards),
        "avg_last_10": round(avg_last_10, 2),
        "avg_last_50": round(avg_last_50, 2),
        "best_training_reward": round(max(rewards), 2),
        "worst_training_reward": round(min(rewards), 2),
        "reward_delta_last_10_vs_50": round(avg_last_10 - avg_last_50, 2),
    }


def evaluate_policy(
    env: TreasureGridEnv,
    agent: QLearningAgent,
) -> tuple[float, dict, list[tuple[int, int]]]:
    """
    Run one greedy evaluation episode after training.

    Returns:
        total_reward, summary, evaluation_path
    """
    state = env.reset()
    done = False
    total_reward = 0.0
    evaluation_path = [env.agent_position]

    while not done:
        action = agent.choose_action(state, training=False)
        next_state, reward, done, _ = env.step(action)

        state = next_state
        total_reward += reward
        evaluation_path.append(env.agent_position)

    summary = env.get_episode_summary()
    return total_reward, summary, evaluation_path


def print_episode_interpretation(
    summary: dict,
    final_reward: float,
    max_steps: int,
) -> None:
    """Print a human-readable interpretation of the final evaluation episode."""
    print("\n=== EPISODE SUMMARY ===")
    print(f"Robot type: {summary['robot_type']}")
    print(f"Exit reached: {'Yes' if summary['exit_reached'] else 'No'}")
    print(f"Treasure collected: {'Yes' if summary['treasure_collected'] else 'No'}")
    print(
        f"Bonus coin collected: "
        f"{'Yes' if summary.get('bonus_coin_collected', False) else 'No'}"
    )
    print(f"Trap hit: {'Yes' if summary['trap_hit'] else 'No'}")
    print(f"Steps used: {summary['steps_taken']}")
    print(f"Stochastic environment: {summary['stochastic_percentage']}%")
    print(f"Final reward: {final_reward:.2f}")

    print("\nInterpretation:")

    if summary["exit_reached"] and not summary["treasure_collected"]:
        print("- The agent prioritized reaching the exit over collecting the treasure.")
        print("- This suggests the reward structure still favors mission completion.")
        if summary["stochastic_percentage"] > 0:
            print(
                "- Under action uncertainty, safer and shorter routes become more attractive."
            )
    elif summary["exit_reached"] and summary["treasure_collected"]:
        print("- The agent successfully balanced treasure collection and mission completion.")
        print("- This suggests the policy is learning to exploit the full reward structure.")
    elif summary["treasure_collected"] and not summary["exit_reached"]:
        print("- The agent collected the treasure but failed to complete the mission.")
        print("- The current constraints may make full completion difficult.")
        if summary["stochastic_percentage"] >= 20:
            print(
                "- High stochasticity likely reduced the chance of reaching the exit in time."
            )
    elif summary["trap_hit"]:
        print("- The agent failed by entering a trap.")
        print("- This may indicate insufficient training or excessive exploration/noise.")
    else:
        print("- The episode ended without reaching the exit or hitting a trap.")
        print("- The agent may still be exploring inefficient paths or timing out.")

    if summary["treasure_collected"]:
        print("- The reward tuning is encouraging treasure-seeking behavior.")

    if summary.get("bonus_coin_collected", False):
        print("- The agent also collected the optional bonus coin.")

    if summary["robot_type"] == "jetpack":
        print("- The jetpack can cross traps, but crossing hazardous cells increases energy cost.")
    elif summary["robot_type"] == "wheels":
        print("- Wheels favor cheap movement, but traps are heavily punishing.")
    elif summary["robot_type"] == "tracks":
        print("- Tracks offer safer heavy traversal, but movement is more expensive.")
    elif summary["robot_type"] == "legs":
        print("- Legs offer balanced mobility with a treasure-oriented reward profile.")

    if summary["steps_taken"] >= 0.8 * max_steps:
        print("- The number of steps was relatively high, which may indicate low path efficiency.")


def analyze_run(summary: dict, metrics: dict, final_reward: float, robot_type: str) -> dict:
    """Generate a structured interpretation of a simulation run."""
    status = "Unclear"
    diagnosis: list[str] = []

    if summary["exit_reached"] and summary["treasure_collected"]:
        status = "Strong success"
        diagnosis.append("The agent completed the full objective.")
        diagnosis.append(
            "The reward structure is encouraging both treasure collection and mission completion."
        )
    elif summary["exit_reached"] and not summary["treasure_collected"]:
        status = "Partial success"
        diagnosis.append("The agent reached the exit but skipped the treasure.")
        diagnosis.append(
            "Mission completion is currently more attractive than full reward optimization."
        )
    elif summary["treasure_collected"] and not summary["exit_reached"]:
        status = "Incomplete mission"
        diagnosis.append("The agent was attracted to the treasure but failed to finish the route.")
        diagnosis.append("This may indicate weak route efficiency or insufficient training.")
    elif summary["trap_hit"]:
        status = "Failure"
        diagnosis.append("The agent ended the run by hitting a trap.")
        diagnosis.append("Trap avoidance is not yet reliable under the current policy.")
    else:
        status = "Timeout"
        diagnosis.append("The agent neither completed the mission nor hit a trap.")
        diagnosis.append("This usually means inefficient exploration or poor convergence.")

    if summary.get("bonus_coin_collected", False):
        diagnosis.append("The agent also captured the secondary bonus coin.")

    if metrics["avg_last_10"] > metrics["avg_last_50"]:
        diagnosis.append("Recent training performance is improving.")
    elif metrics["avg_last_10"] < metrics["avg_last_50"]:
        diagnosis.append("Recent training performance is weaker than the broader trend.")
    else:
        diagnosis.append("Recent training performance is flat.")

    if robot_type == "jetpack":
        diagnosis.append(
            "Jetpack avoids trap failure but pays extra traversal energy on hazardous cells."
        )
    elif robot_type == "wheels":
        diagnosis.append("Wheels are efficient but vulnerable to trap-heavy routes.")
    elif robot_type == "tracks":
        diagnosis.append("Tracks are safer than wheels but more movement-expensive.")
    elif robot_type == "legs":
        diagnosis.append("Legs are better aligned with treasure-seeking behavior.")

    recommendation = "Increase training episodes to improve policy quality."

    if summary["stochastic_percentage"] >= 80:
        recommendation = "Reduce stochasticity. The environment is too noisy for stable learning."
    elif not summary["exit_reached"]:
        recommendation = "Increase max steps or training episodes to help the agent reach the exit."
    elif not summary["treasure_collected"]:
        recommendation = "Increase treasure reward to encourage full objective completion."
    elif metrics["avg_last_10"] < metrics["avg_last_50"]:
        recommendation = "Training is unstable. Consider reducing noise or adjusting learning settings."
    elif metrics["avg_last_10"] > metrics["avg_last_50"]:
        recommendation = "Training is improving. Try increasing stochasticity to test robustness."

    return {
        "status": status,
        "diagnosis": diagnosis,
        "recommendation": recommendation,
        "final_reward": round(final_reward, 2),
    }


def playback_evaluation(
    env: TreasureGridEnv,
    agent: QLearningAgent,
    delay_seconds: float = 0.6,
) -> tuple[float, dict]:
    """
    Run a greedy evaluation episode with console rendering and delays.

    This is useful for CLI demos and debugging, but should stay separate from
    the core evaluation logic used by the app.
    """
    print("\n=== FINAL TEST ===")

    state = env.reset()
    done = False
    total_reward = 0.0

    env.render()
    time.sleep(delay_seconds)

    while not done:
        chosen_action = agent.choose_action(state, training=False)
        next_state, reward, done, executed_action = env.step(chosen_action)

        state = next_state
        total_reward += reward

        print(
            f"Chosen Action: {agent.action_names[chosen_action]} | "
            f"Executed Action: {agent.action_names[executed_action]} | "
            f"Reward: {reward:.2f}"
        )

        env.render()
        time.sleep(delay_seconds)

    print(f"Final Reward: {total_reward:.2f}")
    env.render_visit_stats()

    summary = env.get_episode_summary()
    print_episode_interpretation(summary, total_reward, env.max_steps)

    return total_reward, summary