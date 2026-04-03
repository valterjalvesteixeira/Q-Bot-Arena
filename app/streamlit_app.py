"""Streamlit interface for Q-Bot Arena."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.agent import QLearningAgent
from src.config import ROBOT_TYPES
from src.environment import TreasureGridEnv
from src.simulation import (
    analyze_run,
    calculate_training_metrics,
    evaluate_policy,
    train,
)


st.set_page_config(
    page_title="Q-Bot Arena",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Q-Bot Arena")
st.caption(
    "An interactive reinforcement learning sandbox where different robot types "
    "learn to navigate complex environments with rewards, traps, and uncertainty."
)


ROBOT_LABELS = {
    "wheels": "⚙️ Wheels",
    "tracks": "🚜 Tracks",
    "legs": "🤖 Legs",
    "jetpack": "🚀 Jetpack",
}


def render_path_grid_colored(env: TreasureGridEnv, path: list[tuple[int, int]]) -> str:
    """Render a compact colored path grid."""
    path_positions = set(path[:-1]) if len(path) > 1 else set()
    final_position = path[-1] if path else env.agent_position

    html = (
        "<div style='font-family: monospace; "
        "line-height: 1.15; font-size: 14px; text-align:center;'>"
    )

    for row in range(env.rows):
        row_html = []
        for col in range(env.cols):
            position = (row, col)

            if position == final_position:
                cell = "<span style='color:#ff4b4b; font-weight:bold;'>R</span>"
            elif position == env.start_position:
                cell = "<span style='color:#00c853; font-weight:bold;'>S</span>"
            elif position == env.treasure_position:
                cell = "<span style='color:#ffca28; font-weight:bold;'>T</span>"
            elif (
                env.enable_bonus_coin
                and env.bonus_coin_position is not None
                and position == env.bonus_coin_position
            ):
                cell = "<span style='color:#f9a825; font-weight:bold;'>C</span>"
            elif position in env.trap_positions:
                cell = "<span style='color:#9e9e9e; font-weight:bold;'>X</span>"
            elif position == env.exit_position:
                cell = "<span style='color:#42a5f5; font-weight:bold;'>E</span>"
            elif position in path_positions:
                cell = "<span style='color:#ff9800; font-weight:bold;'>*</span>"
            else:
                cell = "<span style='color:#666;'>.</span>"

            row_html.append(cell)

        html += " ".join(row_html) + "<br>"

    html += "</div>"
    return html


def render_card(title: str, subtitle: str, content_html: str, footer: str = "") -> str:
    """Render a reusable card as raw HTML for components.html."""
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
    body {{
        margin: 0;
        padding: 0;
        background: transparent;
        color: #f5f5f5;
        font-family: Arial, sans-serif;
    }}
    .card {{
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 14px;
        padding: 14px 16px;
        background: rgba(255,255,255,0.02);
        box-sizing: border-box;
        min-height: 100%;
    }}
    .title {{
        font-size: 22px;
        font-weight: 700;
        margin-bottom: 6px;
        text-align: left;
    }}
    .subtitle {{
        font-size: 13px;
        color: #9aa0a6;
        margin-bottom: 12px;
        text-align: center;
    }}
    .content {{
        display: flex;
        justify-content: center;
        align-items: center;
        margin-bottom: 10px;
    }}
    .footer {{
        font-size: 13px;
        color: #cfcfcf;
        margin-top: 10px;
        text-align: center;
    }}
</style>
</head>
<body>
    <div class="card">
        <div class="title">{title}</div>
        <div class="subtitle">{subtitle}</div>
        <div class="content">{content_html}</div>
        <div class="footer">{footer}</div>
    </div>
</body>
</html>
"""


def get_card_height(env: TreasureGridEnv) -> int:
    """Return a dynamic card height based on grid size."""
    base_height = 180
    row_height = 18
    return base_height + (env.rows * row_height)


def build_reward_dataframe(rewards: list[float], window: int = 10) -> pd.DataFrame:
    """Build reward dataframe with moving average and best-so-far."""
    reward_series = pd.Series(rewards)

    df = pd.DataFrame(
        {
            "episode": range(1, len(rewards) + 1),
            "reward": rewards,
            "moving_avg_10": reward_series.rolling(window=window, min_periods=1).mean(),
        }
    )
    df["best_so_far"] = df["reward"].cummax()
    return df


def build_robot_reward_table() -> pd.DataFrame:
    """Build a readable robot profile table."""
    descriptions = {
        "wheels": "Efficient movement, but vulnerable to traps.",
        "tracks": "Safer on risky maps, but slower and costlier.",
        "legs": "Balanced mobility with a treasure-oriented bonus.",
        "jetpack": "Can cross traps, but movement is very expensive.",
    }

    rows = []
    for robot_name, robot_config in ROBOT_TYPES.items():
        rows.append(
            {
                "Robot": robot_name,
                "Symbol": robot_config["symbol"],
                "Movement Cost": robot_config["movement_cost"],
                "Trap Penalty Multiplier": robot_config["trap_penalty_multiplier"],
                "Can Cross Traps": "Yes" if robot_config["can_cross_traps"] else "No",
                "Trap Crossing Cost Multiplier": robot_config.get(
                    "trap_crossing_cost_multiplier", 1.0
                ),
                "Treasure Bonus": robot_config["treasure_bonus"],
                "Interpretation": descriptions.get(robot_name, ""),
            }
        )

    return pd.DataFrame(rows)


def build_comparison_reward_dataframe(
    result_a: dict,
    result_b: dict,
    robot_a: str,
    robot_b: str,
) -> pd.DataFrame:
    """Build a clean comparison dataframe with an explicit episode index."""
    rewards_a = result_a["reward_df"]["moving_avg_10"].tolist()
    rewards_b = result_b["reward_df"]["moving_avg_10"].tolist()

    min_length = min(len(rewards_a), len(rewards_b))

    return pd.DataFrame(
        {
            "episode": range(1, min_length + 1),
            f"{ROBOT_LABELS[robot_a]} Moving Avg": rewards_a[:min_length],
            f"{ROBOT_LABELS[robot_b]} Moving Avg": rewards_b[:min_length],
        }
    )


def validate_compare_selection(robot_a: str, robot_b: str) -> tuple[bool, str]:
    """Validate compare-mode robot selection."""
    if robot_a == robot_b:
        return (
            False,
            "Compare mode requires two different robot types. "
            "Otherwise the labels and reward curves overlap and the chart can appear as a single line.",
        )
    return True, ""


def run_simulation(
    robot_type: str,
    seed: int | None,
    rows: int,
    cols: int,
    trap_count: int,
    max_steps: int,
    stochastic_percent: int,
    episodes: int,
    enable_bonus_coin: bool,
    capture_first_path: bool = False,
) -> dict:
    """Run training and one final greedy evaluation episode."""
    env = TreasureGridEnv(
        stochastic_probability=stochastic_percent / 100,
        robot_type=robot_type,
        rows=rows,
        cols=cols,
        trap_count=trap_count,
        random_seed=seed,
        enable_bonus_coin=enable_bonus_coin,
    )
    env.max_steps = max_steps

    agent = QLearningAgent(
        action_size=env.action_size,
        state_size=env.state_size,
        random_seed=seed,
    )

    if capture_first_path:
        rewards, first_episode_path = train(
            env,
            agent,
            episodes=episodes,
            verbose=False,
            return_first_episode_path=True,
        )
    else:
        rewards = train(
            env,
            agent,
            episodes=episodes,
            verbose=False,
            return_first_episode_path=False,
        )
        first_episode_path = []

    total_reward, summary, final_policy_path = evaluate_policy(env, agent)

    metrics = calculate_training_metrics(rewards)
    analysis = analyze_run(summary, metrics, total_reward, robot_type)
    reward_df = build_reward_dataframe(rewards, window=10)

    return {
        "env": env,
        "agent": agent,
        "rewards": rewards,
        "reward_df": reward_df,
        "first_episode_path": first_episode_path,
        "final_policy_path": final_policy_path,
        "summary": summary,
        "metrics": metrics,
        "analysis": analysis,
        "total_reward": total_reward,
    }

    state = env.reset()
    done = False
    total_reward = 0.0
    final_policy_path = [env.agent_position]

    while not done:
        action = agent.choose_action(state, training=False)
        next_state, reward, done, _ = env.step(action)

        state = next_state
        total_reward += reward
        final_policy_path.append(env.agent_position)

    summary = env.get_episode_summary()
    metrics = calculate_training_metrics(rewards)
    analysis = analyze_run(summary, metrics, total_reward, robot_type)
    reward_df = build_reward_dataframe(rewards, window=10)

    return {
        "env": env,
        "rewards": rewards,
        "reward_df": reward_df,
        "first_episode_path": first_episode_path,
        "final_policy_path": final_policy_path,
        "summary": summary,
        "metrics": metrics,
        "analysis": analysis,
        "total_reward": total_reward,
    }


with st.sidebar:
    st.header("Simulation Settings")

    compare_mode = st.checkbox("Compare two robots", value=False)

    if compare_mode:
        robot_a = st.selectbox(
            "Robot A",
            ["wheels", "tracks", "legs", "jetpack"],
            format_func=lambda value: ROBOT_LABELS[value],
            key="robot_a",
        )
        robot_b = st.selectbox(
            "Robot B",
            ["wheels", "tracks", "legs", "jetpack"],
            format_func=lambda value: ROBOT_LABELS[value],
            key="robot_b",
        )
    else:
        robot_type = st.selectbox(
            "Robot Type",
            ["wheels", "tracks", "legs", "jetpack"],
            format_func=lambda value: ROBOT_LABELS[value],
        )

    preset = st.selectbox(
        "Scenario Preset",
        ["Custom", "Stable Learning", "High Noise", "Trap Heavy"],
    )

    default_grid_size = 10
    default_trap_count = 10
    default_stochastic_percent = 5
    default_episodes = 1200

    if preset == "Stable Learning":
        default_grid_size = 8
        default_trap_count = 6
        default_stochastic_percent = 5
        default_episodes = 1200
    elif preset == "High Noise":
        default_grid_size = 8
        default_trap_count = 6
        default_stochastic_percent = 70
        default_episodes = 1200
    elif preset == "Trap Heavy":
        default_grid_size = 10
        default_trap_count = 20
        default_stochastic_percent = 10
        default_episodes = 1500

    grid_size = st.slider(
        "Grid Size",
        min_value=6,
        max_value=14,
        value=default_grid_size,
        step=2,
    )

    rows = grid_size
    cols = grid_size
    total_cells = rows * cols
    st.caption(f"Grid: {rows} x {cols} ({total_cells} cells)")

    max_traps_allowed = max(0, total_cells - 4)
    trap_count = st.slider(
        "Number of Traps",
        min_value=0,
        max_value=min(40, max_traps_allowed),
        value=min(default_trap_count, min(40, max_traps_allowed)),
        step=1,
    )

    enable_bonus_coin = st.checkbox("Enable bonus coin", value=False)
    if enable_bonus_coin:
        st.caption(
            "A secondary reward item appears on the map with lower value than the main treasure."
        )

    episodes = st.slider(
        "Training Episodes",
        min_value=200,
        max_value=3000,
        value=default_episodes,
        step=100,
    )

    suggested_steps = max(rows * 2, 30)
    max_steps = st.slider(
        "Max Steps per Episode",
        min_value=20,
        max_value=200,
        value=suggested_steps,
        step=5,
    )

    stochastic_percent = st.slider(
        "Stochastic Environment (%)",
        min_value=0,
        max_value=100,
        value=default_stochastic_percent,
        step=5,
    )

    if stochastic_percent == 0:
        st.caption("Deterministic environment: chosen actions are executed exactly.")
    elif stochastic_percent <= 20:
        st.caption("Low noise: the robot usually executes the intended action.")
    elif stochastic_percent <= 50:
        st.caption("Moderate noise: action execution becomes less reliable.")
    elif stochastic_percent <= 80:
        st.caption("High noise: policy quality may degrade significantly.")
    else:
        st.caption("Extreme noise: behavior becomes highly unstable and near-random.")

    show_raw_rewards = st.checkbox("Show raw reward curve", value=False)

    seed_mode = st.selectbox(
        "Seed Mode",
        [
            "Stable Demo (42)",
            "Alternative Demo (99)",
            "Challenge Demo (123)",
            "Random",
            "Custom",
        ],
    )

    if seed_mode == "Stable Demo (42)":
        seed = 42
        st.caption("Recommended for reproducible demos and fair robot comparison.")
    elif seed_mode == "Alternative Demo (99)":
        seed = 99
        st.caption("Alternative reproducible setup with a different map layout.")
    elif seed_mode == "Challenge Demo (123)":
        seed = 123
        st.caption("Reproducible but usually less forgiving than the default demo seed.")
    elif seed_mode == "Random":
        seed = None
        st.caption("A new random layout is generated on each run.")
    else:
        seed = int(
            st.number_input(
                "Custom Seed",
                min_value=0,
                max_value=999999,
                value=42,
                step=1,
            )
        )
        st.caption("Use a custom seed to reproduce a specific environment layout.")

    run_button = st.button("🚀 Run Simulation", use_container_width=True)

    st.caption(
        "Recommended demo setup: 8x8 to 12x12 grid | 8 to 15 traps | "
        "1200+ episodes | 5-10% stochasticity"
    )


st.subheader("Robot Reward Profile")
st.caption(
    "This table explains how each robot changes movement cost, trap handling, and reward behavior. "
    "Robot choice changes the environment dynamics, not only the visual identity."
)
st.dataframe(build_robot_reward_table(), width="stretch", hide_index=True)

if run_button:
    if compare_mode:
        is_valid_compare, compare_error = validate_compare_selection(robot_a, robot_b)
        if not is_valid_compare:
            st.error(compare_error)
            st.stop()

        st.info(
            "Comparison mode uses the same environment settings and seed for both robots. "
            "This keeps the test conditions aligned while allowing robot-specific behavior to differ."
        )

        result_a = run_simulation(
            robot_type=robot_a,
            seed=seed,
            rows=rows,
            cols=cols,
            trap_count=trap_count,
            max_steps=max_steps,
            stochastic_percent=stochastic_percent,
            episodes=episodes,
            enable_bonus_coin=enable_bonus_coin,
            capture_first_path=True,
        )

        result_b = run_simulation(
            robot_type=robot_b,
            seed=seed,
            rows=rows,
            cols=cols,
            trap_count=trap_count,
            max_steps=max_steps,
            stochastic_percent=stochastic_percent,
            episodes=episodes,
            enable_bonus_coin=enable_bonus_coin,
            capture_first_path=True,
        )

        st.subheader("Robot Learning Comparison")
        st.caption(
            "Each robot shows its first training episode path and its final greedy policy path after learning."
        )

        first_steps_a = max(0, len(result_a["first_episode_path"]) - 1)
        final_steps_a = result_a["summary"]["steps_taken"]
        improvement_a = first_steps_a - final_steps_a

        first_steps_b = max(0, len(result_b["first_episode_path"]) - 1)
        final_steps_b = result_b["summary"]["steps_taken"]
        improvement_b = first_steps_b - final_steps_b

        row1_col1, row1_col2 = st.columns(2)
        row2_col1, row2_col2 = st.columns(2)

        with row1_col1:
            components.html(
                render_card(
                    title=f"{ROBOT_LABELS[robot_a]} — First Episode",
                    subtitle="Initial exploratory behavior before learning.",
                    content_html=render_path_grid_colored(
                        result_a["env"], result_a["first_episode_path"]
                    ),
                    footer=f"Steps: {first_steps_a}",
                ),
                height=get_card_height(result_a["env"]),
                scrolling=False,
            )

        with row1_col2:
            components.html(
                render_card(
                    title=f"{ROBOT_LABELS[robot_a]} — Final Policy",
                    subtitle="Greedy path after training.",
                    content_html=render_path_grid_colored(
                        result_a["env"], result_a["final_policy_path"]
                    ),
                    footer=f"Steps: {final_steps_a} | Improvement: {improvement_a} fewer steps",
                ),
                height=get_card_height(result_a["env"]),
                scrolling=False,
            )

        with row2_col1:
            components.html(
                render_card(
                    title=f"{ROBOT_LABELS[robot_b]} — First Episode",
                    subtitle="Initial exploratory behavior before learning.",
                    content_html=render_path_grid_colored(
                        result_b["env"], result_b["first_episode_path"]
                    ),
                    footer=f"Steps: {first_steps_b}",
                ),
                height=get_card_height(result_b["env"]),
                scrolling=False,
            )

        with row2_col2:
            components.html(
                render_card(
                    title=f"{ROBOT_LABELS[robot_b]} — Final Policy",
                    subtitle="Greedy path after training.",
                    content_html=render_path_grid_colored(
                        result_b["env"], result_b["final_policy_path"]
                    ),
                    footer=f"Steps: {final_steps_b} | Improvement: {improvement_b} fewer steps",
                ),
                height=get_card_height(result_b["env"]),
                scrolling=False,
            )

        st.markdown(
            "<div style='text-align:center; color:#9aa0a6; font-size:13px; margin-top:4px;'>"
            "Legend: S = Start | T = Treasure | C = Bonus Coin | X = Trap | E = Exit | * = Path | R = Final Position"
            "</div>",
            unsafe_allow_html=True,
        )

        st.subheader("Learning Insights")

        compare_insights = []

        if result_a["summary"]["exit_reached"] and result_b["summary"]["exit_reached"]:
            compare_insights.append("Both robots successfully reached the exit.")
        elif result_a["summary"]["exit_reached"] or result_b["summary"]["exit_reached"]:
            compare_insights.append(
                "Only one robot managed to reach the exit under the same environment conditions."
            )

        if improvement_a > improvement_b:
            compare_insights.append(
                f"{ROBOT_LABELS[robot_a]} showed stronger path efficiency improvement."
            )
        elif improvement_b > improvement_a:
            compare_insights.append(
                f"{ROBOT_LABELS[robot_b]} showed stronger path efficiency improvement."
            )
        else:
            compare_insights.append("Both robots improved by a similar number of steps.")

        if stochastic_percent > 50:
            compare_insights.append(
                "High stochasticity likely affected route stability for both robots."
            )
        elif stochastic_percent > 20:
            compare_insights.append(
                "Moderate stochasticity introduced visible execution noise."
            )
        else:
            compare_insights.append("Low stochasticity supported stable policy learning.")

        for insight in compare_insights:
            st.write(f"- {insight}")

        st.subheader("Final Outcome Comparison")

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric(
            f"{ROBOT_LABELS[robot_a]} Reward",
            round(result_a["total_reward"], 2),
        )
        metric_col2.metric(
            f"{ROBOT_LABELS[robot_b]} Reward",
            round(result_b["total_reward"], 2),
        )
        metric_col3.metric(
            "Reward Gap",
            round(result_a["total_reward"] - result_b["total_reward"], 2),
        )

        metric_col4, metric_col5, metric_col6 = st.columns(3)
        metric_col4.metric(f"{ROBOT_LABELS[robot_a]} Steps", final_steps_a)
        metric_col5.metric(f"{ROBOT_LABELS[robot_b]} Steps", final_steps_b)
        metric_col6.metric("Step Gap", final_steps_a - final_steps_b)

        metric_col7, metric_col8, metric_col9, metric_col10 = st.columns(4)
        metric_col7.metric(
            f"{ROBOT_LABELS[robot_a]} Exit",
            "Yes" if result_a["summary"]["exit_reached"] else "No",
        )
        metric_col8.metric(
            f"{ROBOT_LABELS[robot_b]} Exit",
            "Yes" if result_b["summary"]["exit_reached"] else "No",
        )
        metric_col9.metric(
            f"{ROBOT_LABELS[robot_a]} Treasure",
            "Yes" if result_a["summary"]["treasure_collected"] else "No",
        )
        metric_col10.metric(
            f"{ROBOT_LABELS[robot_b]} Treasure",
            "Yes" if result_b["summary"]["treasure_collected"] else "No",
        )

        st.subheader("Training Curve Comparison")
        st.caption(
            "10-episode moving average for both robots under the same configuration and seed."
        )

        compare_df = build_comparison_reward_dataframe(
            result_a=result_a,
            result_b=result_b,
            robot_a=robot_a,
            robot_b=robot_b,
        )

        st.line_chart(compare_df.set_index("episode"))

        with st.expander("Show comparison curve data"):
            st.dataframe(compare_df, width="stretch", hide_index=True)

    else:
        result = run_simulation(
            robot_type=robot_type,
            seed=seed,
            rows=rows,
            cols=cols,
            trap_count=trap_count,
            max_steps=max_steps,
            stochastic_percent=stochastic_percent,
            episodes=episodes,
            enable_bonus_coin=enable_bonus_coin,
            capture_first_path=True,
        )

        env = result["env"]
        reward_df = result["reward_df"]
        first_episode_path = result["first_episode_path"]
        final_policy_path = result["final_policy_path"]
        summary = result["summary"]
        metrics = result["metrics"]
        analysis = result["analysis"]
        total_reward = result["total_reward"]

        st.subheader("Path Comparison")

        first_steps = max(0, len(first_episode_path) - 1)
        final_steps = summary["steps_taken"]
        improvement = first_steps - final_steps

        path_col1, path_col2 = st.columns(2)

        with path_col1:
            components.html(
                render_card(
                    title="First Episode Path",
                    subtitle="Exploration-heavy behavior from the first training episode.",
                    content_html=render_path_grid_colored(env, first_episode_path),
                    footer=f"Steps: {first_steps}",
                ),
                height=get_card_height(env),
                scrolling=False,
            )

        with path_col2:
            components.html(
                render_card(
                    title="Final Policy Path",
                    subtitle="Greedy path after training, showing the learned policy.",
                    content_html=render_path_grid_colored(env, final_policy_path),
                    footer=f"Steps: {final_steps} | Improvement: {improvement} fewer steps",
                ),
                height=get_card_height(env),
                scrolling=False,
            )

        st.markdown(
            "<div style='text-align:center; color:#9aa0a6; font-size:13px; margin-top:4px;'>"
            "Legend: S = Start | T = Treasure | C = Bonus Coin | X = Trap | E = Exit | * = Path | R = Final Position"
            "</div>",
            unsafe_allow_html=True,
        )

        st.subheader("Learning Insights")

        insights = []

        if summary["exit_reached"] and summary["treasure_collected"]:
            insights.append(
                "The agent successfully learned to complete the full objective."
            )
        elif summary["treasure_collected"]:
            insights.append(
                "The agent learned to reach the treasure but not the full mission."
            )
        else:
            insights.append("The agent struggled to learn an effective strategy.")

        if metrics["avg_last_10"] > metrics["avg_last_50"]:
            insights.append("Recent performance is improving.")
        else:
            insights.append("Learning appears stable or plateauing.")

        if stochastic_percent > 50:
            insights.append(
                "High stochasticity likely introduced significant learning noise."
            )
        elif stochastic_percent > 20:
            insights.append("Moderate stochasticity impacts action reliability.")
        else:
            insights.append("Low stochasticity supports stable learning.")

        if improvement > 0:
            insights.append(
                f"The learned policy reduced path length by {improvement} steps."
            )
        elif improvement == 0:
            insights.append(
                "The learned policy used the same number of steps as the first episode."
            )
        else:
            insights.append(
                "The learned policy used more steps than the first episode."
            )

        for insight in insights:
            st.write(f"- {insight}")

        st.subheader("What Changed After Training")

        change_col1, change_col2, change_col3 = st.columns(3)
        change_col1.metric("Steps Reduction", improvement)
        change_col2.metric("Final Reward", round(total_reward, 2))
        change_col3.metric(
            "Mission Success",
            "Yes" if summary["exit_reached"] and summary["treasure_collected"] else "No",
        )

        top_left, top_mid, top_right = st.columns([1.2, 1, 1])

        with top_left:
            if summary["exit_reached"] and summary["treasure_collected"]:
                st.success("Successful route: treasure collected and exit reached.")
            elif summary["trap_hit"]:
                st.error("Failed route: the robot hit a trap.")
            elif summary["treasure_collected"]:
                st.warning(
                    "Partial route: treasure collected, but mission not completed."
                )
            else:
                st.info("Exploration route: mission not completed.")

        with top_mid:
            st.metric("Final Reward", round(total_reward, 2))
            st.metric("Steps Used", summary["steps_taken"])
            st.metric("Robot", ROBOT_LABELS[summary["robot_type"]])

        with top_right:
            st.metric("Exit Reached", "Yes" if summary["exit_reached"] else "No")
            st.metric(
                "Treasure Collected",
                "Yes" if summary["treasure_collected"] else "No",
            )
            st.metric(
                "Bonus Coin Collected",
                "Yes" if summary["bonus_coin_collected"] else "No",
            )
            st.metric("Trap Hit", "Yes" if summary["trap_hit"] else "No")

        st.subheader("Training Reward Curve")
        st.caption(
            "The 10-episode moving average shows the learning trend. "
            "The 'best so far' line highlights the best reward achieved during training."
        )

        if show_raw_rewards:
            st.line_chart(
                reward_df.set_index("episode")[
                    ["reward", "moving_avg_10", "best_so_far"]
                ]
            )
        else:
            st.line_chart(
                reward_df.set_index("episode")[["moving_avg_10", "best_so_far"]]
            )

        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric("Avg Reward (Last 10)", metrics["avg_last_10"])
        metric_col2.metric("Avg Reward (Last 50)", metrics["avg_last_50"])
        metric_col3.metric("Best Training Reward", metrics["best_training_reward"])
        metric_col4.metric("Worst Training Reward", metrics["worst_training_reward"])

        analysis_col1, analysis_col2 = st.columns([1, 2])

        with analysis_col1:
            st.subheader("Run Summary")
            st.metric("Assessment", analysis["status"])
            st.metric(
                "Policy Trend",
                "Improving"
                if metrics["avg_last_10"] > metrics["avg_last_50"]
                else "Flat / Weak",
            )
            st.metric("State Size", env.state_size)
            st.metric("Seed", seed if seed is not None else "Random")

        with analysis_col2:
            st.subheader("Diagnosis")
            for item in analysis["diagnosis"]:
                st.write(f"- {item}")

            st.markdown("### Recommended Next Test")
            st.info(analysis["recommendation"])

        config_col1, config_col2, config_col3, config_col4 = st.columns(4)
        config_col1.metric("Robot Type", ROBOT_LABELS[robot_type])
        config_col2.metric("Episodes", episodes)
        config_col3.metric("Max Steps", max_steps)
        config_col4.metric("Environment Noise", f"{stochastic_percent}%")

else:
    st.info("Choose the simulation settings on the left and run an experiment.")
