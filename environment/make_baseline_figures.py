"""
Make the baseline figures from results/baseline_grasps.csv
(run run_baseline_benchmark.py first).

Saves into figures/:
  fig1_baseline_in_action.png      what success and each kind of failure look like
  fig2_success_rates.png           headline: how often the no-regrasp baselines work
  fig3_every_grasp.png             the outcome of every grasp in every environment
  fig4_what_drives_failure.png     outcomes by corner angle and by distance from the robot
  fig5_which_mazes_need_regrasp.png  design map: corner angle x bay size
and the table behind the figures:
  results/baseline_summary.csv     one row per environment

Run from this folder, with the venv activated:
  python make_baseline_figures.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch
from matplotlib.patches import Polygon as PolygonPatch

from arm_planner import resample_path
from baseline import BaselinePlanner
from block_path_planner import plan_block_path
from environment_params import EnvironmentParams, sample_random_params
from maze_layout import Rect, make_two_segment_layout
from plot_top_down import draw_layout
from robot import PALM_ACROSS, PALM_ALONG_BLOCK

RESULTS_FILE = os.path.join("results", "baseline_grasps.csv")
SUMMARY_FILE = os.path.join("results", "baseline_summary.csv")
FIGURE_DIR = "figures"

# Environments whose start or goal pocket is closer than this to the robot
# base are where the arm can't reach straight down (see fig 4, right panel).
REACH_CUTOFF = 0.40  # m

# ----------------------------------------------------------------------
# Look: one color per outcome, the same in every figure
# ----------------------------------------------------------------------
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS_LINE = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CRITICAL = "#d03b3b"

# Outcome -> (label, color). Only three hues (they stay distinguishable in
# any pairing, including for colorblind readers); the rest are grays.
OUTCOMES = {
    "success":           ("Success", BLUE),
    "covered at goal":   ("Covered at goal (needs a regrasp)", ORANGE),
    "arm can't reach":   ("Arm can't reach", AQUA),
    "stuck in the maze": ("Stuck in the maze", INK_2),
    "covered at start":  ("Covered at start (not a candidate)", GRID),
}
FAILURE_ORDER = ["success", "covered at goal", "arm can't reach", "stuck in the maze"]

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": AXIS_LINE, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "legend.frameon": False,
})


def load_results() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_FILE)
    # One grasp in all the runs hit the maze; count it with the arm failures
    # so the figures need only one arm color.
    df["outcome"] = df["outcome"].replace({"arm hits the maze": "arm can't reach"})
    return df


def summarize_environments(df: pd.DataFrame) -> pd.DataFrame:
    """One row per environment: both baselines' results and what went wrong."""
    rows = []
    for (experiment, env_id), d in df.groupby(["experiment", "environment_id"]):
        candidates = d[d.outcome != "covered at start"]
        params = d.iloc[0]
        row = {
            "experiment": experiment, "environment_id": env_id,
            "corner_angle_deg": params.corner_angle_deg, "bay_size": params.bay_size,
            "start_roof_length": params.start_roof_length,
            "goal_roof_length": params.goal_roof_length,
            "uncovered_grasps": len(candidates),
            "random_grasp_success_rate": (candidates.outcome == "success").mean(),
            "best_single_grasp_succeeds": (candidates.outcome == "success").any(),
        }
        for outcome in FAILURE_ORDER:
            row[f"share_{outcome}"] = (candidates.outcome == outcome).mean()
        if experiment == "random":
            layout = make_two_segment_layout(sample_random_params(int(env_id)))
            row["nearest_pocket_to_robot"] = min(np.linalg.norm(layout.block_start.center),
                                                 np.linalg.norm(layout.block_goal.center))
        rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================
# Figure 1: what the baseline does
# ======================================================================

def palm_footprint(block_pose, grasp_position) -> Rect:
    """Top-down outline of the gripper's palm when holding the block."""
    x, y, heading = block_pose
    direction = np.array([np.cos(heading), np.sin(heading)])
    return Rect(center=np.array([x, y]) + grasp_position * direction,
                length=PALM_ALONG_BLOCK, width=PALM_ACROSS, yaw=heading)


def block_footprint(block_pose, params) -> Rect:
    x, y, heading = block_pose
    return Rect(center=np.array([x, y]), length=params.block_length,
                width=params.block_width, yaw=heading)


def outline(ax, rect, color, width=1.0, alpha=1.0, z=5):
    ax.add_patch(PolygonPatch(rect.corners(), facecolor="none", edgecolor=color,
                              linewidth=width, alpha=alpha, zorder=z))


def figure_1_baseline_in_action(summary):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    # (a) Success: default maze, one random grasp
    params = EnvironmentParams()
    layout = make_two_segment_layout(params)
    planner = BaselinePlanner(layout)
    grasp = -0.06
    result = planner.evaluate_grasp(grasp)
    ax = axes[0, 0]
    draw_layout(ax, layout)
    poses = resample_path(result.block_path.path)
    for i, pose in enumerate(poses[:: max(1, len(poses) // 9)]):
        outline(ax, block_footprint(pose, params), BLUE, width=0.8, alpha=0.35 + 0.6 * i / 9)
    ax.plot(poses[:, 0], poses[:, 1], color=BLUE, linewidth=2, zorder=6)
    outline(ax, palm_footprint(poses[0], grasp), INK, width=1.2)
    ax.set_title(f"a  Success: grasp at {grasp * 100:+.0f} cm, default maze")

    # (b) Covered at goal: a reachable random maze where the goal roof blocks the palm
    random_envs = summary[(summary.experiment == "random")
                          & (summary.nearest_pocket_to_robot >= REACH_CUTOFF)
                          & (summary["share_covered at goal"] > 0.3)]
    env_id = int(random_envs.sort_values("environment_id").iloc[0].environment_id)
    params = sample_random_params(env_id)
    layout = make_two_segment_layout(params)
    grid = BaselinePlanner(layout).grid
    grasp = next(s for s in np.arange(-0.14, 0.141, 0.01)
                 if plan_block_path(grid, s, want_path=False).outcome == "covered at goal")
    ax = axes[0, 1]
    draw_layout(ax, layout)
    goal = [*layout.block_goal.center, layout.block_goal.yaw]
    reversed_goal = [*layout.block_goal.center, layout.block_goal.yaw + np.pi]
    for pose in (goal, reversed_goal):
        outline(ax, palm_footprint(pose, grasp), CRITICAL, width=1.5, z=7)
    start = [*layout.block_start.center, layout.block_start.yaw]
    outline(ax, palm_footprint(start, grasp), INK, width=1.2)
    goal_side = 1.0 if layout.block_goal.center[1] > 0 else -1.0
    ax.annotate("red: the palm at the goal,\neither way round, is under\nthe goal roof",
                xy=layout.block_goal.center, xytext=(0.5, 0.47 * goal_side), fontsize=8,
                color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.set_title(f"b  Covered at goal: grasp at {grasp * 100:+.0f} cm, random maze {env_id}")

    # (c) Stuck: a bay too small to turn in
    params = EnvironmentParams(bay_size=0.26)
    layout = make_two_segment_layout(params)
    grid = BaselinePlanner(layout).grid
    grasp = -0.06
    stuck = plan_block_path(grid, grasp, want_path=False)
    ax = axes[1, 0]
    draw_layout(ax, layout)
    outline(ax, block_footprint(stuck.furthest_pose, params), CRITICAL, width=1.5, z=7)
    outline(ax, palm_footprint(stuck.furthest_pose, grasp), CRITICAL, width=1.0, z=7)
    ax.annotate(f"furthest it gets: {stuck.progress * 100:.0f}% of the way",
                xy=stuck.furthest_pose[:2], xytext=(0.55, 0.45), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.set_title("c  Stuck: a 26 cm bay is too small to turn the 30 cm block")

    # (d) Arm can't reach: a sharp corner puts the pockets near the robot
    near = summary[(summary.experiment == "random") & (summary["share_arm can't reach"] > 0.9)]
    env_id = int(near.sort_values("environment_id").iloc[0].environment_id)
    params = sample_random_params(env_id)
    layout = make_two_segment_layout(params)
    ax = axes[1, 1]
    draw_layout(ax, layout)
    ax.add_patch(Circle((0, 0), REACH_CUTOFF, facecolor="none", edgecolor=AQUA,
                        linewidth=1.5, zorder=7))
    distance = np.linalg.norm(layout.block_start.center)
    ax.annotate(f"block starts {distance:.2f} m from the base.\n"
                f"Inside the {REACH_CUTOFF:.2f} m circle the arm\nusually can't reach straight down",
                xy=layout.block_start.center, xytext=(0.45, 0.42), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.set_title(f"d  Arm can't reach: {params.corner_angle_deg:.0f}° corner, random maze {env_id}")

    for ax in axes.flat:
        ax.title.set_fontsize(9)
    fig.suptitle("What the no-regrasp baseline does (seen from above; black outline = palm at pick-up)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "fig1_baseline_in_action.png")


# ======================================================================
# Figure 2: headline rates
# ======================================================================

def bootstrap_interval(values, draws=4000, seed=0):
    """95% interval of the mean, resampling environments."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = [rng.choice(values, len(values)).mean() for _ in range(draws)]
    return np.percentile(means, [2.5, 97.5])


def figure_2_success_rates(summary):
    random_envs = summary[summary.experiment == "random"]
    reachable = random_envs[random_envs.nearest_pocket_to_robot >= REACH_CUTOFF]
    groups = [(f"All {len(random_envs)} random mazes", random_envs, "#86b6ef"),
              (f"The {len(reachable)} where both pockets are\n≥ {REACH_CUTOFF:.2f} m from the robot",
               reachable, "#184f95")]
    measures = [("Random grasp\n(the baseline policy)", "random_grasp_success_rate"),
                ("Best single grasp\n(no regrasp can do better)", "best_single_grasp_succeeds")]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    width = 0.36
    for g, (label, envs, color) in enumerate(groups):
        for m, (_, column) in enumerate(measures):
            values = envs[column].astype(float)
            mean = values.mean()
            low, high = bootstrap_interval(values)
            x = m + (g - 0.5) * (width + 0.02)
            left.bar(x, mean, width, color=color, label=label if m == 0 else None)
            left.plot([x, x], [low, high], color=INK_2, linewidth=1)
            left.text(x, high + 0.02, f"{mean * 100:.0f}%", ha="center", va="bottom",
                      fontsize=9, color=INK)
    left.set_xticks(range(len(measures)), [m[0] for m in measures])
    left.set_ylim(0, 1.12)
    left.set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    left.yaxis.grid(True, color=GRID, linewidth=0.6)
    left.set_axisbelow(True)
    left.set_ylabel("Mazes completed (lines: 95% interval)")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
    left.set_title("How often does carrying the block with one grasp work?")

    # Right: what happens to the baseline's randomly chosen grasp
    shares = {o: [random_envs[f"share_{o}"].mean(), reachable[f"share_{o}"].mean()]
              for o in FAILURE_ORDER}
    y = np.arange(len(FAILURE_ORDER))[::-1]
    for i, outcome in enumerate(FAILURE_ORDER):
        label, color = OUTCOMES[outcome]
        for g, (offset, group_name) in enumerate([(0.18, "all"), (-0.18, "reachable")]):
            value = shares[outcome][g]
            right.barh(y[i] + offset, value, 0.32, color=color,
                       alpha=0.55 if group_name == "all" else 1.0)
            right.text(value + 0.01, y[i] + offset, f"{value * 100:.1f}%  {group_name}",
                       va="center", fontsize=8, color=INK)
    right.set_yticks(y, [OUTCOMES[o][0] for o in FAILURE_ORDER])
    right.set_xlim(0, 1.0)
    right.set_xticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    right.xaxis.grid(True, color=GRID, linewidth=0.6)
    right.set_axisbelow(True)
    right.set_xlabel("Share of the baseline's random grasps")
    right.set_title("What happens to the baseline's random grasp")
    fig.tight_layout()
    save(fig, "fig2_success_rates.png")


# ======================================================================
# Figure 3: every grasp in every environment
# ======================================================================

def figure_3_every_grasp(df, summary):
    random_df = df[df.experiment == "random"]
    order = (summary[summary.experiment == "random"]
             .sort_values(["corner_angle_deg"]).environment_id.tolist())
    outcome_codes = {o: i for i, o in enumerate(OUTCOMES)}
    table = (random_df.assign(code=random_df.outcome.map(outcome_codes))
             .pivot(index="environment_id", columns="grasp_position", values="code")
             .loc[order])
    colors = ListedColormap([OUTCOMES[o][1] for o in OUTCOMES])

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(table.values, cmap=colors, vmin=-0.5, vmax=len(OUTCOMES) - 0.5,
              aspect="auto", interpolation="nearest")
    grasp_cm = (table.columns.values * 100).round().astype(int)
    ticks = [i for i, g in enumerate(grasp_cm) if g % 5 == 0]
    ax.set_xticks(ticks, [f"{grasp_cm[i]:+d}" for i in ticks])
    ax.set_xlabel("Grasp position along the block (cm from its center;\n"
                  "+ = the end that starts deepest in the start pocket, under the roof)")
    angles = summary.set_index("environment_id").loc[order].corner_angle_deg.values
    rows = [np.argmax(angles >= a) for a in [60, 75, 90, 105, 120, 135]] + [len(angles) - 1]
    ax.set_yticks(rows, [f"{angles[r]:.0f}°" for r in rows])
    ax.set_ylabel("Each row is one random maze, sorted by corner angle")
    ax.spines[["left", "bottom"]].set_visible(False)
    handles = [Patch(color=OUTCOMES[o][1], label=OUTCOMES[o][0]) for o in OUTCOMES]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8)
    ax.set_title("Outcome of every grasp (1 cm apart) in all 200 random mazes")
    fig.tight_layout()
    save(fig, "fig3_every_grasp.png")


# ======================================================================
# Figure 4: what drives the failures
# ======================================================================

def stacked_shares(ax, groups, labels, title, xlabel):
    """100% stacked columns of outcome shares, one column per group."""
    x = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    for outcome in FAILURE_ORDER:
        label, color = OUTCOMES[outcome]
        values = np.array([g[outcome] for g in groups])
        ax.bar(x, values, 0.7, bottom=bottom, color=color, label=label,
               edgecolor=SURFACE, linewidth=2)
        for xi, v, b in zip(x, values, bottom):
            if v >= 0.08:
                text_color = INK if outcome == "arm can't reach" else "#ffffff"
                ax.text(xi, b + v / 2, f"{v * 100:.0f}%", ha="center", va="center",
                        fontsize=8, color=text_color)
        bottom += values
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    ax.set_xlabel(xlabel)
    ax.set_title(title)


def figure_4_what_drives_failure(df, summary):
    random_df = df[(df.experiment == "random") & (df.outcome != "covered at start")]
    env_info = summary[summary.experiment == "random"].set_index("environment_id")
    random_df = random_df.join(env_info[["nearest_pocket_to_robot"]], on="environment_id")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    angle_edges = [60, 75, 90, 105, 120, 135, 150]
    groups, labels = [], []
    for lo, hi in zip(angle_edges[:-1], angle_edges[1:]):
        d = random_df[(random_df.corner_angle_deg >= lo) & (random_df.corner_angle_deg < hi)]
        groups.append({o: (d.outcome == o).mean() for o in FAILURE_ORDER})
        labels.append(f"{lo}–{hi}°\nn={d.environment_id.nunique()}")
    stacked_shares(left, groups, labels, "By corner angle", "Corner angle (n = number of mazes)")
    left.set_ylabel("Share of uncovered grasps")

    distance_edges = [0.30, 0.35, 0.40, 0.45, 0.60]
    groups, labels = [], []
    for lo, hi in zip(distance_edges[:-1], distance_edges[1:]):
        d = random_df[(random_df.nearest_pocket_to_robot >= lo)
                      & (random_df.nearest_pocket_to_robot < hi)]
        groups.append({o: (d.outcome == o).mean() for o in FAILURE_ORDER})
        labels.append(f"{lo:.2f}–{hi:.2f} m\nn={d.environment_id.nunique()}")
    stacked_shares(right, groups, labels,
                   "By how close the nearest pocket is to the robot base",
                   "Robot base to the nearer pocket (n = number of mazes)")
    right.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.suptitle("Sharp corners fail mostly because they put the pockets too close to the robot",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "fig4_what_drives_failure.png")


# ======================================================================
# Figure 5: design map
# ======================================================================

REGIMES = {
    "single grasp works": ("A single grasp works", BLUE),
    "needs a regrasp":    ("Needs a regrasp", ORANGE),
    "arm can't reach":    ("Arm can't reach the pockets", AQUA),
    "can't get through":  ("Block can't get around the corner", INK_2),
}


def regime_of(outcomes: pd.Series) -> str:
    candidates = outcomes[outcomes != "covered at start"]
    if (candidates == "success").any():
        return "single grasp works"
    if (candidates == "covered at goal").any():
        return "needs a regrasp"  # it gets to the goal pocket; a regrasp would fix it
    if (candidates == "arm can't reach").mean() > 0.5:
        return "arm can't reach"
    return "can't get through"


def figure_5_design_map(df):
    design = df[df.experiment == "design"]
    regimes = design.groupby(["corner_angle_deg", "bay_size"]).outcome.apply(regime_of).unstack()
    rates = (design[design.outcome != "covered at start"]
             .groupby(["corner_angle_deg", "bay_size"]).outcome
             .apply(lambda s: (s == "success").mean()).unstack())
    codes = {name: i for i, name in enumerate(REGIMES)}
    colors = ListedColormap([color for _, color in REGIMES.values()])

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.imshow(regimes.replace(codes).values.astype(float), cmap=colors,
              vmin=-0.5, vmax=len(REGIMES) - 0.5, aspect="auto", origin="lower")
    for i in range(regimes.shape[0]):
        for j in range(regimes.shape[1]):
            if regimes.iloc[i, j] == "single grasp works":
                ax.text(j, i, f"{rates.iloc[i, j] * 100:.0f}%", ha="center", va="center",
                        fontsize=7.5, color="#ffffff")
    # 2px surface gaps between cells
    for j in range(regimes.shape[1] + 1):
        ax.axvline(j - 0.5, color=SURFACE, linewidth=2)
    for i in range(regimes.shape[0] + 1):
        ax.axhline(i - 0.5, color=SURFACE, linewidth=2)
    ax.set_xticks(range(regimes.shape[1]), [f"{b * 100:.0f}" for b in regimes.columns])
    ax.set_yticks(range(regimes.shape[0]), [f"{a:.0f}°" for a in regimes.index])
    ax.set_xlabel("Bay size (cm)  ·  the block is 30 cm long")
    ax.set_ylabel("Corner angle")
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    handles = [Patch(color=color, label=label) for label, color in REGIMES.values()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax.set_title("Which maze shapes force a regrasp?  (both roofs 15 cm; numbers = random-grasp success)")
    fig.tight_layout()
    save(fig, "fig5_which_mazes_need_regrasp.png")


# ======================================================================

def save(fig, name):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = os.path.join(FIGURE_DIR, name)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    df = load_results()
    summary = summarize_environments(df)
    summary.to_csv(SUMMARY_FILE, index=False)
    print(f"Saved {SUMMARY_FILE}")
    figure_1_baseline_in_action(summary)
    figure_2_success_rates(summary)
    figure_3_every_grasp(df, summary)
    figure_4_what_drives_failure(df, summary)
    figure_5_design_map(df)


if __name__ == "__main__":
    main()
