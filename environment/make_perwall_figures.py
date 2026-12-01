"""
Figures for the per-wall experiment (the paper's current results).
Run run_per_wall_experiment.py, wall_predictor.py, evaluate_alternate1.py and
evaluate_risk_lazy.py first (run_per_wall.sbatch, run_risk_lazy.sbatch and
run_hard_mazes.sbatch do all of it). Saves into figures/, each as a vector
PDF (used by the paper) and a 300 dpi PNG:

  fig6_perwall_example         one held-out maze: plain Dijkstra's plan hits a wall; the checked plan works
  fig7_perwall_how_wrong       how often map edges fail on the arm, why, and how often plain Dijkstra fails
  fig8_perwall_checking        check first vs lazy: failure rate against checking paid (held-out mazes)
  fig9_perwall_risk_weight     lazy Dijkstra with risk-weighted costs as lambda grows, original vs hard mazes
  fig10_perwall_predictor      ROC and calibration of the predictors on held-out edges

Figures are drawn at their printed size (IEEE column 3.5 in, page 7.16 in), in
a Times-like font, so LaTeX places them without rescaling the text.

Run from this folder:
    .venv/bin/python make_perwall_figures.py
"""
import glob
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.patches import Polygon as PolygonPatch

from make_regrasp_figures import REACH_INNER, REACH_OUTER, bootstrap
from maze_layout import Rect
from reach_table import hand_of

PERWALL = "results_perwall"
HARD = "results_perwall_hard"
FIGURES = "figures"
TEST_FROM = 20                     # seeds >= this are held out (evaluate_alternate1.TEST_FROM)
COLUMN, PAGE = 3.5, 7.16           # IEEE widths, inches

# Categorical slots in fixed order (dataviz reference palette, light mode).
GEOMETRIC, REACH, NEARBY, RANDOM, LAZY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK_2, MUTED, GRID = "#1a1a1a", "#555555", "#8c8c8c", "#e6e6e6"
CRITICAL = "#d03b3b"
LOW_WALL, TALL_WALL, FLOOR = "#c2c7d2", "#3d4559", "#eaf1f9"   # 15 cm / 25 cm walls, as in fig11
BLOCK = "#4f9a45"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titlepad": 4,
    "lines.linewidth": 1.4, "lines.markersize": 4,
    "legend.frameon": False, "legend.handlelength": 1.8,
    "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white",
    "axes.titleweight": "normal",
    "pdf.fonttype": 42,
})


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)
    print(f"Saved {FIGURES}/{name}.pdf/.png")


def tidy(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def held_out(df):
    return df[(df.seed >= TEST_FROM) & df.solvable.astype(bool)]


# ======================================================================
# Figure 6: one held-out maze
# ======================================================================

def draw_maze(ax, layout):
    for rect in layout.open_areas.values():
        ax.add_patch(PolygonPatch(rect.corners(), facecolor=FLOOR, edgecolor="none"))
    heights = layout.wall_heights or {}
    tall = max(heights.values()) if heights else None
    short = min(heights.values()) if heights else None
    for name, corners in layout.walls.items():
        color = TALL_WALL if heights and tall > short and heights.get(name) == tall else LOW_WALL
        ax.add_patch(PolygonPatch(corners, facecolor=color, edgecolor=color, linewidth=0.3))
    ax.add_patch(PolygonPatch(layout.block_start.corners(), facecolor=BLOCK, edgecolor="none", zorder=3))
    ax.add_patch(PolygonPatch(layout.block_goal.corners(), facecolor="none", edgecolor=BLOCK,
                              linestyle=(0, (2.5, 1.5)), linewidth=0.9, zorder=3))
    for radius in (REACH_INNER, REACH_OUTER):
        ax.add_patch(Circle((0, 0), radius, facecolor="none", edgecolor=MUTED,
                            linestyle=(0, (2, 2)), linewidth=0.6))
    ax.add_patch(Circle((0, 0), 0.08, facecolor="#5a5a5a", edgecolor="none"))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def draw_plan(ax, example, plan_ids, params, color, failing_edge=None):
    """Block-center path while carried, block outlines where it is set down to
    regrasp, hand positions as dots, and a cross at the first failing step."""
    poses, grasps, flips = example["vertex_pose"], example["vertex_grasp"], example["vertex_flip"]
    for edge_id in plan_ids:
        kind = example["edge_kind"][edge_id]
        u, v = example["edge_u"][edge_id], example["edge_v"][edge_id]
        if kind == "carry":
            path = example["paths"][edge_id]
            ax.plot(path[:, 0], path[:, 1], color=color, linewidth=1.4, solid_capstyle="round",
                    solid_joinstyle="round", zorder=4)
            spot, node = path[len(path) // 2], u
        else:
            node = v if kind in ("pick", "regrasp") else u
            spot = poses[node]
            if kind == "regrasp":
                block = Rect(spot[:2], params.block_length, params.block_width, spot[2])
                ax.add_patch(PolygonPatch(block.corners(), facecolor="white", edgecolor=color,
                                          linewidth=0.9, alpha=0.9, zorder=5))
                for end in (u, v):
                    hand, _ = hand_of(poses[end], grasps[end], flips[end])
                    ax.plot(*hand[0], "o", color=color, markersize=3, zorder=6,
                            markeredgecolor="white", markeredgewidth=0.5)
        if edge_id == failing_edge:
            hand, _ = hand_of(spot, grasps[node], flips[node])
            ax.plot(*hand[0], "X", color=CRITICAL, markersize=8, zorder=8,
                    markeredgecolor="white", markeredgewidth=0.8)


def figure_6_example(methods):
    """First held-out maze (tall fraction 0.5) where plain Dijkstra's plan
    fails by hitting the maze while carrying, and the checked plan works."""
    from run_per_wall_experiment import build_per_wall_maze, job_name
    rows = held_out(methods)
    base = rows[(rows.method == "baseline") & ~rows.works.astype(bool)
                & (rows.failing_check == "carry") & rows.failing_reason.str.contains("hits", na=False)
                & (rows.tall_fraction == 0.5)]
    pick = base.sort_values(["radius", "seed"]).iloc[0]
    fraction, radius, seed = float(pick.tall_fraction), float(pick.radius), int(pick.seed)
    with open(os.path.join(PERWALL, "regrasp_examples",
                           job_name(fraction, radius, seed) + ".pkl"), "rb") as f:
        example = pickle.load(f)
    _, layout, _ = build_per_wall_maze(fraction, radius, seed)
    maze = rows[(rows.seed == seed) & (rows.radius == radius) & (rows.tall_fraction == fraction)]
    maze = maze.set_index("method")

    corners = np.vstack([np.asarray(c) for c in layout.walls.values()])
    reach = REACH_OUTER + 0.02
    lo = np.minimum(corners.min(axis=0), -reach) - 0.02
    hi = np.maximum(corners.max(axis=0), reach) + 0.02

    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 3.35))
    for ax, (method, color) in zip(axes, [("baseline", GEOMETRIC), ("reference", NEARBY)]):
        draw_maze(ax, layout)
        plan_ids = example["plans"][method]
        failing = next((i for i in plan_ids if not example["edge_ok"][i]), None)
        draw_plan(ax, example, plan_ids, layout.params, color, failing)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        n = int(maze.loc[method].regrasps)
        s = "s" if n != 1 else ""
        if method == "baseline":
            ax.set_title(f"(a) Plain Dijkstra: {n} regrasp{s}, fails on the arm")
        else:
            ax.set_title(f"(b) Best plan after checking every edge: {n} regrasp{s}, works")
    key = [Line2D([], [], color=LOW_WALL, linewidth=4, label="15 cm wall"),
           Line2D([], [], color=TALL_WALL, linewidth=4, label="25 cm wall"),
           Line2D([], [], color=BLOCK, linewidth=4, label="block at start"),
           Line2D([], [], color=BLOCK, linewidth=0.9, linestyle=(0, (2.5, 1.5)), label="goal"),
           Line2D([], [], color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)), label="reach limits"),
           Line2D([], [], marker="X", color=CRITICAL, linestyle="none", markersize=6,
                  markeredgecolor="white", label="first failing step")]
    fig.legend(handles=key, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01),
               columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.5)
    save(fig, "fig6_perwall_example")
    return dict(fraction=fraction, radius=radius, seed=seed,
                base_regrasps=int(maze.loc["baseline"].regrasps),
                ref_regrasps=int(maze.loc["reference"].regrasps))


# ======================================================================
# Figure 7: how wrong is the map?
# ======================================================================

def cause(check, reason):
    reason = str(reason)
    if "jump" in reason:
        return "Joint jump"
    if "IK" in reason:
        return "No IK solution"
    if check == "vertex":
        return "Hits maze at grasp pose"
    if check == "carry":
        return "Hits maze while carrying"
    return "Hits maze setting down/lifting"


def paired_bars(ax, groups, series, width=0.36, labels=True, errors=None):
    """Grouped bars: series = [(label, color, values)], one value per group."""
    for j, (label, color, values) in enumerate(series):
        x = np.arange(len(groups)) + (j - (len(series) - 1) / 2) * (width + 0.03)
        ax.bar(x, values, width, color=color, label=label, edgecolor="white", linewidth=0.4)
        if errors is not None:
            ax.errorbar(x, values, yerr=errors[j], fmt="none", ecolor=INK_2, elinewidth=0.6, capsize=1.5)
        if labels:
            for xi, v in zip(x, values):
                ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 1.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6, color=INK_2)
    ax.set_xticks(range(len(groups)), groups)


def figure_7_how_wrong(mazes, edges, methods):
    ok = mazes[mazes.status == "ok"]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.15),
                             gridspec_kw={"width_ratios": [1, 1.35, 1]})
    fractions = [(0.25, GEOMETRIC), (0.5, REACH)]

    ax = axes[0]
    kinds = ["place", "regrasp", "carry"]
    series = []
    for f, color in fractions:
        sub = ok[ok.tall_fraction == f]
        series.append((f"tall fraction {f}", color,
                       [100 * (sub[f"{k}_edges_failing"] * sub[f"{k}_edges"]).sum() / sub[f"{k}_edges"].sum()
                        for k in kinds]))
    paired_bars(ax, kinds, series)
    ax.set_ylabel("edges failing (%)")
    ax.set_ylim(0, 10.5)
    ax.set_title("(a) Failing edges by kind")
    ax.legend(loc="upper left", handlelength=1, borderaxespad=0.2)
    tidy(ax)

    ax = axes[1]
    failing = edges[~edges.passes.astype(bool)]
    counts = failing.apply(lambda e: cause(e.failing_check, e.failing_reason), axis=1).value_counts()
    shares = 100 * counts / counts.sum()
    order = shares.sort_values().index
    ax.barh(range(len(order)), shares[order], color=GEOMETRIC, height=0.62)
    for i, label in enumerate(order):
        ax.annotate(f"{shares[label]:.0f}%", (shares[label], i), xytext=(2, 0),
                    textcoords="offset points", va="center", fontsize=6.5, color=INK_2)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"share of the {len(failing):,} failing edges (%)")
    ax.set_xlim(0, 88)
    ax.set_title("(b) Why edges fail")
    tidy(ax, "x")

    ax = axes[2]
    base = methods[(methods.method == "baseline") & methods.solvable.astype(bool)]
    radii = sorted(base.radius.unique())
    series, errors = [], []
    for f, color in fractions:
        stats = [bootstrap(1 - base[(base.radius == r) & (base.tall_fraction == f)].works.astype(float))
                 for r in radii]
        series.append((f"tall fraction {f}", color, [100 * s[0] for s in stats]))
        errors.append(np.array([[s[0] - s[1], s[2] - s[0]] for s in stats]).T * 100)
    paired_bars(ax, [f"{r:.1f} m" for r in radii], series, labels=False, errors=errors)
    ax.set_xlabel("ring radius")
    ax.set_ylabel("plain Dijkstra fails (%)")
    ax.set_ylim(0, 100)
    ax.set_title("(c) Plain Dijkstra's plan fails")
    tidy(ax)

    fig.tight_layout(w_pad=1.2)
    save(fig, "fig7_perwall_how_wrong")
    return shares


# ======================================================================
# Figure 8: check first vs lazy, held-out mazes
# ======================================================================

def figure_8_checking(alt):
    test = alt[alt.solvable.astype(bool)]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.9))
    plain = 100 * (1 - test[test.method == "baseline"].works.astype(float).mean())
    ax.axhline(plain, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.annotate(f"plain Dijkstra, no checks ({plain:.0f}%)", (1.25, plain), xytext=(0, 2),
                textcoords="offset points", fontsize=6.5, color=INK_2, va="bottom")
    series = [("random", RANDOM, "v", "random"), ("reach", REACH, "s", "reach table"),
              ("nearby wall", NEARBY, "^", "nearby wall"), ("wall", GEOMETRIC, "o", "geometric")]
    for predictor, color, marker, label in series:
        rows = test[(test.method == "check riskiest") & (test.predictor == predictor)]
        g = rows.groupby("setting").agg(ik=("fraction_of_full_check_ik", "mean"),
                                        works=("works", "mean")).sort_index()
        ax.plot(100 * g.ik.values, 100 * (1 - g.works.values), "-", marker=marker, color=color,
                markeredgecolor="white", markeredgewidth=0.5, label=f"check first: {label}")
    oracle = test[(test.method == "check riskiest") & (test.predictor == "oracle")]
    g = oracle.groupby("setting").agg(ik=("fraction_of_full_check_ik", "mean"),
                                      works=("works", "mean")).sort_index()
    ax.plot(100 * g.ik, 100 * (1 - g.works), linestyle=(0, (1, 1.5)), color=INK_2, linewidth=1.1,
            label="check first: oracle")
    for predictor, marker, label in [("", "P", "lazy: path order"), ("wall", "*", "lazy: geometric order")]:
        rows = test[(test.method == "lazy") & (test.predictor.fillna("") == predictor)]
        ax.plot(100 * rows.fraction_of_full_check_ik.mean(), 0, marker, color=LAZY,
                markersize=7 if marker == "*" else 5.5, markeredgecolor="white", markeredgewidth=0.5,
                label=label, clip_on=False, zorder=5, linestyle="none")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlim(1.2, 110)
    ax.set_ylim(0, 100)
    ax.set_xlabel("checking paid (% of the IK solves for a full check)")
    ax.set_ylabel("plan fails on the arm (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.2,
              handlelength=2.2)
    tidy(ax, "both")
    fig.tight_layout()
    save(fig, "fig8_perwall_checking")


# ======================================================================
# Figure 9: risk weight x difficulty
# ======================================================================

def figure_9_risk_weight(lazy_orig, lazy_hard):
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.2))
    sets = [(lazy_orig, "-", "white", "original"), (lazy_hard, (0, (3, 1.5)), None, "hard")]
    measures = [("first_plan_works", 100, "first plan works (%)", "(a) First plan passes every check"),
                ("plans", 1, "plans tried", "(b) Plans tried before one works"),
                ("cost_ratio", 1, "cost / best plan's cost", "(c) Cost of the returned plan")]
    for ax, (col, scale, ylabel, title) in zip(axes, measures):
        for df, style, face, name in sets:
            df = df[df.solvable.astype(bool) & (df.order == "riskiest first")].copy()
            df["cost_ratio"] = df.plan_cost / df.best_cost
            df["first_plan_works"] = df.first_plan_works.astype(float)
            for predictor, color, label in [("wall", GEOMETRIC, "geometric"), ("reach", REACH, "reach table")]:
                g = df[df.predictor == predictor].groupby("lambda")[col].mean() * scale
                ax.plot(g.index, g.values, linestyle=style, marker="o", color=color, markersize=3.2,
                        markerfacecolor=face or color, markeredgecolor=color, markeredgewidth=0.8,
                        label=f"{label}, {name} mazes")
        ax.set_xscale("symlog", linthresh=0.05, linscale=0.4)
        ax.set_xticks([0, 0.1, 0.5, 1, 2, 4, 8], ["0", "0.1", "0.5", "1", "2", "4", "8"])
        ax.minorticks_off()
        ax.set_xlabel(r"risk weight $\lambda$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        tidy(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               columnspacing=1.6, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.2)
    save(fig, "fig9_perwall_risk_weight")


# ======================================================================
# Figure 10: predictor ROC and calibration
# ======================================================================

def roc(score_of_pass, passes):
    """False/true positive rates for flagging failing edges, riskiest first."""
    fails = ~passes
    order = np.argsort(score_of_pass, kind="stable")
    tp = np.cumsum(fails[order]) / fails.sum()
    fp = np.cumsum(~fails[order]) / (~fails).sum()
    return np.r_[0, fp], np.r_[0, tp]


def auc(score_of_pass, passes):
    from scipy.stats import rankdata
    ranks = rankdata(score_of_pass)
    n_pass, n_fail = passes.sum(), (~passes).sum()
    return (ranks[passes].sum() - n_pass * (n_pass + 1) / 2) / (n_pass * n_fail)


def figure_10_predictor():
    from wall_predictor import WallPredictor, load_features
    paths = sorted(glob.glob(os.path.join(PERWALL, "features", "f*.npz")))
    seeds = [int(np.load(p)["seed"]) for p in paths]
    train = load_features([p for p, s in zip(paths, seeds) if s < TEST_FROM])
    test = load_features([p for p, s in zip(paths, seeds) if s >= TEST_FROM])
    model = WallPredictor().fit(train)
    passes = test["edge_ok"].astype(bool)
    scores = [("geometric", GEOMETRIC, "-", model.predict(test)),
              ("nearby wall", NEARBY, (0, (4, 1.5)), test["tall_distance"].astype(float)),
              ("reach table", REACH, (0, (1.5, 1.2)), test["reach_p"].astype(float))]

    fig, axes = plt.subplots(1, 2, figsize=(PAGE * 0.72, 2.55))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8)
    aucs = {}
    for name, color, style, s in scores:
        fp, tp = roc(s, passes)
        step = max(1, len(fp) // 4000)
        aucs[name] = auc(s, passes)
        ax.plot(fp[::step], tp[::step], color=color, linestyle=style, label=f"{name} (AUC {aucs[name]:.2f})")
    ax.set_xlabel("passing edges flagged (false positive rate)")
    ax.set_ylabel("failing edges flagged (true positive rate)")
    ax.set_title("(a) Ranking failing edges first")
    ax.legend(loc="lower right", borderaxespad=0.2)

    ax = axes[1]
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8)
    bins = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0])
    for name, color, style, s in scores:
        if name == "nearby wall":
            continue                     # a distance, not a probability
        idx = np.clip(np.digitize(s, bins) - 1, 0, len(bins) - 2)
        keep = [b for b in range(len(bins) - 1) if (idx == b).sum() >= 100]
        ax.plot([s[idx == b].mean() for b in keep], [passes[idx == b].mean() for b in keep],
                linestyle=style, marker="o", color=color, markersize=3.2,
                markeredgecolor="white", markeredgewidth=0.5, label=name)
    ax.set_xlabel("predicted chance the edge passes")
    ax.set_ylabel("share that actually pass")
    ax.set_title("(b) Calibration")
    ax.legend(loc="upper left", borderaxespad=0.2)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
        tidy(ax, "both")
    fig.tight_layout(w_pad=2)
    save(fig, "fig10_perwall_predictor")
    return aucs, len(passes), 100 * (~passes).mean()


def main():
    mazes = pd.read_csv(os.path.join(PERWALL, "regrasp_mazes.csv"))
    methods = pd.read_csv(os.path.join(PERWALL, "regrasp_methods.csv"),
                          dtype={"failing_reason": str, "failing_check": str})
    edges = pd.read_csv(os.path.join(PERWALL, "regrasp_edges.csv.gz"),
                        usecols=["passes", "failing_check", "failing_reason"])
    alt = pd.read_csv(os.path.join(PERWALL, "alternate1.csv"))
    lazy_orig = pd.read_csv(os.path.join(PERWALL, "risk_lazy.csv"))
    lazy_hard = pd.read_csv(os.path.join(HARD, "risk_lazy.csv"))

    print("fig6 maze:", figure_6_example(methods))
    print("fig7 causes (%):", figure_7_how_wrong(mazes, edges, methods).round(1).to_dict())
    figure_8_checking(alt)
    figure_9_risk_weight(lazy_orig, lazy_hard)
    print("fig10 AUC, edges, % failing:", figure_10_predictor())


if __name__ == "__main__":
    main()
