"""
Figures for the per-wall experiment (the paper's current results).
Run run_per_wall_experiment.py, wall_predictor.py, evaluate_alternate1.py and
evaluate_risk_lazy.py first (run_per_wall.sbatch, run_risk_lazy.sbatch and
run_hard_mazes.sbatch do all of it). Saves into figures/:

  fig6_perwall_example.png         one held-out maze: plain Dijkstra's plan hits a wall; the checked plan works
  fig7_perwall_how_wrong.png       how often map edges fail on the arm, why, and how often plain Dijkstra fails
  fig8_perwall_checking.png        check first vs lazy: failure rate against checking paid (held-out mazes)
  fig9_perwall_risk_weight.png     lazy Dijkstra with risk-weighted costs as lambda grows, original vs hard mazes
  fig10_perwall_predictor.png      ROC and calibration of the predictors on held-out edges

Run from this folder:
    .venv/bin/python make_perwall_figures.py
"""
import glob
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.patches import Polygon as PolygonPatch

from make_baseline_figures import AXIS_LINE, CRITICAL, GRID, INK, INK_2, MUTED, SURFACE, save
from make_regrasp_figures import REACH_INNER, REACH_OUTER, bootstrap, draw_plan

PERWALL = "results_perwall"
HARD = "results_perwall_hard"
TEST_FROM = 20                     # seeds >= this are held out (evaluate_alternate1.TEST_FROM)

# Categorical slots, in fixed order (dataviz reference palette, light mode).
GEOMETRIC, REACH, NEARBY, RANDOM, LAZY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
LOW_WALL, TALL_WALL = "#b4b9c6", "#3d4559"     # 15 cm and 25 cm walls, as in fig11
FLOOR = "#e3edf8"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": AXIS_LINE, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "legend.frameon": False,
})


def tidy(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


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
    for name, corners in layout.walls.items():
        color = TALL_WALL if heights.get(name) == tall and tall > min(heights.values()) else LOW_WALL
        ax.add_patch(PolygonPatch(corners, facecolor=color, edgecolor=color, linewidth=0.5))
    ax.add_patch(PolygonPatch(layout.block_start.corners(), facecolor="#59a64d",
                              edgecolor=INK, linewidth=0.6, zorder=3))
    ax.add_patch(PolygonPatch(layout.block_goal.corners(), facecolor="none",
                              edgecolor="#59a64d", linestyle="--", linewidth=1.2, zorder=3))
    for radius in (REACH_INNER, REACH_OUTER):
        ax.add_patch(Circle((0, 0), radius, facecolor="none", edgecolor=MUTED,
                            linestyle=(0, (3, 3)), linewidth=0.8))
    ax.add_patch(Circle((0, 0), 0.10, facecolor="#4d4d4d"))
    ax.set_aspect("equal")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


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

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9))
    for ax, (method, color) in zip(axes, [("baseline", GEOMETRIC), ("reference", NEARBY)]):
        draw_maze(ax, layout)
        plan_ids = example["plans"][method]
        failing = next((i for i in plan_ids if not example["edge_ok"][i]), None)
        draw_plan(ax, example, plan_ids, layout.params, color, failing)
        r = maze.loc[method]
        n = int(r.regrasps)
        if method == "baseline":
            title = (f"(a) Plain Dijkstra: {n} regrasp{'s' if n != 1 else ''}.\n"
                     f"Fails: the arm or block hits a wall while carrying.")
        else:
            title = (f"(b) Best plan after checking every edge:\n"
                     f"{n} regrasp{'s' if n != 1 else ''}. Works on the arm.")
        ax.set_title(title, fontsize=8, color=INK)
    from matplotlib.lines import Line2D
    key = [Line2D([], [], color=LOW_WALL, linewidth=5, label="15 cm wall"),
           Line2D([], [], color=TALL_WALL, linewidth=5, label="25 cm wall"),
           Line2D([], [], color=MUTED, linestyle=(0, (3, 3)), label="reach table's limits"),
           Line2D([], [], marker="X", color=CRITICAL, linestyle="none", markersize=8,
                  label="first step the arm can't do")]
    fig.legend(handles=key, loc="lower center", ncol=4, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    save(fig, "fig6_perwall_example.png")
    return dict(fraction=fraction, radius=radius, seed=seed,
                base_regrasps=int(maze.loc["baseline"].regrasps),
                ref_regrasps=int(maze.loc["reference"].regrasps))


# ======================================================================
# Figure 7: how wrong is the map?
# ======================================================================

def cause(check, reason):
    reason = str(reason)
    if "jump" in reason:
        return "Arm can't follow\n(joint jump)"
    if "IK" in reason:
        return "No IK solution"
    if check == "vertex":
        return "Hits the maze\nat a grasp pose"
    if check == "carry":
        return "Hits the maze\nwhile carrying"
    return "Hits the maze while\nsetting down or lifting"


def figure_7_how_wrong(mazes, edges, methods):
    ok = mazes[mazes.status == "ok"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.25, 1]})

    # (a) share of edges failing, by kind and tall fraction
    ax = axes[0]
    kinds = ["place", "regrasp", "carry"]
    width = 0.38
    for j, (f, color) in enumerate([(0.25, GEOMETRIC), (0.5, REACH)]):
        sub = ok[ok.tall_fraction == f]
        rates = [100 * (sub[f"{k}_edges_failing"] * sub[f"{k}_edges"]).sum() / sub[f"{k}_edges"].sum()
                 for k in kinds]
        x = np.arange(len(kinds)) + (j - 0.5) * (width + 0.02)
        ax.bar(x, rates, width, color=color, label=f"tall fraction {f}")
        for xi, v in zip(x, rates):
            ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=6.5, color=INK_2)
    ax.set_xticks(range(len(kinds)), kinds)
    ax.set_ylabel("edges that fail on the arm (%)")
    ax.set_title("(a) Failing edges, by kind", fontsize=8, color=INK, loc="left")
    ax.legend(fontsize=6.5, loc="upper left")
    tidy(ax)

    # (b) why edges fail
    ax = axes[1]
    failing = edges[~edges.passes.astype(bool)]
    counts = failing.apply(lambda e: cause(e.failing_check, e.failing_reason), axis=1).value_counts()
    shares = 100 * counts / counts.sum()
    order = shares.sort_values().index
    ax.barh(range(len(order)), shares[order], color=GEOMETRIC, height=0.6)
    for i, label in enumerate(order):
        ax.annotate(f"{shares[label]:.0f}%", (shares[label], i), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=6.5, color=INK_2)
    ax.set_yticks(range(len(order)), order, fontsize=6.5)
    ax.set_xlabel(f"share of failing edges (%), n = {len(failing):,}")
    ax.set_xlim(0, shares.max() * 1.2)
    ax.set_title("(b) Why edges fail", fontsize=8, color=INK, loc="left")
    tidy(ax, "x")

    # (c) plain Dijkstra's plan fails, by radius and tall fraction
    ax = axes[2]
    base = methods[(methods.method == "baseline") & methods.solvable.astype(bool)]
    radii = sorted(base.radius.unique())
    for j, (f, color) in enumerate([(0.25, GEOMETRIC), (0.5, REACH)]):
        stats = [bootstrap(1 - base[(base.radius == r) & (base.tall_fraction == f)].works.astype(float))
                 for r in radii]
        x = np.arange(len(radii)) + (j - 0.5) * (width + 0.02)
        mean = np.array([s[0] for s in stats]) * 100
        err = np.array([[s[0] - s[1], s[2] - s[0]] for s in stats]).T * 100
        ax.bar(x, mean, width, color=color, label=f"tall fraction {f}")
        ax.errorbar(x, mean, yerr=err, fmt="none", ecolor=INK_2, elinewidth=0.8, capsize=2)
    ax.set_xticks(range(len(radii)), [f"{r:.1f} m" for r in radii])
    ax.set_xlabel("ring radius")
    ax.set_ylabel("plain Dijkstra plan fails (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(c) Plain Dijkstra fails", fontsize=8, color=INK, loc="left")
    tidy(ax)

    fig.tight_layout()
    save(fig, "fig7_perwall_how_wrong.png")
    return shares


# ======================================================================
# Figure 8: check first vs lazy, held-out mazes
# ======================================================================

def figure_8_checking(alt):
    test = alt[alt.solvable.astype(bool)]
    fig, ax = plt.subplots(figsize=(3.5, 3.7))
    plain = 100 * (1 - test[test.method == "baseline"].works.astype(float).mean())
    ax.axhline(plain, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    ax.annotate(f"plain Dijkstra, no checks ({plain:.0f}%)", (1.6, plain), xytext=(0, 3),
                textcoords="offset points", fontsize=6.5, color=INK_2)
    series = [("random", RANDOM, "random"), ("reach", REACH, "reach table"),
              ("nearby wall", NEARBY, "nearby wall"), ("wall", GEOMETRIC, "geometric")]
    for predictor, color, label in series:
        rows = test[(test.method == "check riskiest") & (test.predictor == predictor)]
        g = rows.groupby("setting").agg(ik=("fraction_of_full_check_ik", "mean"),
                                        works=("works", "mean")).sort_index()
        x, y = 100 * g.ik.values, 100 * (1 - g.works.values)
        ax.plot(x, y, "-o", color=color, linewidth=2, markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=f"check first, {label}")
    oracle = test[(test.method == "check riskiest") & (test.predictor == "oracle")]
    g = oracle.groupby("setting").agg(ik=("fraction_of_full_check_ik", "mean"), works=("works", "mean"))
    ax.plot(100 * g.ik, 100 * (1 - g.works), ":", color=INK_2, linewidth=1.2,
            label="check first, oracle ranking")
    for predictor, marker, label in [("", "s", "lazy, path order"), ("wall", "D", "lazy, geometric order")]:
        rows = test[(test.method == "lazy") & (test.predictor.fillna("") == predictor)]
        ax.plot(100 * rows.fraction_of_full_check_ik.mean(), 0, marker, color=LAZY, markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=label, clip_on=False, zorder=5)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlim(1.5, 110)
    ax.set_ylim(0, 100)
    ax.set_xlabel("checking paid (% of IK solves for a full check)")
    ax.set_ylabel("plan fails on the arm (%)")
    ax.set_ylim(-2, 100)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=6)
    tidy(ax, "both")
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    save(fig, "fig8_perwall_checking.png")


# ======================================================================
# Figure 9: risk weight x difficulty
# ======================================================================

def figure_9_risk_weight(lazy_orig, lazy_hard):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    sets = [(lazy_orig, "-", "original"), (lazy_hard, "--", "hard")]
    measures = [("first_plan_works", 100, "first plan works (%)", "(a) First plan passes every check"),
                ("plans", 1, "plans tried", "(b) Plans tried before one works"),
                ("cost_ratio", 1, "plan cost / best plan cost", "(c) Cost of the returned plan")]
    for ax, (col, scale, ylabel, title) in zip(axes, measures):
        for df, style, name in sets:
            df = df[df.solvable.astype(bool) & (df.order == "riskiest first")].copy()
            df["cost_ratio"] = df.plan_cost / df.best_cost
            df["first_plan_works"] = df.first_plan_works.astype(float)
            for predictor, color, label in [("wall", GEOMETRIC, "geometric"), ("reach", REACH, "reach table")]:
                g = df[df.predictor == predictor].groupby("lambda")[col].mean() * scale
                ax.plot(g.index, g.values, style, marker="o", color=color, linewidth=2, markersize=3.5,
                        markeredgecolor=SURFACE, markeredgewidth=0.6, label=f"{label}, {name} mazes")
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_xticks([0, 0.1, 0.5, 1, 2, 4, 8], ["0", "0.1", "0.5", "1", "2", "4", "8"])
        ax.set_xlabel(r"risk weight $\lambda$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        tidy(ax)
    axes[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    save(fig, "fig9_perwall_risk_weight.png")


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
    scores = [("geometric", GEOMETRIC, model.predict(test)),
              ("nearby wall", NEARBY, test["tall_distance"].astype(float)),
              ("reach table", REACH, test["reach_p"].astype(float))]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ":", color=MUTED, linewidth=1)
    aucs = {}
    for name, color, s in scores:
        fp, tp = roc(s, passes)
        step = max(1, len(fp) // 4000)
        aucs[name] = auc(s, passes)
        ax.plot(fp[::step], tp[::step], color=color, linewidth=2, label=f"{name} (AUC {aucs[name]:.2f})")
    ax.set_xlabel("passing edges flagged (false positive rate)")
    ax.set_ylabel("failing edges flagged (true positive rate)")
    ax.set_title("(a) Ranking failing edges first", fontsize=8, color=INK, loc="left")
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_aspect("equal")
    tidy(ax, "both")

    ax = axes[1]
    ax.plot([0, 1], [0, 1], ":", color=MUTED, linewidth=1)
    bins = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0])
    for name, color, s in scores:
        if name == "nearby wall":
            continue                     # a distance, not a probability
        idx = np.clip(np.digitize(s, bins) - 1, 0, len(bins) - 2)
        pred = [s[idx == b].mean() for b in range(len(bins) - 1) if (idx == b).sum() >= 100]
        act = [passes[idx == b].mean() for b in range(len(bins) - 1) if (idx == b).sum() >= 100]
        ax.plot(pred, act, "-o", color=color, linewidth=2, markersize=4,
                markeredgecolor=SURFACE, markeredgewidth=0.6, label=name)
    ax.set_xlabel("predicted chance the edge passes")
    ax.set_ylabel("share that actually pass")
    ax.set_title("(b) Calibration (bins of at least 100 edges)", fontsize=8, color=INK, loc="left")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_aspect("equal")
    tidy(ax, "both")
    fig.tight_layout()
    save(fig, "fig10_perwall_predictor.png")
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
