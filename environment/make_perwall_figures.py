"""
Figures for the per-wall experiment (the paper's current results).
Run run_per_wall_experiment.py, wall_predictor.py, evaluate_alternate1.py and
evaluate_risk_lazy.py first (run_per_wall.sbatch, run_risk_lazy.sbatch and
run_hard_mazes.sbatch do all of it). Saves into figures/, each as a vector
PDF (used by the paper) and a 300 dpi PNG:

  fig6_perwall_example         one held-out maze: plain Dijkstra's plan hits a wall; the checked plan works
  fig7_perwall_how_wrong       how often map edges fail on the arm, why, and how often plain Dijkstra fails
  fig8_perwall_checking        check first vs lazy: failure rate against checking paid (held-out mazes)
  fig9_perwall_risk_weight     risk-weighted lazy Dijkstra: checking paid vs extra regrasps, per lambda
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
from robot import PALM_ACROSS, PALM_ALONG_BLOCK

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

def draw_maze(ax, layout, reach_circles=True):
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
    if reach_circles:
        for radius in (REACH_INNER, REACH_OUTER):
            ax.add_patch(Circle((0, 0), radius, facecolor="none", edgecolor=MUTED,
                                linestyle=(0, (2, 2)), linewidth=0.6))
    ax.add_patch(Circle((0, 0), 0.08, facecolor="#5a5a5a", edgecolor="none"))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def draw_plan(ax, example, plan_ids, params, grasp_colors, failing_ids=(), failing_vertex=None):
    """Block-center path colored by the grasp in use, block outlines (with the
    hand for each grasp) where the block is set down to regrasp, the edges that
    fail drawn over in red, and the palm footprint plus a cross at the grasp
    pose where the arm hits the maze."""
    poses, grasps, flips = example["vertex_pose"], example["vertex_grasp"], example["vertex_flip"]
    labeled = set()
    for edge_id in plan_ids:
        kind = example["edge_kind"][edge_id]
        u, v = example["edge_u"][edge_id], example["edge_v"][edge_id]
        if kind == "carry":
            path = example["paths"][edge_id]
            g = round(float(grasps[u]), 2)
            ax.plot(path[:, 0], path[:, 1], color=grasp_colors[g], linewidth=1.6,
                    solid_capstyle="round", solid_joinstyle="round", zorder=4)
            if edge_id in failing_ids:
                ax.plot(path[:, 0], path[:, 1], color=CRITICAL, linewidth=1.1,
                        linestyle=(0, (1.5, 1.2)), zorder=4.5)
        elif kind == "regrasp":
            spot = poses[v]
            block = Rect(spot[:2], params.block_length, params.block_width, spot[2])
            ax.add_patch(PolygonPatch(block.corners(), facecolor="white", edgecolor=INK_2,
                                      linewidth=0.7, alpha=0.95, zorder=5))
            for end in (u, v):
                g = round(float(grasps[end]), 2)
                hand, _ = hand_of(poses[end], grasps[end], flips[end])
                ax.plot(*hand[0], "o", color=grasp_colors[g], markersize=4, zorder=6,
                        markeredgecolor="white", markeredgewidth=0.6)
    if failing_vertex is not None:
        pose = poses[failing_vertex]
        block = Rect(pose[:2], params.block_length, params.block_width, pose[2])
        ax.add_patch(PolygonPatch(block.corners(), facecolor="none", edgecolor=CRITICAL,
                                  linewidth=0.7, linestyle=(0, (2, 1.2)), zorder=6))
        hand, yaw = hand_of(pose, grasps[failing_vertex], flips[failing_vertex])
        palm = Rect(hand[0], PALM_ALONG_BLOCK, PALM_ACROSS, pose[2])
        ax.add_patch(PolygonPatch(palm.corners(), facecolor=CRITICAL, alpha=0.25,
                                  edgecolor=CRITICAL, linewidth=0.7, zorder=6))
        ax.plot(*hand[0], "X", color=CRITICAL, markersize=8, zorder=8,
                markeredgecolor="white", markeredgewidth=0.8)
        return hand[0]


# Found by re-checking the failing grasp pose with Drake's collision checker
# (CalcRobotClearance): which arm body is in collision, and how deep.
EXAMPLE_COLLISION = "wrist (iiwa link 6) cuts 12 mm\ninto a 25 cm wall"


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

    plans = {m: list(example["plans"][m]) for m in ("baseline", "reference")}
    offsets = []                      # grasp offsets in the order the plans use them
    for ids in plans.values():
        for i in ids:
            if example["edge_kind"][i] == "carry":
                g = round(float(example["vertex_grasp"][example["edge_u"][i]]), 2)
                if g not in offsets:
                    offsets.append(g)
    grasp_colors = dict(zip(offsets, [GEOMETRIC, REACH, NEARBY, RANDOM]))

    corners = np.vstack([np.asarray(c) for c in layout.walls.values()])
    lo, hi = corners.min(axis=0) - 0.03, corners.max(axis=0) + 0.03

    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 3.1))
    for ax, method in zip(axes, ("baseline", "reference")):
        draw_maze(ax, layout, reach_circles=False)
        ids = plans[method]
        failing = [i for i in ids if not example["edge_ok"][i]]
        bad_vertex = None
        for i in failing:              # the first grasp pose that is itself in collision
            for key, ok in zip([example["unit_keys"][u] for u in example["edge_units"][i]],
                               [example["unit_ok"][u] for u in example["edge_units"][i]]):
                if key[0] == "vertex" and not ok and bad_vertex is None:
                    bad_vertex = key[1]
        where = draw_plan(ax, example, ids, layout.params, grasp_colors, failing, bad_vertex)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        used = []
        for i in ids:
            if example["edge_kind"][i] == "carry":
                g = round(float(example["vertex_grasp"][example["edge_u"][i]]), 2)
                if not used or used[-1] != g:
                    used.append(g)
        sequence = r" $\rightarrow$ ".join(f"{100 * g:.0f}" for g in used)
        n = int(maze.loc[method].regrasps)
        if method == "baseline":
            ax.set_title(f"(a) Plain Dijkstra: grasp {sequence} cm, {n} regrasp. Fails.")
            ax.annotate(EXAMPLE_COLLISION, where, xytext=(-0.43, 0.15),
                        fontsize=7, color=CRITICAL, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=CRITICAL, linewidth=0.6,
                                        shrinkA=0, shrinkB=4))
        else:
            ax.set_title(f"(b) Best checked plan: grasp {sequence} cm, {n} regrasps. Works.")
    key = [Line2D([], [], color=grasp_colors[g], linewidth=2, label=f"{100 * g:.0f} cm grasp")
           for g in offsets]
    key += [Line2D([], [], color=CRITICAL, linewidth=0.8, linestyle=(0, (2, 1.2)),
                   label="edges that fail"),
            Line2D([], [], marker="X", color=CRITICAL, linestyle="none", markersize=6,
                   markeredgecolor="white", label="colliding grasp pose"),
            Line2D([], [], color=LOW_WALL, linewidth=4, label="15 cm wall"),
            Line2D([], [], color=TALL_WALL, linewidth=4, label="25 cm wall"),
            Line2D([], [], color=BLOCK, linewidth=4, label="start"),
            Line2D([], [], color=BLOCK, linewidth=0.9, linestyle=(0, (2.5, 1.5)), label="goal")]
    fig.legend(handles=key, loc="lower center", ncol=len(key), bbox_to_anchor=(0.5, -0.01),
               columnspacing=1.1, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.5)
    save(fig, "fig6_perwall_example")
    return dict(fraction=fraction, radius=radius, seed=seed, grasps=offsets)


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

def figure_8_checking(alt, methods):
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
    # Check first, regrasp edges only: one point (its budget is set by the
    # number of regrasp edges, not chosen). Same held-out mazes, same IK measure.
    regrasp_only = held_out(methods)
    regrasp_only = regrasp_only[regrasp_only.method == "check regrasp steps"]
    ax.plot(100 * regrasp_only.fraction_of_full_check_ik.mean(),
            100 * (1 - regrasp_only.works.astype(float).mean()), "D", color=INK_2,
            markersize=5, markeredgecolor="white", markeredgewidth=0.5, linestyle="none",
            label="check first: regrasp edges only")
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
    """The trade-off risk weighting makes inside lazy Dijkstra: checking paid
    against extra regrasps in the returned plan, one point per lambda."""
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.6))
    labels_at = {0.0, 0.5, 1.0, 2.0, 4.0, 8.0}
    for ax, (df, title) in zip(axes, [(lazy_orig, "(a) Original mazes (52 held out)"),
                                      (lazy_hard, "(b) Hard mazes (144, predictor not refitted)")]):
        df = df[df.solvable.astype(bool) & (df.order == "riskiest first")].copy()
        df["extra"] = df.regrasps - df.best_regrasps
        for predictor, color, marker, name in [("wall", GEOMETRIC, "o", "geometric")]:
            g = df[df.predictor == predictor].groupby("lambda").agg(
                ik=("fraction_of_full_check_ik", "mean"), extra=("extra", "mean"),
                first=("first_plan_works", "mean"))
            ax.plot(100 * g.ik, g.extra, "-", marker=marker, color=color, markersize=4,
                    markeredgecolor="white", markeredgewidth=0.5, label=name, zorder=3)
            if predictor == "wall":
                for lam, r in g.iterrows():
                    if lam in labels_at:
                        ax.annotate(rf"$\lambda$={lam:g}", (100 * r.ik, r.extra), xytext=(4, 2),
                                    textcoords="offset points", fontsize=6.5, color=INK_2)
        ax.set_xlabel("checking paid (% of the IK solves for a full check)")
        ax.set_ylabel("extra regrasps vs. best plan")
        ax.set_title(title)
        ax.set_ylim(bottom=-0.1)
        tidy(ax, "both")
    fig.tight_layout(w_pad=2)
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
    figure_8_checking(alt, methods)
    figure_9_risk_weight(lazy_orig, lazy_hard)
    print("fig10 AUC, edges, % failing:", figure_10_predictor())


if __name__ == "__main__":
    main()
