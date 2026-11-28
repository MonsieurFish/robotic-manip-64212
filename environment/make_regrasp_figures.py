"""
Figures and the summary table for the regrasp experiment
(run run_regrasp_experiment.py first).

Saves into figures/:
  fig6_ring_example.png          one maze: a cheap-graph plan that fails on the arm, and one that works
  fig7_how_wrong.png             how often cheap-graph edges fail on the arm, and why
  fig8_failure_vs_checking.png   main result: how often plans fail vs how much arm checking was paid
  fig9_risk_weight.png           Alternate 2's trade-off: failures vs extra regrasps as lambda grows
  fig10_by_radius.png            failure rate by ring size
and into results/:
  regrasp_summary.csv            one row per method x setting (the paper's main table)
  regrasp_numbers.txt            every number quoted in the paper, in one place

Run from this folder:
    .venv/bin/python make_regrasp_figures.py
"""

import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.patches import Polygon as PolygonPatch

from make_baseline_figures import (AXIS_LINE, BLUE, CRITICAL, GRID, INK, INK_2,
                                   MUTED, ORANGE, AQUA, SURFACE, save)
from maze_layout import Rect
from reach_table import ReachTable, hand_of
from ring_layout import make_ring_layout, sample_ring_params

RESULTS = "results"
VIOLET = "#6a4ce2"
REACH_INNER, REACH_OUTER = 0.40, 0.775   # where the reach table's IK succeeds (m)

METHOD_COLORS = {"baseline": INK_2, "check riskiest": BLUE, "check random": ORANGE,
                 "check regrasp steps": ORANGE, "risk-weighted": AQUA, "lazy": VIOLET,
                 "reference": INK}

# Failure reasons grouped into four causes for the figures.
CAUSES = [
    ("Arm can't reach the spot", lambda check, reason: check == "vertex" and "IK" in reason),
    ("Arm can't reach partway", lambda check, reason: "IK" in reason),
    ("Arm can't follow the motion", lambda check, reason: "jump" in reason or "configuration" in reason),
    ("Arm or block hits the maze", lambda check, reason: "hits" in reason),
]


def cause_of(check, reason):
    for label, test in CAUSES:
        if test(check, reason):
            return label
    return "Other"


def load():
    mazes = pd.read_csv(os.path.join(RESULTS, "regrasp_mazes.csv"))
    methods = pd.read_csv(os.path.join(RESULTS, "regrasp_methods.csv"),
                          keep_default_na=False, na_values=[""])
    edges = pd.read_csv(os.path.join(RESULTS, "regrasp_edges.csv.gz"),
                        keep_default_na=False, na_values=[""])
    for column in ("setting", "failing_step", "failing_check", "failing_reason"):
        methods[column] = methods[column].fillna("").astype(str)
    for column in ("failing_check", "failing_reason"):
        edges[column] = edges[column].fillna("").astype(str)
    methods["failed"] = ~methods["works"].astype(bool)
    methods["no_plan"] = ~methods["plan_found"].astype(bool)
    methods["plan_fails_on_arm"] = methods["plan_found"].astype(bool) & ~methods["works"].astype(bool)
    reference = methods[methods.method == "reference"].set_index("seed")["regrasps"]
    methods["extra_regrasps"] = methods["regrasps"] - methods["seed"].map(reference)
    return mazes, methods, edges


def bootstrap(values, draws=4000, seed=0):
    """Mean and 95% interval, resampling mazes."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(draws, len(values))).mean(axis=1)
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


# ======================================================================
# Summary table
# ======================================================================

def summary_table(methods):
    solvable = methods[methods.solvable.astype(bool)]
    rows = []
    for (method, setting), group in solvable.groupby(["method", "setting"], sort=False):
        fail, low, high = bootstrap(group.failed)
        working = group[group.works.astype(bool)]
        rows.append({
            "method": method, "setting": setting, "mazes": len(group),
            "failure_rate": round(fail, 3), "failure_low": round(low, 3),
            "failure_high": round(high, 3),
            "plan_fails_on_arm": round(group.plan_fails_on_arm.mean(), 3),
            "no_plan_found": round(group.no_plan.mean(), 3),
            "mean_regrasps": round(group.regrasps.mean(), 2),
            "mean_extra_regrasps_when_works": round(working.extra_regrasps.mean(), 2)
            if len(working) else np.nan,
            "mean_edges_checked": round(group.edges_checked.mean(), 1),
            "mean_fraction_edges_checked": round(group.fraction_checked.mean(), 4),
            "mean_ik_solves": round(group.ik_solves.mean(), 0),
            "mean_fraction_of_full_check_ik": round(group.fraction_of_full_check_ik.mean(), 4),
            "mean_check_seconds": round(group.check_seconds.mean(), 2),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS, "regrasp_summary.csv"), index=False)
    return table


# ======================================================================
# Figure 6: one maze
# ======================================================================

def draw_ring(ax, layout):
    for rect in layout.open_areas.values():
        ax.add_patch(PolygonPatch(rect.corners(), facecolor="#cde0f5", edgecolor="none"))
    for corners in layout.walls.values():
        ax.add_patch(PolygonPatch(corners, facecolor="#737f99", edgecolor="#737f99", linewidth=0.5))
    for rect in layout.roofs.values():
        ax.add_patch(PolygonPatch(rect.corners(), facecolor="#f29933", alpha=0.35,
                                  hatch="///", edgecolor="#b36b1f", linewidth=0.5))
    ax.add_patch(PolygonPatch(layout.block_start.corners(), facecolor="#59a64d",
                              edgecolor=INK, linewidth=0.6))
    ax.add_patch(PolygonPatch(layout.block_goal.corners(), facecolor="none",
                              edgecolor="#59a64d", linestyle="--", linewidth=1.2))
    ax.annotate("start", layout.block_start.center + np.array([-0.02, 0.07]), fontsize=7,
                color=INK_2, ha="center")
    ax.annotate("goal", layout.block_goal.center + np.array([-0.02, -0.09]), fontsize=7,
                color=INK_2, ha="center")
    # Where the reach table says the arm can hold a top-down grasp.
    ax.add_patch(Circle((0, 0), REACH_INNER, facecolor=CRITICAL, alpha=0.06, edgecolor="none"))
    for radius in (REACH_INNER, REACH_OUTER):
        ax.add_patch(Circle((0, 0), radius, facecolor="none", edgecolor=MUTED,
                            linestyle=(0, (3, 3)), linewidth=0.8))
    ax.annotate("arm can't reach\nstraight down", (0, -0.24), fontsize=6.5, color=MUTED, ha="center")
    ax.add_patch(Circle((0, 0), 0.10, facecolor="#4d4d4d"))
    ax.set_aspect("equal")
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(-0.95, 0.95)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def draw_plan(ax, example, plan_ids, params, color, failing_edge=None):
    """Block-center path for carries, block outlines at regrasp spots, hand
    positions as dots; the first failing edge gets a red cross."""
    poses, grasps, flips = example["vertex_pose"], example["vertex_grasp"], example["vertex_flip"]
    for edge_id in plan_ids:
        kind = example["edge_kind"][edge_id]
        u, v = example["edge_u"][edge_id], example["edge_v"][edge_id]
        if kind == "carry":
            path = example["paths"][edge_id]
            ax.plot(path[:, 0], path[:, 1], color=color, linewidth=2, solid_capstyle="round", zorder=4)
            spot = path[len(path) // 2]
            node = u
        else:
            node = v if kind in ("pick", "regrasp") else u
            spot = poses[node]
            if kind == "regrasp":
                block = Rect(spot[:2], params.block_length, params.block_width, spot[2])
                ax.add_patch(PolygonPatch(block.corners(), facecolor="none", edgecolor=color,
                                          linewidth=1.0, zorder=5))
                for end in (u, v):
                    hand, _ = hand_of(poses[end], grasps[end], flips[end])
                    ax.plot(*hand[0], "o", color=color, markersize=3.5, zorder=6,
                            markeredgecolor=SURFACE, markeredgewidth=0.6)
        if edge_id == failing_edge:
            hand, _ = hand_of(spot, grasps[node], flips[node])
            ax.plot(*hand[0], "X", color=CRITICAL, markersize=11, zorder=8,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)


def figure_6_example(methods):
    """A maze where plain Dijkstra's plan fails on the arm but the best checked
    plan works, preferring a reach failure (the most common cause)."""
    base = methods[(methods.method == "baseline") & methods.plan_fails_on_arm]
    reach = base[base.failing_reason.astype(str).str.contains("IK")]
    candidates = (reach if len(reach) else base).sort_values("seed")
    candidates = candidates[candidates.seed.isin(methods[(methods.method == "reference")
                                                         & methods.works.astype(bool)].seed)]
    if len(candidates) == 0:
        print("No maze where the baseline fails but a plan exists; skipping figure 6.")
        return None
    seed = int(candidates.iloc[0].seed)
    with open(os.path.join(RESULTS, "regrasp_examples", f"maze_{seed:03d}.pkl"), "rb") as f:
        example = pickle.load(f)
    ring = sample_ring_params(seed)
    layout = make_ring_layout(ring)
    rows = methods[methods.seed == seed].set_index(["method", "setting"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    panels = [("baseline", "", BLUE), ("reference", "", AQUA)]
    for ax, (method, setting, color) in zip(axes, panels):
        draw_ring(ax, layout)
        row = rows.loc[(method, setting)]
        plan_ids = example["plans"][f"{method} {setting}".strip()]
        failing = next((i for i in plan_ids if not example["edge_ok"][i]), None)
        draw_plan(ax, example, plan_ids, layout.params, color, failing)
        if method == "baseline":
            title = (f"Plain Dijkstra on the cheap graph: {int(row.regrasps)} regrasps.\n"
                     f"Fails on the arm ({row.failing_step}: {row.failing_reason}).")
        else:
            title = (f"Best plan after checking every edge: {int(row.regrasps)} regrasps.\n"
                     f"Works on the arm.")
        ax.set_title(title, fontsize=9)
    fig.suptitle(f"Ring maze, seed {seed} (radius {ring.radius:.2f} m). Lines: the block's path while "
                 "carried. Outlines: where the block is set down to regrasp.\nDots: hand positions. "
                 "×: the first step the arm can't do. Dashed circles: the reach table's limits "
                 f"({REACH_INNER:.2f} and {REACH_OUTER:.3f} m from the base).",
                 fontsize=8, color=INK_2, y=0.015, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig6_ring_example.png")
    return seed


# ======================================================================
# Figure 7: how wrong is the cheap graph?
# ======================================================================

def figure_7_how_wrong(mazes, edges):
    ok = mazes[mazes.status == "ok"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.2, 1, 1]})

    # (a) share of edges failing vs ring radius
    ax = axes[0]
    for kind, color, label in [("regrasp_edges_failing", BLUE, "Regrasp edges"),
                               ("carry_edges_failing", ORANGE, "Carry edges")]:
        ax.plot(ok.radius, ok[kind] * 100, "o", color=color, markersize=4, alpha=0.75,
                markeredgecolor=SURFACE, markeredgewidth=0.5, label=label)
    ax.set_xlabel("Ring radius (m)")
    ax.set_ylabel("Edges that fail on the arm (%)")
    ax.set_title("How wrong is the cheap graph?")
    ax.legend(loc="upper center", fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)

    # (b) why edges fail
    ax = axes[1]
    failing = edges[~edges.passes.astype(bool)].copy()
    failing["cause"] = [cause_of(c, r) for c, r in zip(failing.failing_check,
                                                        failing.failing_reason.astype(str))]
    labels = [label for label, _ in CAUSES]
    shares = [(failing.cause == label).mean() * 100 for label in labels]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, shares, color=INK_2, height=0.6)
    for yi, share in zip(y, shares):
        ax.annotate(f"{share:.1f}%", (share, yi), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of failing edges (%)")
    ax.set_title(f"Why edges fail ({len(failing):,} failing edges)")

    # (c) does the reach table predict it?
    ax = axes[2]
    bins = [("In reach\n(p > 0.99)", edges.predicted > 0.99),
            ("Edge of reach\n(0.01 to 0.99)", (edges.predicted >= 0.01) & (edges.predicted <= 0.99)),
            ("Out of reach\n(p < 0.01)", edges.predicted < 0.01)]
    rates = [edges[mask].passes.mean() * 100 for _, mask in bins]
    counts = [int(mask.sum()) for _, mask in bins]
    x = np.arange(len(bins))
    ax.bar(x, rates, color=[AQUA, MUTED, CRITICAL], width=0.6)
    for xi, rate, count in zip(x, rates, counts):
        ax.annotate(f"{rate:.1f}%\n({count:,} edges)", (xi, rate), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [label for label, _ in bins], fontsize=8)
    ax.set_xlabel("What the reach table predicts")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Edges that pass on the arm (%)")
    ax.set_title("Does the reach table predict it?")
    fig.tight_layout()
    save(fig, "fig7_how_wrong.png")


# ======================================================================
# Figure 8: failure rate vs checking paid (the main result)
# ======================================================================

def figure_8_failure_vs_checking(table):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True,
                                      gridspec_kw={"width_ratios": [1, 1.6]})

    # Left: methods that check nothing.
    no_checks = table[table.method.isin(["baseline", "risk-weighted"])].reset_index(drop=True)
    labels = ["Plain Dijkstra (baseline)" if r.method == "baseline"
              else f"Risk-weighted, λ = {float(r.setting):g}" for r in no_checks.itertuples()]
    x = np.arange(len(no_checks))
    colors = [METHOD_COLORS[m] for m in no_checks.method]
    for xi, r, color in zip(x, no_checks.itertuples(), colors):
        left.plot([xi, xi], [r.failure_low * 100, r.failure_high * 100], color=color, linewidth=1.5)
        left.plot(xi, r.failure_rate * 100, "o", color=color, markersize=7,
                  markeredgecolor=SURFACE, markeredgewidth=1)
        left.annotate(f"+{r.mean_extra_regrasps_when_works:.2f}" if r.mean_extra_regrasps_when_works > 0
                      else f"{r.mean_extra_regrasps_when_works:+.2f}",
                      (xi, r.failure_high * 100), xytext=(0, 4), textcoords="offset points",
                      ha="center", fontsize=7, color=INK_2)
    left.set_xticks(x, labels, rotation=40, ha="right", fontsize=8)
    left.set_ylabel("Plans that fail (%)\n(no plan found, or the plan fails on the arm)")
    left.set_title("No arm checks")
    left.annotate("numbers above the bars: extra regrasps vs the best plan, when the plan works",
                  (0.02, 0.02), xycoords="axes fraction", fontsize=7, color=MUTED)
    left.set_ylim(-2, no_checks.failure_high.max() * 100 + 6)
    left.grid(axis="y", color=GRID, linewidth=0.6)

    # Right: methods that check, against how much checking they paid.
    right.set_xscale("log")
    for method, label in [("check riskiest", "Check the riskiest edges first"),
                          ("check random", "Check random edges")]:
        rows = table[table.method == method].sort_values("mean_fraction_of_full_check_ik")
        color = METHOD_COLORS[method]
        right.plot(rows.mean_fraction_of_full_check_ik * 100, rows.failure_rate * 100, "-o",
                   color=color, linewidth=2, markersize=6, markeredgecolor=SURFACE)
        first = rows.iloc[0]
        right.annotate(label, (first.mean_fraction_of_full_check_ik * 100, first.failure_rate * 100),
                       xytext=(-4, 8), textcoords="offset points", fontsize=8, color=INK)
        for r in (rows.itertuples() if method == "check riskiest" else []):
            right.annotate(f"{float(r.setting) * 100:g}%",
                           (r.mean_fraction_of_full_check_ik * 100, r.failure_rate * 100),
                           xytext=(0, -12), textcoords="offset points", ha="center",
                           fontsize=6.5, color=MUTED)
    singles = [("check regrasp steps", "", "Check only regrasp steps", "s", (-8, -3)),
               ("lazy", "path order", "Lazy Dijkstra", "D", (7, 4)),
               ("reference", "", "Check everything", "o", (-7, 6))]
    for method, setting, label, marker, offset in singles:
        r = table[(table.method == method) & (table.setting.astype(str) == setting)].iloc[0]
        right.plot(r.mean_fraction_of_full_check_ik * 100, r.failure_rate * 100, marker,
                   color=METHOD_COLORS[method], markersize=8, markeredgecolor=SURFACE,
                   clip_on=False, zorder=5)
        right.annotate(label, (r.mean_fraction_of_full_check_ik * 100, r.failure_rate * 100),
                       xytext=offset, textcoords="offset points", fontsize=8, color=INK,
                       ha="left" if offset[0] > 0 else "right")
    baseline_rate = table[table.method == "baseline"].iloc[0].failure_rate * 100
    right.axhline(baseline_rate, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
    right.annotate("plain Dijkstra, no checks", (0.02, baseline_rate), xycoords=("axes fraction", "data"),
                   xytext=(0, 4), textcoords="offset points", ha="left", fontsize=7, color=INK_2)
    right.annotate("numbers on the blue line: share of edges checked", (0.98, 0.97),
                   xycoords="axes fraction", fontsize=7, color=MUTED, ha="right", va="top")
    right.set_xlabel("Arm checking paid (% of the IK solves needed to check every edge, log scale)")
    right.set_title("With arm checks")
    right.grid(axis="y", color=GRID, linewidth=0.6)
    right.set_ylim(bottom=-2)
    fig.tight_layout()
    save(fig, "fig8_failure_vs_checking.png")


# ======================================================================
# Figure 9: Alternate 2's trade-off
# ======================================================================

def figure_9_risk_weight(table):
    rows = table[table.method == "risk-weighted"].copy()
    rows["weight"] = rows.setting.astype(float)
    base = table[table.method == "baseline"].iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.fill_between(rows.weight, rows.failure_low * 100, rows.failure_high * 100, color=AQUA, alpha=0.15,
                   linewidth=0)
    a.plot(rows.weight, rows.failure_rate * 100, "-o", color=AQUA, linewidth=2, markersize=6,
           markeredgecolor=SURFACE)
    a.axhline(base.failure_rate * 100, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
    a.annotate("plain Dijkstra", (rows.weight.max(), base.failure_rate * 100), xytext=(0, 4),
               textcoords="offset points", ha="right", fontsize=7, color=INK_2)
    a.set_xscale("log")
    a.set_xlabel("Risk weight λ (regrasps per unit of −ln p)")
    a.set_ylabel("Plans that fail (%)")
    a.set_title("Failure rate as the risk weight grows")
    a.set_ylim(bottom=0)
    a.grid(axis="y", color=GRID, linewidth=0.6)

    b.plot(rows.weight, rows.mean_regrasps, "-o", color=AQUA, linewidth=2, markersize=6,
           markeredgecolor=SURFACE)
    b.axhline(base.mean_regrasps, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
    b.annotate("plain Dijkstra", (rows.weight.max(), base.mean_regrasps), xytext=(0, 4),
               textcoords="offset points", ha="right", fontsize=7, color=INK_2)
    b.set_xscale("log")
    b.set_xlabel("Risk weight λ (regrasps per unit of −ln p)")
    b.set_ylabel("Regrasps per plan (mean)")
    b.set_title("Regrasps per plan as the risk weight grows")
    b.grid(axis="y", color=GRID, linewidth=0.6)
    fig.tight_layout()
    save(fig, "fig9_risk_weight.png")


# ======================================================================
# Figure 10: by ring radius
# ======================================================================

def figure_10_by_radius(methods):
    solvable = methods[methods.solvable.astype(bool)].copy()
    edges = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    solvable["radius_bin"] = pd.cut(solvable.radius, edges, include_lowest=True)
    shown = [("baseline", "", "Plain Dijkstra"),
             ("risk-weighted", "1.0", "Risk-weighted, λ = 1"),
             ("check riskiest", "0.1", "Check riskiest 10%"),
             ("lazy", "path order", "Lazy Dijkstra")]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    centers = [(lo + hi) / 2 for lo, hi in zip(edges[:-1], edges[1:])]
    for method, setting, label in shown:
        rows = solvable[(solvable.method == method) & (solvable.setting.astype(str) == setting)]
        rates = rows.groupby("radius_bin", observed=False).failed.mean() * 100
        dashed = method == "baseline"   # drawn dashed so lines on top of it stay visible
        ax.plot(centers, rates.values, "--o" if dashed else "-o", color=METHOD_COLORS[method],
                linewidth=2.5 if dashed else 2, markersize=5, markeredgecolor=SURFACE,
                label=label, zorder=2 if dashed else 3)
    counts = solvable[solvable.method == "baseline"].groupby("radius_bin", observed=False).size()
    ax.set_xticks(centers, [f"{lo:.2f}-{hi:.2f}\n({n} mazes)" for lo, hi, n
                            in zip(edges[:-1], edges[1:], counts.values)], fontsize=7.5)
    ax.set_xlabel("Ring radius (m)")
    ax.set_ylabel("Plans that fail (%)")
    ax.set_title("Failure rate by ring size")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "fig10_by_radius.png")


# ======================================================================
# Numbers quoted in the paper
# ======================================================================

def write_numbers(mazes, methods, edges, table, example_seed):
    ok = mazes[mazes.status == "ok"]
    solvable = ok[ok.solvable.astype(bool)]
    failing = edges[~edges.passes.astype(bool)]
    causes = pd.Series([cause_of(c, r) for c, r in zip(failing.failing_check,
                                                        failing.failing_reason.astype(str))])
    in_reach = edges[edges.predicted > 0.99]
    out_reach = edges[edges.predicted < 0.01]
    lines = [
        f"seeds drawn: {len(mazes)}",
        f"skipped (ring shape invalid or block can't pass): {(mazes.status != 'ok').sum()}",
        f"mazes run: {len(ok)}",
        f"mazes where the cheap graph has a plan: {int(ok.cheap_graph_has_plan.astype(bool).sum())}",
        f"mazes solvable on the arm (reference finds a plan): {len(solvable)}",
        f"radius range of mazes run: {ok.radius.min():.3f}-{ok.radius.max():.3f} m",
        f"graph size: pieces mean {ok.pieces.mean():.1f}, vertices mean {ok.vertices.mean():.0f}, "
        f"edges mean {ok.edges.mean():.0f} (min {ok.edges.min()}, max {ok.edges.max()})",
        f"build seconds mean {ok.build_seconds.mean():.1f}; check-every-edge seconds mean "
        f"{ok.check_every_edge_seconds.mean():.1f} (max {ok.check_every_edge_seconds.max():.1f}); "
        f"IK solves to check every edge mean {ok.check_every_edge_ik.mean():.0f}",
        f"edges failing overall: {(~edges.passes.astype(bool)).mean() * 100:.2f}% of {len(edges):,}",
        f"by kind: " + ", ".join(f"{k} {100 * (1 - edges[edges.kind == k].passes.mean()):.2f}%"
                                 for k in ["pick", "place", "regrasp", "carry"]),
        "causes of failing edges: " + ", ".join(f"{k} {v * 100:.1f}%"
                                               for k, v in causes.value_counts(normalize=True).items()),
        f"pass rate where reach table says in reach (p>0.99): {in_reach.passes.mean() * 100:.2f}% "
        f"({len(in_reach):,} edges)",
        f"pass rate where reach table says out of reach (p<0.01): {out_reach.passes.mean() * 100:.2f}% "
        f"({len(out_reach):,} edges)",
        f"mazes with any failing edge: {(ok.edges_failing > 0).mean() * 100:.1f}%",
        f"reference regrasps among solvable: mean {solvable.reference_regrasps.mean():.2f}, "
        f"range {solvable.reference_regrasps.min():.0f}-{solvable.reference_regrasps.max():.0f}",
        f"example maze in fig 6: seed {example_seed}",
        "",
        "summary table (solvable mazes):",
        table.to_string(index=False),
    ]
    with open(os.path.join(RESULTS, "regrasp_numbers.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:17]))


def main():
    mazes, methods, edges = load()
    table = summary_table(methods)
    example_seed = figure_6_example(methods)
    figure_7_how_wrong(mazes, edges)
    figure_8_failure_vs_checking(table)
    figure_9_risk_weight(table)
    figure_10_by_radius(methods)
    write_numbers(mazes, methods, edges, table, example_seed)


if __name__ == "__main__":
    main()
