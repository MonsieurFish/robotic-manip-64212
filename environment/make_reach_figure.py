"""
The reach table along a line out from the iiwa's base (paper Fig. `fig:reach`,
in the reach predictor section). Reads the saved table, so no IK is solved here.

  fig12_reach_table   dots: the raw IK result at each distance (yes = 1, no = 0);
                      line: the table's p after neighbor averaging, as the
                      planner looks it up (bilinear between grid points).

The table is the same at every relative yaw and at both hand heights (checked
below), so one line from the base shows all of it.

Saves figures/fig12_reach_table.pdf (used by the paper) and .png, in the style
of make_perwall_figures.py. Run from this folder:
    .venv/bin/python make_reach_figure.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from make_perwall_figures import COLUMN, INK, INK_2, MUTED, PERWALL, REACH, save, tidy
from reach_table import ReachTable

TABLE = os.path.join(PERWALL, "reach_table.npz")   # identical to results/reach_table.npz


def figure_12_reach_table():
    table = ReachTable(TABLE)
    distances = table.distances

    # The figure shows one line from the base, so first make sure that line
    # stands for the whole table: every yaw and both heights agree.
    for name in ("carry", "hover"):
        for grid in (table.success[name], table.p[name]):
            assert np.allclose(grid, grid[:, :1]), f"{name} table varies with yaw"
        assert np.allclose(table.success[name], table.success["carry"]), "heights differ"
    raw_ik = table.success["carry"][:, 0]           # 1 where IK found a grasp, else 0

    # p as the planner reads it: hand on the +x axis, yaw 0 (any line gives the same).
    r = np.linspace(distances[0], distances[-1], 600)
    hand_xy = np.column_stack([r, np.zeros_like(r)])
    p = table.probability("carry", hand_xy, np.zeros_like(r))

    reach = distances[raw_ik == 1]
    inner, outer = reach.min(), reach.max()          # 0.40 and 0.775 m

    fig, ax = plt.subplots(figsize=(COLUMN, 1.55))
    for edge in (inner, outer):
        ax.axvline(edge, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
        ax.text(edge, 1.09, f"{edge:.3f} m", ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.plot(r, p, color=REACH, label="$p$, averaged with neighbors")
    ax.plot(distances, raw_ik, "o", color=INK, markersize=2.6, markeredgewidth=0,
            label="raw IK result")

    ax.set_xlim(distances[0] - 0.01, distances[-1] + 0.01)
    ax.set_ylim(-0.04, 1.08)
    ax.set_yticks([0, 0.333, 0.667, 1])
    ax.set_yticklabels(["0", "1/3", "2/3", "1"])
    ax.set_xlabel("distance $r$ of the hand from the base (m)")
    ax.set_ylabel("predicted success $p$")
    # Legend in the empty space under the plateau, clear of both ramps.
    ax.legend(loc="center", bbox_to_anchor=((inner + outer) / 2, 0.45),
              bbox_transform=ax.transData)
    tidy(ax, "y")
    fig.tight_layout()
    save(fig, "fig12_reach_table")
    return inner, outer


if __name__ == "__main__":
    print("IK succeeds from %.3f to %.3f m" % figure_12_reach_table())
