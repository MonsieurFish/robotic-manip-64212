"""
Long block in the tall-walls regime: how does bay tightness (bay side / block
length) change how often the maze is solvable at all and how many regrasps
the maze itself forces? Cheap graph only (block + gripper footprints), no
Drake IK. Every bay in a maze gets the same tightness here, to calibrate
ring_layout.BAY_TIGHTNESS_RANGE.

    .venv/bin/python probe_bay_tightness.py --out results_probe/bay_tightness.csv
"""

import argparse
import csv
import multiprocessing
from dataclasses import replace

import demo_tall_walls  # noqa: F401  (applies the tall-walls patches)
from cheap_graph import build_cheap_graph
from environment_params import EnvironmentParams
from ring_layout import make_ring_layout, sample_scaled_ring_params
from search_methods import dijkstra

TIGHTNESS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80)
MIN_CORRIDOR = (0.7, 0.85, 1.0)
RADII = (0.50, 0.60, 0.70)
SEEDS = range(20)


def run_one(job):
    length, corridor, min_corridor, tightness, radius, seed = job
    env = replace(EnvironmentParams(), corridor_width=corridor, wall_height=0.25,
                  block_length=length)
    row = dict(length=length, corridor=corridor, min_corridor=min_corridor, tightness=tightness, radius=radius, seed=seed)
    try:
        ring = sample_scaled_ring_params(seed, env, radius=radius,
                                         tightness_range=(tightness, tightness),
                                         min_corridor_per_block=min_corridor)
        row["num_bays"] = ring.num_bays
        graph = build_cheap_graph(make_ring_layout(ring))
    except ValueError as problem:
        return {**row, "status": f"skipped: {problem}"}
    plan = dijkstra(graph)
    return {**row, "status": "ok" if plan.success else "unsolvable",
            "edges": len(graph.edges),
            "regrasps": plan.regrasp_count if plan.success else ""}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results_probe/bay_tightness.csv")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--length", type=float, default=0.60)
    parser.add_argument("--corridor", type=float, default=0.22)
    args = parser.parse_args()
    jobs = [(args.length, args.corridor, m, t, r, s) for m in MIN_CORRIDOR for t in TIGHTNESS
            for r in RADII for s in SEEDS]
    with multiprocessing.Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(run_one, jobs))
    fields = ["length", "corridor", "min_corridor", "tightness", "radius", "seed", "num_bays", "status",
              "edges", "regrasps"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
