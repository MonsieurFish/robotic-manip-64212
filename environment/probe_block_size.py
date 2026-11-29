"""
Tall-walls regime: which block sizes make the maze itself (block + gripper
footprints, no arm) force regrasps? Cheap graph only, no Drake IK.

    .venv/bin/python probe_block_size.py --out results_probe/block_size.csv
"""

import argparse
import csv
import multiprocessing
from dataclasses import replace

import demo_tall_walls  # noqa: F401  (applies the tall-walls patches)
from cheap_graph import build_cheap_graph
from environment_params import EnvironmentParams
from ring_layout import make_ring_layout, sample_ring_params
from search_methods import dijkstra

LENGTHS = (0.30, 0.40, 0.50, 0.60)
WIDTHS = (0.05, 0.08)
CORRIDORS = (0.18, 0.22)
SEEDS = range(20)


def run_one(job):
    length, width, corridor, seed = job
    env = replace(EnvironmentParams(), corridor_width=corridor, wall_height=0.20,
                  block_length=length, block_width=width)
    ring = replace(sample_ring_params(seed, radius=0.6), env=env, gates=(),
                   start_roof_length=0.0, goal_roof_length=0.0)
    row = dict(length=length, width=width, corridor=corridor, seed=seed)
    try:
        graph = build_cheap_graph(make_ring_layout(ring))
    except ValueError as problem:
        return {**row, "status": f"skipped: {problem}"}
    plan = dijkstra(graph)
    kinds = [graph.edges[e.edge_id].kind for e in plan.edges] if plan.success else []
    return {**row, "status": "ok" if plan.success else "unsolvable",
            "edges": len(graph.edges),
            "regrasp_edges": sum(e.kind == "regrasp" for e in graph.edges),
            "regrasps": plan.regrasp_count if plan.success else "",
            "plan_edges": len(kinds)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results_probe/block_size.csv")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = [(l, w, c, s) for l in LENGTHS for w in WIDTHS for c in CORRIDORS for s in SEEDS]
    with multiprocessing.Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(run_one, jobs))
    fields = ["length", "width", "corridor", "seed", "status", "edges",
              "regrasp_edges", "regrasps", "plan_edges"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
