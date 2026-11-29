"""
The main experiment (run_regrasp_experiment.py) on per-wall mazes: scaled
rings with a 60 cm block where each corridor / bay has tall (25 cm) walls with
probability `tall fraction`, and the demo_tall_walls patches (grasp height,
palm in the cheap graph, hover above the walls). Same settings as the
per-wall sweep (analyze_tall_regrasps.py --scaled --tall-fractions ...).

Every edge is checked (ground truth), every method is run with the reach
table, and each maze's full unit-level truth is saved, so other predictors
(wall_predictor.py) can be scored offline by evaluate_alternate1.py.

    .venv/bin/python run_per_wall_experiment.py --workers 16
    .venv/bin/python run_per_wall_experiment.py --quick      # 2 mazes, to test

Outputs (results_perwall/): regrasp_mazes.csv, regrasp_methods.csv,
regrasp_edges.csv.gz, regrasp_examples/f{fraction}_r{radius}_s{seed}.pkl,
reach_table.npz (the reach table for these settings, built if missing).
"""

import argparse
import os
import time

import demo_tall_walls as demo        # noqa: F401  (patches: must come first)
from cheap_graph import build_cheap_graph
from reach_table import ReachTable, compute_reach_table
from ring_layout import make_ring_layout, sample_scaled_ring_params
from run_regrasp_experiment import evaluate_maze, run_jobs
from wall_table import per_wall_env

RESULTS = "results_perwall"
REACH_FILE = os.path.join(RESULTS, "reach_table.npz")
TALL_FRACTIONS = (0.25, 0.5)
RADII = (0.5, 0.6, 0.7)
SEEDS = range(30)
TALL_WALL = 0.25


def job_name(fraction, radius, seed):
    return f"f{fraction:.2f}_r{radius:.2f}_s{seed:03d}"


def build_per_wall_maze(fraction, radius, seed, env=None):
    """(ring params, layout, cheap graph) for one job, hover set for it.
    Raises ValueError for an invalid maze."""
    env = per_wall_env() if env is None else env
    ring = sample_scaled_ring_params(seed, env, radius=radius, tall_fraction=fraction,
                                     tall_wall_height=TALL_WALL)
    layout = make_ring_layout(ring)
    graph = build_cheap_graph(layout)
    demo.set_hover_above_walls(env, layout.tallest_wall())
    return ring, layout, graph


def run_job(job):
    fraction, radius, seed = job
    started = time.perf_counter()
    maze = {"name": job_name(*job), "seed": seed, "tall_fraction": fraction,
            "radius": radius, "num_gates": 0}
    try:
        ring, layout, graph = build_per_wall_maze(fraction, radius, seed)
    except ValueError as problem:
        maze["status"] = f"skipped: {problem}"
        return maze, [], [], None
    maze.update(num_bays=ring.num_bays, tall_areas=len(ring.tall_areas),
                areas=2 * ring.num_bays + 1, tallest_wall=layout.tallest_wall())
    maze, method_rows, edge_rows, example = evaluate_maze(
        maze, layout, graph, seed, started, reach=ReachTable(REACH_FILE))
    for row in method_rows + edge_rows:
        row["tall_fraction"] = fraction
        row["radius"] = radius
    if example is not None:
        example["job"] = job
    return maze, method_rows, edge_rows, example


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="2 mazes, to test the pipeline")
    parser.add_argument("--results", default=RESULTS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not os.path.exists(REACH_FILE):
        compute_reach_table(per_wall_env(), REACH_FILE)
    jobs = ([(0.25, 0.6, 0), (0.5, 0.6, 1)] if args.quick else
            [(f, r, s) for f in TALL_FRACTIONS for r in RADII for s in SEEDS])
    run_jobs(run_job, jobs, args.results, args.workers, quick=args.quick,
             save_quick_examples=True)


if __name__ == "__main__":
    main()
