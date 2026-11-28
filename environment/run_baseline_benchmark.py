"""
Run the no-regrasp baselines on many environments and save the results.

Two experiments:
  random : 200 randomized environments (sample_random_params, seeds 0-199).
           This is the benchmark described in the proposal.
  design : a grid of corner angles x bay sizes, with both roofs fixed at
           15 cm, to show which shapes of maze actually force a regrasp.

In every environment, every grasp position along the block (1 cm apart) is
tried with the shared planners (see baseline.py). Output:
  results/baseline_grasps.csv   one row per (environment, grasp)

Run from this folder, with the venv activated:
  python run_baseline_benchmark.py            # both experiments (~3 min on 10 cores)
  python run_baseline_benchmark.py --quick    # 20 random environments only, for testing
"""

import argparse
import csv
import multiprocessing
import os
import time

import numpy as np

from baseline import evaluate_every_grasp
from environment_params import EnvironmentParams, sample_random_params
from maze_layout import make_two_segment_layout

OUTPUT_FILE = os.path.join("results", "baseline_grasps.csv")

NUM_RANDOM_ENVIRONMENTS = 200
DESIGN_CORNER_ANGLES = [60, 75, 90, 105, 120, 135, 150]       # degrees
DESIGN_BAY_SIZES = np.round(np.arange(0.20, 0.421, 0.02), 2)   # meters
DESIGN_ROOF_LENGTH = 0.15                                      # both roofs, meters


def make_jobs(quick: bool):
    """One job per environment: (experiment name, environment id, params)."""
    jobs = []
    num_random = 20 if quick else NUM_RANDOM_ENVIRONMENTS
    for seed in range(num_random):
        jobs.append(("random", seed, sample_random_params(seed)))
    if not quick:
        for angle in DESIGN_CORNER_ANGLES:
            for bay in DESIGN_BAY_SIZES:
                params = EnvironmentParams(corner_angle_deg=angle, bay_size=float(bay),
                                           start_roof_length=DESIGN_ROOF_LENGTH,
                                           goal_roof_length=DESIGN_ROOF_LENGTH)
                jobs.append(("design", len(jobs), params))
    return jobs


def run_job(job):
    """Evaluate every grasp in one environment; return one table row per grasp."""
    experiment, environment_id, params = job
    outcomes = evaluate_every_grasp(make_two_segment_layout(params))
    rows = []
    for o in outcomes:
        rows.append({
            "experiment": experiment,
            "environment_id": environment_id,
            "corner_angle_deg": round(params.corner_angle_deg, 2),
            "bay_size": round(params.bay_size, 4),
            "start_roof_length": round(params.start_roof_length, 4),
            "goal_roof_length": round(params.goal_roof_length, 4),
            "start_corridor": params.start_corridor,
            "grasp_position": round(o.grasp_position, 4),
            "outcome": o.outcome,
            "progress": round(o.progress, 4),
            "failed_segment": o.arm_plan.failed_segment if o.arm_plan else "",
            "wrist_flipped": o.arm_plan.wrist_flipped if o.arm_plan else "",
            "seconds": round(o.seconds, 3),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="20 random environments only")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    args = parser.parse_args()

    jobs = make_jobs(args.quick)
    print(f"Evaluating {len(jobs)} environments on {args.workers} workers...")
    started = time.time()
    all_rows = []
    with multiprocessing.Pool(args.workers) as pool:
        for done, rows in enumerate(pool.imap_unordered(run_job, jobs), start=1):
            all_rows.extend(rows)
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} environments ({time.time() - started:.0f} s)")

    # Sort so the file reads in a sensible order.
    all_rows.sort(key=lambda r: (r["experiment"], r["environment_id"], r["grasp_position"]))
    os.makedirs("results", exist_ok=True)
    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
