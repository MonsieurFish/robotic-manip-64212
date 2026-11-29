"""
The main experiment: on random ring mazes, how often does a plan from the
cheap graph fail on the real arm, and how much do checking (Alternate 1) or
risk-weighting (Alternate 2) help?

For each maze (one random seed):
  1. Build the ring maze (ring_layout.py) and its cheap graph (cheap_graph.py).
  2. Ground truth: check EVERY edge with the arm once (arm_checker.py).
  3. Run every method (search_methods.py) and score its plan against the
     ground truth: does it work, how many regrasps, how much checking it paid.

Outputs (results/):
  regrasp_mazes.csv         one row per maze: its shape, graph size, how wrong
                            the cheap graph was
  regrasp_methods.csv       one row per maze x method x setting
  regrasp_edges.csv.gz      one row per edge of every cheap graph: predicted
                            and actual arm-check result
  regrasp_examples/*.pkl    compact graphs + plans, for drawing figures

Run from this folder (about half an hour on 6 cores):
    .venv/bin/python run_regrasp_experiment.py
    .venv/bin/python run_regrasp_experiment.py --quick    # 3 mazes, to test
"""

import argparse
import csv
import gzip
import multiprocessing
import os
import pickle
import time

import numpy as np

from arm_checker import ArmChecker
from cheap_graph import build_cheap_graph
from reach_table import ReachTable, hand_distance_range, predict_edge_success
from ring_layout import make_ring_layout, sample_ring_params
from search_methods import GroundTruth, run_all_methods

NUM_SEEDS = 120          # seeds 0..119; invalid ring shapes are skipped and recorded
WORKERS = 6              # each worker needs ~1.5 GB of memory
RESULTS = "results"
EXAMPLES = os.path.join(RESULTS, "regrasp_examples")
# Plans saved for drawing (method, setting):
PLANS_TO_SAVE = [("baseline", ""), ("risk-weighted", 1.0), ("check riskiest", 0.1),
                 ("lazy", "path order"), ("reference", "")]


def run_maze(seed):
    """Everything for one maze. Returns (maze row, method rows, edge rows, example)."""
    started = time.perf_counter()
    ring = sample_ring_params(seed)
    maze = {"seed": seed, "radius": round(ring.radius, 4), "num_bays": ring.num_bays,
            "num_gates": len(ring.gates),
            "gate_lengths": ";".join(f"{length:.3f}" for _, length in ring.gates),
            "start_roof": round(ring.start_roof_length, 4),
            "goal_roof": round(ring.goal_roof_length, 4)}
    try:
        layout = make_ring_layout(ring)
        graph = build_cheap_graph(layout)
    except ValueError as problem:
        maze["status"] = f"skipped: {problem}"
        return maze, [], [], None
    return evaluate_maze(maze, layout, graph, seed, started)


def evaluate_maze(maze, layout, graph, seed, started=None, reach=None):
    """Ground truth + every method on one built maze (the part of run_maze
    after the maze and its cheap graph exist). Returns the same as run_maze.
    reach: the ReachTable to predict with (default: results/reach_table.npz)."""
    started = time.perf_counter() if started is None else started
    maze["status"] = "ok"
    maze.update(graph.stats)

    # --- Prediction (cheap) and ground truth (every edge checked) ---
    predicted = predict_edge_success(graph, reach or ReachTable())
    checker = ArmChecker(layout, graph)
    check_started = time.perf_counter()
    truth = GroundTruth(checker, checker.check_every_edge())
    maze["check_every_edge_seconds"] = round(time.perf_counter() - check_started, 2)
    all_ik, all_seconds = truth.cost_of_checking(range(len(graph.edges)))
    maze["check_every_edge_ik"] = all_ik

    # --- How wrong is the cheap graph? ---
    kinds = np.array([e.kind for e in graph.edges])
    maze["edges_failing"] = round(float(1 - truth.edge_ok.mean()), 4)
    for kind in ("pick", "place", "regrasp", "carry"):
        mask = kinds == kind
        maze[f"{kind}_edges_failing"] = (round(float(1 - truth.edge_ok[mask].mean()), 4)
                                         if mask.any() else "")

    # --- Every method ---
    rng = np.random.default_rng(seed)
    method_rows, example_plans = [], {}
    runs = run_all_methods(graph, truth, predicted, rng)
    reference_plan = [run for run in runs if run[0] == "reference"][0][2]
    maze["cheap_graph_has_plan"] = runs[0][2].success   # runs[0] is the baseline
    maze["solvable"] = reference_plan.success
    maze["reference_regrasps"] = reference_plan.regrasp_count if reference_plan.success else ""
    for method, setting, plan, checked in runs:
        works, failing_edge = truth.score(plan) if plan.success else (False, None)
        ik_solves, check_seconds = truth.cost_of_checking(checked)
        row = {"seed": seed, "radius": maze["radius"], "num_gates": maze["num_gates"],
               "solvable": maze["solvable"], "method": method, "setting": setting,
               "plan_found": plan.success, "works": works,
               "regrasps": plan.regrasp_count if plan.success else "",
               "carry_m": round(sum(graph.edges[i].length for i in plan.edge_ids), 3)
               if plan.success else "",
               "predicted_success": round(float(np.prod(predicted[plan.edge_ids])), 4)
               if plan.success else "",
               "edges_checked": len(set(checked)),
               "fraction_checked": round(len(set(checked)) / len(graph.edges), 4),
               "ik_solves": ik_solves,
               "fraction_of_full_check_ik": round(ik_solves / max(all_ik, 1), 4),
               "check_seconds": round(check_seconds, 2),
               "failing_step": "", "failing_check": "", "failing_reason": ""}
        if failing_edge is not None:
            unit = truth.failed_unit[failing_edge]
            row["failing_step"] = graph.edges[failing_edge].kind
            row["failing_check"] = unit[0]
            row["failing_reason"] = truth.unit[unit].reason
        method_rows.append(row)
        if (method, setting) in PLANS_TO_SAVE and plan.success:
            example_plans[f"{method} {setting}".strip()] = plan.edge_ids

    # --- Per-edge rows (prediction vs truth) ---
    edge_rows = []
    for edge_id, e in enumerate(graph.edges):
        closest, farthest = hand_distance_range(graph, edge_id)
        unit = truth.failed_unit[edge_id]
        edge_rows.append({"seed": seed, "edge_id": edge_id, "kind": e.kind,
                          "predicted": round(float(predicted[edge_id]), 4),
                          "passes": bool(truth.edge_ok[edge_id]),
                          "failing_check": unit[0] if unit else "",
                          "failing_reason": truth.unit[unit].reason if unit else "",
                          "hand_closest_m": round(closest, 4),
                          "hand_farthest_m": round(farthest, 4)})

    # --- A compact copy for figures (and for re-scoring) ---
    unit_index = {key: i for i, key in enumerate(truth.unit)}
    example = {
        "seed": seed,
        "vertex_pose": np.array([n.pose if n.pose else (np.nan,) * 3 for n in graph.map.nodes]),
        "vertex_grasp": np.array([n.grasp if n.grasp is not None else np.nan
                                  for n in graph.map.nodes]),
        "vertex_flip": np.array([n.flip if n.flip is not None else -1 for n in graph.map.nodes]),
        "edge_kind": kinds, "edge_u": np.array([e.u for e in graph.edges]),
        "edge_v": np.array([e.v for e in graph.edges]), "edge_ok": truth.edge_ok,
        "predicted": predicted,
        "plans": example_plans,
        # The full ground truth, so methods can be re-scored without re-checking:
        # every check unit's result, and which units each edge needs, in order
        # (up to its first failing unit; later ones were never run).
        "unit_keys": list(truth.unit.keys()),
        "unit_ok": np.array([r.ok for r in truth.unit.values()]),
        "unit_ik_solves": np.array([r.ik_solves for r in truth.unit.values()]),
        "unit_seconds": np.array([r.seconds for r in truth.unit.values()]),
        "edge_units": [[unit_index[k] for k in units if k in unit_index]
                       for units in truth.units_of_edge],
        "paths": {i: graph.edges[i].path for ids in example_plans.values() for i in ids
                  if graph.edges[i].path is not None},
    }
    maze["total_seconds"] = round(time.perf_counter() - started, 1)
    return maze, method_rows, edge_rows, example


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3 mazes, to test the pipeline")
    parser.add_argument("--results", default=RESULTS,
                        help="output folder (default: results; the reach table is still read from results/)")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    seeds = [0, 1, 4] if args.quick else list(range(NUM_SEEDS))
    run_jobs(run_maze, seeds, args.results, args.workers, quick=args.quick)


def run_jobs(worker, jobs, results, workers, quick=False, save_quick_examples=False):
    """Run `worker` (returns what run_maze does) on every job in a pool and
    write the mazes / methods / edges files and example pickles to `results`."""
    examples = os.path.join(results, "regrasp_examples")
    suffix = "_quick" if quick else ""
    os.makedirs(examples, exist_ok=True)

    maze_file = os.path.join(results, f"regrasp_mazes{suffix}.csv")
    method_file = os.path.join(results, f"regrasp_methods{suffix}.csv")
    edge_file = os.path.join(results, f"regrasp_edges{suffix}.csv.gz")
    for path in (maze_file, method_file, edge_file):
        if os.path.exists(path):
            os.remove(path)

    def append(path, rows, opener=open):
        if not rows:
            return
        is_new = not os.path.exists(path)
        with opener(path, "at", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if is_new:
                writer.writeheader()
            writer.writerows(rows)

    started = time.perf_counter()
    maze_rows = []
    with multiprocessing.Pool(workers, maxtasksperchild=1) as pool:
        for done, (maze, method_rows, edge_rows, example) in enumerate(
                pool.imap_unordered(worker, jobs), start=1):
            maze_rows.append(maze)
            append(method_file, method_rows)
            append(edge_file, edge_rows, opener=gzip.open)
            if example is not None and (save_quick_examples or not quick):
                name = maze.get("name", f"maze_{maze['seed']:03d}")
                with open(os.path.join(examples, f"{name}.pkl"), "wb") as f:
                    pickle.dump(example, f)
            print(f"[{done}/{len(jobs)}] seed {maze['seed']}: {maze['status']}"
                  f"{'' if maze['status'] != 'ok' else ', %d edges, %.0f s' % (maze['edges'], maze['total_seconds'])}"
                  f"  ({time.perf_counter() - started:.0f} s elapsed)", flush=True)

    # Mazes file last, with every column any row has (skipped mazes have fewer).
    fields = list(dict.fromkeys(k for row in maze_rows for k in row))
    maze_rows.sort(key=lambda row: row["seed"])
    with open(maze_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(maze_rows)
    print(f"Saved {maze_file}, {method_file}, {edge_file} "
          f"in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
