"""
Alternate 1 ("check the riskiest k% of edges, delete the failures, plan") on
the per-wall mazes, with different rankings of "riskiest":
    random        (control)
    reach         the reach table alone
    nearby wall   hand closest to a tall wall first
    wall          wall_predictor.WallPredictor (calibrated: walls + reach)
    oracle        the edges that truly fail first (an upper bound)
plus lazy Dijkstra checking riskiest-first with each ranking.

Fitted on seeds < TEST_FROM, scored on the rest, from the saved ground truth
(run_per_wall_experiment.py) and features (wall_predictor.py); no arm checks.

    .venv/bin/python evaluate_alternate1.py --workers 6
        -> results_perwall/alternate1.csv, results_perwall/calibration.csv
"""

import argparse
import csv
import glob
import multiprocessing
import os
import pickle

import numpy as np
from scipy.stats import rankdata

from search_methods import (CHECK_BUDGETS, GroundTruth, check_first, choose_random,
                            choose_riskiest, dijkstra, lazy, reference)
from wall_predictor import FEATURE_NAMES, FEATURES, RESULTS, WallPredictor, load_features

TEST_FROM = 20      # seeds >= this are held out
BINS = (0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0001)
BOOTSTRAP_AUC = 200      # maze resamples for AUC intervals
BOOTSTRAP = 5000         # maze resamples for paired method comparisons


def auc(score_of_pass, passes):
    """Chance a random failing edge ranks riskier (lower score) than a random passing one."""
    passes = np.asarray(passes, bool)
    if passes.all() or not passes.any():
        return float("nan")
    r = rankdata(score_of_pass)
    n_pass, n_fail = passes.sum(), (~passes).sum()
    return float((r[passes].sum() - n_pass * (n_pass + 1) / 2) / (n_pass * n_fail))


def score_maze(job):
    """Every predictor x method on one held-out maze."""
    import demo_tall_walls  # noqa: F401  (patches, before building the graph)
    from run_per_wall_experiment import build_per_wall_maze, job_name
    example_path, predictions = job
    with open(example_path, "rb") as f:
        example = pickle.load(f)
    fraction, radius, seed = example["job"]
    _, _, graph = build_per_wall_maze(fraction, radius, seed)
    truth = GroundTruth.from_saved(example, graph)
    all_ik, _ = truth.cost_of_checking(range(len(graph.edges)))
    solvable = reference(graph, truth)[0].success
    rng = np.random.default_rng(seed)
    rows = []

    def add(predictor, method, setting, plan, checked):
        works = truth.score(plan)[0] if plan.success else False
        ik, seconds = truth.cost_of_checking(checked)
        rows.append({"maze": job_name(fraction, radius, seed), "tall_fraction": fraction,
                     "radius": radius, "seed": seed, "solvable": solvable,
                     "predictor": predictor, "method": method, "setting": setting,
                     "plan_found": plan.success, "works": works,
                     "regrasps": plan.regrasp_count if plan.success else "",
                     "edges_checked": len(set(checked)),
                     "fraction_of_full_check_ik": round(ik / max(all_ik, 1), 4),
                     "check_seconds": round(seconds, 2)})

    add("", "baseline", "", dijkstra(graph), [])
    add("", "reference", "", *reference(graph, truth))
    for budget in CHECK_BUDGETS:
        add("random", "check riskiest", budget,
            *check_first(graph, truth, choose_random(predictions["reach"], budget, rng)))
        for name, p in predictions.items():
            add(name, "check riskiest", budget,
                *check_first(graph, truth, choose_riskiest(p, budget)))
    add("", "lazy", "path order", *lazy(graph, truth))
    for name, p in predictions.items():
        add(name, "lazy", "riskiest first", *lazy(graph, truth, p))
    return rows


def calibration_rows(name, p, passes):
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            rows.append({"predictor": name, "bin": f"{lo:.2f}-{min(hi, 1):.2f}",
                         "edges": int(m.sum()), "mean_predicted": round(float(p[m].mean()), 4),
                         "actual_pass_rate": round(float(passes[m].mean()), 4)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--examples", default=os.path.join(RESULTS, "regrasp_examples"))
    parser.add_argument("--out", default=os.path.join(RESULTS, "alternate1.csv"))
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(FEATURES, "f*.npz")))
    seeds = np.array([int(np.load(p)["seed"]) for p in paths])
    train = [p for p, s in zip(paths, seeds) if s < TEST_FROM]
    test = [p for p, s in zip(paths, seeds) if s >= TEST_FROM]
    print(f"{len(train)} training mazes, {len(test)} test mazes")
    training = load_features(train)
    models = {"wall": WallPredictor().fit(training),
              "wall shape only": WallPredictor(use=[n for n in FEATURE_NAMES
                                                    if n != "tall_distance"]).fit(training)}
    for name, model in models.items():
        print(f"{name} (standardized weights: {', '.join(FEATURE_NAMES)}, bias)")
        for kind, w in model.weights.items():
            print(f"  {kind:8s}", np.round(w, 3))

    names = ("reach", "nearby wall", "wall shape only", "wall", "oracle")
    jobs, pooled = [], {k: [] for k in names}
    passes, maze_of_edge = [], []
    for path in test:
        f = dict(np.load(path, allow_pickle=True))
        f["maze"] = np.zeros(len(f["kind"]))
        predictions = {"reach": f["reach_p"],
                       "nearby wall": f["tall_distance"],
                       "wall shape only": models["wall shape only"].predict(f),
                       "wall": models["wall"].predict(f),
                       "oracle": f["edge_ok"].astype(float)}
        for k, v in predictions.items():
            pooled[k].append(v)
        passes.append(f["edge_ok"])
        maze_of_edge.append(np.full(len(f["kind"]), len(jobs)))
        example = os.path.join(args.examples, os.path.basename(path)[:-4] + ".pkl")
        jobs.append((example, predictions))

    passes = np.concatenate(passes).astype(bool)
    maze_of_edge = np.concatenate(maze_of_edge)
    pooled = {k: np.concatenate(v) for k, v in pooled.items()}
    cal = []
    print("\nHeld-out edges:", len(passes), f"({1 - passes.mean():.1%} fail)")
    rng = np.random.default_rng(0)
    edges_of = [np.flatnonzero(maze_of_edge == m) for m in range(len(jobs))]
    resamples = [np.concatenate([edges_of[m] for m in rng.integers(0, len(jobs), len(jobs))])
                 for _ in range(BOOTSTRAP_AUC)]
    for k, v in pooled.items():
        boot = [auc(v[idx], passes[idx]) for idx in resamples]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        print(f"  AUC {k:16s} {auc(v, passes):.3f}  [{lo:.3f}, {hi:.3f}]")
        if k in ("reach", "wall shape only", "wall"):
            cal += calibration_rows(k, v, passes)
    with open(os.path.join(RESULTS, "calibration.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cal[0]))
        w.writeheader()
        w.writerows(cal)
    for r in cal:
        print("  ", r)

    with multiprocessing.Pool(args.workers, maxtasksperchild=4) as pool:
        rows = [r for maze_rows in pool.imap_unordered(score_maze, jobs) for r in maze_rows]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nSolvable held-out mazes: plan works (%) / regrasps / IK paid (% of full check)")
    solv = [r for r in rows if r["solvable"]]
    keys = list(dict.fromkeys((r["predictor"], r["method"], r["setting"]) for r in solv))
    for key in keys:
        sel = [r for r in solv if (r["predictor"], r["method"], r["setting"]) == key]
        works = np.mean([r["works"] for r in sel])
        regr = [r["regrasps"] for r in sel if r["works"]]
        ik = np.mean([r["fraction_of_full_check_ik"] for r in sel])
        print(f"  {key[1]:15s} {str(key[2]):15s} {key[0]:12s} {works:6.1%}  "
              f"{np.mean(regr) if regr else float('nan'):5.2f}  {ik:6.1%}")
    paired_comparisons(solv)
    print(f"Saved {args.out}")


def paired_comparisons(rows, pairs=(("wall", "nearby wall"), ("wall shape only", "nearby wall"),
                                    ("wall", "reach"))):
    """Per-maze differences (a - b), mean and 95% bootstrap interval over mazes:
    lazy riskiest-first IK cost, and Alternate 1 plans that work, per budget."""
    rng = np.random.default_rng(1)
    by = {}
    for r in rows:
        by[(r["predictor"], r["method"], str(r["setting"]), r["maze"])] = r
    mazes = sorted({r["maze"] for r in rows})
    print("\nPaired per-maze differences (a - b), mean [95% bootstrap interval]:")
    settings = [("lazy", "riskiest first", "fraction_of_full_check_ik", "IK cost")] + [
        ("check riskiest", str(b), "works", "works") for b in CHECK_BUDGETS]
    for a, b in pairs:
        for method, setting, field, label in settings:
            d = np.array([float(by[(a, method, setting, m)][field])
                          - float(by[(b, method, setting, m)][field]) for m in mazes])
            boot = d[rng.integers(0, len(d), (BOOTSTRAP, len(d)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"  {a:16s} - {b:12s} {method:15s} {setting:15s} {label:8s} "
                  f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
