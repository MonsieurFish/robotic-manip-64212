"""
Tall-walls regime: where do the regrasps and the arm failures come from?

For each (corridor, wall height, radius, seed), with the demo_tall_walls
patches (8 cm-wall grasp, palm in the cheap graph, hover above the walls):
  cheap_regrasps : regrasps in the cheap-graph shortest plan (block + gripper
                   footprints only, no arm) -- regrasps the maze geometry forces
  lazy_regrasps  : regrasps in the plan lazy Dijkstra ends with (arm checked)
  baseline_works : the cheap plan passes every arm check as it is
  fail_*         : the failing check units lazy found, by what failed:
                   no_ik, block (only the held block hits), gripper (palm or
                   fingers hit), link (an iiwa link hits), self, free_move

    .venv/bin/python analyze_tall_regrasps.py --out results_probe/tall_regrasps.csv
"""

import argparse
import csv
import multiprocessing
import os
import time
from collections import Counter
from dataclasses import replace

import demo_tall_walls as demo        # applies the tall-walls patches on import
from arm_checker import ArmChecker
from cheap_graph import build_cheap_graph
from environment_params import EnvironmentParams
from ring_layout import make_ring_layout, sample_ring_params, sample_scaled_ring_params
from search_methods import dijkstra

CORRIDOR = 0.22
WALLS = (0.15, 0.20, 0.25, 0.30)
RADII = (0.50, 0.60, 0.70)
SEEDS = range(20)
BLOCK_LENGTH = 0.30
GRIPPER_BODIES = ("body", "left_finger", "right_finger")


class ClassifyingChecker:
    """Stands in for the arm's collision checker; when a configuration is in
    collision, records what is hitting the maze."""

    def __init__(self, arm):
        self._inner, self._arm, self._X_BG, self.last = arm.checker, arm, None, None
        attach, detach = arm.attach_block, arm.detach_block

        def attach_block(X_BG):
            self._X_BG = X_BG
            attach(X_BG)

        def detach_block():
            self._X_BG = None
            detach()
        arm.attach_block, arm.detach_block = attach_block, detach_block

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def CheckConfigCollisionFree(self, q):
        free = self._inner.CheckConfigCollisionFree(q)
        if not free:
            self.last = self._classify(q)
        return free

    def CheckEdgeCollisionFree(self, a, b):
        free = self._inner.CheckEdgeCollisionFree(a, b)
        if not free:
            self.last = "free_move"
        return free

    def _classify(self, q):
        inner = self._inner
        if self._X_BG is not None:
            inner.RemoveAllAddedCollisionShapes("held block")
            try:
                if inner.CheckConfigCollisionFree(q):
                    return "block"
            finally:
                _reattach(inner, self._arm, self._X_BG)
        plant = inner.plant()
        c = inner.CalcRobotClearance(q, 0.01)
        robot = {plant.get_body(i).name() for i in c.robot_indices()}
        kinds = set()
        for i, o, d in zip(c.robot_indices(), c.other_indices(), c.distances()):
            if d >= 0:
                continue
            name, other = plant.get_body(i).name(), plant.get_body(o).name()
            if other in robot or other.startswith(("iiwa",) + GRIPPER_BODIES):
                kinds.add("self")
            elif name.startswith("iiwa"):
                kinds.add("link")
            else:
                kinds.add("gripper")
        for k in ("link", "gripper", "self"):     # most informative first
            if k in kinds:
                return k
        return "unknown"


def _reattach(inner, arm, X_BG):
    """Put the held block back (as ArmPlanner.attach_block does)."""
    from pydrake.all import Box
    p = arm.params
    inner.AddCollisionShapeToBody(
        "held block", arm.gripper_body,
        Box(p.block_length - 0.002, p.block_width - 0.002, p.block_height - 0.002),
        X_BG.inverse())


def run_one(job):
    wall, radius, seed, length, scaled, tall_fraction, tall_wall = job
    env = replace(EnvironmentParams(), corridor_width=CORRIDOR, wall_height=wall,
                  block_length=length)
    row = {"corridor": CORRIDOR, "block_length": length, "scaled": scaled, "wall": wall,
           "tall_fraction": tall_fraction, "tall_wall": tall_wall,
           "radius": radius, "seed": seed}
    try:
        if scaled:
            ring = sample_scaled_ring_params(seed, env, radius=radius,
                                             tall_fraction=tall_fraction or 0.0,
                                             tall_wall_height=tall_wall)
            row["tall_areas"] = len(ring.tall_areas)
            row["areas"] = 2 * ring.num_bays + 1
        else:
            ring = replace(sample_ring_params(seed, radius=radius), env=env, gates=(),
                           start_roof_length=0.0, goal_roof_length=0.0)
        layout = make_ring_layout(ring)
        graph = build_cheap_graph(layout)
    except ValueError as problem:
        return {**row, "status": f"skipped: {problem}"}
    demo.set_hover_above_walls(env, layout.tallest_wall())
    cheap = dijkstra(graph)
    if not cheap.success:
        return {**row, "status": "cheap graph unsolvable"}
    checker = ArmChecker(layout, graph)
    spy = ClassifyingChecker(checker.arm)
    checker.arm.checker = spy

    kinds = {}
    original_unit = checker.check_unit

    def check_unit(key):
        fresh = key not in checker.results
        spy.last = None
        result = original_unit(key)
        if fresh and not result.ok:
            reason = result.reason
            kinds[key] = ("no_ik" if "no IK" in reason else spy.last or "unknown")
        return result
    checker.check_unit = check_unit

    started = time.perf_counter()
    plan, rounds = demo.lazy_plan(graph, checker)
    counts = Counter(kinds.values())
    by_unit = Counter(f"{k[0]}:{v}" for k, v in kinds.items())
    return {**row, "status": "ok" if plan else "no arm plan",
            "edges": len(graph.edges),
            "cheap_regrasps": cheap.regrasp_count,
            "lazy_regrasps": plan.regrasp_count if plan else "",
            "baseline_works": rounds == 1 and plan is not None,
            "rounds": rounds, "units_checked": len(checker.results),
            "seconds": round(time.perf_counter() - started, 1),
            **{f"fail_{k}": counts.get(k, 0) for k in
               ("no_ik", "block", "gripper", "link", "self", "free_move", "unknown")},
            "fail_by_unit": ";".join(f"{k}={n}" for k, n in sorted(by_unit.items()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results_probe/tall_regrasps.csv")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lengths", type=float, nargs="+", default=[0.30])
    parser.add_argument("--walls", type=float, nargs="+", default=list(WALLS))
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    parser.add_argument("--scaled", action="store_true",
                        help="use ring_layout.sample_scaled_ring_params")
    parser.add_argument("--tall-fractions", type=float, nargs="+", default=[None],
                        help="with --scaled: chance each corridor/bay gets tall walls "
                             "(--walls is then the low height)")
    parser.add_argument("--tall-wall", type=float, default=0.25)
    args = parser.parse_args()
    jobs = [(w, r, s, l, args.scaled, f, args.tall_wall) for l in args.lengths
            for w in args.walls for f in args.tall_fractions for r in RADII
            for s in range(args.seeds)]
    with multiprocessing.Pool(args.workers) as pool:
        rows = []
        for row in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            print(row, flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: next(
        (i for r in rows for i, kk in enumerate(r) if kk == k), 99))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
