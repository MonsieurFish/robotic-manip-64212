"""
Probe: do taller walls (with corridors wide enough for the gripper's palm to
go down between them) make the arm itself hit the maze, and where?

For each (corridor width, wall height) and a few ring radii, with no roofs or
gates (so only walls matter), take a sample of the cheap graph's vertices and,
for each one:
  hold   : the arm holding the block at that spot (as ArmChecker's vertex check)
  hover  : the gripper raised until its fingertips clear the wall tops, i.e.
           the pose a regrasp has to pass through to leave the corridor
Each is: IK ok? collision free? and if not, which robot bodies are touching
the maze. Palm/finger hits are a gripper-footprint problem (a 2D graph could
model it); hits on iiwa links are what the cheap graph can't see.

    .venv/bin/python probe_wall_height.py --out results_probe/wall_probe_v2.csv
"""

import argparse
import csv
import multiprocessing
import os
from dataclasses import replace

import numpy as np

from arm_checker import ArmChecker
from arm_planner import CARRY_LIFT, gripper_pose
from cheap_graph import build_cheap_graph
from environment_params import EnvironmentParams
from ring_layout import make_ring_layout, sample_ring_params
import robot
from robot import FINGERTIP_DEPTH

# robot.gripper_height_above_block_center puts the palm just above the wall
# tops, which for tall walls lifts the fingers off the block. For this probe,
# keep the grasp the 8 cm-wall one (fingers around the block, palm in the
# corridor when the walls are taller).
_original_height = robot.gripper_height_above_block_center
GRASP_WALL = 0.08
robot.gripper_height_above_block_center = (
    lambda params: _original_height(replace(params, wall_height=GRASP_WALL)))

CONFIGS = [(0.10, 0.08)] + [(c, h) for c in (0.18, 0.22, 0.26) for h in (0.15, 0.20, 0.25, 0.30)]
RADII = (0.50, 0.60, 0.70)
SEEDS_TO_TRY = range(40)      # first seed that builds a valid ring at each radius
VERTICES_PER_MAZE = 150
CLEARANCE = 0.02              # fingertips this far above the wall tops at "hover"


def colliding_bodies(checker, q):
    """Robot bodies in collision, as 'robot body>other body'; other = self
    for a self-collision (the other body is also part of the robot)."""
    plant = checker.plant()
    c = checker.CalcRobotClearance(q, 0.01)
    robot_bodies = {plant.get_body(i).name() for i in c.robot_indices()}
    names = set()
    for i, o, d in zip(c.robot_indices(), c.other_indices(), c.distances()):
        if d < 0:
            other = plant.get_body(o).name()
            names.add(f"{plant.get_body(i).name()}>{'self' if other in robot_bodies or other.startswith(('iiwa', 'body', 'left', 'right')) else other}")
    return sorted(names)


def check_pose(checker_obj, X_WG, fingers, X_BG=None):
    q, _ = checker_obj.solve_hand_pose(X_WG, fingers)
    if q is None:
        return "no IK", ""
    arm = checker_obj.arm
    if X_BG is not None:
        arm.attach_block(X_BG)
    try:
        free = arm.checker.CheckConfigCollisionFree(q)
        bodies = "" if free else ";".join(colliding_bodies(arm.checker, q))
    finally:
        if X_BG is not None:
            arm.detach_block()
    return ("ok" if free else "collision"), bodies


def run_config(args):
    corridor, wall = args
    env = replace(EnvironmentParams(), corridor_width=corridor, wall_height=wall)
    rows = []
    for radius in RADII:
        for seed in SEEDS_TO_TRY:
            ring = sample_ring_params(seed, radius=radius)
            ring = replace(ring, env=env, gates=(), start_roof_length=0.0, goal_roof_length=0.0)
            try:
                layout = make_ring_layout(ring)
                graph = build_cheap_graph(layout)
            except ValueError:
                continue
            break
        else:
            print(f"{corridor} {wall} r={radius}: no valid ring", flush=True)
            continue
        checker = ArmChecker(layout, graph)
        nodes = [i for i, n in enumerate(graph.map.nodes) if n.pose is not None and n.grasp is not None]
        rng = np.random.default_rng(0)
        for node in rng.choice(nodes, size=min(VERTICES_PER_MAZE, len(nodes)), replace=False):
            X_BG, pose = checker._grasp_and_pose(int(node))
            X_hold = gripper_pose(pose, CARRY_LIFT, 0.0, X_BG, env)
            # Fingertips are FINGERTIP_DEPTH below the gripper origin; raise
            # until they are CLEARANCE above the wall tops.
            fingertip_z = env.block_height / 2 + robot.gripper_height_above_block_center(env) - FINGERTIP_DEPTH
            raise_ = max(0.0, wall + CLEARANCE - fingertip_z)
            X_hover = gripper_pose(pose, 0.0, raise_, X_BG, env)
            hold, hold_bodies = check_pose(checker, X_hold, checker.closed, X_BG)
            hover, hover_bodies = check_pose(checker, X_hover, checker.opened)
            rows.append({"corridor": corridor, "wall": wall, "radius": radius, "seed": seed,
                         "node": int(node),
                         "hand_dist": round(float(np.hypot(*X_hold.translation()[:2])), 3),
                         "hold": hold, "hold_bodies": hold_bodies,
                         "hover": hover, "hover_bodies": hover_bodies})
        print(f"corridor {corridor} wall {wall} radius {radius} (seed {seed}): "
              f"{len(rows)} rows so far", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results_probe/wall_probe_v2.csv")
    parser.add_argument("--workers", type=int, default=len(CONFIGS))
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with multiprocessing.Pool(args.workers) as pool:
        rows = [r for rs in pool.map(run_config, CONFIGS) for r in rs]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved {args.out}")
    print(f"{'corr':>5s} {'wall':>5s} {'n':>4s} | {'hold ok':>7s} {'noIK':>5s} {'coll':>5s} | "
          f"{'hover ok':>8s} {'noIK':>5s} {'coll':>5s} | what hits (poses with a gripper / link / self hit)")
    from collections import Counter
    for corridor, wall in CONFIGS:
        rs = [r for r in rows if r["corridor"] == corridor and r["wall"] == wall]
        if not rs:
            continue
        n = len(rs)
        frac = lambda key, val: sum(r[key] == val for r in rs) / n
        def kinds(text):
            """gripper (palm/fingers) vs arm link hitting the maze, or self."""
            out = set()
            for b in filter(None, text.split(";")):
                robot_body, other = b.split(">")
                out.add("self" if other == "self" else
                        "link" if robot_body.startswith("iiwa") else "gripper")
            return out
        bodies = Counter(k for r in rs for key in ("hold_bodies", "hover_bodies")
                         for k in kinds(r[key]))
        print(f"{corridor:5.2f} {wall:5.2f} {n:4d} | {frac('hold','ok'):7.2f} {frac('hold','no IK'):5.2f} "
              f"{frac('hold','collision'):5.2f} | {frac('hover','ok'):8.2f} {frac('hover','no IK'):5.2f} "
              f"{frac('hover','collision'):5.2f} | {dict(bodies.most_common(6))}")


if __name__ == "__main__":
    main()
