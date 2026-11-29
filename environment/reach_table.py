"""
The reach table: a cheap guess, made once, of where the iiwa can put its hand.

Joint 1 turns the whole arm about the vertical axis through its base, so
whether the arm can hold a top-down grasp depends (inside joint 1's limits)
only on:
  - how far the hand is from the base, and
  - the hand's yaw measured from the line out from the base,
not on which direction around the base the hand is. So one table of IK
results over (distance, relative yaw) covers every maze. It is computed at
two heights: holding the block ("carry") and the hover height above it.

It knows nothing about walls. It is the predictor used to guess which edges
of the cheap graph will fail:
  - Alternate 1 checks the edges it predicts are riskiest first;
  - Alternate 2 adds  lambda * -ln(p)  to each edge's cost.

Run once (about a minute):
    .venv/bin/python reach_table.py      -> results/reach_table.npz
"""

import os

import numpy as np

from arm_planner import CARRY_LIFT, HOVER_HEIGHT, gripper_pose
from robot import X_BlockGripper, finger_setting_to_hold, finger_setting_to_release

TABLE_FILE = os.path.join("results", "reach_table.npz")
DISTANCES = np.round(np.arange(0.20, 0.9001, 0.025), 3)   # m from the base to the hand
RELATIVE_YAWS = np.radians(np.arange(0.0, 360.0, 10.0))   # hand yaw minus the hand's azimuth
HEIGHTS = {"carry": (CARRY_LIFT, 0.0),        # (block lift, extra gripper raise)
           "hover": (0.0, HOVER_HEIGHT)}
# A cell's probability is the success rate of it and its 8 neighbors, kept
# away from exactly 0 and 1 so -ln(p) stays finite.
P_MIN, P_MAX = 0.001, 0.999


def compute_reach_table(env=None, path=TABLE_FILE):
    """env: the EnvironmentParams the table is for (default: RingParams()'s)."""
    # Imported here so that loading a saved table doesn't need Drake set up.
    from dataclasses import replace

    from arm_checker import ArmChecker
    from ring_layout import RingParams, make_ring_layout

    ring = RingParams() if env is None else replace(RingParams(), env=env)
    layout = make_ring_layout(ring)   # any layout: only the IK plant is used
    checker = ArmChecker(layout)
    params = layout.params
    X_BG = X_BlockGripper(0.0, params)
    fingers = {"carry": finger_setting_to_hold(params),
               "hover": finger_setting_to_release(params)}

    tables = {}
    for name, (lift, raise_) in HEIGHTS.items():
        success = np.zeros((len(DISTANCES), len(RELATIVE_YAWS)))
        for i, distance in enumerate(DISTANCES):
            for j, yaw in enumerate(RELATIVE_YAWS):
                # Hand on the +x axis (azimuth 0), turned to `yaw`.
                X_WG = gripper_pose(np.array([distance, 0.0, yaw]), lift, raise_, X_BG, params)
                q, _ = checker.solve_hand_pose(X_WG, fingers[name])
                success[i, j] = q is not None
        tables[f"{name}_success"] = success
        tables[f"{name}_p"] = smooth(success)
        print(f"{name}: IK succeeded in {success.mean():.0%} of cells")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, distances=DISTANCES, relative_yaws=RELATIVE_YAWS, **tables)
    print(f"Saved {path}")


def smooth(success):
    """Average each cell with its 8 neighbors (yaw wraps around)."""
    padded = np.pad(success, ((1, 1), (0, 0)), mode="edge")
    total = np.zeros_like(success)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            total += np.roll(padded, dj, axis=1)[1 + di:1 + di + len(success)]
    return np.clip(total / 9.0, P_MIN, P_MAX)


class ReachTable:
    def __init__(self, path=TABLE_FILE):
        data = np.load(path)
        self.distances = data["distances"]
        self.relative_yaws = data["relative_yaws"]
        self.p = {name: data[f"{name}_p"] for name in HEIGHTS}
        self.success = {name: data[f"{name}_success"] for name in HEIGHTS}

    def probability(self, height, hand_xy, hand_yaw):
        """Predicted chance the arm can hold the hand at these poses.
        hand_xy: (N, 2); hand_yaw: (N,). Bilinear lookup; yaw wraps around."""
        hand_xy = np.atleast_2d(hand_xy)
        distance = np.hypot(hand_xy[:, 0], hand_xy[:, 1])
        relative = (np.asarray(hand_yaw) - np.arctan2(hand_xy[:, 1], hand_xy[:, 0])) % (2 * np.pi)

        step_d = self.distances[1] - self.distances[0]
        fd = np.clip((distance - self.distances[0]) / step_d, 0, len(self.distances) - 1.000001)
        step_y = self.relative_yaws[1] - self.relative_yaws[0]
        fy = relative / step_y
        i0, j0 = np.floor(fd).astype(int), np.floor(fy).astype(int)
        ti, tj = fd - i0, fy - j0
        i1 = np.minimum(i0 + 1, len(self.distances) - 1)
        j0, j1 = j0 % len(self.relative_yaws), (j0 + 1) % len(self.relative_yaws)
        table = self.p[height]
        return ((1 - ti) * (1 - tj) * table[i0, j0] + ti * (1 - tj) * table[i1, j0]
                + (1 - ti) * tj * table[i0, j1] + ti * tj * table[i1, j1])


def hand_of(poses, grasp, flip):
    """Hand (x, y) and yaw for block poses (N, 3) held at `grasp` with `flip`."""
    poses = np.atleast_2d(poses)
    xy = poses[:, :2] + grasp * np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
    return xy, poses[:, 2] + np.pi * flip


def predict_edge_success(graph, table: ReachTable) -> np.ndarray:
    """Predicted chance each edge of the cheap graph passes the arm check:
      pick / place : p(hold here) * p(hover here)
      regrasp      : the same for both grasps, multiplied
      carry        : the lowest p(hold) anywhere along the carry
    """
    from arm_checker import resample  # same waypoints the checker uses

    def p_at_vertex(node):
        v = graph.vertex(node)
        xy, yaw = hand_of(np.array(v.pose), v.grasp, v.flip)
        return float(table.probability("carry", xy, yaw)[0]
                     * table.probability("hover", xy, yaw)[0])

    vertex_p = {}
    predictions = np.zeros(len(graph.edges))
    for edge_id, e in enumerate(graph.edges):
        if e.kind == "pick":
            predictions[edge_id] = vertex_p.setdefault(e.v, p_at_vertex(e.v))
        elif e.kind == "place":
            predictions[edge_id] = vertex_p.setdefault(e.u, p_at_vertex(e.u))
        elif e.kind == "regrasp":
            predictions[edge_id] = (vertex_p.setdefault(e.u, p_at_vertex(e.u))
                                    * vertex_p.setdefault(e.v, p_at_vertex(e.v)))
        else:
            v = graph.vertex(e.u)
            xy, yaw = hand_of(resample(e.path), v.grasp, v.flip)
            predictions[edge_id] = float(table.probability("carry", xy, yaw).min())
    return predictions


def hand_distance_range(graph, edge_id):
    """Closest and farthest the hand gets to the robot base during an edge (m)."""
    e = graph.edges[edge_id]
    if e.kind == "carry":
        v = graph.vertex(e.u)
        xy, _ = hand_of(e.path, v.grasp, v.flip)
    else:
        nodes = [n for n in (e.u, e.v) if graph.vertex(n).pose is not None]
        xy = np.vstack([hand_of(np.array(graph.vertex(n).pose), graph.vertex(n).grasp,
                                graph.vertex(n).flip)[0] for n in nodes])
    distance = np.hypot(xy[:, 0], xy[:, 1])
    return float(distance.min()), float(distance.max())


if __name__ == "__main__":
    compute_reach_table()
