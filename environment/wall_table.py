"""
The wall table: what the arm looks like, made once, at each hand pose of the
reach table's grid, so a maze's walls can be checked against it cheaply.

Like the reach table, the hand is put at (distance from the base, yaw from the
line out from the base) with azimuth 0. Turning joint 1 turns the whole arm, so
for a maze pose at azimuth a the arm is (to within joint 1's limits) the stored
one turned by a about the base's vertical axis.

For each cell and each "level" (the hand heights the checker visits: holding
the block, lowered to the floor, and the rises to hover), every IK starting
guess the checker uses (ArmChecker.seeds_for) is solved. For each solution we
keep points on the collision boxes of the iiwa links and the gripper body
(fingers left out: the cheap graph already keeps them in the open floor), in
the world frame, only the ones low enough to ever meet a wall.

wall_predictor.py turns these into per-edge features against a maze's height map.

Built for the per-wall mazes (demo_tall_walls patches; grasp 0, not flipped:
the yaw grid covers the flip):
    .venv/bin/python wall_table.py --workers 16    -> results_perwall/wall_table.npz
"""

import argparse
import multiprocessing
import os
from dataclasses import replace

import numpy as np

import demo_tall_walls as demo      # noqa: F401  (grasp-height patch, before X_BlockGripper)
from arm_planner import CARRY_LIFT, gripper_pose
from environment_params import EnvironmentParams
from reach_table import DISTANCES, RELATIVE_YAWS
from robot import X_BlockGripper, finger_setting_to_hold, finger_setting_to_release

TABLE_FILE = os.path.join("results_perwall", "wall_table.npz")
POINT_SPACING = 0.02     # m between sampled points on a collision box
KEEP_BELOW = 0.35        # m; points higher than this never meet a wall (walls <= 0.25)
COLUMN = 0.01           # m; one point kept per column of this width
GRIPPER_BODIES = ("body",)        # gripper bodies kept (fingers left out)
RAISES = (0.05, 0.10, 0.15, 0.20)  # m above the grasp, plus the maze's top hover


def per_wall_env(corridor=0.22, wall=0.15, block_length=0.6):
    """The per-wall experiment's environment (see run_per_wall_experiment.py)."""
    return replace(EnvironmentParams(), corridor_width=corridor, wall_height=wall,
                   block_length=block_length)


def levels_for(env, tall_wall=0.25):
    """name -> (block lift, extra gripper raise, fingers 'closed'/'open')."""
    top_hover = demo.set_hover_above_walls(env, tall_wall)
    levels = {"carry": (CARRY_LIFT, 0.0, "closed"), "floor": (0.0, 0.0, "open")}
    for r in RAISES + (top_hover,):
        levels[f"raise_{r:.3f}"] = (0.0, float(r), "open")
    return levels


# ----------------------------------------------------------------------
# Points on the robot's collision boxes
# ----------------------------------------------------------------------
def box_surface_points(size, spacing=POINT_SPACING):
    """Points on the surface of a box (size: full lengths), in its own frame."""
    half = np.asarray(size) / 2
    axes = [np.linspace(-h, h, max(2, int(np.ceil(2 * h / spacing)) + 1)) for h in half]
    points = []
    for k in range(3):
        a, b = [axes[i] for i in range(3) if i != k]
        A, B = np.meshgrid(a, b, indexing="ij")
        for sign in (-1, 1):
            p = np.zeros((A.size, 3))
            p[:, k] = sign * half[k]
            p[:, [i for i in range(3) if i != k]] = np.column_stack([A.ravel(), B.ravel()])
            points.append(p)
    return np.unique(np.round(np.vstack(points), 5), axis=0)


class RobotPoints:
    """Points on the collision geometry of the iiwa links and gripper body,
    from the collision checker's plant."""

    def __init__(self, checker):
        from pydrake.geometry import Box, Capsule, Cylinder, Sphere
        from pydrake.multibody.tree import BodyIndex
        model = checker.model()
        self.plant = model.plant()
        inspector = model.scene_graph().model_inspector()
        self.context = self.plant.CreateDefaultContext()
        self.bodies = []          # (body, points in body frame (N, 3), is_link)
        for i in range(self.plant.num_bodies()):
            body = self.plant.get_body(BodyIndex(i))
            name = body.name()
            is_link = name.startswith("iiwa")
            if not (is_link or name in GRIPPER_BODIES):
                continue
            pieces = []
            for gid in self.plant.GetCollisionGeometriesForBody(body):
                shape = inspector.GetShape(gid)
                X_BS = inspector.GetPoseInFrame(gid)
                if isinstance(shape, Box):
                    size = (shape.width(), shape.depth(), shape.height())
                elif isinstance(shape, Sphere):
                    size = (2 * shape.radius(),) * 3
                elif isinstance(shape, (Cylinder, Capsule)):
                    extra = 2 * shape.radius() if isinstance(shape, Capsule) else 0.0
                    size = (2 * shape.radius(), 2 * shape.radius(), shape.length() + extra)
                else:
                    print(f"wall_table: skipping a {type(shape).__name__} on {name}")
                    continue
                local = box_surface_points(size)
                pieces.append(local @ X_BS.rotation().matrix().T + X_BS.translation())
            if pieces:
                self.bodies.append((body, np.vstack(pieces), is_link))

    def at(self, q):
        """(points (N, 3) in the world, is_link (N,)) at configuration q."""
        self.plant.SetPositions(self.context, q)
        points, link = [], []
        for body, local, is_link in self.bodies:
            X = self.plant.EvalBodyPoseInWorld(self.context, body)
            points.append(local @ X.rotation().matrix().T + X.translation())
            link.append(np.full(len(local), is_link))
        return np.vstack(points), np.concatenate(link)


def lowest_per_column(p, link, cell=COLUMN):
    """Only the lowest point in each `cell` x `cell` column (of links and of
    the gripper body separately): only it can be the first to meet a wall."""
    if not len(p):
        return p, link
    key = np.column_stack([np.floor(p[:, :2] / cell).astype(np.int64), link])
    order = np.lexsort((p[:, 2], key[:, 2], key[:, 1], key[:, 0]))
    k = key[order]
    first = np.r_[True, np.any(k[1:] != k[:-1], axis=1)]
    keep = order[first]
    return p[keep], link[keep]


# ----------------------------------------------------------------------
# Building the table (one distance row per job)
# ----------------------------------------------------------------------
_worker = {}


def _setup(env, tall_wall):
    from arm_checker import ArmChecker
    from ring_layout import RingParams, make_ring_layout
    layout = make_ring_layout(replace(RingParams(), env=env))   # only the robot is used
    checker = ArmChecker(layout)
    _worker.update(checker=checker, points=RobotPoints(checker.arm.checker),
                   levels=levels_for(env, tall_wall), env=env,
                   fingers={"closed": finger_setting_to_hold(env),
                            "open": finger_setting_to_release(env)})


def _row(job):
    i, env, tall_wall = job
    if not _worker:
        _setup(env, tall_wall)
    checker, points, levels = _worker["checker"], _worker["points"], _worker["levels"]
    env, fingers = _worker["env"], _worker["fingers"]
    X_BG = X_BlockGripper(0.0, env)
    shapes = []    # (i, j, level index, seed index, first?, q, points, is_link)
    for j, yaw in enumerate(RELATIVE_YAWS):
        for k, (lift, raise_, finger) in enumerate(levels.values()):
            X_WG = gripper_pose(np.array([DISTANCES[i], 0.0, yaw]), lift, raise_, X_BG, env)
            first = True
            for s, seed in enumerate(checker.seeds_for(X_WG, fingers[finger])):
                q = checker.arm.solve_ik(X_WG, fingers[finger], seed)
                if q is None:
                    continue
                p, link = points.at(q)
                low = p[:, 2] < KEEP_BELOW
                p, link = lowest_per_column(p[low], link[low])
                shapes.append((i, j, k, s, first, q, p, link))
                first = False
    return shapes


def build_wall_table(env, tall_wall, workers, path=TABLE_FILE, rows=None):
    """rows: distance indices to fill (default all; others are left empty)."""
    levels = levels_for(env, tall_wall)
    with multiprocessing.Pool(workers) as pool:
        rows = range(len(DISTANCES)) if rows is None else rows
        shapes = [s for row in pool.imap(_row, [(i, env, tall_wall) for i in rows]) for s in row]
    num_seeds = 3
    shape_of = -np.ones((len(DISTANCES), len(RELATIVE_YAWS), len(levels), num_seeds), int)
    first_seed = -np.ones(shape_of.shape[:3], int)
    q = np.zeros((len(shapes), len(shapes[0][5])), np.float32)
    offsets = np.zeros(len(shapes) + 1, np.int64)
    for n, (i, j, k, s, first, qn, p, _) in enumerate(shapes):
        shape_of[i, j, k, s] = n
        if first:
            first_seed[i, j, k] = s
        q[n] = qn
        offsets[n + 1] = offsets[n] + len(p)
    points = np.vstack([s[6] for s in shapes]).astype(np.float16)
    is_link = np.concatenate([s[7] for s in shapes])
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, distances=DISTANCES, relative_yaws=RELATIVE_YAWS,
                        level_names=np.array(list(levels)),
                        level_lift=np.array([v[0] for v in levels.values()]),
                        level_raise=np.array([v[1] for v in levels.values()]),
                        shape_of=shape_of, first_seed=first_seed, q=q,
                        offsets=offsets, points=points, is_link=is_link)
    filled = (first_seed >= 0).mean(axis=(0, 1))
    print("IK found per level:", dict(zip(levels, np.round(filled, 2))))
    print(f"Saved {path}: {len(shapes)} arm shapes, {len(points)} points")


class WallTable:
    """A saved wall table, for lookups."""

    def __init__(self, path=TABLE_FILE):
        d = np.load(path)
        self.distances, self.relative_yaws = d["distances"], d["relative_yaws"]
        self.level_names = list(d["level_names"])
        self.level_raise = d["level_raise"]
        self.shape_of, self.first_seed = d["shape_of"], d["first_seed"]
        self.offsets = d["offsets"]
        self.points = d["points"].astype(np.float32)
        self.is_link = d["is_link"]

    def cell(self, hand_xy, hand_yaw):
        """Nearest (distance index, relative-yaw index) for each hand pose, and
        the hand azimuths. hand_xy (N, 2), hand_yaw (N,)."""
        hand_xy = np.atleast_2d(hand_xy)
        azimuth = np.arctan2(hand_xy[:, 1], hand_xy[:, 0])
        distance = np.hypot(hand_xy[:, 0], hand_xy[:, 1])
        step_d = self.distances[1] - self.distances[0]
        i = np.clip(np.round((distance - self.distances[0]) / step_d), 0,
                    len(self.distances) - 1).astype(int)
        step_y = self.relative_yaws[1] - self.relative_yaws[0]
        rel = (np.asarray(hand_yaw) - azimuth) % (2 * np.pi)
        j = np.round(rel / step_y).astype(int) % len(self.relative_yaws)
        return i, j, azimuth

    def shape_points(self, n, azimuth):
        """Points (M, 3) and is_link (M,) of arm shape n, turned to `azimuth`."""
        p = self.points[self.offsets[n]:self.offsets[n + 1]]
        c, s = np.cos(azimuth), np.sin(azimuth)
        xy = p[:, :2] @ np.array([[c, s], [-s, c]])
        return np.column_stack([xy, p[:, 2]]), self.is_link[self.offsets[n]:self.offsets[n + 1]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tall-wall", type=float, default=0.25)
    parser.add_argument("--out", default=TABLE_FILE)
    parser.add_argument("--rows", type=int, nargs="+", help="distance indices only (to test)")
    args = parser.parse_args()
    build_wall_table(per_wall_env(), args.tall_wall, args.workers, args.out, args.rows)


if __name__ == "__main__":
    main()
