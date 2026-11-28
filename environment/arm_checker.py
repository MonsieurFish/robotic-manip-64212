"""
The arm check: can the real iiwa do one step of a regrasp plan?

The cheap graph (cheap_graph.py) is built from the block and gripper
footprints only. This file asks what the cheap graph skips: can the 7-joint
arm actually do it? It reuses arm_planner.py's inverse kinematics (IK) and
Drake collision checker (arm, gripper and held block against the maze).

What gets checked ("check units"). Each runs at most once and is cached.

  vertex  : IK for the arm holding the block at one place, with one grasp and
            wrist orientation, plus a collision check. Each graph vertex keeps
            this one joint configuration, so every later check starts and ends
            at the same arm pose no matter how the arm got there. (Without
            this, whether an edge passes would depend on the path taken to it,
            and checking edges one at a time would not be meaningful.)
  release : starting from the vertex's configuration: lower the block to the
            floor, open the fingers, and rise to the hover height. Run
            backwards, the same motion is "approach, grasp and lift".
  transit : a free move between two hover configurations: a straight line in
            joint space, collision-checked; if that hits something, try going
            up and over.
  carry   : follow the cheap graph's block path while holding the block: IK at
            every waypoint, no big joint jumps, no collisions, and end at the
            next vertex's stored configuration. If the arm arrives with its
            elbow swung differently, it may swing the elbow back with the hand
            held still (the iiwa has one joint more than it needs); if even
            that is impossible, the carry fails.

Graph edges are made of units:
  pick    (start -> v)        : vertex v, release v, transit home -> hover v
  place   (v -> goal)         : vertex v, release v
  regrasp (u <-> v, one spot) : vertex u, vertex v, release u, release v,
                                transit hover u -> hover v
  carry   (u <-> v, one piece): vertex u, vertex v, carry u -> v
An edge passes if all of its units pass. Units are checked in that order and
an edge's check stops at its first failing unit, as a real planner would.
"""

import time
from dataclasses import dataclass

import numpy as np
from pydrake.all import RigidTransform

from arm_planner import (CARRY_LIFT, HOVER_HEIGHT, MAX_JOINT_JUMP, ArmPlanner,
                         gripper_pose)
from maze_layout import MazeLayout
from robot import (Q_HOME, X_BlockGripper, finger_setting_to_hold,
                   finger_setting_to_release)

# How finely carries are checked (arm_planner.py uses 1 cm / 2 degrees for
# whole-trip plans; we use half the waypoints to check thousands of edges).
CARRY_CHECK_STEP = 0.02                 # m between carry waypoints
CARRY_CHECK_TURN_STEP = np.radians(4)   # rad between carry waypoints
RELEASE_RAISE_STEPS = (0.025, 0.05, 0.075, HOVER_HEIGHT)  # m above the grasp
UP_AND_OVER_HEIGHT = 0.15               # m extra height for a transit that hits something
JOINT_LIMIT_MARGIN = 0.15               # rad kept from the joint limits in IK seeds
SELF_MOTION_STEP = 0.1                  # rad; step size when swinging the elbow with the hand still
SELF_MOTION_TOLERANCE = 0.15            # rad; how far a step may stray from the straight joint-space line

HOME = "home"   # the arm's starting configuration, as a transit endpoint


@dataclass
class UnitResult:
    ok: bool
    ik_solves: int
    reason: str = ""                  # why it failed
    q: np.ndarray | None = None       # vertex: its configuration; release: the hover configuration
    seconds: float = 0.0


class ArmChecker:
    """Checks edges of one cheap graph. Pass graph=None to use only
    solve_hand_pose() (the reach table does this)."""

    def __init__(self, layout: MazeLayout, graph=None):
        self.layout = layout
        self.params = layout.params
        self.graph = graph
        self.arm = ArmPlanner(layout)   # IK plant + collision checker
        self.opened = finger_setting_to_release(self.params)   # pads 3 mm clear of the block
        self.closed = finger_setting_to_hold(self.params)
        self.q_home = np.concatenate([Q_HOME, [-self.opened, self.opened]])
        self.results = {}               # unit key -> UnitResult
        self._learn_wrist_direction()

    # ==================================================================
    # Edges
    # ==================================================================
    def units_of_edge(self, edge_id: int) -> list:
        """The check units an edge needs, in the order they are checked."""
        e = self.graph.edges[edge_id]
        if e.kind == "pick":
            return [("vertex", e.v), ("release", e.v), ("transit", HOME, e.v)]
        if e.kind == "place":
            return [("vertex", e.u), ("release", e.u)]
        u, v = sorted((e.u, e.v))
        if e.kind == "regrasp":
            return [("vertex", u), ("vertex", v), ("release", u), ("release", v),
                    ("transit", u, v)]
        return [("vertex", u), ("vertex", v), ("carry", edge_id)]

    def check_edge(self, edge_id: int):
        """Check one edge (running only units not already cached).
        Returns (passed, the failing unit key or None)."""
        for key in self.units_of_edge(edge_id):
            if not self.check_unit(key).ok:
                return False, key
        return True, None

    def check_every_edge(self):
        """Ground truth: check every edge of the graph."""
        return [self.check_edge(edge_id) for edge_id in range(len(self.graph.edges))]

    # ==================================================================
    # Units
    # ==================================================================
    def check_unit(self, key) -> UnitResult:
        if key not in self.results:
            started = time.perf_counter()
            kind = key[0]
            if kind == "vertex":
                result = self._check_vertex(key[1])
            elif kind == "release":
                result = self._check_release(key[1])
            elif kind == "transit":
                result = self._check_transit(key[1], key[2])
            else:
                result = self._check_carry(key[1])
            result.seconds = time.perf_counter() - started
            self.results[key] = result
        return self.results[key]

    def _check_vertex(self, node) -> UnitResult:
        X_BG, pose = self._grasp_and_pose(node)
        X_WG = gripper_pose(pose, CARRY_LIFT, 0.0, X_BG, self.params)
        q, solves = self.solve_hand_pose(X_WG, self.closed)
        if q is None:
            return UnitResult(False, solves, "no IK solution")
        self.arm.attach_block(X_BG)
        try:
            collision_free = self.arm.checker.CheckConfigCollisionFree(q)
        finally:
            self.arm.detach_block()
        if not collision_free:
            return UnitResult(False, solves, "arm or block hits the maze")
        return UnitResult(True, solves, q=q)

    def _check_release(self, node) -> UnitResult:
        X_BG, pose = self._grasp_and_pose(node)
        q = self.results[("vertex", node)].q
        lower = [(pose, lift, 0.0, self.closed) for lift in (CARRY_LIFT / 2, 0.0)]
        open_fingers = [(pose, 0.0, 0.0, f)
                        for f in np.linspace(self.closed, self.opened, 3)[1:]]
        rise = [(pose, 0.0, h, self.opened) for h in RELEASE_RAISE_STEPS]
        solves = 0
        for step, waypoints, holding in [("lowering the block", lower, True),
                                         ("opening the fingers", open_fingers, False),
                                         ("rising to hover", rise, False)]:
            ok, q, n, reason = self._follow(q, waypoints, X_BG, holding)
            solves += n
            if not ok:
                return UnitResult(False, solves, f"{reason} ({step})")
        return UnitResult(True, solves, q=q)

    def _check_transit(self, a, b) -> UnitResult:
        q_a = self.q_home if a == HOME else self.results[("release", a)].q
        q_b = self.results[("release", b)].q
        checker = self.arm.checker
        if checker.CheckEdgeCollisionFree(q_a, q_b):
            return UnitResult(True, 0)
        # Go up and over: raise both hover poses, then move across.
        solves, ups = 0, []
        for end, q_end in [(a, q_a), (b, q_b)]:
            if end == HOME:
                ups.append(q_end)
                continue
            X_up = RigidTransform([0, 0, UP_AND_OVER_HEIGHT]) @ self._hover_pose(end)
            q_up = self.arm.solve_ik(X_up, self.opened, q_end)
            solves += 1
            if q_up is None:
                return UnitResult(False, solves, "no IK solution going up and over")
            ups.append(q_up)
        route = [q_a, ups[0], ups[1], q_b]
        if all(checker.CheckEdgeCollisionFree(p, q) for p, q in zip(route[:-1], route[1:])):
            return UnitResult(True, solves)
        return UnitResult(False, solves, "free move hits the maze")

    def _check_carry(self, edge_id) -> UnitResult:
        e = self.graph.edges[edge_id]
        u, v = sorted((e.u, e.v))
        path = e.path if e.u == u else e.path[::-1]
        X_BG, _ = self._grasp_and_pose(u)
        waypoints = [(pose, CARRY_LIFT, 0.0, self.closed) for pose in resample(path)[1:]]
        ok, q_end, solves, reason = self._follow(self.results[("vertex", u)].q,
                                                 waypoints, X_BG, holding=True)
        if not ok:
            return UnitResult(False, solves, reason)
        # The carry must end in the next vertex's stored arm configuration. The
        # iiwa has one more joint than it needs, so it can swing its elbow
        # around while the hand stays still ("self-motion"); try that first.
        q_v = self.results[("vertex", v)].q
        ok, n, reason = self._swing_elbow(q_end, q_v, X_BG, path[-1])
        solves += n
        if not ok:
            return UnitResult(False, solves, reason)
        return UnitResult(True, solves)

    # ==================================================================
    # Shared pieces
    # ==================================================================
    def _follow(self, q_start, waypoints, X_BG, holding):
        """Solve IK waypoint by waypoint from q_start, each seeded with the
        previous answer. Returns (ok, last q, IK solves, reason)."""
        q_previous, solves = q_start, 0
        if holding:
            self.arm.attach_block(X_BG)
        try:
            for block_pose, block_lift, gripper_raise, fingers in waypoints:
                X_WG = gripper_pose(block_pose, block_lift, gripper_raise, X_BG, self.params)
                q = self.arm.solve_ik(X_WG, fingers, q_previous)
                solves += 1
                if q is None:
                    return False, q_previous, solves, "no IK solution"
                if np.max(np.abs(q[:7] - q_previous[:7])) > MAX_JOINT_JUMP:
                    return False, q_previous, solves, "joint jump (arm can't follow)"
                if not (self.arm.checker.CheckConfigCollisionFree(q)
                        and self.arm.checker.CheckEdgeCollisionFree(q_previous, q)):
                    return False, q_previous, solves, "arm or block hits the maze"
                q_previous = q
        finally:
            if holding:
                self.arm.detach_block()
        return True, q_previous, solves, ""

    def _swing_elbow(self, q_from, q_to, X_BG, block_pose):
        """Move from q_from to q_to while the hand (and held block) stay still,
        by following the straight joint-space line between them and pulling
        each step back onto the fixed hand pose with IK. Works only if the two
        configurations differ by self-motion (the same arm "branch").
        Returns (ok, IK solves, reason)."""
        X_WG = gripper_pose(block_pose, CARRY_LIFT, 0.0, X_BG, self.params)
        steps = int(np.ceil(np.max(np.abs(q_to[:7] - q_from[:7])) / SELF_MOTION_STEP))
        q_previous, solves = q_from, 0
        self.arm.attach_block(X_BG)
        try:
            for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
                q_line = q_from + t * (q_to - q_from)
                q = self.arm.solve_ik(X_WG, self.closed, q_line)
                solves += 1
                if (q is None or np.max(np.abs(q[:7] - q_line[:7])) > SELF_MOTION_TOLERANCE
                        or np.max(np.abs(q[:7] - q_previous[:7])) > MAX_JOINT_JUMP):
                    return False, solves, "arrives in a different arm configuration"
                if not (self.arm.checker.CheckConfigCollisionFree(q)
                        and self.arm.checker.CheckEdgeCollisionFree(q_previous, q)):
                    return False, solves, "arm or block hits the maze"
                q_previous = q
            if not self.arm.checker.CheckEdgeCollisionFree(q_previous, q_to):
                return False, solves, "arm or block hits the maze"
        finally:
            self.arm.detach_block()
        return True, solves, ""

    def _grasp_and_pose(self, node):
        vertex = self.graph.vertex(node)
        return (X_BlockGripper(vertex.grasp, self.params, flipped=bool(vertex.flip)),
                np.array(vertex.pose))

    def _hover_pose(self, node) -> RigidTransform:
        X_BG, pose = self._grasp_and_pose(node)
        return gripper_pose(pose, 0.0, HOVER_HEIGHT, X_BG, self.params)

    # ------------------------------------------------------------------
    # IK from a few fixed starting guesses (also used by reach_table.py)
    # ------------------------------------------------------------------
    def solve_hand_pose(self, X_WG: RigidTransform, fingers: float):
        """IK for a gripper pose, trying fixed starting guesses in order and
        keeping the first answer. Returns (q or None, IK solves used)."""
        solves = 0
        for seed in self.seeds_for(X_WG, fingers):
            q = self.arm.solve_ik(X_WG, fingers, seed)
            solves += 1
            if q is not None:
                return q, solves
        return None, solves

    def seeds_for(self, X_WG: RigidTransform, fingers: float) -> list:
        """Starting guesses: the home posture turned toward the hand (joint 1)
        with the wrist (joint 7) set for the hand's yaw; then the same reaching
        farther out and closer in. The fixed order makes the answer repeatable."""
        x, y, _ = X_WG.translation()
        azimuth = np.arctan2(y, x)
        z_axis = X_WG.rotation().matrix()[:, 2]
        hand_yaw = np.arctan2(z_axis[1], z_axis[0])
        q1 = np.clip(azimuth, -self.joint_limit[0], self.joint_limit[0])
        q7 = wrap((hand_yaw - q1 - self.home_yaw) / self.wrist_direction)
        q7 = np.clip(q7, -self.joint_limit[6], self.joint_limit[6])
        seeds = []
        for shoulder, elbow in [(0.0, 0.0), (0.5, 0.6), (-0.4, -0.4)]:   # nominal, farther, closer
            q = Q_HOME.copy()
            q[0], q[6] = q1, q7
            q[1] += shoulder
            q[3] += elbow
            seeds.append(np.concatenate([q, [-fingers, fingers]]))
        return seeds

    def _learn_wrist_direction(self):
        """Work out, once, how joint 7 turns the hand's yaw in the home posture."""
        plant, context = self.arm.ik_plant, self.arm.ik_context
        frame = self.arm.ik_gripper_frame
        limits = plant.GetPositionUpperLimits()
        self.joint_limit = limits[:7] - JOINT_LIMIT_MARGIN

        def yaw_at(q7):
            q = np.concatenate([Q_HOME, [0.0, 0.0]])
            q[6] = q7
            plant.SetPositions(context, q)
            z_axis = plant.CalcRelativeTransform(context, plant.world_frame(),
                                                 frame).rotation().matrix()[:, 2]
            return np.arctan2(z_axis[1], z_axis[0])

        self.home_yaw = yaw_at(0.0)
        self.wrist_direction = np.sign(wrap(yaw_at(0.3) - self.home_yaw))


def resample(path: np.ndarray) -> np.ndarray:
    """Add poses along a block path so neighbors are at most CARRY_CHECK_STEP
    apart and CARRY_CHECK_TURN_STEP apart in heading."""
    poses = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        steps = max(1, int(np.ceil(max(np.hypot(*(b[:2] - a[:2])) / CARRY_CHECK_STEP,
                                       abs(b[2] - a[2]) / CARRY_CHECK_TURN_STEP))))
        for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
            poses.append(a + t * (b - a))
    return np.array(poses)


def wrap(angle):
    """Wrap to (-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
