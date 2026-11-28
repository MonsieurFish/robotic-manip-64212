"""
Checks whether the iiwa can actually carry out a block path, and turns it into
a joint-space motion the robot can follow.

  1. For each pose along the block path, work out where the gripper must be
     (robot.X_BlockGripper) and solve inverse kinematics (IK) for the arm's
     joint angles. Each solve starts from the previous answer, so the arm
     moves smoothly; a sudden big jump means the arm can't follow the path.
  2. Check the whole motion with Drake's collision checker: arm, gripper and
     (while carried) the block against the floor, walls and roofs. The checker
     also tests the in-between configurations along every step.

The full motion, in order (each piece is one MotionSegment):
    move above block -> lower onto block -> close fingers -> lift -> carry
    -> lower at goal -> open fingers -> move up
Waypoints are planned and checked one at a time, so a failure also tells us
how far the block got.

Joint vectors have 9 numbers: the iiwa's 7 joints, then the 2 finger joints.
"""

from dataclasses import dataclass, field

import numpy as np
from pydrake.all import (
    Box,
    InverseKinematics,
    MultibodyPlant,
    RigidTransform,
    RotationMatrix,
    Solve,
)
from pydrake.planning import RobotDiagramBuilder, SceneGraphCollisionChecker

from block_path_planner import wrap_angle
from drake_environment import add_environment_to_plant
from maze_layout import MazeLayout
from robot import (CARRY_LIFT, Q_HOME, X_BlockGripper, add_iiwa_and_gripper,
                   finger_setting_to_approach, finger_setting_to_hold)

# Outcomes of the arm stage
SUCCESS = "success"
ARM_CANNOT_REACH = "arm can't reach"  # no IK solution (out of reach, joint limits), or the arm would have to jump
ARM_COLLIDES = "arm hits the maze"

HOVER_HEIGHT = 0.10             # how high above the grasp the gripper starts / ends
CARRY_STEP = 0.01               # max block move between carry waypoints (m)
CARRY_TURN_STEP = np.radians(2)  # max block turn between carry waypoints
MAX_JOINT_JUMP = 0.3            # rad; a bigger change between nearby waypoints = arm can't follow
IK_POSITION_TOLERANCE = 1e-4    # m
IK_ANGLE_TOLERANCE = 1e-3       # rad


@dataclass
class MotionSegment:
    name: str             # e.g. "carry"
    q: np.ndarray         # (N, 9) joint positions, in order
    holding_block: bool   # is the block in the gripper during this segment?


@dataclass
class ArmPlanResult:
    outcome: str
    failed_segment: str | None = None   # which segment failed, if any
    segments: list = field(default_factory=list)  # the motion (as far as it got)
    wrist_flipped: bool = False
    # The last block pose (x, y, heading) the arm managed to carry the block to.
    last_block_pose: np.ndarray | None = None

    def waypoints_done(self) -> int:
        return sum(len(segment.q) for segment in self.segments)


class ArmPlanner:
    """Built once per environment, then used for every grasp."""

    def __init__(self, layout: MazeLayout):
        self.layout = layout
        self.params = layout.params

        # --- A robot-only plant, used for inverse kinematics ---
        self.ik_plant = MultibodyPlant(time_step=0.0)
        add_iiwa_and_gripper(self.ik_plant)
        self.ik_plant.Finalize()
        self.ik_context = self.ik_plant.CreateDefaultContext()
        self.ik_gripper_frame = self.ik_plant.GetFrameByName("body")

        # --- Robot + maze (without the loose block), used for collision checks ---
        builder = RobotDiagramBuilder(time_step=0.0)
        add_environment_to_plant(builder.plant(), layout, include_block=False)
        iiwa, wsg = add_iiwa_and_gripper(builder.plant())
        builder.plant().Finalize()
        self.checker = SceneGraphCollisionChecker(
            model=builder.Build(),
            robot_model_instances=[iiwa, wsg],
            edge_step_size=0.01,  # rad between in-between checks
            env_collision_padding=0.0,
            self_collision_padding=0.0)
        self.gripper_body = self.checker.plant().GetBodyByName("body", wsg)

    # ------------------------------------------------------------------
    def plan(self, block_path: np.ndarray, grasp_position: float) -> ArmPlanResult:
        """Plan the full pick-carry-place motion for a block path (an (N, 3)
        array of x, y, heading). Tries both wrist orientations and returns the
        first that works, or else the one that got further."""
        attempts = []
        for flipped in (False, True):
            attempt = self._plan_one_wrist(block_path, grasp_position, flipped)
            if attempt.outcome == SUCCESS:
                return attempt
            attempts.append(attempt)
        return max(attempts, key=lambda a: a.waypoints_done())

    def _plan_one_wrist(self, block_path, grasp_position, flipped) -> ArmPlanResult:
        p = self.params
        X_BG = X_BlockGripper(grasp_position, p, flipped)
        opened, closed = finger_setting_to_approach(p), finger_setting_to_hold(p)
        start, goal = block_path[0], block_path[-1]
        carry_poses = resample_path(block_path)

        # The whole motion as a list of steps. Each waypoint of a step says
        # where the block is (x, y, heading), how far the block is lifted,
        # how far the gripper is raised above its grasp, and the finger setting.
        hover = np.linspace(HOVER_HEIGHT, 0.0, 6)
        lift = np.linspace(0.0, CARRY_LIFT, 3)
        close = np.linspace(opened, closed, 4)
        steps = [
            # (name,              waypoints [(block pose, lift, raise, fingers)],     holding)
            ("move above block", [(start, 0.0, HOVER_HEIGHT, opened)],                False),
            ("lower onto block", [(start, 0.0, h, opened) for h in hover],            False),
            ("close fingers",    [(start, 0.0, 0.0, f) for f in close],               False),
            ("lift",             [(start, h, 0.0, closed) for h in lift],             True),
            ("carry",            [(pose, CARRY_LIFT, 0.0, closed) for pose in carry_poses], True),
            ("lower at goal",    [(goal, h, 0.0, closed) for h in lift[::-1]],        True),
            ("open fingers",     [(goal, 0.0, 0.0, f) for f in close[::-1]],          False),
            ("move up",          [(goal, 0.0, h, opened) for h in hover[::-1]],       False),
        ]

        result = ArmPlanResult(outcome=SUCCESS, wrist_flipped=flipped, last_block_pose=start)
        q_previous = np.concatenate([Q_HOME, [-opened, opened]])
        for name, waypoints, holding in steps:
            segment = MotionSegment(name, [], holding)
            result.segments.append(segment)
            if holding:
                self.attach_block(X_BG)
            try:
                for block_pose, block_lift, gripper_raise, fingers in waypoints:
                    X_WG = gripper_pose(block_pose, block_lift, gripper_raise, X_BG, p)

                    # 1. Inverse kinematics, starting from the previous pose.
                    q = self.solve_ik(X_WG, fingers, q_previous)
                    # (The first move, from home, is a free transfer; after
                    # that, every step must be small.)
                    first_move = name == "move above block"
                    if q is None or (not first_move and
                                     np.max(np.abs(q[:7] - q_previous[:7])) > MAX_JOINT_JUMP):
                        result.outcome, result.failed_segment = ARM_CANNOT_REACH, name
                        return result

                    # 2. Collision check: this pose, and the move into it.
                    if not (self.checker.CheckConfigCollisionFree(q)
                            and self.checker.CheckEdgeCollisionFree(q_previous, q)):
                        result.outcome, result.failed_segment = ARM_COLLIDES, name
                        return result

                    segment.q.append(q)
                    q_previous = q
                    if holding:
                        result.last_block_pose = block_pose
            finally:
                self.detach_block()
            segment.q = np.array(segment.q)
        return result

    # ------------------------------------------------------------------
    def solve_ik(self, X_WG: RigidTransform, finger_setting: float, q_guess):
        """Joint angles that put the gripper at X_WG, as close as possible to
        q_guess. Returns None if there is no solution."""
        ik = InverseKinematics(self.ik_plant, self.ik_context, with_joint_limits=True)
        q = ik.q()
        world = self.ik_plant.world_frame()
        target = X_WG.translation()
        ik.AddPositionConstraint(self.ik_gripper_frame, [0, 0, 0], world,
                                 target - IK_POSITION_TOLERANCE,
                                 target + IK_POSITION_TOLERANCE)
        ik.AddOrientationConstraint(world, X_WG.rotation(),
                                    self.ik_gripper_frame, RotationMatrix(),
                                    IK_ANGLE_TOLERANCE)
        prog = ik.get_mutable_prog()
        prog.AddBoundingBoxConstraint([-finger_setting, finger_setting],
                                      [-finger_setting, finger_setting], q[7:])
        prog.AddQuadraticErrorCost(np.eye(9), q_guess, q)  # stay close to the last pose
        prog.SetInitialGuess(q, q_guess)
        result = Solve(prog)
        return result.GetSolution(q) if result.is_success() else None

    def attach_block(self, X_BG: RigidTransform):
        """Tell the collision checker the block is in the gripper."""
        p = self.params
        # Shrink the held block by 1 mm per side so it doesn't register as
        # touching the fingers holding it or the floor it's resting on.
        self.checker.AddCollisionShapeToBody(
            "held block", self.gripper_body,
            Box(p.block_length - 0.002, p.block_width - 0.002, p.block_height - 0.002),
            X_BG.inverse())

    def detach_block(self):
        self.checker.RemoveAllAddedCollisionShapes("held block")


# ======================================================================
# Helpers
# ======================================================================

def resample_path(path: np.ndarray) -> np.ndarray:
    """Add poses along an (N, 3) block path so consecutive poses are at most
    CARRY_STEP apart and CARRY_TURN_STEP apart in heading."""
    poses = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        turn = wrap_angle(b[2] - a[2])
        move = np.hypot(*(b[:2] - a[:2]))
        steps = max(1, int(np.ceil(max(move / CARRY_STEP, abs(turn) / CARRY_TURN_STEP))))
        for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
            poses.append(np.array([*(a[:2] + t * (b[:2] - a[:2])), a[2] + t * turn]))
    return np.array(poses)


def gripper_pose(block_pose, block_lift, gripper_raise, X_BG, params) -> RigidTransform:
    """Where the gripper must be (X_WG) to hold the block at `block_pose`
    (x, y, heading) lifted `block_lift` off the floor, with the gripper raised
    a further `gripper_raise` straight up (for approaching from above)."""
    x, y, heading = block_pose
    X_WB = RigidTransform(RotationMatrix.MakeZRotation(heading),
                          [x, y, params.block_height / 2 + block_lift])
    return RigidTransform([0, 0, gripper_raise]) @ X_WB @ X_BG
