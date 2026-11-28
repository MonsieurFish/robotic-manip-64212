"""
Run the baseline policy once, in a full physics simulation built as a Drake
systems diagram, and save a replayable 3D animation.

    ┌──────────────────────┐  desired arm joint angles + speeds
    │ arm trajectory source├────────────────────────────────┐
    └──────────────────────┘                                ▼
    ┌─────────────────────────┐  desired finger positions  ┌──────────────────┐     ┌──────────┐
    │ finger trajectory source├──────────────────────────► │ MultibodyPlant   │────►│ Meshcat  │
    └─────────────────────────┘                            │ + SceneGraph     │     │ (records)│
                                                           │ (arm, gripper,   │     └──────────┘
                                                           │  maze, block)    │
                                                           └──────────────────┘
The plant's joints have built-in PD controllers that track the desired values.

Unlike the planners, the block is NOT glued to the gripper here: it's a real
free body, so it only reaches the goal if the fingers actually hold it.

If the baseline fails in this maze, the animation shows the attempt up to where
it goes wrong (e.g. the block carried as far as it can get, then set down).

Run from this folder, with the venv activated:
    python simulate_baseline.py                 # default maze, random grasp (seed 0)
    python simulate_baseline.py --env-seed 4    # a randomized maze
    python simulate_baseline.py --grasp -0.06   # choose the grasp yourself (m from block center)
    python simulate_baseline.py --env-seed 188  # a maze where no single grasp works
Saves figures/baseline_demo.html (open it in a browser and press play).
"""

import argparse
import os

import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    DiagramBuilder,
    EventStatus,
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    PdControllerGains,
    PiecewisePolynomial,
    Simulator,
    StartMeshcat,
    TrajectorySource,
)

from arm_planner import SUCCESS, MotionSegment
from baseline import BaselinePlanner, random_grasp_baseline
from block_path_planner import path_as_far_as_possible, wrap_angle
from drake_environment import add_environment_to_plant
from environment_params import EnvironmentParams, sample_random_params
from maze_layout import make_two_segment_layout
from robot import add_iiwa_and_gripper

# Motion timing
MAX_JOINT_SPEED = 0.5   # rad/s, for the arm
MIN_STEP_TIME = 0.05    # s, shortest time between two waypoints
FINGER_STEP_TIME = 0.2  # s per waypoint while the fingers open / close
SETTLE_TIME = 1.0       # s to wait at the start and the end

# How hard the fingers squeeze: they are told to close this much further
# than the block's surface, and the PD controller pushes to get there.
SQUEEZE = 0.004         # m

ARM_GAINS = PdControllerGains(p=2000.0, d=200.0)   # N·m/rad, N·m·s/rad
FINGER_GAINS = PdControllerGains(p=2000.0, d=40.0)  # N/m, N·s/m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-seed", type=int, default=None,
                        help="randomized maze with this seed (default: the default maze)")
    parser.add_argument("--policy-seed", type=int, default=0,
                        help="seed for the baseline's random grasp choice")
    parser.add_argument("--grasp", type=float, default=None,
                        help="use this grasp position instead of a random one")
    parser.add_argument("--out", default=os.path.join("figures", "baseline_demo.html"))
    args = parser.parse_args()

    params = EnvironmentParams() if args.env_seed is None else sample_random_params(args.env_seed)
    layout = make_two_segment_layout(params)

    # 1. Plan with the baseline (no regrasp).
    if args.grasp is None:
        plan = random_grasp_baseline(layout, seed=args.policy_seed)
    else:
        plan = BaselinePlanner(layout).evaluate_grasp(args.grasp)
    print(f"Baseline grasp: {plan.grasp_position * 100:+.1f} cm from the block center "
          f"-> planner says: {plan.outcome}")
    segments = motion_to_show(plan, layout)
    if segments is None:
        print("Nothing to show: the arm can't even get to the block with this grasp.")
        return

    # 2. Turn the planned waypoints into timed trajectories.
    times, q = timed_waypoints(segments)
    q_fingers = q[:, 7:].copy()
    holding = holding_mask(segments)
    q_fingers[holding] += [SQUEEZE, -SQUEEZE]  # squeeze while holding
    arm_trajectory = PiecewisePolynomial.FirstOrderHold(times, q[:, :7].T)
    finger_trajectory = PiecewisePolynomial.FirstOrderHold(times, q_fingers.T)

    # 3. Build the systems diagram.
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.001)
    env = add_environment_to_plant(plant, layout)  # includes the free block
    iiwa, wsg = add_iiwa_and_gripper(plant)
    # Give every motor a PD controller. (Loop over all motors: asking for one
    # model's motors returns nothing until the plant is finalized.)
    for index in plant.GetJointActuatorIndices():
        motor = plant.get_mutable_joint_actuator(index)
        motor.set_controller_gains(ARM_GAINS if motor.model_instance() == iiwa else FINGER_GAINS)
    # Turning off gravity on the robot stands in for the gravity compensation
    # a real iiwa controller does. The block still feels gravity.
    plant.set_gravity_enabled(iiwa, False)
    plant.set_gravity_enabled(wsg, False)
    plant.Finalize()

    arm_source = builder.AddSystem(TrajectorySource(arm_trajectory, output_derivative_order=1))
    finger_source = builder.AddSystem(TrajectorySource(finger_trajectory, output_derivative_order=1))
    builder.Connect(arm_source.get_output_port(), plant.get_desired_state_input_port(iiwa))
    builder.Connect(finger_source.get_output_port(), plant.get_desired_state_input_port(wsg))

    meshcat = StartMeshcat()
    MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat,
                                   MeshcatVisualizerParams(publish_period=1 / 30))
    diagram = builder.Build()

    # 4. Simulate, recording the animation and watching for wall contact.
    simulator = Simulator(diagram)
    context = simulator.get_mutable_context()
    plant_context = plant.GetMyMutableContextFromRoot(context)
    plant.SetPositions(plant_context, iiwa, q[0, :7])
    plant.SetPositions(plant_context, wsg, q[0, 7:])
    touches = WallContactMonitor(plant, scene_graph, env.block)
    simulator.set_monitor(touches.check)

    meshcat.StartRecording(frames_per_second=30)
    simulator.AdvanceTo(times[-1] + SETTLE_TIME)
    meshcat.StopRecording()
    meshcat.PublishRecording()

    # 5. Did the block really end up at the goal?
    final = plant.GetFreeBodyPose(plant_context, env.block)
    goal = env.block_goal_pose
    position_error = np.linalg.norm(final.translation()[:2] - goal.translation()[:2])
    heading_error = block_heading_error(final, goal)
    reached = position_error < 0.02 and heading_error < 5.0
    print(f"Simulated {times[-1] + SETTLE_TIME:.1f} s.")
    print(f"  Block ended {position_error * 100:.1f} cm and {heading_error:.1f} deg from the goal "
          f"-> {'REACHED the goal' if reached else 'did NOT reach the goal'}")
    print(f"  Block touched a wall or roof: {'yes, ' + ', '.join(sorted(touches.names)) if touches.names else 'no'}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(meshcat.StaticHtml())
    print(f"Saved the animation to {args.out}")


# ======================================================================
# Helpers
# ======================================================================

def motion_to_show(plan, layout):
    """The arm motion to animate. For a success, the full plan. For a failure,
    the attempt up to where it goes wrong, so you can watch it fail.
    Returns a list of MotionSegments, or None if there is nothing to show."""
    if plan.succeeded:
        return plan.arm_plan.segments

    if plan.arm_plan is not None:
        # The block path was fine but the arm failed partway: replay the
        # waypoints the arm did manage (the robot freezes where it got stuck).
        done = [MotionSegment(s.name, np.array(s.q), s.holding_block)
                for s in plan.arm_plan.segments if len(s.q) > 0]
        print("Showing the attempt up to where the arm fails "
              f"(during '{plan.arm_plan.failed_segment}').")
        return done if len(done) > 1 else None

    # The block itself can't get to the goal with this grasp: carry it as far
    # as it can go, then set it down there.
    planner = BaselinePlanner(layout)
    partial_path = path_as_far_as_possible(planner.grid, plan.grasp_position)
    if partial_path is None:
        return None
    attempt = planner.arm.plan(partial_path, plan.grasp_position)
    if attempt.outcome != SUCCESS:
        return None
    print(f"Showing the attempt: the block gets {plan.progress * 100:.0f}% of the way, "
          "then the robot sets it down where it got stuck.")
    return attempt.segments


def timed_waypoints(segments):
    """Stack every segment's waypoints and give each one a time, moving the
    arm no faster than MAX_JOINT_SPEED."""
    q = np.vstack([segment.q for segment in segments])
    times = [SETTLE_TIME]
    for a, b in zip(q[:-1], q[1:]):
        arm_change = np.max(np.abs(b[:7] - a[:7]))
        fingers_moving = np.max(np.abs(b[7:] - a[7:])) > 1e-6
        step = max(arm_change / MAX_JOINT_SPEED, MIN_STEP_TIME)
        if fingers_moving:
            step = max(step, FINGER_STEP_TIME)
        times.append(times[-1] + step)
    # Hold still at the start, so the block and robot settle first.
    times = np.concatenate([[0.0], times])
    q = np.vstack([q[0], q])
    return np.array(times), q


def holding_mask(segments):
    """True for each waypoint (matching timed_waypoints) where the block is held."""
    mask = np.concatenate([[segment.holding_block] * len(segment.q) for segment in segments])
    return np.concatenate([[False], mask])


def block_heading_error(X_final, X_goal) -> float:
    """Heading difference in degrees, treating the block as the same when
    turned end-for-end."""
    yaw_final = np.arctan2(X_final.rotation().matrix()[1, 0], X_final.rotation().matrix()[0, 0])
    yaw_goal = np.arctan2(X_goal.rotation().matrix()[1, 0], X_goal.rotation().matrix()[0, 0])
    return abs(np.degrees(wrap_angle(2 * (yaw_final - yaw_goal)) / 2))


class WallContactMonitor:
    """Records the names of any walls or roofs the block touches."""

    def __init__(self, plant, scene_graph, block):
        self.plant = plant
        self.inspector = scene_graph.model_inspector()
        self.block_geometries = set(plant.GetCollisionGeometriesForBody(block))
        self.names = set()

    def check(self, root_context):
        contacts = self.plant.get_contact_results_output_port().Eval(
            self.plant.GetMyContextFromRoot(root_context))
        pairs = [(contacts.hydroelastic_contact_info(i).contact_surface().id_M(),
                  contacts.hydroelastic_contact_info(i).contact_surface().id_N())
                 for i in range(contacts.num_hydroelastic_contacts())]
        pairs += [(contacts.point_pair_contact_info(i).point_pair().id_A,
                   contacts.point_pair_contact_info(i).point_pair().id_B)
                  for i in range(contacts.num_point_pair_contacts())]
        for a, b in pairs:
            for mine, other in [(a, b), (b, a)]:
                name = self.inspector.GetName(other)
                if mine in self.block_geometries and ("wall" in name or "roof" in name):
                    self.names.add(name.replace("_collision", ""))
        return EventStatus.Succeeded()


if __name__ == "__main__":
    main()
