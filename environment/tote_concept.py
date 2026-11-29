"""
Concept render of the warehouse version of the task: move a long boxed item
from a divided tote to a floor-level rack lane, sliding it in under a shelf.

Not produced by the regrasp planner (which only slides the block in one
plane; lifting the item out over the tote walls needs the multi-surface
graph). The motion here is scripted: a fixed sequence of hand waypoints,
each solved with the same IK as arm_planner.py and checked for collisions
with the same SceneGraphCollisionChecker setup (held item attached to the
gripper). It shows the two things the planner would have to deal with:
  - the wrist working down inside tall tote walls (the arm-link collisions
    of the tall-walls regime);
  - a regrasp forced by the shelf: the palm can't go under it, so the item
    is pushed in as far as the palm allows, let go, re-gripped at its front
    end, and pushed the rest of the way.

    .venv/bin/python tote_concept.py --out figures/tote_concept.html
"""

import argparse
import os
from dataclasses import replace

import numpy as np
from pydrake.all import (AddMultibodyPlantSceneGraph, Box, DiagramBuilder, InverseKinematics,
                         MeshcatVisualizer, MeshcatVisualizerParams, MultibodyPlant,
                         RigidTransform, RobotDiagramBuilder, RotationMatrix, Rgba,
                         SceneGraphCollisionChecker, Solve, StartMeshcat)

from arm_checker import Q_HOME
from arm_planner import CARRY_LIFT
from drake_environment import add_block, rigid_contact_properties
from environment_params import EnvironmentParams
from robot import (FINGER_ALONG_BLOCK, FINGERTIP_DEPTH, PALM_ALONG_BLOCK, X_BlockGripper,
                   add_iiwa_and_gripper, finger_setting_to_hold, finger_setting_to_release,
                   gripper_height_above_block_center)

# --- The item: the long block of the tall-walls regime ---
ITEM = replace(EnvironmentParams(), block_length=0.60, block_width=0.05, block_height=0.05,
               corridor_width=0.22, wall_height=0.08)   # wall_height: keep the 8 cm-wall grasp

# --- Source tote: two compartments side by side, long axis around the robot ---
TOTE_AZIMUTH, TOTE_RADIUS = np.radians(60), 0.56
TOTE_LENGTH, TOTE_DEPTH = 0.80, 0.50          # around the robot, and toward it
TOTE_WALL, TOTE_HEIGHT = 0.012, 0.25          # tote side walls: taller than the gripper
DIVIDER_HEIGHT = 0.15

# --- Destination rack lane: floor level, shelf over its far end ---
RACK_AZIMUTH, RACK_RADIUS = np.radians(-60), 0.62
LANE_LENGTH, LANE_WIDTH = 1.10, 0.22
LANE_DIVIDER_HEIGHT = 0.15
SHELF_DEPTH, SHELF_HEIGHT, SHELF_THICKNESS = 0.45, 0.12, 0.015   # item (5 cm) fits under
POST_HEIGHT = 0.45

CARRY_HEIGHT = TOTE_HEIGHT + 0.04 + ITEM.block_height / 2   # item center while carried
STEP = 0.01             # m between hand waypoints
JOINT_SPEED = 0.8       # rad/s for playback timing
FPS = 30

COLORS = dict(tote=(0.16, 0.42, 0.72, 1), divider=(0.30, 0.55, 0.82, 1),
              rack=(0.55, 0.57, 0.60, 1), shelf=(0.85, 0.55, 0.15, 1),
              floor=(0.82, 0.82, 0.80, 1), clutter=(0.62, 0.48, 0.32, 1))


# ======================================================================
# The scene
# ======================================================================
def frame_at(azimuth, radius):
    """A point on the circle around the robot, the clockwise tangent there,
    and the direction away from the robot."""
    center = radius * np.array([np.cos(azimuth), np.sin(azimuth)])
    along = np.array([np.sin(azimuth), -np.cos(azimuth)])     # clockwise tangent
    out = np.array([np.cos(azimuth), np.sin(azimuth)])         # away from the robot
    return center, along, out


def box(plant, name, center_xy, along, size, z0, color, collide=True):
    """A box standing on height z0, its x-axis along `along`."""
    yaw = np.arctan2(along[1], along[0])
    X = RigidTransform(RotationMatrix.MakeZRotation(yaw), [*center_xy, z0 + size[2] / 2])
    if collide:
        plant.RegisterCollisionGeometry(plant.world_body(), X, Box(*size), name + "_c",
                                        rigid_contact_properties())
    plant.RegisterVisualGeometry(plant.world_body(), X, Box(*size), name, np.array(color))


def add_scene(plant):
    box(plant, "floor", (0, 0), (1, 0), (2.4, 2.4, 0.02), -0.02, COLORS["floor"])

    # Tote: four walls and a divider down the middle.
    c, along, out = frame_at(TOTE_AZIMUTH, TOTE_RADIUS)
    for side in (-1, 1):
        box(plant, f"tote_side_{side}", c + side * (TOTE_DEPTH - TOTE_WALL) / 2 * out, along,
            (TOTE_LENGTH, TOTE_WALL, TOTE_HEIGHT), 0, COLORS["tote"])
        box(plant, f"tote_end_{side}", c + side * (TOTE_LENGTH - TOTE_WALL) / 2 * along, along,
            (TOTE_WALL, TOTE_DEPTH, TOTE_HEIGHT), 0, COLORS["tote"])
    box(plant, "tote_divider", c, along, (TOTE_LENGTH - 2 * TOTE_WALL, TOTE_WALL, DIVIDER_HEIGHT),
        0, COLORS["divider"])
    # Another item left in the inner compartment.
    inner = c - (TOTE_DEPTH / 4) * out
    box(plant, "tote_other_item", inner, along, (0.50, 0.08, 0.06), 0, COLORS["clutter"])

    # Rack lane: two side dividers, a back panel, a shelf over the far end, posts.
    c, along, out = frame_at(RACK_AZIMUTH, RACK_RADIUS)
    dead_end = c + along * LANE_LENGTH / 2
    for side in (-1, 1):
        box(plant, f"lane_side_{side}", c + side * (LANE_WIDTH + TOTE_WALL) / 2 * out, along,
            (LANE_LENGTH, TOTE_WALL, LANE_DIVIDER_HEIGHT), 0, COLORS["rack"])
        post = dead_end - along * 0.02 + side * (LANE_WIDTH / 2 + TOTE_WALL + 0.02) * out
        box(plant, f"post_{side}", post, along, (0.04, 0.04, POST_HEIGHT), 0, COLORS["rack"])
    box(plant, "lane_back", dead_end + along * TOTE_WALL / 2, along,
        (TOTE_WALL, LANE_WIDTH + 2 * TOTE_WALL, POST_HEIGHT), 0, COLORS["rack"])
    box(plant, "shelf", dead_end - along * SHELF_DEPTH / 2, along,
        (SHELF_DEPTH, LANE_WIDTH + 2 * TOTE_WALL + 0.08, SHELF_THICKNESS), SHELF_HEIGHT,
        COLORS["shelf"])
    return dead_end, along


# ======================================================================
# Arm: IK and collision checks (as in arm_planner.ArmPlanner)
# ======================================================================
class Arm:
    def __init__(self):
        self.ik_plant = MultibodyPlant(time_step=0.0)
        add_iiwa_and_gripper(self.ik_plant)
        self.ik_plant.Finalize()
        self.ik_context = self.ik_plant.CreateDefaultContext()
        self.G = self.ik_plant.GetFrameByName("body")
        builder = RobotDiagramBuilder(time_step=0.0)
        self.dead_end, self.lane_along = add_scene(builder.plant())
        iiwa, wsg = add_iiwa_and_gripper(builder.plant())
        builder.plant().Finalize()
        self.checker = SceneGraphCollisionChecker(
            model=builder.Build(), robot_model_instances=[iiwa, wsg],
            edge_step_size=0.01, env_collision_padding=0.0, self_collision_padding=0.0)
        self.gripper_body = self.checker.plant().GetBodyByName("body", wsg)

    def ik(self, X_WG, fingers, q_guess):
        ik = InverseKinematics(self.ik_plant, self.ik_context, with_joint_limits=True)
        q = ik.q()
        t = X_WG.translation()
        ik.AddPositionConstraint(self.G, [0, 0, 0], self.ik_plant.world_frame(), t - 1e-3, t + 1e-3)
        ik.AddOrientationConstraint(self.ik_plant.world_frame(), X_WG.rotation(), self.G,
                                    RotationMatrix(), 0.01)
        prog = ik.get_mutable_prog()
        prog.AddBoundingBoxConstraint([-fingers, fingers], [-fingers, fingers], q[7:])
        prog.AddQuadraticErrorCost(np.eye(9), q_guess, q)
        prog.SetInitialGuess(q, q_guess)
        result = Solve(prog)
        return result.GetSolution(q) if result.is_success() else None

    def ik_seeded(self, X_WG, fingers, X_BG=None):
        """IK from several starting guesses (joint 1 turned toward the hand,
        different elbow and wrist settings); the first collision-free answer."""
        x, y, _ = X_WG.translation()
        tried = []
        for shoulder, elbow in [(0.0, 0.0), (0.5, 0.6), (-0.4, -0.4), (0.3, 0.9)]:
            for q7 in np.linspace(-2.8, 2.8, 8):
                guess = np.concatenate([Q_HOME, [-fingers, fingers]])
                guess[0], guess[1], guess[3], guess[6] = (np.arctan2(y, x), guess[1] + shoulder,
                                                          guess[3] - elbow, q7)
                q = self.ik(X_WG, fingers, guess)
                if q is None:
                    continue
                if self.collision_free(q, X_BG):
                    return q, None
                tried.append(q)
        return None, (self.hits(tried[0], X_BG) if tried else "no IK")

    def hits(self, q, X_BG=None):
        """Names of robot bodies touching something, for error messages."""
        plant = self.checker.plant()
        if X_BG is not None:
            p = ITEM
            self.checker.AddCollisionShapeToBody(
                "held", self.gripper_body,
                Box(p.block_length - 0.002, p.block_width - 0.002, p.block_height - 0.002),
                X_BG.inverse())
        try:
            c = self.checker.CalcRobotClearance(q, 0.01)
        finally:
            self.checker.RemoveAllAddedCollisionShapes("held")
        return sorted({f"{plant.get_body(i).name()}>{plant.get_body(o).name()}"
                       for i, o, d in zip(c.robot_indices(), c.other_indices(), c.distances())
                       if d < 0})

    def collision_free(self, q, X_BG=None):
        if X_BG is not None:
            p = ITEM
            self.checker.AddCollisionShapeToBody(
                "held", self.gripper_body,
                Box(p.block_length - 0.002, p.block_width - 0.002, p.block_height - 0.002),
                X_BG.inverse())
        try:
            return self.checker.CheckConfigCollisionFree(q)
        finally:
            self.checker.RemoveAllAddedCollisionShapes("held")


# ======================================================================
# The scripted task
# ======================================================================
def item_pose(xy, heading, z=ITEM.block_height / 2):
    return RigidTransform(RotationMatrix.MakeZRotation(heading), [xy[0], xy[1], z])


def heading_at(xy):
    """Item lies around the robot (clockwise tangent), like the ring maze."""
    return np.arctan2(xy[1], xy[0]) - np.pi / 2


def run(out_path):
    arm = Arm()
    # As ArmChecker: open just 3 mm past the item (the approach opening is past the
    # WSG joint limit for a 22 cm lane).
    opened, closed = finger_setting_to_release(ITEM), finger_setting_to_hold(ITEM)
    half_range = ITEM.block_length / 2 - FINGER_ALONG_BLOCK / 2
    frames = []          # (q, item pose X_WB)
    log = []

    tote_c, _, tote_out = frame_at(TOTE_AZIMUTH, TOTE_RADIUS)
    pick_xy = tote_c + (TOTE_DEPTH / 4) * tote_out             # outer compartment
    lane_front = -arm.lane_along                                 # from dead end toward the open end
    s_shelf_edge = SHELF_DEPTH

    def lane_xy(s_center):
        """Item center `s_center` from the lane's dead end."""
        return arm.dead_end + lane_front * s_center

    # Hover: fingertips 3 cm over the tallest thing nearby.
    fingertip_z = ITEM.block_height / 2 + gripper_height_above_block_center(ITEM) - FINGERTIP_DEPTH

    def hover(top):
        return top + 0.03 - fingertip_z

    def hand(X_WB, grasp, flipped, raise_=0.0):
        X_BG = X_BlockGripper(grasp, ITEM, flipped)
        return RigidTransform([0, 0, raise_]) @ X_WB @ X_BG, X_BG

    def solve_path(name, targets, fingers, q, holding_X_BG=None, item=None):
        """targets: list of (X_WG, item X_WB or None for item = `item`)."""
        bad = 0
        for X_WG, X_WB in targets:
            q_new = arm.ik(X_WG, fingers, q)
            if q_new is None:
                raise RuntimeError(f"{name}: no IK solution at {X_WG.translation().round(3)}")
            ok = arm.collision_free(q_new, holding_X_BG)
            if not ok and not bad:
                log.append(f"  first hit in '{name}': {arm.hits(q_new, holding_X_BG)}")
            bad += not ok
            q = q_new
            frames.append((q, X_WB if X_WB is not None else item))
        log.append(f"{name}: {len(targets)} waypoints, {bad} in collision")
        return q

    def line(a, b):
        n = max(2, int(np.ceil(np.linalg.norm(a - b) / STEP)) + 1)
        return [a + s * (b - a) for s in np.linspace(0, 1, n)]

    q = np.concatenate([Q_HOME, [-opened, opened]])
    frames.append((q, item_pose(pick_xy, heading_at(pick_xy))))
    X_item = item_pose(pick_xy, heading_at(pick_xy))

    # Choose the wrist orientation that works at the pick (checked at the
    # grasp itself, the tightest pose), then the pose above it from there.
    for flipped in (False, True):
        X_grasp, X_BG = hand(X_item, 0.0, flipped)
        q_grasp, why = arm.ik_seeded(X_grasp, closed, X_BG)
        log.append(f"grasp in the tote, wrist {'flipped' if flipped else 'normal'}: "
                   f"{'ok' if q_grasp is not None else why}")
        if q_grasp is not None:
            break
    else:
        print("\n".join(log))
        raise RuntimeError("no collision-free grasp in the tote")
    up = [(hand(X_item, 0.0, flipped, r)[0], None)
          for r in np.linspace(0, hover(TOTE_HEIGHT), int(hover(TOTE_HEIGHT) / STEP) + 1)]
    q_top = q_grasp.copy()
    q_top[7:] = [-opened, opened]
    for i, (X_WG, _) in enumerate(up):
        q_prev, q_top = q_top, arm.ik(X_WG, opened, q_top)
        if q_top is None:
            raise RuntimeError(f"no IK rising out of the tote, step {i}/{len(up)}, "
                               f"hand at {X_WG.translation().round(3)}, from q {q_prev.round(2)}")
    # 1. Home -> above the item (joint-space move).
    ok = arm.checker.CheckEdgeCollisionFree(q, q_top)
    log.append(f"home -> above the tote: joint move, {'clear' if ok else 'IN COLLISION'}")
    for s in np.linspace(0, 1, 12)[1:]:
        frames.append((q + s * (q_top - q), X_item))
    q = q_top

    # 2. Down into the tote, close the fingers.
    down = [(hand(X_item, 0.0, flipped, r)[0], None)
            for r in np.linspace(hover(TOTE_HEIGHT), 0.0, int(hover(TOTE_HEIGHT) / STEP) + 1)[1:]]
    q = solve_path("down into the tote", down, opened, q, item=X_item)
    q = solve_path("close the fingers", [(hand(X_item, 0.0, flipped)[0], None)], closed, q, X_BG,
                   item=X_item)

    # 3. Lift out over the tote walls.
    lift = []
    for z in np.linspace(ITEM.block_height / 2, CARRY_HEIGHT, 30)[1:]:
        X_WB = item_pose(pick_xy, heading_at(pick_xy), z)
        lift.append((hand(X_WB, 0.0, flipped)[0], X_WB))
    q = solve_path("lift out of the tote", lift, closed, q, X_BG)

    # 4. Carry around the robot to above the rack lane's open part.
    s_first = s_shelf_edge + ITEM.block_length / 2 + 0.03        # item fully clear of the shelf
    place_xy = lane_xy(s_first)
    lane_heading = np.arctan2(arm.lane_along[1], arm.lane_along[0])
    h0 = heading_at(pick_xy)
    h1 = h0 + (lane_heading - h0 + np.pi) % (2 * np.pi) - np.pi
    a0, a1 = np.arctan2(pick_xy[1], pick_xy[0]), np.arctan2(place_xy[1], place_xy[0])
    r0, r1 = np.hypot(*pick_xy), np.hypot(*place_xy)
    n = int(abs(a1 - a0) * max(r0, r1) / STEP)
    carry = []
    for s in np.linspace(0, 1, n)[1:]:
        a, r = a0 + s * (a1 - a0), r0 + s * (r1 - r0)
        xy = r * np.array([np.cos(a), np.sin(a)])
        X_WB = item_pose(xy, h0 + s * (h1 - h0), CARRY_HEIGHT)
        carry.append((hand(X_WB, 0.0, flipped)[0], X_WB))
    q = solve_path("carry to the rack", carry, closed, q, X_BG)

    # 5. Lower into the lane (item along the lane, pointing at the dead end).
    lower = []
    slide_z = ITEM.block_height / 2 + CARRY_LIFT     # slid just off the lane floor, as in a carry
    for z in np.linspace(CARRY_HEIGHT, slide_z, 30)[1:]:
        X_WB = item_pose(place_xy, lane_heading, z)
        lower.append((hand(X_WB, 0.0, flipped)[0], X_WB))
    q = solve_path("lower into the lane", lower, closed, q, X_BG)

    # 6. Push in until the palm reaches the shelf edge.
    palm_stop = s_shelf_edge + PALM_ALONG_BLOCK / 2 + 0.02       # palm 2 cm short of the shelf
    push1 = []
    for s in np.linspace(s_first, palm_stop, int((s_first - palm_stop) / STEP) + 1)[1:]:
        X_WB = item_pose(lane_xy(s), lane_heading, slide_z)
        push1.append((hand(X_WB, 0.0, flipped)[0], X_WB))
    q = solve_path("push in, first grasp (palm reaches the shelf)", push1, closed, q, X_BG)
    rest_z = ITEM.block_height / 2 + 0.001   # 1 mm up: inside the IK's position tolerance
    X_item = item_pose(lane_xy(palm_stop), lane_heading, rest_z)
    q = solve_path("set down", [(hand(X_item, 0.0, flipped)[0], X_item)], closed, q, X_BG)
    under1 = SHELF_DEPTH - (palm_stop - ITEM.block_length / 2)

    # 7. Regrasp: open, rise above the lane dividers, slide back along the
    #    item to its front end, come down, close.
    q = solve_path("open the fingers", [(hand(X_item, 0.0, flipped)[0], None)], opened, q,
                   item=X_item)
    h = hover(LANE_DIVIDER_HEIGHT)
    up = [(hand(X_item, 0.0, flipped, r)[0], None) for r in np.linspace(0, h, int(h / STEP) + 1)[1:]]
    q = solve_path("rise", up, opened, q, item=X_item)
    regrasp = -half_range        # front end (the item's +x points at the dead end)
    across = [(hand(X_item, g, flipped, h)[0], None)
              for g in np.linspace(0.0, regrasp, int(half_range / STEP) + 1)[1:]]
    q = solve_path("move to the item's front end", across, opened, q, item=X_item)
    down = [(hand(X_item, regrasp, flipped, r)[0], None)
            for r in np.linspace(h, 0, int(h / STEP) + 1)[1:]]
    q = solve_path("come down", down, opened, q, item=X_item)
    X_BG = X_BlockGripper(regrasp, ITEM, flipped)
    q = solve_path("close the fingers", [(hand(X_item, regrasp, flipped)[0], None)], closed, q,
                   X_BG, item=X_item)

    # 8. Push the rest of the way in.
    s_final = ITEM.block_gap_to_dead_end + ITEM.block_length / 2
    push2 = []
    for s in np.linspace(palm_stop, s_final, int((palm_stop - s_final) / STEP) + 1)[1:]:
        X_WB = item_pose(lane_xy(s), lane_heading, slide_z)
        push2.append((hand(X_WB, regrasp, flipped)[0], X_WB))
    lift = item_pose(lane_xy(palm_stop), lane_heading, slide_z)
    q = solve_path("lift off the lane floor", [(hand(lift, regrasp, flipped)[0], lift)], closed, q, X_BG)
    q = solve_path("push in, second grasp", push2, closed, q, X_BG)
    X_item = item_pose(lane_xy(s_final), lane_heading, rest_z)
    q = solve_path("set down", [(hand(X_item, regrasp, flipped)[0], X_item)], closed, q, X_BG)
    under2 = SHELF_DEPTH - (s_final - ITEM.block_length / 2)

    # 9. Let go, rise, go home.
    q = solve_path("let go", [(hand(X_item, regrasp, flipped)[0], None)], opened, q, item=X_item)
    up = [(hand(X_item, regrasp, flipped, r)[0], None) for r in np.linspace(0, h, int(h / STEP) + 1)[1:]]
    q = solve_path("rise", up, opened, q, item=X_item)
    q_home = np.concatenate([Q_HOME, [-opened, opened]])
    ok = arm.checker.CheckEdgeCollisionFree(q, q_home)
    log.append(f"back home: joint move, {'clear' if ok else 'IN COLLISION'}")
    for s in np.linspace(0, 1, 12)[1:]:
        frames.append((q + s * (q_home - q), X_item))

    log.append(f"item under the shelf: {under1:.2f} m after the first push, {under2:.2f} m at the end")
    seconds = animate(frames, out_path)
    print("\n".join(log))
    print(f"Saved {out_path} ({len(frames)} frames, {seconds:.0f} s)")


def animate(frames, out_path):
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    add_scene(plant)
    item = add_block(plant, ITEM.block_length, ITEM.block_width, ITEM.block_height,
                     ITEM.block_mass, frames[0][1])
    iiwa, wsg = add_iiwa_and_gripper(plant)
    plant.Finalize()
    meshcat = StartMeshcat()
    MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat,
                                   MeshcatVisualizerParams(publish_period=1 / FPS))
    diagram = builder.Build()
    context = diagram.CreateDefaultContext()
    pctx = plant.GetMyMutableContextFromRoot(context)
    meshcat.StartRecording(frames_per_second=FPS, set_visualizations_while_recording=False)
    t = 0.0
    for (q0, X0), (q1, X1) in zip(frames[:-1], frames[1:]):
        steps = max(1, int(np.ceil(np.max(np.abs(q1[:7] - q0[:7])) / JOINT_SPEED * FPS)))
        for s in np.linspace(0, 1, steps + 1)[1:]:
            q = q0 + s * (q1 - q0)
            plant.SetPositions(pctx, iiwa, q[:7])
            plant.SetPositions(pctx, wsg, q[7:])
            plant.SetFreeBodyPose(pctx, item, X1)
            context.SetTime(t)
            diagram.ForcedPublish(context)
            t += 1 / FPS
    meshcat.StopRecording()
    meshcat.PublishRecording()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(meshcat.StaticHtml())
    return t


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join("figures", "tote_concept.html"))
    run(parser.parse_args().out)
