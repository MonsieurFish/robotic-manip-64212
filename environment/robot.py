"""
The robot: a KUKA iiwa 7 arm with a Schunk WSG 50 parallel-jaw gripper,
plus the math for where the gripper must be to hold the block.

Frame names follow Drake's convention (X_AB = pose of frame B measured in frame A):
  W : world. The arm's base sits at the origin, +z is up, the floor top is z = 0.
  B : block. Origin at the block's center, +x along its length, +z up.
  G : gripper ("body" frame of the WSG). +y points out through the fingers,
      +x is the direction the fingers open, +z is the third axis.

A grasp is a top-down pinch across the block's width. It is described by one
number, `grasp_position`: where the gripper sits along the block, measured
from the block's center (meters, along the block's +x axis). For example
-0.15 is the block's back end and +0.15 is its front end.
"""

import numpy as np
from pydrake.all import (
    MultibodyPlant,
    Parser,
    RigidTransform,
    RollPitchYaw,
    RotationMatrix,
)

from environment_params import EnvironmentParams

IIWA_URL = "package://drake_models/iiwa_description/sdf/iiwa7_with_box_collision.sdf"
WSG_URL = "package://drake_models/wsg_50_description/sdf/schunk_wsg_50_with_tip.sdf"

# Where the gripper is bolted onto the arm's last link. This is the same mount
# used in the course examples and in scene/scene.py.
X_LINK7_GRIPPER = RigidTransform(RollPitchYaw(np.radians([90, 0, 90])), [0, 0, 0.09])

# A comfortable starting pose for the arm, with the gripper pointing down.
Q_HOME = np.array([0.0, 0.3, 0.0, -1.6, 0.0, 1.2, 0.0])

# ----------------------------------------------------------------------
# Gripper measurements, taken from the WSG collision geometry, in frame G
# ----------------------------------------------------------------------
PALM_HALF_HEIGHT = 0.0363    # the palm box spans y = -0.0363 ... +0.0363
PALM_ACROSS = 0.146          # palm size along x (across the block)
PALM_ALONG_BLOCK = 0.05      # palm size along z (along the block)

FINGER_ALONG_BLOCK = 0.02    # each finger is 2 cm wide along the block
FINGERTIP_DEPTH = 0.119      # the fingertips reach y = 0.119 below the gripper origin

# Each finger joint position d (left = -d, right = +d) puts:
#   the small fingertip pads (which touch the block) at |x| = d + 0.0025
#   the outside face of the finger at                  |x| = d + 0.0175
FINGER_PAD_OFFSET = 0.0025
FINGER_OUTER_OFFSET = 0.0175

# ----------------------------------------------------------------------
# How we hold the block
# ----------------------------------------------------------------------
# The palm is wider than the corridor, so it hovers just above the walls
# while the fingers reach down beside the block. It must stay below the roof
# top, so a roof always blocks it (see block_path_planner.py).
PALM_CLEARANCE_ABOVE_WALLS = 0.005

# How far the block is lifted off the floor while being carried. (The task
# rules allow up to `max_block_lift`; we only need to stop it dragging.)
CARRY_LIFT = 0.003

# Wall clearance kept by the fingers while they open to approach the block.
APPROACH_WALL_CLEARANCE = 0.003


def add_iiwa_and_gripper(plant: MultibodyPlant):
    """Add the arm (base welded at the world origin) and the gripper.
    Returns (iiwa_model_instance, wsg_model_instance)."""
    parser = Parser(plant)
    iiwa = parser.AddModelsFromUrl(IIWA_URL)[0]
    wsg = parser.AddModelsFromUrl(WSG_URL)[0]
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("iiwa_link_0", iiwa))
    plant.WeldFrames(plant.GetFrameByName("iiwa_link_7", iiwa),
                     plant.GetFrameByName("body", wsg),
                     X_LINK7_GRIPPER)
    return iiwa, wsg


def finger_setting_to_hold(params: EnvironmentParams) -> float:
    """Finger joint position d at which the fingertip pads just touch the block."""
    return params.block_width / 2 - FINGER_PAD_OFFSET


def finger_setting_to_approach(params: EnvironmentParams) -> float:
    """Widest finger opening that still keeps the fingers clear of the corridor
    walls, used while lowering onto the block and when letting go."""
    room = params.corridor_width / 2 - APPROACH_WALL_CLEARANCE
    return room - FINGER_OUTER_OFFSET


RELEASE_PAD_CLEARANCE = 0.003  # m between each fingertip pad and the block when letting go


def finger_setting_to_release(params: EnvironmentParams) -> float:
    """Finger opening used to let go of the block, and to come down around it
    again, during a regrasp: each pad just RELEASE_PAD_CLEARANCE clear of the
    block. Narrower than finger_setting_to_approach (as wide as the corridor
    allows): inside a 10 cm corridor only this narrower opening leaves room
    for the fingers when the block isn't exactly centered."""
    return finger_setting_to_hold(params) + RELEASE_PAD_CLEARANCE


def gripper_height_above_block_center(params: EnvironmentParams) -> float:
    """Vertical distance from the block's center up to the gripper origin, chosen
    so the palm's bottom face hovers just above the wall tops while the block
    rests on the floor."""
    palm_bottom = params.wall_height + PALM_CLEARANCE_ABOVE_WALLS
    gripper_origin = palm_bottom + PALM_HALF_HEIGHT
    return gripper_origin - params.block_height / 2


def X_BlockGripper(grasp_position: float, params: EnvironmentParams,
                   flipped: bool = False) -> RigidTransform:
    """Pose of the gripper in the block frame for a top-down pinch at
    `grasp_position` along the block.

    The gripper's fingers point straight down, opening across the block's width.
    `flipped=True` is the same grasp with the wrist turned 180 degrees (the
    gripper is symmetric, so both hold the block identically; it only changes
    which way the arm's last joint has to turn).
    """
    # Columns are the gripper's x, y, z axes written in the block frame:
    #   x_G = -y_B (fingers open across the block)
    #   y_G = -z_B (fingers point down)
    #   z_G = +x_B (along the block)
    R_BG = RotationMatrix(np.array([[0.0, 0.0, 1.0],
                                    [-1.0, 0.0, 0.0],
                                    [0.0, -1.0, 0.0]]))
    if flipped:
        R_BG = R_BG @ RotationMatrix.MakeYRotation(np.pi)
    height = gripper_height_above_block_center(params)
    return RigidTransform(R_BG, [grasp_position, 0.0, height])


def grasp_positions_to_try(params: EnvironmentParams, spacing: float = 0.01) -> np.ndarray:
    """Every grasp position along the block, `spacing` apart, keeping the
    fingers fully on the block."""
    half_range = params.block_length / 2 - FINGER_ALONG_BLOCK / 2
    count = int(round(2 * half_range / spacing)) + 1
    return np.linspace(-half_range, half_range, count)
