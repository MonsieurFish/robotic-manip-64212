"""
Ring mazes: corridors that wrap around the robot base, like Hailey's
`ring_noflip` maze from the Nov 26 progress report.

Seen from above, with the robot base R at the origin:

                 bay ======= bay
                //               \\
              //                   \\
   start pocket         R          bay      (the open side, -x, is on the left)
   (roofed)                         ||
                                    ||
   goal pocket                     bay
   (roofed)   \\                  //
                bay ========== bay

The block starts in a roofed dead end ("pocket"), travels the long way around
the base through straight corridors joined by square bays, and ends in a
roofed pocket on the other side of the open (-x) side.

Optional "gates" are short roofs over the middle of a corridor. The block
slides under a gate, but the gripper's palm (which hovers at roof height)
cannot, so every gate forces a regrasp: the robot sets the block down with
part of it under the gate and picks it up again on the far side. Gates are
how the "Thread" setting from the plan is added to the ring.

The ring's `radius` is the knob for how often the arm can't reach: our
single-grasp baseline found that the iiwa can't reach straight down closer
than about 0.40 m to its base, and very far poses fail too.

Like maze_layout.py, nothing here uses Drake. It returns the same MazeLayout,
so drake_environment.py and block_path_planner.py work on it unchanged.
"""

from dataclasses import dataclass, field

import numpy as np

from environment_params import EnvironmentParams
from maze_layout import (MazeLayout, Rect, make_walls_around, make_walls_with_heights,
                         merge_open_areas, unit_vector)


@dataclass
class RingParams:
    # Shared physical numbers (block size, corridor width, wall and roof
    # heights) come from the original environment parameters.
    env: EnvironmentParams = field(default_factory=EnvironmentParams)

    # Distance from the robot base to the corners of the ring (bay centers
    # and pocket dead ends), in meters.
    radius: float = 0.60
    # Extra per-corner change to the radius, one number per corner
    # (num_bays + 2 corners: start dead end, bays, goal dead end). None = 0.
    corner_radius_offsets: tuple | None = None

    # Where the start and goal dead ends are, as angles around the base
    # (degrees, counter-clockwise from +x). The block travels from start to
    # goal the long way round, through azimuth 0 (the +x side).
    start_azimuth_deg: float = 140.0
    goal_azimuth_deg: float = -140.0

    # Number of square bays between the start and goal corridors, and their
    # side lengths (one per bay).
    num_bays: int = 4
    bay_sizes: tuple = (0.26, 0.26, 0.26, 0.26)

    # Roofs over the start and goal pockets, measured from the dead end
    # (same meaning as in EnvironmentParams).
    start_roof_length: float = 0.12
    goal_roof_length: float = 0.12

    # Gates: (corridor number, gate length in meters). Corridor 0 is the start
    # pocket's corridor; gates go only on corridors 1 .. num_bays - 1 (the
    # ones between two bays).
    gates: tuple = ()

    # Stretch the start and goal corridors (moving their dead ends outward
    # along the corridor) until the block, lying against the dead end, ends
    # POCKET_MARGIN short of the first bay's edge. Off by default, so the
    # original experiment's mazes are unchanged.
    pocket_fits_block: bool = False

    # Open areas ("corridor_3", "bay_1", ...) whose walls are `tall_wall_height`
    # instead of env.wall_height. Empty: every wall is env.wall_height, built
    # exactly as before.
    tall_areas: tuple = ()
    tall_wall_height: float = 0.25

    def corner_azimuths(self) -> np.ndarray:
        """Angles (radians) of the num_bays + 2 corners, from start to goal."""
        start = np.radians(self.start_azimuth_deg)
        goal = np.radians(self.goal_azimuth_deg)
        if goal > start:
            goal -= 2 * np.pi  # go clockwise from start to goal
        return np.linspace(start, goal, self.num_bays + 2)

    def corner_points(self) -> np.ndarray:
        """(num_bays + 2, 2) array: start dead end, bay centers, goal dead end."""
        offsets = (np.zeros(self.num_bays + 2) if self.corner_radius_offsets is None
                   else np.asarray(self.corner_radius_offsets))
        corners = np.array([(self.radius + dr) * unit_vector(a)
                            for a, dr in zip(self.corner_azimuths(), offsets)])
        if self.pocket_fits_block:
            p = self.env
            for end, bay_corner, bay in [(0, 1, 0), (-1, -2, -1)]:
                need = (p.block_gap_to_dead_end + p.block_length
                        + self.bay_sizes[bay] / 2 + POCKET_MARGIN)
                out = corners[end] - corners[bay_corner]
                if np.linalg.norm(out) < need:
                    corners[end] = corners[bay_corner] + out / np.linalg.norm(out) * need
        return corners


def make_ring_layout(ring: RingParams) -> MazeLayout:
    """Build the floor plan for one ring maze."""
    p = ring.env
    corners = ring.corner_points()
    num_corridors = ring.num_bays + 1
    if len(ring.bay_sizes) != ring.num_bays:
        raise ValueError("bay_sizes needs one size per bay")

    # --- Open areas: one corridor between each pair of consecutive corners,
    #     and a square bay at every corner except the two dead ends ---
    open_areas = {}
    corridor_heading = {}
    for c in range(num_corridors):
        a, b = corners[c], corners[c + 1]
        heading = np.arctan2(*(b - a)[::-1])
        corridor_heading[str(c)] = heading
        open_areas[f"corridor_{c}"] = Rect(center=(a + b) / 2,
                                           length=np.linalg.norm(b - a),
                                           width=p.corridor_width,
                                           yaw=heading)
    for k in range(ring.num_bays):
        # Turn the square so it bisects the corner between its two corridors.
        incoming = corridor_heading[str(k)]
        outgoing = corridor_heading[str(k + 1)]
        bisector = incoming + wrap(outgoing - incoming) / 2
        open_areas[f"bay_{k}"] = Rect(center=corners[k + 1],
                                      length=ring.bay_sizes[k],
                                      width=ring.bay_sizes[k],
                                      yaw=bisector)

    open_space = merge_open_areas(open_areas.values())
    if len(open_space.interiors) > 0:
        raise ValueError("The corridors overlap each other (the ring closed on itself).")
    if ring.tall_areas:
        unknown = set(ring.tall_areas) - set(open_areas)
        if unknown:
            raise ValueError(f"tall_areas names no open area: {sorted(unknown)}")
        bays_first = sorted(open_areas, key=lambda n: (not n.startswith("bay"), n))
        walls, wall_heights = make_walls_with_heights(
            open_space, p.wall_thickness, open_areas,
            {n: ring.tall_wall_height for n in ring.tall_areas}, p.wall_height, bays_first)
    else:
        walls, wall_heights = make_walls_around(open_space, p.wall_thickness), None

    # --- Block start and goal: lying lengthwise in each dead end ---
    block_start = block_at_dead_end(corners[0], corners[1], p)
    block_goal = block_at_dead_end(corners[-1], corners[-2], p)
    for label, block in [("start", block_start), ("goal", block_goal)]:
        if not open_space.contains(block.as_polygon()):
            raise ValueError(f"The block's {label} position overlaps a wall.")

    # --- Roofs: over the two pockets, plus any gates ---
    roofs = {}
    if ring.start_roof_length > 0:
        roofs["start_roof"] = roof_at_dead_end(corners[0], corners[1],
                                               ring.start_roof_length, p)
    if ring.goal_roof_length > 0:
        roofs["goal_roof"] = roof_at_dead_end(corners[-1], corners[-2],
                                              ring.goal_roof_length, p)
    for number, (corridor, gate_length) in enumerate(ring.gates):
        if not 1 <= corridor <= ring.num_bays - 1:
            raise ValueError("Gates go only on corridors between two bays.")
        a, b = corners[corridor], corners[corridor + 1]
        heading = corridor_heading[str(corridor)]
        roofs[f"gate_{number}"] = Rect(center=(a + b) / 2,
                                       length=gate_length,
                                       width=p.corridor_width + 2 * p.wall_thickness,
                                       yaw=heading)

    return MazeLayout(
        params=p,
        open_areas=open_areas,
        walls=walls,
        roofs=roofs,
        open_space=open_space,
        corridor_heading=corridor_heading,
        block_start=block_start,
        block_goal=block_goal,
        route_points=[block_start.center, *corners[1:-1], block_goal.center],
        wall_heights=wall_heights,
    )


def block_at_dead_end(dead_end, next_corner, p: EnvironmentParams) -> Rect:
    """The block lying lengthwise against a corridor's dead end."""
    inward = (next_corner - dead_end) / np.linalg.norm(next_corner - dead_end)
    distance = p.block_gap_to_dead_end + p.block_length / 2
    return Rect(center=dead_end + inward * distance,
                length=p.block_length,
                width=p.block_width,
                yaw=np.arctan2(-inward[1], -inward[0]))  # pointing into the dead end


def roof_at_dead_end(dead_end, next_corner, covered_length, p: EnvironmentParams) -> Rect:
    """A roof covering the last `covered_length` of a corridor, resting on the
    side walls and also covering the dead-end wall (as in maze_layout.py)."""
    inward = (next_corner - dead_end) / np.linalg.norm(next_corner - dead_end)
    length = covered_length + p.wall_thickness
    center = dead_end + inward * (covered_length - p.wall_thickness) / 2
    return Rect(center=center,
                length=length,
                width=p.corridor_width + 2 * p.wall_thickness,
                yaw=np.arctan2(inward[1], inward[0]))


def wrap(angle):
    """Wrap to (-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


# ======================================================================
# Randomized rings for the experiment
# ======================================================================
RADIUS_RANGE = (0.45, 0.80)          # m; the "how often can't the arm reach" knob
RADIUS_JITTER = 0.04                 # m; per-corner change to the radius
NUM_BAYS_CHOICES = (3, 4, 5)
END_AZIMUTH_RANGE = (125.0, 150.0)   # degrees; start at +this, goal at -this
BAY_SIZE_RANGE = (0.22, 0.32)        # m
GATE_COUNT_CHOICES = (0, 1, 2)
GATE_LENGTH_RANGE = (0.04, 0.10)     # m

# For blocks long compared with the ring (see sample_scaled_ring_params).
POCKET_MARGIN = 0.03                 # m between the block's end and the first bay
# Calibrated for a 60 cm block in 22 cm corridors (probe_bay_tightness.py):
# with 2-3 bays the turns are too sharp (about 70-90 degrees) for the block to
# get round at all; with 4-5 bays a corner forces a regrasp when its bay is
# below about 0.5 block lengths, so drawing each bay from this range mixes
# corners that do and don't.
BAY_TIGHTNESS_RANGE = (0.40, 0.55)   # bay side / block length; lower = tighter turn
MIN_CORRIDOR_PER_BLOCK = 0.6         # bay center to bay center >= this * block length
SCALED_NUM_BAYS_CHOICES = (4, 5)


def sample_ring_params(seed, radius=None) -> RingParams:
    """A random ring maze. Pass `radius` to fix the ring's size."""
    rng = np.random.default_rng(seed)
    ring = RingParams()
    ring.radius = rng.uniform(*RADIUS_RANGE) if radius is None else radius
    ring.num_bays = int(rng.choice(NUM_BAYS_CHOICES))
    ring.corner_radius_offsets = tuple(rng.uniform(-RADIUS_JITTER, RADIUS_JITTER,
                                                   ring.num_bays + 2))
    ring.start_azimuth_deg = rng.uniform(*END_AZIMUTH_RANGE)
    ring.goal_azimuth_deg = -rng.uniform(*END_AZIMUTH_RANGE)
    ring.bay_sizes = tuple(rng.uniform(*BAY_SIZE_RANGE, ring.num_bays))
    max_roof = ring.env.max_roof_length()
    ring.start_roof_length = rng.uniform(0.0, max_roof)
    ring.goal_roof_length = rng.uniform(0.0, max_roof)

    num_gates = min(int(rng.choice(GATE_COUNT_CHOICES)), ring.num_bays - 1)
    corridors = rng.choice(np.arange(1, ring.num_bays), size=num_gates, replace=False)
    ring.gates = tuple((int(c), float(rng.uniform(*GATE_LENGTH_RANGE)))
                       for c in sorted(corridors))
    return ring


def sample_scaled_ring_params(seed, env: EnvironmentParams, radius=None,
                              tightness_range=BAY_TIGHTNESS_RANGE,
                              min_corridor_per_block=MIN_CORRIDOR_PER_BLOCK,
                              tall_fraction=0.0, tall_wall_height=0.25) -> RingParams:
    """A random ring maze sized to the block in `env`, for blocks too long
    for sample_ring_params' fixed sizes:
      - each bay's side is block_length * a tightness drawn from
        `tightness_range` (how hard that corner is to turn; lower = tighter,
        so some corners force a regrasp and others don't);
      - only as many bays as leave every corridor between two bays at least
        `min_corridor_per_block` block lengths long (bay center to bay center);
      - the start and goal corridors are stretched so the block fits its pocket;
      - each corridor and bay independently gets tall walls
        (`tall_wall_height`) with probability `tall_fraction`; the rest keep
        env.wall_height.
    No gates or roofs (add them with dataclasses.replace)."""
    rng = np.random.default_rng(seed)
    ring = RingParams(env=env, pocket_fits_block=True, gates=(),
                      start_roof_length=0.0, goal_roof_length=0.0)
    ring.radius = rng.uniform(*RADIUS_RANGE) if radius is None else radius
    ring.start_azimuth_deg = rng.uniform(*END_AZIMUTH_RANGE)
    ring.goal_azimuth_deg = -rng.uniform(*END_AZIMUTH_RANGE)
    sweep = np.radians(ring.start_azimuth_deg - ring.goal_azimuth_deg)

    def shortest_corridor(num_bays):
        # Corridors between bays span sweep / (num_bays + 1) of the ring;
        # allow for the radius jitter shrinking the chord.
        step = sweep / (num_bays + 1)
        return 2 * (ring.radius - RADIUS_JITTER) * np.sin(step / 2)
    choices = [n for n in SCALED_NUM_BAYS_CHOICES
               if shortest_corridor(n) >= min_corridor_per_block * env.block_length]
    if not choices:
        raise ValueError("The ring is too small for corridors a block length long.")
    ring.num_bays = int(rng.choice(choices))
    ring.corner_radius_offsets = tuple(rng.uniform(-RADIUS_JITTER, RADIUS_JITTER,
                                                   ring.num_bays + 2))
    tightness = rng.uniform(*tightness_range, ring.num_bays)
    ring.bay_sizes = tuple(np.maximum(tightness * env.block_length,
                                      env.corridor_width + 0.02))
    # Drawn last, from its own stream, so the maze shape for a seed is the
    # same at every tall_fraction (only which walls are tall changes).
    areas = ([f"corridor_{c}" for c in range(ring.num_bays + 1)]
             + [f"bay_{k}" for k in range(ring.num_bays)])
    draws = np.random.default_rng([seed, 1]).random(len(areas))
    ring.tall_areas = tuple(a for a, d in zip(areas, draws) if d < tall_fraction)
    ring.tall_wall_height = tall_wall_height
    return ring
