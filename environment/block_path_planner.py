"""
Plans how to slide the held block through the maze, seen from above.

While the robot carries the block, the block stays flat and just above the
floor, so its pose is three numbers: x, y and heading. We cut that 3D space
into a grid of small cells ("configurations") and mark each cell as FREE if,
with the block at that pose and the gripper holding it at `grasp_position`:
  - the block and both fingers lie inside the open area (they are below the
    wall tops, so they must stay out of the walls), and
  - the palm is not under a roof (the palm hovers just above the walls, at
    roof height, so a roof is in its way).
A path exists if the start cell and a goal cell are connected through free
cells. A breadth-first search then finds the shortest such path.

Speed trick: for each heading, the free cells are found all at once by
sliding a pixel picture of the footprint (block, fingers or palm) over a
pixel picture of the floor ("erosion"), which scipy does quickly with FFTs.
The block's footprint doesn't depend on the grasp; the fingers and palm just
shift along the block, so we compute their pictures once and shift them for
each grasp.

The arm itself is checked later, in 3D, by arm_planner.py.
"""

from dataclasses import dataclass

import numpy as np
import shapely
from scipy import ndimage, signal
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order

from maze_layout import MazeLayout
from robot import (FINGER_ALONG_BLOCK, FINGER_OUTER_OFFSET, PALM_ACROSS,
                   PALM_ALONG_BLOCK, finger_setting_to_hold)

# Outcomes of the block-path stage
SUCCESS = "success"
COVERED_AT_START = "covered at start"  # palm would be under the start roof
COVERED_AT_GOAL = "covered at goal"    # could get there, but palm would be under the goal roof
STUCK = "stuck in the maze"            # block + gripper can't get through the corridors


@dataclass
class PlannerSettings:
    cell_size: float = 0.005          # meters per grid cell (x and y)
    heading_step_deg: float = 2.5     # degrees per grid cell (heading)
    # Extra clearance kept around the block, fingers and palm, on top of the
    # half-cell needed to make the pixel pictures conservative.
    safety_margin: float = 0.003


@dataclass
class BlockPathResult:
    grasp_position: float
    outcome: str
    # How far through the maze the block can get, from 0 (start) to 1 (goal),
    # measured along the line start -> bay center -> goal.
    progress: float
    # The furthest pose the block can reach (x, y, heading). For a success
    # this is the goal.
    furthest_pose: np.ndarray
    # The planned path as an (N, 3) array of (x, y, heading) poses, or None.
    path: np.ndarray | None = None


# ======================================================================
# Per-environment precomputation
# ======================================================================

class ConfigurationGrid:
    """Everything about the (x, y, heading) grid that doesn't depend on the grasp.

    Arrays indexed [heading_index, row, col] have rows along y and columns along x.
    """

    def __init__(self, layout: MazeLayout, settings: PlannerSettings = PlannerSettings()):
        self.layout = layout
        self.settings = settings
        p = layout.params
        cell = settings.cell_size

        # --- The grid: covers the open area plus enough border for the footprints ---
        border = np.hypot(p.block_length, p.block_width) / 2 + 0.02
        min_x, min_y, max_x, max_y = layout.open_space.bounds
        self.x_values = np.arange(min_x - border, max_x + border, cell)
        self.y_values = np.arange(min_y - border, max_y + border, cell)
        self.headings = np.radians(np.arange(0.0, 360.0, settings.heading_step_deg))
        xx, yy = np.meshgrid(self.x_values, self.y_values)

        # --- Pixel pictures of the floor ---
        self.open_floor = shapely.contains_xy(layout.open_space, xx, yy)
        self.under_roof = {name: shapely.contains_xy(rect.as_polygon(), xx, yy)
                           for name, rect in layout.roofs.items()}

        # --- Footprint rectangles in the block frame: (along, across, length, width) ---
        hold = finger_setting_to_hold(p)
        finger_inner, finger_outer = p.block_width / 2, hold + FINGER_OUTER_OFFSET
        finger_center = (finger_inner + finger_outer) / 2
        finger_thickness = finger_outer - finger_inner
        block_rects = [(0.0, 0.0, p.block_length, p.block_width)]
        finger_rects = [(0.0, +finger_center, FINGER_ALONG_BLOCK, finger_thickness),
                        (0.0, -finger_center, FINGER_ALONG_BLOCK, finger_thickness)]
        palm_rects = [(0.0, 0.0, PALM_ALONG_BLOCK, PALM_ACROSS)]

        # --- For every heading: where do the block / fingers / palm fit? ---
        # (Fingers and palm are computed for a grasp at the block's center and
        # shifted later for other grasps.)
        blocked_floor = ~self.open_floor
        self.block_fits = np.array([slide_footprint(blocked_floor, block_rects, h, settings)
                                    for h in self.headings])
        self.fingers_fit = np.array([slide_footprint(blocked_floor, finger_rects, h, settings)
                                     for h in self.headings])
        self.palm_clear_of = {
            name: np.array([slide_footprint(roof, palm_rects, h, settings) for h in self.headings])
            for name, roof in self.under_roof.items()}

        # --- Progress map: how far along the route each spot is ---
        # (start -> bay center -> goal, unless the layout gives its own route)
        route_points = layout.route_points or [layout.block_start.center,
                                               layout.open_areas["bay"].center,
                                               layout.block_goal.center]
        route = shapely.LineString(route_points)
        self.progress_map = shapely.line_locate_point(route, shapely.points(xx, yy),
                                                      normalized=True)

    # ---------------- converting between poses and cells ----------------

    def cell_of(self, x, y, heading):
        """Nearest grid cell (heading_index, row, col) to a pose."""
        step = np.radians(self.settings.heading_step_deg)
        k = int(round((heading % (2 * np.pi)) / step)) % len(self.headings)
        i = int(round((y - self.y_values[0]) / self.settings.cell_size))
        j = int(round((x - self.x_values[0]) / self.settings.cell_size))
        return k, i, j

    def pose_of(self, k, i, j):
        """Pose (x, y, heading) at the center of a grid cell."""
        return np.array([self.x_values[j], self.y_values[i], self.headings[k]])

    # ---------------- free cells for one grasp ----------------

    def free_cells(self, grasp_position: float, ignore_roofs=()):
        """Boolean array [heading, row, col]: True where block + gripper fit."""
        free = self.block_fits.copy()
        for k, heading in enumerate(self.headings):
            # Fingers and palm sit `grasp_position` along the block's axis.
            shift_x = grasp_position * np.cos(heading)
            shift_y = grasp_position * np.sin(heading)
            free[k] &= shift_picture(self.fingers_fit[k], shift_x, shift_y, self.settings.cell_size)
            for name, palm_clear in self.palm_clear_of.items():
                if name not in ignore_roofs:
                    free[k] &= shift_picture(palm_clear[k], shift_x, shift_y,
                                             self.settings.cell_size)
        return free


# ======================================================================
# Planning for one grasp
# ======================================================================

def plan_block_path(grid: ConfigurationGrid, grasp_position: float,
                    want_path: bool = True) -> BlockPathResult:
    """Try to carry the block from start to goal holding it at `grasp_position`."""
    layout = grid.layout
    start = grid.cell_of(*layout.block_start.center, layout.block_start.yaw)
    # The block looks the same turned end-for-end, so the goal can be reached
    # facing either way.
    goal_heading = layout.block_goal.yaw
    goals = [grid.cell_of(*layout.block_goal.center, goal_heading),
             grid.cell_of(*layout.block_goal.center, goal_heading + np.pi)]
    start_pose = grid.pose_of(*start)

    free = grid.free_cells(grasp_position)

    # 1. Can we even hold the block here at the start?
    if not free[start]:
        return BlockPathResult(grasp_position, COVERED_AT_START, 0.0, start_pose)

    # 2. Which cells can the block reach from the start?
    reachable = connected_region(free, start)
    reached_goals = [g for g in goals if reachable[g]]

    if reached_goals:
        if not want_path:
            return BlockPathResult(grasp_position, SUCCESS, 1.0, grid.pose_of(*reached_goals[0]))
        path = shortest_path(reachable, start, reached_goals, grid)
        # Begin and end exactly at the real start / goal poses (the grid
        # rounds them to the nearest cell).
        path[0] = [*layout.block_start.center, layout.block_start.yaw]
        path[-1] = [*layout.block_goal.center,
                    nearest_goal_heading(path[-1][2], goal_heading)]
        return BlockPathResult(grasp_position, SUCCESS, 1.0, path[-1].copy(), path)

    # 3. Failed. Record how far it got, then work out why: would it have
    #    reached the goal if the goal roof weren't there?
    progress, furthest_pose = furthest_progress(grid, reachable)
    free_without_goal_roof = grid.free_cells(grasp_position, ignore_roofs=("goal_roof",))
    reachable_without_goal_roof = connected_region(free_without_goal_roof, start)
    if any(reachable_without_goal_roof[g] for g in goals):
        return BlockPathResult(grasp_position, COVERED_AT_GOAL, progress, furthest_pose)
    return BlockPathResult(grasp_position, STUCK, progress, furthest_pose)


def path_as_far_as_possible(grid: ConfigurationGrid, grasp_position: float):
    """For a grasp that can't make it to the goal: the path from the start to
    the furthest pose the block CAN reach. Used to animate failures.
    Returns an (N, 3) array of poses, or None if the grasp is covered at the start."""
    layout = grid.layout
    start = grid.cell_of(*layout.block_start.center, layout.block_start.yaw)
    free = grid.free_cells(grasp_position)
    if not free[start]:
        return None
    reachable = connected_region(free, start)
    _, furthest_pose = furthest_progress(grid, reachable)
    path = shortest_path(reachable, start, [grid.cell_of(*furthest_pose)], grid)
    path[0] = [*layout.block_start.center, layout.block_start.yaw]
    return path


def connected_region(free, start_cell):
    """All free cells connected to `start_cell`, moving one cell at a time in
    x, y or heading. Heading wraps around (359 degrees is next to 0)."""
    labels, _ = ndimage.label(free, structure=ndimage.generate_binary_structure(3, 1))

    # Join regions that touch across the 360 -> 0 degree wrap-around.
    same = {}  # union-find parent pointers

    def root(a):
        while same.get(a, a) != a:
            a = same[a]
        return a

    first, last = labels[0], labels[-1]
    touching = (first > 0) & (last > 0)
    for a, b in set(zip(first[touching].tolist(), last[touching].tolist())):
        ra, rb = root(a), root(b)
        if ra != rb:
            same[ra] = rb

    start_root = root(labels[start_cell])
    region_ids = [label for label in np.unique(labels[labels > 0]) if root(label) == start_root]
    return np.isin(labels, region_ids)


def furthest_progress(grid: ConfigurationGrid, reachable):
    """The furthest the block gets along the route, and a pose that gets there."""
    reachable_xy = reachable.any(axis=0)
    progress_values = np.where(reachable_xy, grid.progress_map, -1.0)
    i, j = np.unravel_index(np.argmax(progress_values), progress_values.shape)
    k = int(np.argmax(reachable[:, i, j]))
    return float(progress_values[i, j]), grid.pose_of(k, i, j)


def nearest_goal_heading(heading, goal_heading):
    """Of the goal heading and its reverse, the one closest to `heading`."""
    options = [goal_heading, goal_heading + np.pi]
    return min(options, key=lambda h: abs(wrap_angle(h - heading)))


def shortest_path(reachable, start_cell, goal_cells, grid: ConfigurationGrid):
    """Breadth-first search through reachable cells to whichever goal cell is
    nearest, then straighten the result. Returns an (N, 3) array of poses
    (x, y, heading)."""
    shape = reachable.shape
    cells = np.flatnonzero(reachable)  # flat indices of the cells we may use
    node_of_cell = np.full(reachable.size, -1, dtype=np.int64)
    node_of_cell[cells] = np.arange(len(cells))

    # Connect each cell to its neighbor one step up in heading, row and column
    # (connections are two-way, so this covers all six neighbors).
    k, i, j = np.unravel_index(cells, shape)
    from_nodes, to_nodes = [], []
    for nk, ni, nj in [((k + 1) % shape[0], i, j),
                       (k, np.minimum(i + 1, shape[1] - 1), j),
                       (k, i, np.minimum(j + 1, shape[2] - 1))]:
        neighbor = node_of_cell[np.ravel_multi_index((nk, ni, nj), shape)]
        ok = (neighbor >= 0) & (neighbor != np.arange(len(cells)))
        from_nodes.append(np.arange(len(cells))[ok])
        to_nodes.append(neighbor[ok])
    from_nodes, to_nodes = np.concatenate(from_nodes), np.concatenate(to_nodes)
    graph = coo_matrix((np.ones(len(from_nodes)), (from_nodes, to_nodes)),
                       shape=(len(cells), len(cells))).tocsr()

    start_node = node_of_cell[np.ravel_multi_index(start_cell, shape)]
    goal_nodes = [node_of_cell[np.ravel_multi_index(g, shape)] for g in goal_cells]
    visit_order, came_from = breadth_first_order(graph, start_node, directed=False,
                                                 return_predecessors=True)
    # Breadth-first search visits cells in order of distance, so the goal
    # visited first is the nearest one.
    visit_rank = np.empty(len(cells), dtype=np.int64)
    visit_rank[visit_order] = np.arange(len(visit_order))
    goal_node = min(goal_nodes, key=lambda node: visit_rank[node])
    nodes = [goal_node]
    while nodes[-1] != start_node:
        nodes.append(came_from[nodes[-1]])
    nodes.reverse()

    path_cells = np.array(np.unravel_index(cells[nodes], shape)).T
    poses = np.array([grid.pose_of(*c) for c in path_cells])
    return straighten_path(poses, reachable, grid)


def straighten_path(poses, reachable, grid: ConfigurationGrid):
    """Replace the grid search's staircase steps with straight segments,
    keeping every in-between pose inside reachable cells."""
    kept = [0]
    while kept[-1] < len(poses) - 1:
        a = kept[-1]
        b = a + 1
        while b + 1 < len(poses) and segment_is_free(poses[a], poses[b + 1], reachable, grid):
            b += 1
        kept.append(b)
    return poses[kept]


def segment_is_free(pose_a, pose_b, reachable, grid: ConfigurationGrid):
    """Check poses evenly spaced along a straight move from pose_a to pose_b."""
    turn = wrap_angle(pose_b[2] - pose_a[2])
    move = np.hypot(*(pose_b[:2] - pose_a[:2]))
    steps = int(np.ceil(max(move / (grid.settings.cell_size / 2),
                            abs(np.degrees(turn)) / (grid.settings.heading_step_deg / 2)))) + 1
    for t in np.linspace(0.0, 1.0, steps):
        x, y = pose_a[:2] + t * (pose_b[:2] - pose_a[:2])
        if not reachable[grid.cell_of(x, y, pose_a[2] + t * turn)]:
            return False
    return True


# ======================================================================
# Picture helpers
# ======================================================================

def footprint_picture(rects, heading, settings: PlannerSettings):
    """Pixel picture of some rectangles (given in the block frame as
    (along, across, length, width)), turned to `heading`. The block's center is
    the picture's center pixel. Rectangles are grown by the safety margin plus
    half a cell diagonal, so the picture never under-covers the real shape."""
    cell = settings.cell_size
    grow = settings.safety_margin + cell * np.sqrt(2) / 2
    reach = max(np.hypot(abs(a) + l / 2, abs(c) + w / 2) for a, c, l, w in rects) + grow
    radius = int(np.ceil(reach / cell))
    offsets = np.arange(-radius, radius + 1) * cell
    dx, dy = np.meshgrid(offsets, offsets)
    # Express every pixel in the block's frame
    along = dx * np.cos(heading) + dy * np.sin(heading)
    across = -dx * np.sin(heading) + dy * np.cos(heading)
    picture = np.zeros(dx.shape, dtype=bool)
    for a, c, length, width in rects:
        picture |= ((np.abs(along - a) <= length / 2 + grow)
                    & (np.abs(across - c) <= width / 2 + grow))
    return picture


def slide_footprint(blocked, rects, heading, settings: PlannerSettings):
    """For every pixel: True if the footprint, centered there at `heading`,
    touches no blocked pixel."""
    picture = footprint_picture(rects, heading, settings).astype(np.float32)
    # Correlation = convolution with the picture flipped.
    overlap = signal.fftconvolve(blocked.astype(np.float32), picture[::-1, ::-1], mode="same")
    return overlap < 0.5


def shift_picture(picture, shift_x, shift_y, cell_size):
    """result[row, col] = picture at (x + shift_x, y + shift_y); False off the edge."""
    di = int(round(shift_y / cell_size))
    dj = int(round(shift_x / cell_size))
    result = np.zeros_like(picture)
    rows, cols = picture.shape
    result[max(0, -di):rows - max(0, di), max(0, -dj):cols - max(0, dj)] = \
        picture[max(0, di):rows - max(0, -di), max(0, dj):cols - max(0, -dj)]
    return result


def wrap_angle(angle):
    """Wrap to (-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
