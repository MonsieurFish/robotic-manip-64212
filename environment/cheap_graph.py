"""
The cheap regrasp graph: built from the block and gripper footprints only,
with no arm. This is what "build the graph cheaply" means in our scope.

It follows the construction in Hailey's Nov 26 progress report:
  1. Flood-fill from the start: every block pose (x, y, heading) that the
     block alone can slide to without hitting a wall.
  2. For each grasp, keep the poses where the gripper also fits: fingers
     inside the corridors, palm not under a roof.
  3. Split each grasp's poses into connected "pieces". A piece is a set of
     poses the block can be carried through without letting go.
  4. Two pieces with different grasps that share a pose can be joined by a
     regrasp there: set the block down, pick it up with the other grasp.
     (Added: only where both grasps also have room to open their fingers to
     let go, which is still a gripper-footprint test. In a first try that
     opened the fingers as wide as the corridor allows and skipped this test,
     half of all regrasp edges failed the moment the fingers opened; we now
     open each pad only 3 mm past the block, robot.finger_setting_to_release.)
and stores the result in Raymond's RegraspMap format (regrasp_map.py).

Steps 1-3 reuse the (x, y, heading) grid from block_path_planner.py (5 mm,
2.5 degree cells; Hailey used 3 mm and 2 degrees).

From pieces to a graph we can plan on and check
-----------------------------------------------
A piece is too coarse to plan on directly: crossing it can be a 5 cm carry
or a 60 cm one, depending on where the block enters and leaves. (That is why
the progress report found 1080 tied plans.) So, like the "(g, A)" notation in
the progress report, a vertex is a grasp at a concrete place:

  vertex = (piece, regrasp spot, wrist orientation)
    regrasp spot : one block pose inside the overlap of two pieces. We keep up
                   to SPOTS_PER_OVERLAP well-spread spots per overlapping pair,
                   so the planner can choose WHERE to regrasp.
    wrist        : flip 0 or 1, the gripper turned 180 degrees about the
                   vertical. Both hold the block the same way, but they are
                   different arm poses, and the arm may manage only one.

  edges (Raymond's two kinds):
    "regrasp" : two vertices at the same spot with different grasps, or the
                same grasp with the wrist turned over.
    "move"    : a carry between two spots of the same piece and wrist,
                following a block path through the piece; also "pick" (from
                the start node) and "place" (into the goal node).

Symmetry: the block looks the same turned end for end, so "grasp at -g with
the block heading theta" is the same arm pose as "grasp at +g with heading
theta + 180 degrees". We therefore use only g >= 0 with the full 360 degrees
of heading; a grasp on the other half of the block shows up as the same g at
the opposite heading. This covers Hailey's 13 grasps (-12 ... +12 cm) with 7.
"""

import time
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path

from block_path_planner import (ConfigurationGrid, PlannerSettings, connected_region,
                                slide_footprint)
from maze_layout import MazeLayout
from regrasp_map import RegraspEdge, RegraspMap, RegraspNode
from robot import (FINGER_ALONG_BLOCK, FINGER_OUTER_OFFSET, FINGER_PAD_OFFSET,
                   finger_setting_to_release)

# ----------------------------------------------------------------------
# Settings (documented in the paper, Sec. "Cheap graph")
# ----------------------------------------------------------------------
GRASPS = np.round(np.arange(0.0, 0.1201, 0.02), 3)  # 0, 2, ..., 12 cm along the block
MIN_PIECE_CELLS = 30         # drop pieces smaller than this (as in the progress report)
MIN_OVERLAP_CELLS = 5        # ignore overlaps of fewer shared poses than this
SPOTS_PER_OVERLAP = 3        # regrasp spots kept per overlapping pair of pieces
MIN_SPOT_SEPARATION = 0.03   # m; spots closer than this are not worth keeping separately
CARRY_NEIGHBORS = 2          # each vertex gets carries to its 2 nearest vertices in its piece
PATH_KEEP_EVERY = 3          # carry paths keep every 3rd grid cell

# Edge costs for plain Dijkstra: fewest regrasps first, then shortest carrying.
# 10 m of carrying costs as much as one regrasp, and no plan carries that far.
REGRASP_COST = 1.0
CARRY_COST_PER_METER = 0.1

START_NODE = 0   # the block resting in the start pocket, not held
GOAL_NODE = 1    # the block resting in the goal pocket, released


@dataclass
class Piece:
    id: int
    grasp: float
    cells: np.ndarray     # sorted flat indices into the grid's [heading, row, col] arrays
    centroid: np.ndarray  # mean (x, y) of the block centers in the piece


@dataclass
class EdgeInfo:
    """One physical step of a plan. Both directions of a carry or regrasp share it."""
    kind: str                          # "pick", "carry", "regrasp" or "place"
    u: int                             # map node it starts from (START_NODE for picks)
    v: int                             # map node it ends at (GOAL_NODE for places)
    length: float = 0.0                # carry length in meters (carries only)
    path: np.ndarray | None = None     # (N, 3) block poses from u to v (carries only)


@dataclass
class CheapGraph:
    layout: MazeLayout
    map: RegraspMap               # Raymond's interface, what the planners search
    edges: list                   # EdgeInfo, indexed by RegraspEdge.edge_id
    pieces: list                  # Piece
    stats: dict = field(default_factory=dict)

    def vertex(self, node: int) -> RegraspNode:
        return self.map.nodes[node]


# ======================================================================
# Building the graph
# ======================================================================

def build_cheap_graph(layout: MazeLayout,
                      settings: PlannerSettings = PlannerSettings()) -> CheapGraph:
    started = time.perf_counter()
    grid = ConfigurationGrid(layout, settings)
    shape = grid.block_fits.shape            # (headings, rows, cols)
    num_headings, plane = shape[0], shape[1] * shape[2]

    def cell_xy(flat):
        """Block-center (x, y) of flat cell indices, as an (N, 2) array."""
        _, i, j = np.unravel_index(flat, shape)
        return np.column_stack([grid.x_values[j], grid.y_values[i]])

    def half_turn(flat):
        """The same (x, y) with the heading turned 180 degrees."""
        k, rest = np.divmod(flat, plane)
        return ((k + num_headings // 2) % num_headings) * plane + rest

    # --- 1. Flood fill: where can the block alone go from the start? ---
    start_cell = grid.cell_of(*layout.block_start.center, layout.block_start.yaw)
    goal_cells = [grid.cell_of(*layout.block_goal.center, layout.block_goal.yaw + turn)
                  for turn in (0.0, np.pi)]
    block_region = connected_region(grid.block_fits, start_cell)
    # The block turned 180 degrees is the same block placement, so the poses
    # reachable "the other way round" count too.
    block_region |= np.roll(block_region, num_headings // 2, axis=0)
    if not any(block_region[c] for c in goal_cells):
        raise ValueError("The block alone cannot get from the start to the goal.")
    start_flat = np.ravel_multi_index(start_cell, shape)
    goal_flats = [np.ravel_multi_index(c, shape) for c in goal_cells]

    # --- 2 + 3. For each grasp: where does the gripper fit, and in what pieces? ---
    pieces = []
    cells_of_grasp = []    # per grasp: sorted flat cells where block + gripper fit
    piece_of_cell = []     # per grasp: the piece id of each of those cells
    for g in GRASPS:
        free = grid.free_cells(g) & block_region
        labels = label_with_heading_wrap(free)
        cells = np.flatnonzero(labels)
        cell_labels = labels.ravel()[cells]
        label_ids, counts = np.unique(cell_labels, return_counts=True)
        keep_labels = set(label_ids[counts >= MIN_PIECE_CELLS].tolist())
        for special in [start_flat, *goal_flats]:  # never drop the start or goal piece
            if labels.ravel()[special] > 0:
                keep_labels.add(int(labels.ravel()[special]))
        keep = np.isin(cell_labels, list(keep_labels))
        cells, cell_labels = cells[keep], cell_labels[keep]

        ids = np.full(cell_labels.max() + 1 if len(cell_labels) else 1, -1, dtype=np.int64)
        for label in sorted(keep_labels):
            piece_cells = cells[cell_labels == label]
            ids[label] = len(pieces)
            pieces.append(Piece(len(pieces), float(g), piece_cells,
                                cell_xy(piece_cells).mean(axis=0)))
        cells_of_grasp.append(cells)
        piece_of_cell.append(ids[cell_labels])

    def piece_at(grasp_index, flat):
        """Piece id for cells known to be free for this grasp."""
        position = np.searchsorted(cells_of_grasp[grasp_index], flat)
        return piece_of_cell[grasp_index][position]

    def is_free(grasp_index, flat):
        cells = cells_of_grasp[grasp_index]
        position = np.searchsorted(cells, flat)
        return position < len(cells) and cells[min(position, len(cells) - 1)] == flat

    # --- 4. Regrasp spots: poses shared by pieces of different grasps ---
    # A regrasp also needs room to OPEN the fingers (to let go, and to come
    # down around the block with the new grasp). That is still just the
    # gripper's footprint, so the cheap graph checks it too.
    open_fingers_fit = fingers_open_footprint_fits(grid)

    def fingers_can_open(grasp, flat):
        k, i, j = np.unravel_index(flat, shape)
        heading = grid.headings[k]
        i2 = i + np.round(grasp * np.sin(heading) / settings.cell_size).astype(int)
        j2 = j + np.round(grasp * np.cos(heading) / settings.cell_size).astype(int)
        inside = (i2 >= 0) & (i2 < shape[1]) & (j2 >= 0) & (j2 < shape[2])
        result = np.zeros(len(flat), dtype=bool)
        result[inside] = open_fingers_fit[k[inside], i2[inside], j2[inside]]
        return result

    spots = []  # (piece_a, cell_a, piece_b, cell_b): same block placement, two grasps
    for a in range(len(GRASPS)):
        for b in range(a, len(GRASPS)):
            for opposite in (False, True):
                # same heading: hand at +a -> hand at +b (needs a != b)
                # opposite    : hand at +a -> hand at -b, written as b at heading + 180
                if not opposite and a == b:
                    continue
                if opposite and (GRASPS[a] == 0 or GRASPS[b] == 0):
                    continue  # grasp 0 is the same at both headings: already covered
                other = np.sort(half_turn(cells_of_grasp[b])) if opposite else cells_of_grasp[b]
                common = np.intersect1d(cells_of_grasp[a], other, assume_unique=True)
                if opposite and a == b:
                    common = common[common // plane < num_headings // 2]  # each pair once
                cells_b = half_turn(common) if opposite else common
                room = fingers_can_open(GRASPS[a], common) & fingers_can_open(GRASPS[b], cells_b)
                common, cells_b = common[room], cells_b[room]
                if len(common) == 0:
                    continue
                pieces_a, pieces_b = piece_at(a, common), piece_at(b, cells_b)

                # Group the shared poses by which two pieces they join.
                key = pieces_a * len(pieces) + pieces_b
                order = np.argsort(key, kind="stable")
                groups = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
                for group in groups:
                    if len(group) < MIN_OVERLAP_CELLS:
                        continue
                    for index in spread_out(cell_xy(common[group]), SPOTS_PER_OVERLAP):
                        s = group[index]
                        spots.append((int(pieces_a[s]), int(common[s]),
                                      int(pieces_b[s]), int(cells_b[s])))

    # --- Vertices: (piece, cell) places, each with two wrist orientations ---
    nodes = [RegraspNode("start"), RegraspNode("goal")]
    place_index = {}   # (piece, cell) -> map node of flip 0 (flip 1 is the next node)

    def add_place(piece_id, flat, exact_pose=None):
        key = (piece_id, flat)
        if key not in place_index:
            k, i, j = np.unravel_index(flat, shape)
            pose = (exact_pose if exact_pose is not None
                    else (grid.x_values[j], grid.y_values[i], grid.headings[k]))
            place_index[key] = len(nodes)
            for flip in (0, 1):
                piece = pieces[piece_id]
                nodes.append(RegraspNode(
                    label=f"g={piece.grasp * 100:.0f}cm flip={flip} piece={piece_id} "
                          f"at ({pose[0]:.3f}, {pose[1]:.3f}, {np.degrees(pose[2]):.0f} deg)",
                    grasp=piece.grasp, flip=flip, piece=piece_id,
                    pose=tuple(float(x) for x in pose), cell=(int(k), int(i), int(j))))
        return place_index[key]

    # Start and goal places, with the exact start / goal block poses.
    start_places, goal_places = [], []
    for gi, g in enumerate(GRASPS):
        for flat, exact, places in [(start_flat, layout.block_start, start_places),
                                    (goal_flats[0], layout.block_goal, goal_places),
                                    (goal_flats[1], layout.block_goal, goal_places)]:
            turned_cells = [flat] if g == 0 else [flat, int(half_turn(flat))]
            for c in turned_cells:
                if not is_free(gi, c):
                    continue
                # The exact pose's heading (or its reverse) closest to the cell's.
                cell_heading = grid.headings[c // plane]
                turns = round(wrap(cell_heading - exact.yaw) / np.pi)
                exact_heading = exact.yaw + np.pi * turns
                place = add_place(int(piece_at(gi, c)), int(c),
                                  (exact.center[0], exact.center[1], exact_heading))
                if place not in places:
                    places.append(place)
    for (pa, ca, pb, cb) in spots:
        add_place(pa, ca)
        add_place(pb, cb)

    # --- Edges ---
    edge_infos, map_edges = [], []

    def add_edge(kind, u, v, cost, length=0.0, path=None, both_ways=True):
        edge_id = len(edge_infos)
        edge_infos.append(EdgeInfo(kind, u, v, length, path))
        map_kind = "regrasp" if kind == "regrasp" else "move"
        map_edges.append(RegraspEdge(u, v, cost, map_kind, edge_id))
        if both_ways:
            map_edges.append(RegraspEdge(v, u, cost, map_kind, edge_id))

    for place in start_places:
        for flip in (0, 1):
            add_edge("pick", START_NODE, place + flip, 0.0, both_ways=False)
    for place in goal_places:
        for flip in (0, 1):
            add_edge("place", place + flip, GOAL_NODE, 0.0, both_ways=False)

    # Regrasps between two grasps at a spot (any wrist orientations) ...
    for (pa, ca, pb, cb) in spots:
        for flip_a in (0, 1):
            for flip_b in (0, 1):
                add_edge("regrasp", place_index[(pa, ca)] + flip_a,
                         place_index[(pb, cb)] + flip_b, REGRASP_COST)
    # ... and turning the wrist over without changing the grasp.
    for place in place_index.values():
        add_edge("regrasp", place, place + 1, REGRASP_COST)

    # Carries between places of the same piece (same wrist orientation).
    places_in_piece = {}
    for (piece_id, flat), place in place_index.items():
        places_in_piece.setdefault(piece_id, []).append((flat, place))
    half_length = layout.params.block_length / 2
    for piece_id, members in places_in_piece.items():
        if len(members) < 2:
            continue
        flats = np.array([flat for flat, _ in members])
        for (m, n), path_cells in connect_places(pieces[piece_id].cells, flats, shape).items():
            poses = cells_to_poses(path_cells, grid, shape)
            poses[0] = snap_pose(nodes[members[m][1]].pose, poses[0])
            poses[-1] = snap_pose(nodes[members[n][1]].pose, poses[-1])
            length = (np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
                      + half_length * np.abs(np.diff(poses[:, 2])).sum())
            for flip in (0, 1):
                add_edge("carry", members[m][1] + flip, members[n][1] + flip,
                         CARRY_COST_PER_METER * length, length, poses)

    regrasp_map = RegraspMap(nodes=nodes, edges=map_edges, start=START_NODE,
                             goals=frozenset({GOAL_NODE}))
    regrasp_map.build_adjacency()

    kinds = [e.kind for e in edge_infos]
    stats = {
        "pieces": len(pieces),
        "places": len(place_index),
        "vertices": len(nodes) - 2,
        "spots": len(spots),
        "edges": len(edge_infos),
        "pick_edges": kinds.count("pick"),
        "place_edges": kinds.count("place"),
        "regrasp_edges": kinds.count("regrasp"),
        "carry_edges": kinds.count("carry"),
        "build_seconds": time.perf_counter() - started,
    }
    return CheapGraph(layout=layout, map=regrasp_map, edges=edge_infos,
                      pieces=pieces, stats=stats)


# ======================================================================
# Helpers
# ======================================================================

def fingers_open_footprint_fits(grid: ConfigurationGrid):
    """Boolean [heading, row, col]: True where both fingers, opened to let go
    of the block (robot.finger_setting_to_release: pads 3 mm clear of it), fit
    inside the open area for a grasp at the block's center (shift by the grasp
    position for other grasps, as block_path_planner does).
    The opening already includes the 3 mm clearance, so this test adds only
    the grid's own rounding margin, not the planner's extra safety margin;
    the arm check verifies the real clearance in 3D."""
    d = finger_setting_to_release(grid.layout.params)
    inner, outer = d + FINGER_PAD_OFFSET, d + FINGER_OUTER_OFFSET
    center, thickness = (inner + outer) / 2, outer - inner
    rects = [(0.0, +center, FINGER_ALONG_BLOCK, thickness),
             (0.0, -center, FINGER_ALONG_BLOCK, thickness)]
    blocked = ~grid.open_floor
    no_extra_margin = replace(grid.settings, safety_margin=0.0)
    return np.array([slide_footprint(blocked, rects, h, no_extra_margin) for h in grid.headings])


def label_with_heading_wrap(free):
    """Label connected free cells (6-neighbors), joining cells that touch
    across the 360 -> 0 degree heading wrap. Returns an int32 array (0 = not free)."""
    labels, count = ndimage.label(free, structure=ndimage.generate_binary_structure(3, 1))
    parent = np.arange(count + 1)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first, last = labels[0], labels[-1]
    touching = (first > 0) & (last > 0)
    for a, b in set(zip(first[touching].tolist(), last[touching].tolist())):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([root(a) for a in range(count + 1)], dtype=np.int32)
    return roots[labels]


def spread_out(xy, count):
    """Indices of up to `count` well-spread points: the one nearest the middle,
    then repeatedly the one farthest from those already chosen."""
    chosen = [int(np.argmin(np.linalg.norm(xy - xy.mean(axis=0), axis=1)))]
    distance = np.linalg.norm(xy - xy[chosen[0]], axis=1)
    while len(chosen) < count:
        farthest = int(np.argmax(distance))
        if distance[farthest] < MIN_SPOT_SEPARATION:
            break
        chosen.append(farthest)
        distance = np.minimum(distance, np.linalg.norm(xy - xy[farthest], axis=1))
    return chosen


def connect_places(piece_cells, place_flats, shape):
    """Choose which places inside one piece get a carry between them, and the
    grid path for each. Every place is joined to its CARRY_NEIGHBORS nearest
    places, plus a minimum spanning tree so the piece stays connected.
    Distances are breadth-first steps through the piece's cells.
    Returns {(m, n): flat cells along the path from place m to place n}."""
    num_headings, rows, cols = shape
    n = len(piece_cells)
    k, i, j = np.unravel_index(piece_cells, shape)
    from_nodes, to_nodes = [], []
    for nk, ni, nj in [((k + 1) % num_headings, i, j), (k, i + 1, j), (k, i, j + 1)]:
        inside = (ni < rows) & (nj < cols)
        neighbor_flat = np.ravel_multi_index((nk[inside], ni[inside], nj[inside]), shape)
        position = np.minimum(np.searchsorted(piece_cells, neighbor_flat), n - 1)
        found = piece_cells[position] == neighbor_flat
        from_nodes.append(np.flatnonzero(inside)[found])
        to_nodes.append(position[found])
    from_nodes, to_nodes = np.concatenate(from_nodes), np.concatenate(to_nodes)
    graph = coo_matrix((np.ones(len(from_nodes)), (from_nodes, to_nodes)), shape=(n, n)).tocsr()
    sources = np.searchsorted(piece_cells, place_flats)

    # Pass 1: distances between all places in the piece.
    m = len(sources)
    steps = np.zeros((m, m))
    for a, s in enumerate(sources):
        steps[a] = shortest_path(graph, method="D", directed=False, unweighted=True,
                                 indices=s)[sources]
    pairs = set()
    tree = minimum_spanning_tree(np.where(np.isfinite(steps), steps, 0)).tocoo()
    for a, b in zip(tree.row, tree.col):
        pairs.add((min(a, b), max(a, b)))
    for a in range(m):
        order = [b for b in np.argsort(steps[a]) if b != a and np.isfinite(steps[a, b])]
        for b in order[:CARRY_NEIGHBORS]:
            pairs.add((min(a, b), max(a, b)))

    # Pass 2: the actual paths.
    paths = {}
    for a in sorted({a for a, _ in pairs}):
        _, previous = shortest_path(graph, method="D", directed=False, unweighted=True,
                                    indices=sources[a], return_predecessors=True)
        for (first, second) in pairs:
            if first != a:
                continue
            walk = [sources[second]]
            while walk[-1] != sources[a]:
                walk.append(previous[walk[-1]])
            walk.reverse()
            keep = list(range(0, len(walk), PATH_KEEP_EVERY))
            if keep[-1] != len(walk) - 1:
                keep.append(len(walk) - 1)
            paths[(first, second)] = piece_cells[np.array(walk)[keep]]
    return paths


def cells_to_poses(flat_cells, grid, shape):
    """(N, 3) block poses for grid cells, with the heading unwrapped so it
    changes smoothly along the path."""
    k, i, j = np.unravel_index(flat_cells, shape)
    poses = np.column_stack([grid.x_values[j], grid.y_values[i], grid.headings[k]])
    poses[:, 2] = np.unwrap(poses[:, 2])
    return poses


def snap_pose(exact_pose, path_pose):
    """The vertex's pose, with its heading written within 180 degrees of the path's."""
    x, y, heading = exact_pose
    return np.array([x, y, path_pose[2] + wrap(heading - path_pose[2])])


def wrap(angle):
    """Wrap to (-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
