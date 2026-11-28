"""
The regrasp map: the graph the planners search over.

This is Raymond's interface from `maze/regrasp_map.py` on the branch
`raymond/planner-scaffold` (commit d8abf01), kept as-is where possible and
extended with the data the cheap graph and the arm checker need. Changes:
  - RegraspNode also records the grasp, wrist orientation, piece and block
    pose of the vertex (all optional, so Raymond's toy map still works).
  - RegraspEdge also records `edge_id`, which points into the cheap graph's
    table of physical edges (both directions of a carry or regrasp share one).
  - RegraspMap keeps an adjacency table so out_edges() doesn't scan every
    edge (call build_adjacency() after adding edges).

From Raymond's docstring:

  A node represents "the block is somewhere in the maze AND the robot is
  holding it with some grasp (or has set it down)".

  Two kinds of edges:
    - "move":    the robot transports the block without releasing it.
                 The grasp is the same at both endpoints.
    - "regrasp": the robot sets the block down, releases, and picks it up
                 with a different grasp. Expensive.

In the cheap graph, picking the block up at the start and setting it down
at the goal are also "move" edges (from the "start" node and into the
"goal" node).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RegraspNode:
    label: str  # free-form, for debugging/printing
    # Added for the cheap graph (None for the special "start" / "goal" nodes):
    grasp: float | None = None   # grasp position along the block (m), see cheap_graph.py
    flip: int | None = None      # 0 or 1: the wrist turned 180 degrees or not
    piece: int | None = None     # which piece (connected pose set) the vertex lies in
    pose: tuple | None = None    # block pose (x, y, heading) at this vertex
    cell: tuple | None = None    # the same pose as a grid cell (heading, row, col)


@dataclass(frozen=True)
class RegraspEdge:
    src: int       # index into RegraspMap.nodes
    dst: int
    cost: float
    kind: str      # "move" or "regrasp"
    edge_id: int = field(default=-1, compare=False)  # added: physical edge id

    def __post_init__(self):
        if self.kind not in ("move", "regrasp"):
            raise ValueError(f"edge.kind must be 'move' or 'regrasp', got {self.kind!r}")


@dataclass
class RegraspMap:
    nodes: list = field(default_factory=list)   # RegraspNode
    edges: list = field(default_factory=list)   # RegraspEdge
    start: int = 0
    goals: frozenset = field(default_factory=frozenset)   # node indices
    _out: dict = field(default_factory=dict, repr=False)  # added: node -> its edges

    def build_adjacency(self):
        """Added: index edges by their source node. Call after adding edges."""
        self._out = {}
        for e in self.edges:
            self._out.setdefault(e.src, []).append(e)

    # ---------- queries the planners use ----------
    def out_edges(self, node: int):
        if self._out:
            return self._out.get(node, [])
        return [e for e in self.edges if e.src == node]

    def move_out_edges(self, node: int):
        return [e for e in self.out_edges(node) if e.kind == "move"]

    def is_goal(self, node: int) -> bool:
        return node in self.goals

    def node_label(self, node: int) -> str:
        return self.nodes[node].label


# ======================================================================
# Raymond's toy map, for testing the planners without the real maze geometry.
# ======================================================================

def toy_map() -> RegraspMap:
    """
    A 6-node map where:
      - the baseline (no regrasp) cannot reach the goal,
      - greedy finds a plan with 1 regrasp but costly moves (total 26),
      - global finds a plan with 2 regrasps but cheaper moves (total 12).

    Topology (M = move, R = regrasp):

           start -M-> A -M-> B
                      R (cost 5)
                      v
                      C -M (cost 1)-> D -R (cost 5)-> goal
                      C -M (cost 20)-------------------> goal
    """
    nodes = [
        RegraspNode("start"),       # 0
        RegraspNode("A_grasp1"),    # 1
        RegraspNode("B_grasp1"),    # 2
        RegraspNode("C_grasp2"),    # 3
        RegraspNode("D_grasp2"),    # 4
        RegraspNode("goal"),        # 5
    ]
    edges = [
        RegraspEdge(0, 1, cost=1.0,  kind="move"),
        RegraspEdge(1, 2, cost=1.0,  kind="move"),
        RegraspEdge(1, 3, cost=5.0,  kind="regrasp"),
        RegraspEdge(3, 4, cost=1.0,  kind="move"),
        RegraspEdge(3, 5, cost=20.0, kind="move"),
        RegraspEdge(4, 5, cost=5.0,  kind="regrasp"),
    ]
    return RegraspMap(nodes=nodes, edges=edges, start=0, goals=frozenset({5}))
