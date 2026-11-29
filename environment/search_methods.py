"""
The planners compared in the paper. All of them search the same cheap graph
with Dijkstra's algorithm; they differ only in which edges they check with
the arm first, and in the edge costs.

  baseline        Plain Dijkstra on the cheap graph. No arm checks.
  check-first     (Alternate 1) Check a chosen set of edges with the arm,
                  delete the ones that fail, then plain Dijkstra.
                  Which edges: the riskiest by the reach table, a random set,
                  or only the regrasp steps (picks, places, regrasps).
  risk-weighted   (Alternate 2) Dijkstra with each edge's cost increased by
                  lambda * -ln(p), p = the reach table's predicted chance the
                  edge passes. Adding -ln(p) along a path = -ln(product of p),
                  so this trades regrasps against the predicted chance that
                  the whole plan works. No arm checks.
  lazy            (Extra) Plan, check that plan's edges one at a time, delete
                  the first one that fails, re-plan; stop when a plan passes.
  reference       Check every edge, then Dijkstra: the best plan the arm can
                  really do. Instances where it finds none can't be solved
                  with this graph and are left out of failure rates.

Dijkstra and the Plan record are Raymond's (`maze/planners.py`), extended to
take an edge-cost function and a set of edges known to fail.

Every method's plan is scored against the ground truth (every edge checked
once). Check costs are counted the way a real run would pay them: an edge's
check units run in order and stop at the first failure, and a unit shared
by several checked edges is paid for once.

When a check finds a failing unit (say, a regrasp spot the arm can't reach),
every other edge that needs that unit must fail too, so the methods that
check delete all of those edges for free.
"""

import heapq
from dataclasses import dataclass

import numpy as np

from cheap_graph import CheapGraph

# ----------------------------------------------------------------------
# Settings (documented in the paper, Sec. "Methods")
# ----------------------------------------------------------------------
CHECK_BUDGETS = (0.02, 0.05, 0.10, 0.25, 0.50)        # fraction of the graph's edges
RISK_WEIGHTS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)   # lambda, in regrasps per unit of -ln(p)


@dataclass
class Plan:
    """Raymond's Plan, plus the list of physical edge ids."""
    success: bool        # did the search find a path? (not: does it work on the arm)
    nodes: list
    edges: list          # RegraspEdge sequence
    total_cost: float
    regrasp_count: int

    @classmethod
    def failed(cls):
        return cls(success=False, nodes=[], edges=[], total_cost=float("inf"), regrasp_count=0)

    @property
    def edge_ids(self):
        return [e.edge_id for e in self.edges]


def dijkstra(graph: CheapGraph, cost_of=None, known_failures=frozenset()) -> Plan:
    """Raymond's `_dijkstra`, with a cost function and edges to skip."""
    m = graph.map
    cost_of = cost_of or (lambda e: e.cost)
    dist = {m.start: 0.0}
    prev_edge = {}
    pq = [(0.0, m.start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if m.is_goal(u):
            return build_plan(m, u, dist, prev_edge)
        for e in m.out_edges(u):
            if e.edge_id in known_failures:
                continue
            nd = d + cost_of(e)
            if nd < dist.get(e.dst, float("inf")):
                dist[e.dst] = nd
                prev_edge[e.dst] = e
                heapq.heappush(pq, (nd, e.dst))
    return Plan.failed()


def build_plan(m, goal, dist, prev_edge) -> Plan:
    nodes, edges = [goal], []
    while nodes[-1] != m.start:
        e = prev_edge[nodes[-1]]
        edges.append(e)
        nodes.append(e.src)
    nodes.reverse()
    edges.reverse()
    return Plan(True, nodes, edges, dist[goal],
                sum(1 for e in edges if e.kind == "regrasp"))


# ======================================================================
# Ground truth, and paying for checks
# ======================================================================

class GroundTruth:
    """Every edge's arm-check result, from ArmChecker.check_every_edge()."""

    def __init__(self, checker, edge_results):
        self.edge_ok = np.array([ok for ok, _ in edge_results])
        self.failed_unit = [key for _, key in edge_results]
        self.units_of_edge = [checker.units_of_edge(i) for i in range(len(edge_results))]
        self.unit = checker.results   # unit key -> UnitResult
        self.edges_needing = {}       # unit key -> edges that include it
        for edge_id, units in enumerate(self.units_of_edge):
            for key in units:
                self.edges_needing.setdefault(key, []).append(edge_id)

    @classmethod
    def from_saved(cls, example, graph):
        """Rebuild from a run_regrasp_experiment example pickle and the
        (rebuilt) cheap graph it came from, without the arm."""
        from types import SimpleNamespace

        from arm_checker import ArmChecker, UnitResult
        units = {key: UnitResult(bool(ok), int(n), seconds=float(s))
                 for key, ok, n, s in zip(example["unit_keys"], example["unit_ok"],
                                          example["unit_ik_solves"], example["unit_seconds"])}
        stand_in = SimpleNamespace(graph=graph, results=units)
        edge_results = []
        for edge_id in range(len(graph.edges)):
            failed = next((k for k in ArmChecker.units_of_edge(stand_in, edge_id)
                           if not units[k].ok), None)
            edge_results.append((failed is None, failed))
        truth = cls(SimpleNamespace(units_of_edge=lambda i: ArmChecker.units_of_edge(stand_in, i),
                                    results=units), edge_results)
        assert np.array_equal(truth.edge_ok, example["edge_ok"]), "saved truth doesn't match the graph"
        return truth

    def edges_known_to_fail(self, failing_edges):
        """Every edge that must fail, given that these checked edges failed:
        each failed at a unit, and every edge needing that unit fails too."""
        known = set()
        for edge_id in failing_edges:
            known.update(self.edges_needing[self.failed_unit[edge_id]])
        return known

    def cost_of_checking(self, edge_ids):
        """(IK solves, seconds) to check these edges, paying for shared units once
        and stopping each edge at its first failing unit."""
        paid = set()
        for edge_id in edge_ids:
            for key in self.units_of_edge[edge_id]:
                paid.add(key)
                if not self.unit[key].ok:
                    break
        return (sum(self.unit[k].ik_solves for k in paid),
                sum(self.unit[k].seconds for k in paid))

    def score(self, plan: Plan):
        """Does the plan work on the arm? Returns (works, first failing edge id or None)."""
        for edge_id in plan.edge_ids:
            if not self.edge_ok[edge_id]:
                return False, edge_id
        return True, None


# ======================================================================
# The methods. Each returns (plan, edges it checked with the arm).
# ======================================================================

def baseline(graph):
    return dijkstra(graph), []


def check_first(graph, truth, edges_to_check):
    """Alternate 1: check the given edges, delete the ones that fail, Dijkstra."""
    failed = [i for i in edges_to_check if not truth.edge_ok[i]]
    failures = frozenset(truth.edges_known_to_fail(failed))
    return dijkstra(graph, known_failures=failures), list(edges_to_check)


def choose_riskiest(predicted, budget):
    """The `budget` fraction of edges with the lowest predicted success."""
    count = int(np.ceil(budget * len(predicted)))
    return list(np.argsort(predicted, kind="stable")[:count])


def choose_random(predicted, budget, rng):
    count = int(np.ceil(budget * len(predicted)))
    return list(rng.permutation(len(predicted))[:count])


def choose_regrasp_steps(graph):
    """Every pick, place and regrasp edge; no carries."""
    return [i for i, e in enumerate(graph.edges) if e.kind != "carry"]


def risk_weighted(graph, predicted, risk_weight):
    """Alternate 2: Dijkstra with cost + lambda * -ln(p)."""
    risk = -np.log(predicted)
    return dijkstra(graph, cost_of=lambda e: e.cost + risk_weight * risk[e.edge_id]), []


def lazy(graph, truth, predicted=None):
    """Extra: plan, check the plan's unchecked edges one at a time (in path
    order, or riskiest first if `predicted` is given), delete the first that
    fails, re-plan. Ends with a plan whose every edge passed, or no plan."""
    failures, passed, checked = set(), set(), []
    while True:
        plan = dijkstra(graph, known_failures=frozenset(failures))
        if not plan.success:
            return plan, checked
        to_check = [i for i in dict.fromkeys(plan.edge_ids) if i not in passed]
        if predicted is not None:
            to_check.sort(key=lambda i: predicted[i])
        found_failure = False
        for edge_id in to_check:
            checked.append(edge_id)
            if truth.edge_ok[edge_id]:
                passed.add(edge_id)
            else:
                failures.update(truth.edges_known_to_fail([edge_id]))
                found_failure = True
                break
        if not found_failure:
            return plan, checked


def reference(graph, truth):
    failures = frozenset(np.flatnonzero(~truth.edge_ok).tolist())
    return dijkstra(graph, known_failures=failures), list(range(len(graph.edges)))


def run_all_methods(graph, truth, predicted, rng):
    """Every method and setting on one maze. Returns a list of
    (method, setting, plan, edges checked)."""
    runs = [("baseline", "", *baseline(graph))]
    for budget in CHECK_BUDGETS:
        runs.append(("check riskiest", budget, *check_first(graph, truth,
                                                             choose_riskiest(predicted, budget))))
        runs.append(("check random", budget, *check_first(graph, truth,
                                                           choose_random(predicted, budget, rng))))
    runs.append(("check regrasp steps", "", *check_first(graph, truth,
                                                          choose_regrasp_steps(graph))))
    for weight in RISK_WEIGHTS:
        runs.append(("risk-weighted", weight, *risk_weighted(graph, predicted, weight)))
    runs.append(("lazy", "path order", *lazy(graph, truth)))
    runs.append(("lazy", "riskiest first", *lazy(graph, truth, predicted)))
    runs.append(("reference", "", *reference(graph, truth)))
    return runs
