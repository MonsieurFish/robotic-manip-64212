"""
The wall predictor: how likely each cheap-graph edge is to pass the arm check,
from the reach table plus the arm's shape (wall_table.py) against the maze's
walls.

For each hand pose an edge visits, the nearest wall-table cell gives the arm
shapes the checker's IK starting guesses lead to there, turned to the hand's
azimuth. Each shape is laid over the maze's height map:
    violation = max over the shape's points of (wall top under it - point height)
(positive: that point is inside a wall). Per edge:
    link_clearance  the checker's first-choice shape, iiwa links: the smallest
                    signed distance from its points to a wall (m; negative =
                    inside a wall), worst over the edge
    body_clearance  the same, gripper body
    clear_fraction  of all IK shapes found, the fraction with no violation (worst)
    no_ik           some pose of the edge has no IK solution in the table
    reach_risk      -ln p from the reach table (predict_edge_success)
    tall_distance   hand to the nearest tall wall (m; the "nearby wall" baseline)
A logistic regression for each edge kind, fitted on ground truth, turns these
into a calibrated p(pass).

Features for every maze of run_per_wall_experiment.py (rebuilds each graph):
    .venv/bin/python wall_predictor.py --workers 6
        -> results_perwall/features/<maze>.npz
"""

import argparse
import glob
import multiprocessing
import os
import pickle

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from shapely.geometry import Polygon

RESULTS = "results_perwall"
FEATURES = os.path.join(RESULTS, "features")
CELL = 0.01            # m, height-map resolution
FAR = 0.5              # m; clearances (and tall-wall distances) capped here
FEATURE_NAMES = ("link_clearance", "body_clearance", "clear_fraction", "no_ik",
                 "reach_risk", "tall_distance")


# ----------------------------------------------------------------------
# Height map
# ----------------------------------------------------------------------
class HeightMap:
    """Wall-top height on a CELL grid (0 on the open floor), and for every
    cell the distance to the nearest wall cell and that wall's height."""

    def __init__(self, layout, cell=CELL):
        names = list(layout.walls)
        polys = [Polygon(layout.walls[n]) for n in names]
        lo = np.min([p.bounds[:2] for p in polys], axis=0) - 0.05
        hi = np.max([p.bounds[2:] for p in polys], axis=0) + 0.05
        self.origin, self.cell = lo, cell
        nx, ny = np.ceil((hi - lo) / cell).astype(int)
        top = np.zeros((ny, nx))
        for name, poly in zip(names, polys):
            x0, y0, x1, y1 = poly.bounds
            j0, i0 = np.floor((np.array([x0, y0]) - lo) / cell).astype(int)
            j1, i1 = np.ceil((np.array([x1, y1]) - lo) / cell).astype(int)
            xs = lo[0] + (np.arange(j0, j1 + 1) + 0.5) * cell
            ys = lo[1] + (np.arange(i0, i1 + 1) + 0.5) * cell
            X, Y = np.meshgrid(xs, ys)
            inside = shapely.contains_xy(poly, X, Y)
            block = top[i0:i1 + 1, j0:j1 + 1]
            block[inside[:block.shape[0], :block.shape[1]]] = np.maximum(
                block[inside[:block.shape[0], :block.shape[1]]], layout.wall_height(name))
        self.top = top
        self.distance, (ni, nj) = distance_transform_edt(top <= 0, sampling=cell,
                                                         return_indices=True)
        self.nearest_top = top[ni, nj]

    def clearance(self, p):
        """Signed distance (m) from points (N, 3) to the walls, roughly:
        over a wall, height above its top (negative: inside it); elsewhere the
        distance to the nearest wall, counting how far above its top."""
        j = np.clip(np.floor((p[:, 0] - self.origin[0]) / self.cell).astype(int), 0,
                    self.top.shape[1] - 1)
        i = np.clip(np.floor((p[:, 1] - self.origin[1]) / self.cell).astype(int), 0,
                    self.top.shape[0] - 1)
        d, top = self.distance[i, j], self.nearest_top[i, j]
        above = p[:, 2] - top
        return np.where(d > 0, np.hypot(d, np.maximum(above, 0.0)), above)

    def at(self, xy):
        j = np.floor((xy[:, 0] - self.origin[0]) / self.cell).astype(int)
        i = np.floor((xy[:, 1] - self.origin[1]) / self.cell).astype(int)
        ok = (i >= 0) & (i < self.top.shape[0]) & (j >= 0) & (j < self.top.shape[1])
        out = np.zeros(len(xy))
        out[ok] = self.top[i[ok], j[ok]]
        return out


# ----------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------
class EdgeFeatures:
    def __init__(self, layout, graph, table, hover, low_wall):
        from arm_checker import resample
        self.resample = resample
        self.graph, self.table, self.map = graph, table, HeightMap(layout)
        # Levels the checker visits at a vertex: holding, on the floor, rises up to hover.
        self.vertex_levels = [k for k, name in enumerate(table.level_names)
                              if not name.startswith("raise_") or table.level_raise[k] <= hover + 1e-6]
        self.carry_level = table.level_names.index("carry")
        names = [n for n in layout.walls if layout.wall_height(n) > low_wall + 1e-6]
        self.tall = shapely.STRtree([Polygon(layout.walls[n]) for n in names]) if names else None
        self._vertex = {}

    def _poses(self, poses, grasp, flip, levels):
        """(link_clearance, body_clearance, clear_fraction, no_ik) worst over
        poses (N, 3) x levels."""
        from reach_table import hand_of
        xy, yaw = hand_of(poses, grasp, flip)
        I, J, azimuth = self.table.cell(xy, yaw)
        worst_link = worst_body = FAR
        clear, no_ik = 1.0, False
        for n_pose in range(len(I)):
            for k in levels:
                found = 0
                n_clear = 0
                first = self.table.first_seed[I[n_pose], J[n_pose], k]
                if first < 0:
                    no_ik = True
                    continue
                for s, shape in enumerate(self.table.shape_of[I[n_pose], J[n_pose], k]):
                    if shape < 0:
                        continue
                    found += 1
                    p, link = self.table.shape_points(shape, azimuth[n_pose])
                    gap = self.map.clearance(p)
                    n_clear += gap.min() > 0
                    if s == first:
                        if link.any():
                            worst_link = min(worst_link, gap[link].min())
                        if (~link).any():
                            worst_body = min(worst_body, gap[~link].min())
                clear = min(clear, n_clear / found)
        return float(min(worst_link, FAR)), float(min(worst_body, FAR)), clear, no_ik

    def vertex(self, node):
        if node not in self._vertex:
            v = self.graph.vertex(node)
            self._vertex[node] = self._poses(np.array([v.pose]), v.grasp, v.flip,
                                             self.vertex_levels)
        return self._vertex[node]

    def tall_distance(self, poses, grasp, flip):
        from reach_table import hand_of
        if self.tall is None:
            return FAR
        xy, _ = hand_of(poses, grasp, flip)
        points = shapely.points(xy)
        _, d = self.tall.query_nearest(points, return_distance=True, all_matches=False)
        return float(min(np.min(d), FAR))

    def edge(self, edge_id):
        e = self.graph.edges[edge_id]
        nodes = [n for n in (e.u, e.v) if self.graph.vertex(n).pose is not None]
        parts = [self.vertex(n) for n in nodes]
        g = self.graph.vertex(nodes[0])
        if e.kind == "carry":
            poses = self.resample(e.path)
            parts.append(self._poses(poses, g.grasp, g.flip, [self.carry_level]))
        else:
            poses = np.array([self.graph.vertex(n).pose for n in nodes])
        if e.kind == "regrasp":
            distance = min(self.tall_distance(np.array([self.graph.vertex(n).pose]),
                                              self.graph.vertex(n).grasp, self.graph.vertex(n).flip)
                           for n in nodes)
        else:
            distance = self.tall_distance(poses, g.grasp, g.flip)
        return (min(p[0] for p in parts), min(p[1] for p in parts),
                min(p[2] for p in parts), any(p[3] for p in parts), distance)


def maze_features(example_path, table_path=None):
    """Rebuild one maze of run_per_wall_experiment.py and compute every edge's
    features. Saves FEATURES/<maze>.npz."""
    import demo_tall_walls as demo   # noqa: F401
    from run_per_wall_experiment import build_per_wall_maze, job_name
    from wall_table import TABLE_FILE, WallTable, per_wall_env

    with open(example_path, "rb") as f:
        example = pickle.load(f)
    fraction, radius, seed = example["job"]
    env = per_wall_env()
    _, layout, graph = build_per_wall_maze(fraction, radius, seed, env)
    assert len(graph.edges) == len(example["edge_ok"]), "rebuilt graph differs from the saved one"
    hover = demo.set_hover_above_walls(env, layout.tallest_wall())
    features = EdgeFeatures(layout, graph, WallTable(table_path or TABLE_FILE), hover,
                            env.wall_height)
    rows = np.array([features.edge(i) for i in range(len(graph.edges))], float)
    out = os.path.join(FEATURES, job_name(*example["job"]) + ".npz")
    np.savez(out, link_clearance=rows[:, 0], body_clearance=rows[:, 1],
             clear_fraction=rows[:, 2], no_ik=rows[:, 3], tall_distance=rows[:, 4],
             reach_p=example["predicted"], kind=example["edge_kind"],
             edge_ok=example["edge_ok"], seed=seed, fraction=fraction, radius=radius)
    return out


# ----------------------------------------------------------------------
# Calibration: one logistic regression per edge kind
# ----------------------------------------------------------------------
def design(f):
    """Feature matrix (N, d) from a features dict / npz."""
    return np.column_stack([np.asarray(f["link_clearance"]) * 100,   # cm
                            np.asarray(f["body_clearance"]) * 100,
                            f["clear_fraction"], f["no_ik"],
                            -np.log(np.asarray(f["reach_p"])),
                            np.minimum(np.asarray(f["tall_distance"]), FAR) * 100,   # cm
                            np.ones(len(f["kind"]))])


def fit_logistic(X, y, l2=1e-2):
    def loss(w):
        z = X @ w
        nll = np.sum(np.logaddexp(0, z) - y * z)
        return nll / len(y) + l2 * np.sum(w[:-1] ** 2)

    def grad(w):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y) / len(y)
        g[:-1] += 2 * l2 * w[:-1]
        return g
    return minimize(loss, np.zeros(X.shape[1]), jac=grad, method="L-BFGS-B").x


class WallPredictor:
    """One logistic regression per edge kind on the (standardized) features.
    use: which of FEATURE_NAMES to use (default all)."""

    def __init__(self, use=FEATURE_NAMES):
        self.columns = [FEATURE_NAMES.index(n) for n in use] + [len(FEATURE_NAMES)]

    def _X(self, features):
        return design(features)[:, self.columns]

    def fit(self, features):
        """features: dict of concatenated arrays (as load_features gives)."""
        X, y, kinds = self._X(features), features["edge_ok"].astype(float), features["kind"]
        self.mean, self.std = X[:, :-1].mean(0), X[:, :-1].std(0) + 1e-9
        X = np.column_stack([(X[:, :-1] - self.mean) / self.std, X[:, -1]])
        self.weights = {}
        for kind in np.unique(kinds):
            m = kinds == kind
            if y[m].min() == y[m].max():        # all pass (or all fail): a constant
                self.weights[kind] = np.r_[np.zeros(X.shape[1] - 1), 6.0 if y[m][0] else -6.0]
            else:
                self.weights[kind] = fit_logistic(X[m], y[m])
        return self

    def predict(self, features):
        X, kinds = self._X(features), np.asarray(features["kind"])
        X = np.column_stack([(X[:, :-1] - self.mean) / self.std, X[:, -1]])
        p = np.full(len(kinds), 0.5)
        for kind, w in self.weights.items():
            m = kinds == kind
            p[m] = 1 / (1 + np.exp(-(X[m] @ w)))
        return np.clip(p, 1e-6, 1 - 1e-6)


def load_features(paths):
    """Concatenate feature files into one dict of arrays (plus 'maze': index)."""
    parts = [dict(np.load(p, allow_pickle=True)) for p in paths]
    out = {k: np.concatenate([np.broadcast_to(d[k], len(d["kind"])) for d in parts])
           for k in parts[0]}
    out["maze"] = np.concatenate([np.full(len(d["kind"]), i) for i, d in enumerate(parts)])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--table", default=None)
    parser.add_argument("--examples", default=os.path.join(RESULTS, "regrasp_examples"))
    args = parser.parse_args()
    os.makedirs(FEATURES, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.examples, "f*.pkl")))
    with multiprocessing.Pool(args.workers, maxtasksperchild=4) as pool:
        for out in pool.imap_unordered(_features_job, [(p, args.table) for p in paths]):
            print(out, flush=True)


def _features_job(job):
    return maze_features(*job)


if __name__ == "__main__":
    main()
