"""
Rendered figure of why the 2D regrasp map fails: a plain-Dijkstra grasp pose
whose iiwa wrist (link 6) collision box is inside a 25 cm wall, next to the
nearest grasp pose of the best arm-feasible plan, which clears it.

    figures/fig15_wall_collision.png / .pdf

The paper's figure is the deepest box collision among plain Dijkstra's failing
grasp poses over all mazes (link 6 box 14.6 mm into the wall):

    ./render_env.sh make_collision_render.py --maze 0.5 0.5 3 --vertex 1560

Collisions here are against the checker's box model of the iiwa
(iiwa7_with_box_collision.sdf). The visible link meshes do not touch the wall.

Step 1 (slow, cached in results_perwall/collision_render.pkl): build the maze
and its map, find the first failing vertex of plain Dijkstra's plan and the
nearest vertex of the reference (fully checked) plan, and solve IK for both.
Step 2: render both with Drake's VTK renderer (shadows, 2x supersampled).

Drake needs EGL for rendering. Inside the python312 container there is none,
so bind the host's Mesa (llvmpipe) in; run it with render_env.sh next to this file.
"""
import argparse
import os
import pickle

import numpy as np

MAZE = (0.5, 0.5, 24)
CACHE = os.path.join("results_perwall", "collision_render.pkl")
OUT = os.path.join("figures", "fig15_wall_collision")


# ======================================================================
# Step 1: the two arm configurations
# ======================================================================
def extract(vertex=None):
    import demo_tall_walls as demo
    from arm_checker import ArmChecker
    from arm_planner import gripper_pose
    from make_method_figures import colliding_bodies
    from robot import CARRY_LIFT
    from run_per_wall_experiment import build_per_wall_maze, job_name

    _, layout, graph = build_per_wall_maze(*MAZE)
    demo.set_hover_above_walls(layout.params, layout.tallest_wall())
    checker = ArmChecker(layout, graph)
    with open(os.path.join("results_perwall", "regrasp_examples",
                           job_name(*MAZE) + ".pkl"), "rb") as f:
        ex = pickle.load(f)

    def plan_vertices(name):
        out = []
        for i in ex["plans"][name]:
            for v in (ex["edge_u"][i], ex["edge_v"][i]):
                if v not in out:
                    out.append(int(v))
        return out

    bad = vertex
    for i in ex["plans"]["baseline"]:
        for uk in ex["edge_units"][i]:
            key = ex["unit_keys"][uk]
            if key[0] == "vertex" and not ex["unit_ok"][uk] and bad is None:
                bad = int(key[1])
    p_bad = np.array(graph.vertex(bad).pose)

    def solve(n):
        X_BG, pose = checker._grasp_and_pose(n)
        q, _ = checker.solve_hand_pose(gripper_pose(pose, CARRY_LIFT, 0.0, X_BG, layout.params),
                                       checker.closed)
        return q, X_BG, pose

    q_bad, X_bad, _ = solve(bad)
    hits = colliding_bodies(checker, q_bad, X_bad)

    # Reference-plan vertex nearest the failing one that is collision free.
    ref_vs = sorted([n for n in plan_vertices("reference")
                     if np.ndim(graph.vertex(n).pose) == 1 and graph.vertex(n).grasp is not None],
                    key=lambda n: np.linalg.norm(np.array(graph.vertex(n).pose)[:2] - p_bad[:2]))
    good = q_good = X_good = None
    for n in ref_vs[:12]:
        q, X, _ = solve(n)
        if q is not None and not colliding_bodies(checker, q, X):
            good, q_good, X_good = n, q, X
            break
    clear = checker.arm.checker.CalcRobotClearance(q_good, 0.2)
    plant = checker.arm.checker.plant()
    focus_body = min(hits, key=hits.get)
    link6 = min(d for b, d in zip(clear.robot_indices(), clear.distances())
                if plant.get_body(b).name() == focus_body)

    rec = dict(bad=bad, good=good, q_bad=q_bad, q_good=q_good, X_bad=X_bad, X_good=X_good,
               pose_bad=p_bad, pose_good=np.array(graph.vertex(good).pose),
               grasp_bad=graph.vertex(bad).grasp, grasp_good=graph.vertex(good).grasp,
               hits=hits, good_link6_clearance=link6,
               maze=MAZE, body=focus_body)
    with open(CACHE, "wb") as f:
        pickle.dump(rec, f)
    print({k: v for k, v in rec.items() if not k.startswith(("q_", "X_"))})
    return rec


# ======================================================================
# Step 2: rendering
# ======================================================================
def look_at(eye, target):
    from pydrake.all import RigidTransform, RotationMatrix
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return RigidTransform(RotationMatrix(np.column_stack([x, y, z])), eye)


class Scene:
    """Maze + iiwa + WSG + held block, with a VTK renderer."""

    def __init__(self, layout, highlight_hits=(), see_through=None):
        import drake_environment as de
        from pydrake.all import (AddMultibodyPlantSceneGraph, Box, DiagramBuilder,
                                 LightParameter, MakeRenderEngineVtk, RenderEngineVtkParams, Rgba)
        from robot import add_iiwa_and_gripper

        # A calmer palette for print.
        de.FLOOR_COLOR = np.array([0.93, 0.93, 0.92, 1.0])
        de.OPEN_AREA_COLOR = np.array([0.86, 0.91, 0.97, 1.0])
        de.WALL_COLOR = np.array([0.80, 0.83, 0.88, 1.0])
        de.TALL_WALL_COLOR = np.array([0.42, 0.48, 0.60, 1.0])
        de.ROOF_COLOR = np.array([0.95, 0.65, 0.25, 0.35])
        de.ROBOT_BASE_COLOR = np.array([0.35, 0.35, 0.35, 1.0])
        de.GOAL_MARKER_COLOR = np.array([0.35, 0.65, 0.30, 0.0])
        orig_prism = de.add_fixed_prism

        def prism(plant, name, footprint, height, color):
            if see_through is not None and see_through(name, footprint, height):
                color = np.r_[color[:3], 0.45]
            orig_prism(plant, name, footprint, height, color)
        de.add_fixed_prism = prism

        builder = DiagramBuilder()
        self.plant, self.sg = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
        self.env = de.add_environment_to_plant(self.plant, layout)
        de.add_fixed_prism = orig_prism
        self.iiwa, self.wsg = add_iiwa_and_gripper(self.plant)
        # Red shell around each colliding robot body's collision geometry.
        inspector = self.sg.model_inspector()
        for name in highlight_hits:
            body = self.plant.GetBodyByName(name)
            for gid in self.plant.GetCollisionGeometriesForBody(body):
                shape = inspector.GetShape(gid)
                if isinstance(shape, Box):
                    self.plant.RegisterVisualGeometry(
                        body, inspector.GetPoseInFrame(gid),
                        Box(shape.width() + 0.006, shape.depth() + 0.006, shape.height() + 0.006),
                        f"hit_{name}_{gid}", np.array([0.86, 0.12, 0.12, 0.55]))
        self.plant.Finalize()

        lights = [
            LightParameter(type="directional", color=Rgba(1.0, 0.98, 0.94), intensity=1.15,
                           direction=[0.35, 0.45, -1.0], frame="world"),
            LightParameter(type="directional", color=Rgba(0.85, 0.9, 1.0), intensity=0.55,
                           direction=[-0.6, -0.2, -0.6], frame="world"),
            LightParameter(type="point", color=Rgba(1, 1, 1), intensity=0.35,
                           position=[0, 0, 0], frame="camera"),
        ]
        params = RenderEngineVtkParams(backend="EGL", lights=lights,
                                       default_clear_color=[1.0, 1.0, 1.0],
                                       cast_shadows=True, shadow_map_size=4096)
        self.sg.AddRenderer("vtk", MakeRenderEngineVtk(params))
        self.diagram = builder.Build()
        self.ctx = self.diagram.CreateDefaultContext()
        self.pctx = self.plant.GetMyMutableContextFromRoot(self.ctx)
        self.G = self.plant.GetFrameByName("body", self.wsg)

    def set(self, q, X_BG):
        self.plant.SetPositions(self.pctx, self.iiwa, q[:7])
        self.plant.SetPositions(self.pctx, self.wsg, q[7:9])
        X_WG = self.plant.CalcRelativeTransform(self.pctx, self.plant.world_frame(), self.G)
        self.plant.SetFreeBodyPose(self.pctx, self.env.block, X_WG @ X_BG.inverse())

    def wrist_focus(self, body="iiwa_link_6"):
        """(wall name, point on `body`, point on the wall, signed distance) for
        the wall nearest that robot body; negative distance = inside."""
        qo = self.sg.get_query_output_port().Eval(self.sg.GetMyContextFromRoot(self.ctx))
        insp = self.sg.model_inspector()
        best = None
        for sd in qo.ComputeSignedDistancePairwiseClosestPoints(0.3):
            a, b = insp.GetName(sd.id_A), insp.GetName(sd.id_B)
            if f"::{body}_" not in a + b and not (a + b).startswith(f"{body}_") \
                    or not ("wall_" in a or "wall_" in b):
                continue
            if "wall_" in a:
                a, b = b, a
                ida, idb, p_A, p_B = sd.id_B, sd.id_A, sd.p_BCb, sd.p_ACa
            else:
                ida, idb, p_A, p_B = sd.id_A, sd.id_B, sd.p_ACa, sd.p_BCb
            if best is None or sd.distance < best[3]:
                X_WA = qo.GetPoseInWorld(ida)
                X_WB = qo.GetPoseInWorld(idb)
                best = (b.removesuffix("_collision"), X_WA @ p_A, X_WB @ p_B, sd.distance)
        return best

    def robot_section(self, origin, normal, u_axis):
        """Cut every robot / block collision box with the vertical plane through
        `origin` with unit `normal`; returns [(body name, (N, 2) polygon in
        (u, z))], u measured along `u_axis` from origin."""
        from pydrake.geometry import Box
        from scipy.spatial import ConvexHull
        qo = self.sg.get_query_output_port().Eval(self.sg.GetMyContextFromRoot(self.ctx))
        insp = self.sg.model_inspector()
        out = []
        for gid in insp.GetAllGeometryIds():
            name = insp.GetName(gid)
            if not name.endswith("collision") and "::" not in name:
                continue
            if name.startswith(("wall_", "floor", "roof")) or "roof" in name:
                continue
            shape = insp.GetShape(gid)
            if not isinstance(shape, Box) or insp.GetProximityProperties(gid) is None:
                continue
            X = qo.GetPoseInWorld(gid)
            h = np.array([shape.width(), shape.depth(), shape.height()]) / 2
            signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            corners = np.array([X @ (h * sgn) for sgn in signs])
            side = (corners - origin) @ normal
            pts = []
            for a in range(8):
                for b in range(a + 1, 8):
                    # box edges join corners that differ in exactly one sign
                    if np.count_nonzero(signs[a] != signs[b]) == 1 and side[a] * side[b] < 0:
                        t = side[a] / (side[a] - side[b])
                        pts.append(corners[a] + t * (corners[b] - corners[a]))
            if len(pts) >= 3:
                P = np.array([[(p - origin) @ u_axis, p[2]] for p in pts])
                try:
                    P = P[ConvexHull(P).vertices]
                except Exception:
                    continue
                body = self.plant.GetBodyFromFrameId(insp.GetFrameId(gid))
                out.append((body.name() if body is not None else name, P))
        return out

    def render(self, eye, target, width, height, fov_deg, ss=2):
        from PIL import Image
        from pydrake.all import (CameraInfo, ClippingRange, ColorRenderCamera, RenderCameraCore,
                                 RigidTransform)
        core = RenderCameraCore("vtk", CameraInfo(width * ss, height * ss, np.radians(fov_deg)),
                                ClippingRange(0.01, 20.0), RigidTransform())
        qo = self.sg.get_query_output_port().Eval(self.sg.GetMyContextFromRoot(self.ctx))
        X_WC = look_at(np.asarray(eye, float), target)
        img = qo.RenderColorImage(ColorRenderCamera(core, False),
                                  self.sg.model_inspector().world_frame_id(), X_WC)
        rgb = np.array(img.data)[..., :3]
        im = Image.fromarray(rgb).resize((width, height), Image.LANCZOS)
        return np.asarray(im), X_WC, CameraInfo(width, height, np.radians(fov_deg))


def project(p_W, X_WC, info):
    p = X_WC.inverse() @ np.asarray(p_W, float)
    return (info.focal_x() * p[0] / p[2] + info.center_x(),
            info.focal_y() * p[1] / p[2] + info.center_y())


def body_label(name):
    if name.startswith("iiwa_link_"):
        return "link " + name.split("_")[-1]
    return {"body": "gripper", "block": "block"}.get(name, name.replace("_", " "))


def main():
    global MAZE
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="recompute the cached poses")
    ap.add_argument("--maze", nargs=3, type=float, metavar=("FRACTION", "RADIUS", "SEED"),
                    help=f"maze to show (default {MAZE})")
    ap.add_argument("--vertex", type=int, help="failing vertex of plain Dijkstra's plan "
                    "(default: its first failing vertex)")
    args = ap.parse_args()
    if args.maze:
        MAZE = (args.maze[0], args.maze[1], int(args.maze[2]))
    cached = None
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            cached = pickle.load(f)
    if (args.refresh or cached is None or cached.get("maze") != MAZE
            or (args.vertex is not None and cached["bad"] != args.vertex)):
        rec = extract(args.vertex)
    else:
        rec = cached

    from run_per_wall_experiment import build_per_wall_maze
    _, layout, _ = build_per_wall_maze(*MAZE)
    print(f"bad vertex {rec['bad']} ({100 * rec['grasp_bad']:.0f} cm grasp), "
          f"good vertex {rec['good']} ({100 * rec['grasp_good']:.0f} cm grasp)")

    W, H = 760, 900            # main view
    os.makedirs("figures", exist_ok=True)
    panels = {}
    main_view = None
    for tag, q, X, hits in (("bad", rec["q_bad"], rec["X_bad"], rec["hits"]),
                            ("good", rec["q_good"], rec["X_good"], {})):
        probe = Scene(layout)
        probe.set(q, X)
        wall, p_link, p_wall, dist = probe.wrist_focus(rec["body"])
        focus = 0.5 * (p_link + p_wall)
        top = layout.wall_height(wall)
        print(f"  {tag}: {rec['body']} to {wall} ({100 * top:.0f} cm): {1000 * dist:+.1f} mm at "
              f"{np.round(focus, 3)}")

        # Cross-section across the wall at the wrist. The corridor walls run
        # along the block, so the block's heading gives the wall direction d;
        # u runs across the wall, positive from the pocket outward.
        pose = rec["pose_" + tag]
        d = np.array([np.cos(pose[2]), np.sin(pose[2]), 0.0])
        n = np.array([-d[1], d[0], 0.0])
        if np.dot(focus[:2] - pose[:2], n[:2]) < 0:
            n = -n
        origin = np.r_[focus[:2], 0.0]
        robot = probe.robot_section(origin, d, n)
        walls = wall_section(layout, origin, n)
        witness = [((p - origin) @ n, p[2]) for p in (p_link, p_wall)]
        del probe

        if main_view is None:
            # From outside the ring, high, looking back at the robot over the
            # pocket; both panels share this camera.
            radial = focus[:2] / np.linalg.norm(focus[:2])
            side = np.array([-radial[1], radial[0]])
            main_view = (np.r_[focus[:2] * 2.7 + side * 0.75, 1.3],
                         np.r_[focus[:2] * 0.65, 0.22])
            hit_xy = focus[:2]

        def see_through(name, footprint, height, c=hit_xy):
            from shapely.geometry import Point, Polygon
            return Polygon(footprint).distance(Point(c)) < 0.03

        sc = Scene(layout, highlight_hits=tuple(hits), see_through=see_through)
        sc.set(q, X)
        img, X_WC, info = sc.render(*main_view, W, H, 40)
        panels[tag] = dict(img=img, uv=project(focus, X_WC, info), robot=robot, walls=walls,
                           witness=witness, wall=wall, top=top, dist=dist,
                           body=rec["body"], label=body_label(rec["body"]))
        del sc

    compose(panels, rec)


def wall_section(layout, origin, u_axis, reach=0.5):
    """[(u0, u1, height)] where the line through origin along u_axis crosses walls."""
    from shapely.geometry import LineString, Polygon
    a, b = origin[:2] - reach * u_axis[:2], origin[:2] + reach * u_axis[:2]
    line = LineString([a, b])
    out = []
    for name, fp in layout.walls.items():
        cut = Polygon(fp).intersection(line)
        if cut.is_empty or cut.length < 1e-6:
            continue
        us = [(np.asarray(c) - origin[:2]) @ u_axis[:2] for c in cut.coords]
        out.append([min(us), max(us), layout.wall_height(name)])
    merged = []                       # join the triangles of one wall
    for u0, u1, h in sorted(out):
        if merged and u0 <= merged[-1][1] + 1e-6 and abs(h - merged[-1][2]) < 1e-6:
            merged[-1][1] = max(merged[-1][1], u1)
        else:
            merged.append([u0, u1, h])
    return [tuple(m) for m in merged]


def compose(panels, rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch, Polygon as MPoly, Rectangle
    from shapely.geometry import Polygon as SPoly, box as sbox

    RED, GREEN = "#c62828", "#2e7d32"
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "hatch.linewidth": 0.5})
    fig = plt.figure(figsize=(7.16, 2.85))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 0.62, 0.07, 1.0, 0.62], wspace=0.02,
                          left=0.004, right=0.99, top=0.92, bottom=0.09)
    titles = {"bad": f"(a) Plain Dijkstra's plan: {100 * rec['grasp_bad']:.0f} cm grasp",
              "good": f"(b) Arm-checked plan: {100 * rec['grasp_good']:.0f} cm grasp"}
    turn = abs((rec["pose_good"][2] - rec["pose_bad"][2] + np.pi) % (2 * np.pi) - np.pi)
    if np.linalg.norm(rec["pose_good"][:2] - rec["pose_bad"][:2]) < 0.01 and turn > 3.0:
        titles["good"] += ", block turned 180°"
    U0, U1, Z0, Z1 = -0.10, 0.075, 0.13, 0.365   # section window (m)
    for col, tag in ((0, "bad"), (3, "good")):
        P = panels[tag]
        color = RED if tag == "bad" else GREEN
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(P["img"])
        ax.set_axis_off()
        ax.set_title(titles[tag], fontsize=8.5, loc="left", pad=3, x=0.02)

        # --- Cross-section inset ---
        sx = fig.add_subplot(gs[0, col + 1])
        sx.set_xlim(U0, U1); sx.set_ylim(Z0, Z1); sx.set_aspect("equal")
        sx.set_facecolor("#fbfbfb")
        walls = []
        for u0, u1, h in P["walls"]:
            tall = h > 0.2
            r = Rectangle((u0, 0), u1 - u0, h, fc="#6b778d" if tall else "#c3cad6",
                          ec="#3d4554", lw=0.6, hatch="////", zorder=2)
            sx.add_patch(r)
            walls.append(sbox(u0, 0, u1, h))
        link6 = None
        for name, poly in P["robot"]:
            is6 = name == P["body"]
            if name == "block":
                fc, ec = "#5ea050", "#2f5f28"
            elif is6:
                fc, ec = ("#e8a29d" if tag == "bad" else "#f0b27a"), color
            else:
                fc, ec = "#d9d9d9", "#7a7a7a"
            sx.add_patch(MPoly(poly, closed=True, fc=fc, ec=ec, lw=0.9 if is6 else 0.5,
                               alpha=0.9, zorder=3 if not is6 else 4))
            if is6:
                link6 = SPoly(poly) if link6 is None else link6.union(SPoly(poly))
        if link6 is not None and tag == "bad":
            for w in walls:
                ov = link6.intersection(w)
                if not ov.is_empty and ov.area > 0:
                    geoms = getattr(ov, "geoms", [ov])
                    for g in geoms:
                        sx.add_patch(MPoly(np.asarray(g.exterior.coords), closed=True,
                                           fc=RED, ec="none", zorder=5))
        top = P["top"]
        sx.axhline(top, color="#3d4554", lw=0.5, ls=(0, (2, 2)), zorder=1)
        (ua, za), (ub, zb) = P["witness"]
        if P["dist"] < 0:
            note = f"{P['label']} is {-1000 * P['dist']:.0f} mm\ninside the wall"
        else:
            sx.annotate("", xy=(ua, za), xytext=(ub, zb),
                        arrowprops=dict(arrowstyle="<->", color=color, lw=0.8,
                                        shrinkA=0, shrinkB=0), zorder=6)
            note = f"{P['label']} clears the\nwall by {1000 * P['dist']:.0f} mm"
        sx.text(0.5, -0.03, note, transform=sx.transAxes, ha="center", va="top", fontsize=7.5,
                color=color)
        sx.text(U1 - 0.004, top + 0.003, "wall top", ha="right", va="bottom", fontsize=6,
                color="#3d4554", zorder=7)
        u_w = max(u1 for u0, u1, h in P["walls"] if u0 < 0.03 and u1 > -0.03)
        sx.text(u_w + 0.004, top - 0.03, f"{100 * top:.0f} cm\nwall", ha="left", va="top",
                fontsize=6, color="#3d4554", zorder=7)
        sx.text(0.03, 0.97, P["label"], transform=sx.transAxes, ha="left", va="top", fontsize=6,
                color=color, zorder=7)
        sx.set_xticks([]); sx.set_yticks([])
        for sp in sx.spines.values():
            sp.set_edgecolor(color); sp.set_linewidth(1.2)
        # 5 cm scale bar, top right
        sx.plot([U1 - 0.058, U1 - 0.008], [Z1 - 0.022] * 2, color="k", lw=1.0, zorder=7)
        sx.text(U1 - 0.033, Z1 - 0.018, "5 cm", ha="center", va="bottom", fontsize=5.8, zorder=7)

        u, v = P["uv"]
        bx = 40
        ax.add_patch(Rectangle((u - bx, v - bx), 2 * bx, 2 * bx, fill=False, ec=color, lw=1.1))
        for (yb, yz) in ((v - bx, 1.0), (v + bx, 0.0)):
            fig.add_artist(ConnectionPatch((u + bx, yb), (0, yz), "data", "axes fraction",
                                           axesA=ax, axesB=sx, color=color, lw=0.6, alpha=0.8))
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=300)
    print(f"Saved {OUT}.png/.pdf")


if __name__ == "__main__":
    main()
