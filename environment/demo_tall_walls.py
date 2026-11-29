"""
One ring maze in the "tall walls" regime (wide corridor, walls taller than
the gripper, so the wrist goes down into the corridor), planned with lazy
Dijkstra on the cheap graph, and the working plan played back in Meshcat.

Playback is kinematic (joint positions set frame by frame, the block moved
with the hand while held), not a physics simulation.

Changes from the main experiment, needed once the walls are taller than the
gripper (see probe_wall_height.py):
  - the grasp height is the 8 cm-wall one (fingers around the block, palm in
    the corridor), instead of "palm just above the wall tops";
  - the hover pose between regrasps is raised until the fingertips clear the
    wall tops, instead of a fixed 10 cm;
  - the cheap graph checks that the palm, not only the fingers, fits between
    the walls (the arm's links are still not modeled).

    .venv/bin/python demo_tall_walls.py --corridor 0.22 --wall 0.25 \
        --out figures/tall_walls_demo.html
"""

import argparse
import os
import time
from dataclasses import replace

import numpy as np
from pydrake.all import (AddMultibodyPlantSceneGraph, DiagramBuilder, MeshcatVisualizer,
                         MeshcatVisualizerParams, RigidTransform, StartMeshcat)

import robot
from robot import FINGERTIP_DEPTH, add_iiwa_and_gripper

# --- Grasp height: keep the 8 cm-wall grasp (must patch before X_BlockGripper is used) ---
_original_height = robot.gripper_height_above_block_center
robot.gripper_height_above_block_center = (
    lambda params: _original_height(replace(params, wall_height=0.08)))

# --- Cheap graph: the palm is now below the wall tops, so it must fit in the
#     open floor like the fingers do (the arm links are still not modeled) ---
import block_path_planner as bpp                      # noqa: E402
from robot import PALM_ACROSS, PALM_ALONG_BLOCK       # noqa: E402
_original_grid_init = bpp.ConfigurationGrid.__init__


def _grid_init_with_palm(self, layout, settings=bpp.PlannerSettings()):
    _original_grid_init(self, layout, settings)
    palm = [(0.0, 0.0, PALM_ALONG_BLOCK, PALM_ACROSS)]
    blocked = ~self.open_floor
    self.fingers_fit &= np.array([bpp.slide_footprint(blocked, palm, h, settings)
                                  for h in self.headings])


bpp.ConfigurationGrid.__init__ = _grid_init_with_palm

import arm_checker                                   # noqa: E402
from arm_checker import HOME, ArmChecker              # noqa: E402
from arm_planner import CARRY_LIFT, gripper_pose      # noqa: E402
from cheap_graph import build_cheap_graph             # noqa: E402
from drake_environment import add_environment_to_plant  # noqa: E402
from environment_params import EnvironmentParams     # noqa: E402
from ring_layout import (make_ring_layout, sample_ring_params,  # noqa: E402
                         sample_scaled_ring_params)
from search_methods import dijkstra                   # noqa: E402

WALL_CLEARANCE = 0.03     # fingertips this far above the wall tops at hover
JOINT_SPEED = 0.8         # rad/s for playback timing
FPS = 30


def set_hover_above_walls(params, top=None):
    """Make arm_checker's hover (and the rise to it) clear the wall tops
    (`top`: the tallest wall, if not params.wall_height)."""
    fingertip_z = (params.block_height / 2 + robot.gripper_height_above_block_center(params)
                   - FINGERTIP_DEPTH)
    top = params.wall_height if top is None else top
    hover = max(0.10, top + WALL_CLEARANCE - fingertip_z)
    arm_checker.HOVER_HEIGHT = hover
    arm_checker.RELEASE_RAISE_STEPS = tuple(np.arange(0.025, hover, 0.025)) + (hover,)
    return hover


# ======================================================================
# Lazy Dijkstra with on-demand arm checks
# ======================================================================
def lazy_plan(graph, checker, max_rounds=500):
    edges_needing = {}
    for edge_id in range(len(graph.edges)):
        for key in checker.units_of_edge(edge_id):
            edges_needing.setdefault(key, set()).add(edge_id)
    failures, passed = set(), set()
    for round_ in range(max_rounds):
        plan = dijkstra(graph, known_failures=frozenset(failures))
        if not plan.success:
            return None, round_
        bad = None
        for edge_id in dict.fromkeys(plan.edge_ids):
            if edge_id in passed:
                continue
            ok, key = checker.check_edge(edge_id)
            if ok:
                passed.add(edge_id)
            else:
                bad = key
                break
        if bad is None:
            return plan, round_ + 1
        failures |= edges_needing[bad]
        print(f"  round {round_ + 1}: {checker.results[bad].reason} at {bad[0]} -> "
              f"{len(failures)} edges ruled out", flush=True)
    return None, max_rounds


# ======================================================================
# Recording the motion of a plan
# ======================================================================
class Recorder:
    """Wraps the arm's IK so every accepted answer can be collected."""

    def __init__(self, checker):
        self.checker, self.qs = checker, []
        original = checker.arm.solve_ik

        def solve_ik(*args, **kwargs):
            q = original(*args, **kwargs)
            if q is not None:
                self.qs.append(q)
            return q
        checker.arm.solve_ik = solve_ik

    def rerun(self, key):
        """Run one check unit again from scratch; return the IK answers it made."""
        self.checker.results.pop(key, None)
        self.qs = []
        result = self.checker.check_unit(key)
        assert result.ok, (key, result.reason)
        return list(self.qs)


def plan_motion(plan, graph, checker):
    """The plan as a list of (q, holding, X_BG) frames."""
    rec = Recorder(checker)
    vq = lambda n: checker.results[("vertex", n)].q
    grasp = lambda n: checker._grasp_and_pose(n)[0]
    frames = [(checker.q_home, False, None)]

    def release_forward(n):
        # lowering (holding), opening, rising (not holding)
        qs = rec.rerun(("release", n))
        n_lower = 2
        return ([(q, True, grasp(n)) for q in qs[:n_lower]] +
                [(q, False, grasp(n)) for q in qs[n_lower:]])

    def transit(a, b):
        key = ("transit", a, b) if a == HOME else ("transit", *sorted((a, b)))
        ups = rec.rerun(key)
        q_a = checker.q_home if a == HOME else checker.results[("release", a)].q
        q_b = checker.results[("release", b)].q
        if a != HOME and (a, b) != tuple(sorted((a, b))):
            ups = ups[::-1]
        return [(q, False, None) for q in ups + [q_b]]

    for e in plan.edges:
        info = graph.edges[e.edge_id]
        if info.kind == "pick":
            n = info.v
            frames += transit(HOME, n)
            frames += [(q, h, X) for q, h, X in release_forward(n)[::-1]]   # descend, close, lift
            frames.append((vq(n), True, grasp(n)))
        elif info.kind == "place":
            frames += release_forward(info.u)
        elif info.kind == "regrasp":
            u, v = e.src, e.dst
            frames += release_forward(u)
            frames += transit(u, v)
            frames += [(q, h, X) for q, h, X in release_forward(v)[::-1]]
            frames.append((vq(v), True, grasp(v)))
        else:  # carry
            u, v = sorted((info.u, info.v))
            qs = rec.rerun(("carry", e.edge_id)) + [vq(v)]
            seq = [vq(u)] + qs
            if e.src != u:
                seq = seq[::-1]
            frames += [(q, True, grasp(e.src)) for q in seq[1:]]
    return frames


# ======================================================================
# Playback in Meshcat
# ======================================================================
def animate(layout, frames, out_path):
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    env = add_environment_to_plant(plant, layout)
    iiwa, wsg = add_iiwa_and_gripper(plant)
    plant.Finalize()
    meshcat = StartMeshcat()
    MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat,
                                   MeshcatVisualizerParams(publish_period=1 / FPS))
    diagram = builder.Build()
    context = diagram.CreateDefaultContext()
    pctx = plant.GetMyMutableContextFromRoot(context)
    G = plant.GetFrameByName("body", wsg)

    X_block = plant.GetFreeBodyPose(pctx, env.block)
    meshcat.StartRecording(frames_per_second=FPS, set_visualizations_while_recording=False)
    t = 0.0
    for (q0, _, _), (q1, holding, X_BG) in zip(frames[:-1], frames[1:]):
        steps = max(1, int(np.ceil(np.max(np.abs(q1[:7] - q0[:7])) / JOINT_SPEED * FPS)))
        for s in np.linspace(0, 1, steps + 1)[1:]:
            q = q0 + s * (q1 - q0)
            plant.SetPositions(pctx, iiwa, q[:7])
            plant.SetPositions(pctx, wsg, q[7:])
            if holding:
                X_block = plant.CalcRelativeTransform(pctx, plant.world_frame(), G) @ X_BG.inverse()
            plant.SetFreeBodyPose(pctx, env.block, X_block)
            context.SetTime(t)
            diagram.ForcedPublish(context)
            t += 1 / FPS
    meshcat.StopRecording()
    meshcat.PublishRecording()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(meshcat.StaticHtml())
    return t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corridor", type=float, default=0.22)
    parser.add_argument("--wall", type=float, default=0.25)
    parser.add_argument("--radius", type=float, default=0.60)
    parser.add_argument("--block-length", type=float, default=0.30)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--min-regrasps", type=int, default=1)
    parser.add_argument("--out", default=os.path.join("figures", "tall_walls_demo.html"))
    parser.add_argument("--tall-fraction", type=float, default=None,
                        help="block-scaled ring with this chance of tall walls per "
                             "corridor/bay (--wall is then the low height)")
    parser.add_argument("--tall-wall", type=float, default=0.25)
    args = parser.parse_args()

    env = replace(EnvironmentParams(), corridor_width=args.corridor, wall_height=args.wall,
                  block_length=args.block_length)
    hover = set_hover_above_walls(env)
    print(f"block {args.block_length} m, corridor {args.corridor} m, walls {args.wall} m, hover {hover:.3f} m above the grasp")
    for seed in args.seeds:
        try:
            if args.tall_fraction is None:
                ring = replace(sample_ring_params(seed, radius=args.radius), env=env, gates=(),
                               start_roof_length=0.0, goal_roof_length=0.0)
            else:
                ring = sample_scaled_ring_params(seed, env, radius=args.radius,
                                                 tall_fraction=args.tall_fraction,
                                                 tall_wall_height=args.tall_wall)
                print(f"seed {seed}: tall walls around {list(ring.tall_areas)}")
            layout = make_ring_layout(ring)
            graph = build_cheap_graph(layout)
        except ValueError as problem:
            print(f"seed {seed}: skipped ({problem})")
            continue
        set_hover_above_walls(env, layout.tallest_wall())
        cheap = dijkstra(graph)
        print(f"seed {seed}: cheap-graph plan: {cheap.regrasp_count} regrasps, "
              f"{len(cheap.edges)} edges")
        print(f"seed {seed}: {len(graph.edges)} edges; lazy planning...", flush=True)
        checker = ArmChecker(layout, graph)
        started = time.perf_counter()
        plan, rounds = lazy_plan(graph, checker)
        if plan is None:
            print(f"seed {seed}: no plan the arm can do ({rounds} rounds)")
            continue
        print(f"seed {seed}: plan works after {rounds} rounds, {plan.regrasp_count} regrasps, "
              f"{len(plan.edges)} edges, {time.perf_counter() - started:.0f} s; "
              f"edges checked {sum(1 for k in checker.results if k[0] == 'carry')} carries")
        if plan.regrasp_count < args.min_regrasps:
            print("  (fewer regrasps than wanted; trying the next seed)")
            continue
        reasons = {}
        for key, r in checker.results.items():
            if not r.ok:
                reasons[r.reason] = reasons.get(r.reason, 0) + 1
        print(f"  failing check units found on the way: {reasons}")
        frames = plan_motion(plan, graph, checker)
        seconds = animate(layout, frames, args.out)
        print(f"Saved {args.out} ({len(frames)} waypoints, {seconds:.0f} s of animation)")
        return
    print("No seed gave a working plan.")


if __name__ == "__main__":
    main()
