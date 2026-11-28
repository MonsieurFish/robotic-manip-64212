# Regrasping through a maze

Drake code for the 6.4212 project: carry a 30 × 5 × 5 cm block from a start pocket
to a goal pocket through corridors that are too narrow to turn in, regrasping in the
square "bay" at the corner. So far: the environment, plus the **no-regrasp baseline**
(iiwa + WSG gripper), with a benchmark, figures and a physics demo. See
[Baseline](#baseline-no-regrasp) below.

![default environment](top_down.png)

## Setup (once)

From this folder (`environment/` in the repo):

```bash
uv venv .venv --python 3.13          # or: python3.13 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
```

## Run

From this folder, with the venv activated (`source .venv/bin/activate`):

```bash
python show_in_meshcat.py            # 3D viewer: open the printed localhost URL
python show_in_meshcat.py --seed 7   # a randomized environment
python plot_top_down.py              # top-down picture -> top_down.png
python plot_top_down.py --gallery --out top_down_gallery.png   # 9 random ones
```

`show_in_meshcat.py` also simulates 2 s of gravity and prints how far the block
moved. It should be 0.00 mm. A big jump would mean the block started inside a wall.

## Files (read in this order)

| File | What it does |
|---|---|
| `environment_params.py` | **Every number** (block, corridors, bay, walls, roofs, placement) in one dataclass, plus `sample_random_params(seed)` for randomized environments. |
| `maze_layout.py` | Turns the params into a 2D floor plan of named shapes: open areas, walls, roofs, block start/goal. No Drake here. |
| `drake_environment.py` | `add_environment_to_plant(plant, layout)`: adds the floor plan to a Drake `MultibodyPlant` as 3D collision + visual geometry. |
| `show_in_meshcat.py` | Opens the environment in Drake's 3D viewer. |
| `plot_top_down.py` | Draws the floor plan from above, like the proposal figures. |

Baseline files are listed in the [Baseline](#baseline-no-regrasp) section.

## Using it from robot / planning code

```python
from pydrake.all import AddMultibodyPlantSceneGraph, DiagramBuilder
from environment_params import EnvironmentParams
from maze_layout import make_two_segment_layout
from drake_environment import add_environment_to_plant

builder = DiagramBuilder()
plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.001)
env = add_environment_to_plant(plant, make_two_segment_layout(EnvironmentParams()))
# ... add the iiwa + gripper to the same plant here ...
plant.Finalize()

env.block                  # the block's RigidBody (a free body)
env.block_start_pose       # RigidTransform, block pose in world at the start
env.block_goal_pose        # RigidTransform, block pose in world at the goal
env.layout.open_space      # 2D shapely polygon of where the block may go
env.layout.corridor_heading  # {"A": angle, "B": angle}, from bay center toward each dead end
```

## How the geometry is built

1. **Open areas.** The bay is a square. Each corridor is a rectangle running from the
   bay center out to its dead end. Together they are "where the block may be".
2. **Walls** are generated automatically: grow the open area outward by the wall
   thickness, subtract the open area, and what's left is a wall ring 2 cm thick.
   Drake collision shapes must be convex, so the ring is cut into triangles. Each
   triangle becomes a 3-sided prism. This works for any corner angle and any number
   of corridors, so composed mazes (proposal Fig 2) can reuse it.
3. **Roofs** over the dead ends of both the start and the goal corridor, resting on
   the wall tops, so the gripper can't reach the covered part of the block when
   picking it up or setting it down.
4. **Block** is a free body lying in the start pocket. A see-through green "ghost"
   shows the goal.

World frame: the iiwa base will sit at the origin (dark disk), and the floor top is z = 0.
Both corridors open back toward the robot.

## Randomized variables (proposal §Experimental Setup)

| Variable | Range |
|---|---|
| Start roof length | 0 to 22 cm (always leaves ≥ 10 cm of block uncovered so a grasp exists) |
| Goal roof length | 0 to 22 cm, drawn separately from the start roof (same limit) |
| Bay size | 30–42 cm |
| Corner angle | 60–150° (below ~60° the two corridors start to merge) |
| Start corridor | A or B |

## Assumptions to check as a team

- **Corridor width = 10 cm**, not "barely wider than 5 cm". A top-down pinch puts the
  two WSG fingers (1.2 cm thick each) *beside* the block inside the corridor, so about
  9 cm is the minimum. The block still can't rotate more than ~10° in a corridor.
- **Wall height = 8 cm.** The gripper's palm (14.6 cm across) is wider than the
  corridor, so it must stay above the walls while the 8.2 cm fingers reach down.
- **The height limit is a rule, not an object.** `max_block_lift = 2 cm` (block bottom
  above the floor) is stored in the params for the planner to enforce. Nothing in
  the scene blocks it.
- **Where the robot base goes.** This environment assumes the iiwa base at the world
  origin. Hailey's `scene/scene.py` welds it at (0, −0.5, 0), rotated 180°. Pick one
  convention before combining them.
- **Reachability: the problem is the near side, not the far side.** The baseline
  benchmark shows that when a pocket ends up closer than about 0.40 m to the robot
  base (which happens at sharp corners, below about 90°), the iiwa can't reach straight
  down to it. The far side of the bay was never a problem. See figure 4.
- **Contact model:** hydroelastic (slightly soft block, rigid scenery), so flat faces
  touch over a patch instead of at a point.

## Baseline (no regrasp)

The baseline picks one grasp and never lets go. Every grasp position along the
block (1 cm apart) is run through the same two planners, which the regrasp methods
can reuse later:

1. **Block path** (`block_path_planner.py`): while carried, the block's pose is just
   x, y and heading. The planner grids that space, marks every pose where the block
   and fingers fit inside the corridors with the palm clear of the roofs, and searches
   for the shortest route from start to goal.
2. **Arm** (`arm_planner.py`): inverse kinematics for the iiwa along that route
   (pick up, carry, set down), checked by Drake's collision checker with the held
   block attached to the gripper.

From that sweep come both baselines: **random grasp** (the policy: pick an
uncovered grasp at random) and **best single grasp** (succeeds if any grasp works).
If even the best single grasp fails, the maze really needs a regrasp.

| File | What it does |
|---|---|
| `robot.py` | Adds the iiwa 7 + WSG gripper. Gripper measurements, and where the gripper must be to pinch the block at a given grasp position. |
| `block_path_planner.py` | The block-path planner described above (x, y, heading grid, then search). |
| `arm_planner.py` | IK + collision checking for the full pick, carry and place motion. |
| `baseline.py` | Runs both planners for every grasp; `random_grasp_baseline()` is the policy itself. |
| `run_baseline_benchmark.py` | 200 random mazes + a corner-angle × bay-size grid, in parallel; saves `results/baseline_grasps.csv`. |
| `make_baseline_figures.py` | Makes `figures/fig1`–`fig5` and `results/baseline_summary.csv`. |
| `simulate_baseline.py` | Runs one baseline plan in full physics (a Drake systems diagram: trajectory sources → plant PD controllers → Meshcat recording). Saves `figures/baseline_demo.html`. |

```bash
python run_baseline_benchmark.py     # ~3 min on 10 cores
python make_baseline_figures.py
python simulate_baseline.py          # default maze; try --env-seed 4 or --grasp -0.14
```

Possible outcomes for a grasp: **covered at start** (palm would be under the start roof,
so it's not a candidate), **stuck in the maze**, **covered at goal** (gets there,
but the palm would be under the goal roof), **arm can't reach**, **arm hits the maze**,
or **success**.

### Results (200 random mazes)

| | All 200 mazes | 145 mazes with both pockets ≥ 0.40 m from the robot |
|---|---|---|
| Random grasp (baseline policy) | 66% | 82% |
| Best single grasp | 92% | 99% |

- **Most failures in sharp-corner mazes are reach failures, not maze failures.**
  Below about 90°, both pockets sit 0.31–0.40 m from the robot base, where the iiwa
  can't reach straight down. 15 of the 17 mazes that no single grasp can solve are
  of this kind; a regrasp wouldn't help there either.
- **Otherwise, the one real failure is "covered at goal"** (17% of random grasps): the
  block arrives, but the chosen grasp sits under the goal roof.
- **The current random mazes almost never force a regrasp.** With bays ≥ 30 cm the
  block can turn round completely in the bay, so some single grasp almost always
  works (99% of reachable mazes). Figure 5 shows where regrasps *are* forced:
  shallow corners (120–150°) with bays under about 32 cm, when both roofs are 15 cm.
- **The plans hold up in physics.** In the full simulation the block (held only by
  finger friction) ends 0.1 cm from the goal without touching a wall, for grasps
  at the block's center and its end, and in random mazes.

![baseline success rates](figures/fig2_success_rates.png)

## Regrasp experiment (ring mazes)

The project's current scope (Nov 27): build the regrasp graph **cheaply** (block and
gripper footprints only, no arm), then compare three ways to plan on it, by how
often the plan fails on the real iiwa:

1. **Baseline:** plain Dijkstra on the cheap graph, no arm checks.
2. **Alternate 1, check first:** check some edges with the arm (riskiest first,
   random, or only the regrasp steps), delete the ones that fail, then Dijkstra.
3. **Alternate 2, risk-weighted Dijkstra:** no checks; each edge costs
   `cost + λ · (−ln p)`, where `p` is the reach table's predicted chance it works.

Lazy Dijkstra (plan, check the plan, re-plan) and "check everything" are reported
as reference points. The write-up, with every choice explained, is
`paper/regrasp_paper.tex`.

| File | What it does |
|---|---|
| `ring_layout.py` | Random ring mazes around the robot base, like Hailey's `ring_noflip`: roofed start/goal pockets, square bays, optional low **gates** that force a regrasp. |
| `regrasp_map.py` | Raymond's graph interface (`RegraspNode`, `RegraspEdge`, `RegraspMap`, "move"/"regrasp" edges), extended with poses and an adjacency table. |
| `cheap_graph.py` | The cheap graph, following the progress report: flood fill, per-grasp pieces, regrasp spots where two grasps share a pose (and the fingers have room to open). Vertex = (piece, spot, wrist orientation). |
| `arm_checker.py` | The real arm check for one edge (IK, collisions, no joint jumps), built from `arm_planner.py`. Each vertex stores one arm configuration so edge checks are independent. |
| `reach_table.py` | One-time IK table over (distance from base, hand yaw); gives each edge a predicted success `p`. Run once: writes `results/reach_table.npz`. |
| `search_methods.py` | Raymond's Dijkstra, extended, plus every method above and how check costs are counted. |
| `run_regrasp_experiment.py` | 120 random ring mazes: build, check every edge (ground truth), run every method. Writes `results/regrasp_*.csv`. |
| `make_regrasp_figures.py` | `figures/fig6`–`fig10`, `results/regrasp_summary.csv` and `results/regrasp_numbers.txt` (every number quoted in the paper). |

```bash
python reach_table.py                 # ~10 s, once
python run_regrasp_experiment.py      # ~25 min on 6 cores (python run_regrasp_experiment.py --quick to test)
python make_regrasp_figures.py
cd paper && latexmk -pdf regrasp_paper.tex
```

Two large outputs are left out of the repo (see `.gitignore`); the scripts rebuild them:

- `results/regrasp_examples/`: one file per maze with its full ground truth
  (every check's result), so methods can be re-scored without re-checking. Only
  `maze_005.pkl`, the maze drawn in Fig. 6, is in the repo; the other 100
  (85 MB) come from `run_regrasp_experiment.py`.
- `figures/baseline_demo*.html`: Meshcat recordings of the physics demo
  (8 MB each), from `simulate_baseline.py`.
