"""
The no-regrasp baselines.

`evaluate_every_grasp(layout)` tries every grasp position along the block
(1 cm apart) with the shared planners, and records what happened to each:

    block_path_planner.py   can the block + gripper get from start to goal?
            |
    arm_planner.py          can the iiwa follow that path without hitting anything?

From that table we get both baselines without any extra planning:

  * Random-grasp baseline: picks one of the grasps that is uncovered at the
    start, uniformly at random, and never lets go. Its success rate in an
    environment is the fraction of uncovered grasps that succeed.
    (`random_grasp_baseline` also runs it as an actual policy, for demos.)

  * Best-single-grasp baseline: succeeds if ANY grasp succeeds. If even this
    fails, the environment truly needs a regrasp.

Possible outcomes for a grasp (in the order they are checked):
    covered at start   - the palm would be under the start roof
    stuck in the maze  - block + gripper can't fit through the corridors
    covered at goal    - can get there, but the palm would be under the goal roof
    arm can't reach    - no IK solution somewhere (too close, too far, joint limits),
                         or the arm would have to jump to follow the path
    arm hits the maze  - the arm, gripper or block would hit a wall or roof
    success
"""

import time
from dataclasses import dataclass

import numpy as np

from arm_planner import ArmPlanner, ArmPlanResult
from block_path_planner import (COVERED_AT_START, SUCCESS, BlockPathResult,
                                ConfigurationGrid, plan_block_path)
from maze_layout import MazeLayout
from robot import grasp_positions_to_try


@dataclass
class GraspOutcome:
    grasp_position: float  # meters along the block from its center
    outcome: str           # one of the outcomes listed above
    progress: float        # how far through the maze the block got, 0 to 1
    block_path: BlockPathResult
    arm_plan: ArmPlanResult | None  # None if we never got to the arm stage
    seconds: float         # planning time for this grasp

    @property
    def uncovered_at_start(self) -> bool:
        return self.outcome != COVERED_AT_START

    @property
    def succeeded(self) -> bool:
        return self.outcome == SUCCESS


class BaselinePlanner:
    """Sets up the planners for one environment, then evaluates grasps."""

    def __init__(self, layout: MazeLayout):
        self.layout = layout
        self.grid = ConfigurationGrid(layout)
        self.arm = ArmPlanner(layout)

    def evaluate_grasp(self, grasp_position: float) -> GraspOutcome:
        started = time.perf_counter()
        block_path = plan_block_path(self.grid, grasp_position)

        if block_path.outcome != SUCCESS:
            return GraspOutcome(grasp_position, block_path.outcome, block_path.progress,
                                block_path, None, time.perf_counter() - started)

        arm_plan = self.arm.plan(block_path.path, grasp_position)
        if arm_plan.outcome == SUCCESS:
            progress = 1.0
        else:
            # The block was moved only as far as the arm got along the path.
            progress = self.progress_at(arm_plan.last_block_pose)
        return GraspOutcome(grasp_position, arm_plan.outcome, progress,
                            block_path, arm_plan, time.perf_counter() - started)

    def progress_at(self, block_pose) -> float:
        """How far along start -> bay -> goal a block pose is (0 to 1)."""
        if block_pose is None:
            return 0.0
        _, row, col = self.grid.cell_of(*block_pose)
        return float(self.grid.progress_map[row, col])


def evaluate_every_grasp(layout: MazeLayout, spacing: float = 0.01) -> list:
    """Try every grasp position along the block. Returns a list of GraspOutcome."""
    planner = BaselinePlanner(layout)
    return [planner.evaluate_grasp(s)
            for s in grasp_positions_to_try(layout.params, spacing)]


def random_grasp_baseline(layout: MazeLayout, seed=None) -> GraspOutcome:
    """The baseline policy itself: pick an uncovered grasp uniformly at random,
    then plan the whole trip with that one grasp."""
    rng = np.random.default_rng(seed)
    planner = BaselinePlanner(layout)
    # Uncovered at the start = the palm isn't under the start roof. This only
    # needs the cheap block-path check.
    candidates = [s for s in grasp_positions_to_try(layout.params)
                  if plan_block_path(planner.grid, s, want_path=False).outcome != COVERED_AT_START]
    return planner.evaluate_grasp(float(rng.choice(candidates)))


def summarize(outcomes: list) -> dict:
    """Both baselines' results for one environment."""
    candidates = [o for o in outcomes if o.uncovered_at_start]
    return {
        "random_grasp_success_rate": np.mean([o.succeeded for o in candidates]),
        "random_grasp_mean_progress": np.mean([o.progress for o in candidates]),
        "best_single_grasp_succeeds": any(o.succeeded for o in outcomes),
        "uncovered_grasps": len(candidates),
    }
