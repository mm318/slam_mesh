"""Episode loop, reactive interrupt engine, and benchmark CLI."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path as FilePath
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .adapters.base_adapter import EnvMapAdapter, StepOutcome
from .core.candidate import (
    DOOR_OPEN_ACTION,
    FRONTIER,
    NAVIGATE,
    Candidate,
    CandidateGenerator,
    Plan,
    occupied_by_entities,
)
from .core.mental_map import AgentState, Cell, CellState, EntityType, MentalMapState, shifted
from .nav.astar import DIMENSIONS, Path, plan_path
from .nav.config import NavConfig, load_yaml
from .nav.controller import MiniGridController, MotionController
from .nav.frontiers import unknown_neighbors
from .nav.inflation import touches_solid
from .policy.base_policy import DecisionPolicy
from .policy.committed_explorer import CommittedExplorer
from .policy.heuristic_policy import HeuristicPolicy

CONFIG_DIR = FilePath(__file__).resolve().parent.parent / "config"
MINIGRID_BENCHMARKS = (
    "MiniGrid-DoorKey-8x8-v0",
    "MiniGrid-DoorKey-16x16-v0",
    "MiniGrid-MultiRoom-N6-v0",
    "MiniGrid-ObstructedMaze-1Dlhb-v0",
)

# Why the current target was abandoned or finished.
NO_TARGET = "no_target"
TARGET_REACHED = "target_reached"
INTERACTION_DONE = "interaction_done"
ENTITY_CHANGED = "entity_changed"
PATH_BLOCKED = "path_blocked"
FRONTIER_RESOLVED = "frontier_resolved"
STUCK = "stuck"
PERIODIC = "periodic"

_PRIORITY_TYPES = (EntityType.GOAL, EntityType.KEY, EntityType.DOOR)


@dataclass
class EpisodeResult:
    success: bool = False
    steps: int = 0
    replans: int = 0
    oscillated: bool = False
    deadlocked: bool = False
    collisions: int = 0
    reward: float = 0.0
    replan_ms: List[float] = field(default_factory=list)
    step_ms: List[float] = field(default_factory=list)
    reasons: Counter = field(default_factory=Counter)
    decisions: List[str] = field(default_factory=list)


class AgentLoop:
    """Perceive -> interrupt check -> plan -> act, one primitive step at a time.

    The caller supplies each decision, so the heuristic runner and the learned
    policy's macro-step environment share this code unchanged.
    """

    def __init__(
        self,
        adapter: EnvMapAdapter,
        controller: MotionController,
        config: NavConfig,
        sink: Optional[Any] = None,
    ):
        self.adapter = adapter
        self.controller = controller
        self.config = config
        self.generator = CandidateGenerator(config)
        self.sink = sink
        self._clear_target()

    @property
    def state(self) -> MentalMapState:
        return self.adapter.state

    @property
    def settling(self) -> bool:
        """Holding still after an interaction until perception catches up."""
        return self._interacted

    def reset(self, seed: Optional[int] = None) -> None:
        self.adapter.reset(seed)
        self.generator.reset()
        self._attempts: Counter = Counter()
        self._blind = False
        self._known = self._entity_snapshot()
        self._clear_target()
        if self.sink is not None:
            self.sink.begin_episode(self.state)

    def _clear_target(self) -> None:
        self.target: Optional[Candidate] = None
        self.path: Path = []
        self._interacted = False
        self._settling = 0
        self._looked = 0
        self._target_age = 0
        self.controller.reset()

    def _entity_snapshot(self) -> List[Tuple[EntityType, int, int, Cell]]:
        return [
            (e.entity_type, e.color, e.state, e.grid_pos)
            for e in self.state.iter_entities(*_PRIORITY_TYPES)
        ]

    def _entities_changed(self) -> bool:
        """A goal, key, or door appeared, vanished, or changed state."""
        before, now = self._known, self._entity_snapshot()
        self._known = now
        if before == now:
            return False

        def unmatched(items, others) -> bool:
            limit = self.config.entity_tolerance
            return any(
                not any(i[:3] == o[:3] and math.dist(i[3], o[3]) <= limit for o in others)
                for i in items
            )

        return unmatched(now, before) or unmatched(before, now)

    def replan_reason(self) -> Optional[str]:
        """The interrupt that ends the current target, or None to carry on."""
        changed = self._entities_changed()
        if self.target is None:
            return NO_TARGET
        if self._interacted:
            if changed and self.target.kind == DOOR_OPEN_ACTION:
                door = self.state.grid_to_world(*self.target.target_cell)
                self.generator.opened_doors.append(door)
            done = changed or self._settling <= 0
            return INTERACTION_DONE if done else None
        if changed:
            return ENTITY_CHANGED
        if self.controller.stuck:
            self.generator.blacklist.add(self.target.target_cell, self.state.step_count)
            return STUCK

        if self.target.kind == FRONTIER:
            revisit = self.target.frontier_size == 0
            if not revisit and not unknown_neighbors(self.state.occ, self.target.target_cell):
                return FRONTIER_RESOLVED
            # Four quarter turns (or a full sweep in 3D) must have shown the
            # unknown neighbor; if not, it is unobservable from here.
            if not self.path and self._looked > self._look_budget():
                self.generator.blacklist.add(self.target.target_cell, self.state.step_count)
                return STUCK
        elif not self.path:
            # Still running, so standing here did not achieve anything.
            self._count_attempt()
            return TARGET_REACHED

        if self._path_blocked():
            return PATH_BLOCKED
        period = self.config.replan_period_steps
        if period and self._target_age >= period:
            return PERIODIC
        return None

    def _look_budget(self) -> int:
        return getattr(self.controller, "look_budget_steps", 4)

    def _path_blocked(self) -> bool:
        cells = self.path if self.target.interaction_mode == NAVIGATE else self.path[:-1]
        if not cells:
            return False
        occ = occupied_by_entities(self.state, self.config.entity_radius)
        return touches_solid(
            occ, cells, self.config.min_passable_radius, self.state.agent.grid_pos
        )

    def plan(self) -> Plan:
        """Reachable candidates now, retrying once without the blacklist."""
        plan = self.generator.generate(self.state)
        exploring = any(c.kind == FRONTIER for c in plan.candidates)
        if not exploring and len(self.generator.blacklist):
            self.generator.blacklist.clear()
            plan = self.generator.generate(self.state)
        return plan

    def commit(self, plan: Plan, choice: Optional[Candidate], reason: str) -> None:
        if reason == PERIODIC and self._continues(choice):
            # Same goal, fresher path: patience and stuck detection must keep
            # counting, or a refresh period shorter than either disables both.
            self._target_age = 0
        else:
            self._clear_target()
        self.target = choice
        if choice is not None:
            self.path = plan.path_to(choice)
        if self.sink is not None:
            self.sink.log_plan(self.state, plan, choice, self.path, reason)

    def _continues(self, choice: Optional[Candidate]) -> bool:
        """`choice` is the current target again, allowing for map jitter."""
        return (
            choice is not None
            and self.target is not None
            and choice.kind == self.target.kind
            and choice.interaction_mode == self.target.interaction_mode
            and math.dist(choice.target_cell, self.target.target_cell)
            <= max(self.config.blacklist_radius, self.config.entity_tolerance)
        )

    def act(self) -> StepOutcome:
        """Execute one primitive step towards the target, or scan without one."""
        if self.target is None:
            return self._execute(self.controller.scan_action(self.state))
        if self._interacted:
            self._settling -= 1
            return self._execute(self.controller.hold_action())
        if not self.adapter.localized:
            # Never drive on a stale pose. Looking around, not just turning at the
            # present pitch, brings features into view: a plain ceiling has none
            # in any direction. A target that keeps costing tracking is given up.
            if not self._blind:
                self._blind = True
                self._count_attempt()
            return self._execute(self.controller.scan_action(self.state))
        self._blind = False

        look_at = None
        if not self.path and self.target.kind == FRONTIER:
            unknown = unknown_neighbors(self.state.occ, self.target.target_cell)
            look_at = unknown[0] if unknown else self.target.target_cell
            self._looked += 1

        action = self.controller.next_action(
            self.state, self.path, self.target.interaction_mode, look_at
        )
        if self.controller.is_interaction(action):
            self._interacted = True
            self._settling = self.config.interaction_settle_steps
            self._count_attempt()
        return self._execute(action)

    def _execute(self, action: Any) -> StepOutcome:
        origin = self.state.origin_world
        outcome = self.adapter.step(action)
        if self.state.origin_world != origin:
            self._follow_growth(origin)
        self._target_age += 1
        self.path = self.controller.advance(self.state, self.path)
        if self.sink is not None:
            self.sink.log_step(self.state)
        return outcome

    def _follow_growth(self, origin: Tuple[float, ...]) -> None:
        """The map grew below its old origin: renumber every remembered cell."""
        size = self.state.cell_size
        offset = tuple(round((a - b) / size) for a, b in zip(origin, self.state.origin_world))
        self.path = [shifted(cell, offset) for cell in self.path]
        if self.target is not None:
            cell = shifted(self.target.target_cell, offset)
            self.target = replace(self.target, target_cell=cell)
        self._known = [(*what, shifted(cell, offset)) for *what, cell in self._known]
        self._attempts = Counter(
            {(mode, shifted(cell, offset)): n for (mode, cell), n in self._attempts.items()}
        )
        self.generator.blacklist.shift(offset)

    def _count_attempt(self) -> None:
        """Blacklist a target whose interaction keeps having no effect."""
        key = (self.target.interaction_mode, self.target.target_cell)
        self._attempts[key] += 1
        if self._attempts[key] >= self.config.max_interaction_attempts:
            self.generator.blacklist.add(self.target.target_cell, self.state.step_count)
            self._attempts[key] = 0


class EpisodeRunner:
    """Drives an AgentLoop with a DecisionPolicy and records benchmark metrics."""

    # Revisiting an identical body *and* map state this often is a livelock.
    MAX_REPEATS = 8

    def __init__(self, loop: AgentLoop, policy: DecisionPolicy):
        self.loop = loop
        self.policy = policy

    def run(self, seed: Optional[int] = None, max_steps: Optional[int] = None) -> EpisodeResult:
        loop, result = self.loop, EpisodeResult()
        loop.reset(seed)
        self.policy.reset()
        bodies: Set[int] = set()
        visits: Counter = Counter()
        idle = 0

        while max_steps is None or result.steps < max_steps:
            started = time.perf_counter()
            reason = loop.replan_reason()
            if reason is not None:
                plan = loop.plan()
                choice = self.policy.select(loop.state, plan.candidates)
                loop.commit(plan, choice, reason)
                result.replan_ms.append((time.perf_counter() - started) * 1e3)
                result.replans += 1
                result.reasons[reason] += 1
                result.decisions.append(choice.kind if choice else "NONE")
                idle = idle + 1 if choice is None else 0
                if idle > loop.config.rescan_steps:
                    result.deadlocked = True
                    break

            outcome = loop.act()
            result.steps += 1
            result.step_ms.append((time.perf_counter() - started) * 1e3)
            result.reward += outcome.reward
            if outcome.terminated or outcome.truncated:
                result.success = outcome.terminated and outcome.reward > 0
                break

            if loop.settling or not loop.adapter.localized:
                continue  # Holding still on purpose, or blind: not a livelock.
            # Hashing the map is slow, and a moving body is rarely where it was.
            body = self._body_signature(loop.state)
            if body not in bodies:
                bodies.add(body)
                continue
            signature = hash((body, loop.state.occ.tobytes()))
            visits[signature] += 1
            if visits[signature] > self.MAX_REPEATS:
                result.oscillated = True
                break
        result.collisions = getattr(loop.adapter, "collisions", 0)
        return result

    @staticmethod
    def _body_signature(state: MentalMapState) -> int:
        agent = state.agent
        entities = sorted((c, e.entity_type, e.color, e.state) for c, e in state.entities.items())
        body = (agent.world_pos, agent.yaw_rad, agent.pitch_rad, agent.inventory)
        return hash((body, tuple(entities)))


def warm_up() -> None:
    """Compile the numba kernels so the first episode's timings are honest."""
    for connectivity, ndim in DIMENSIONS.items():
        start, goal = (2,) * ndim, (5,) * ndim
        state = MentalMapState.empty((8,) * ndim)
        state.occ[(slice(2, 6),) * ndim] = CellState.FREE
        state.agent = AgentState(start, (2.0, 2.0, 0.0), 0.0, 0)
        config = NavConfig(
            connectivity=connectivity, inflate_radius=1, soft_radius=1, view_range_cells=2,
            unseen_depth_cells=1,
        )
        CandidateGenerator(config).generate(state)
        plan_path(state.occ, start, goal, connectivity=connectivity)
        touches_solid(state.occ, [goal], 1)


def make_minigrid_loop(
    env_id: str, config: Dict[str, Any], sink: Optional[Any] = None, **env_kwargs: Any
) -> AgentLoop:
    import gymnasium as gym
    import minigrid  # noqa: F401  (registers the environments)

    from .adapters.minigrid_adapter import MiniGridAdapter

    return AgentLoop(
        MiniGridAdapter(gym.make(env_id, **env_kwargs), config.get("map_size", 32)),
        MiniGridController(**config.get("controller", {})),
        NavConfig.from_dict(config.get("nav", {})),
        sink,
    )


def make_miniworld_loop(
    config: Dict[str, Any],
    config_dir: FilePath = CONFIG_DIR,
    sink: Optional[Any] = None,
    raycast: bool = False,
) -> AgentLoop:
    """`raycast` swaps rendering and the TSDF for the fast training stand-in."""
    from .adapters.miniworld_slam_adapter import MiniWorldSLAMAdapter, SlamConfig
    from .adapters.raycast_adapter import RayCastAdapter
    from .envs.cube_world import CubeWorld
    from .nav.controller import FlightController

    adapter = (RayCastAdapter if raycast else MiniWorldSLAMAdapter)(
        CubeWorld(**config.get("env", {})), SlamConfig.from_dict(config["slam"]), config_dir
    )
    adapter.sink = sink
    return AgentLoop(
        adapter,
        FlightController(**config.get("controller", {})),
        NavConfig.from_dict(config["nav"]),
        sink,
    )


def summarize(results: List[EpisodeResult]) -> Dict[str, Any]:
    replan = np.concatenate([r.replan_ms for r in results])
    step = np.concatenate([r.step_ms for r in results])
    reasons: Counter = sum((r.reasons for r in results), Counter())
    return {
        "episodes": len(results),
        "success_rate": sum(r.success for r in results) / len(results),
        "mean_steps": float(np.mean([r.steps for r in results])),
        "mean_replans": float(np.mean([r.replans for r in results])),
        "replan_ms_mean": float(replan.mean()),
        "replan_ms_p99": float(np.percentile(replan, 99)),
        "step_ms_mean": float(step.mean()),
        "step_ms_max": float(step.max()),
        "oscillations": sum(r.oscillated for r in results),
        "deadlocks": sum(r.deadlocked for r in results),
        "collisions": sum(r.collisions for r in results),
        "replan_reasons": dict(reasons.most_common()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("minigrid", "miniworld"), default="minigrid")
    parser.add_argument("--env", nargs="+", default=list(MINIGRID_BENCHMARKS), help="MiniGrid ids")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0, help="first seed; episodes use seed+i")
    parser.add_argument("--config", type=FilePath, help="defaults to the backend's file in config/")
    parser.add_argument(
        "--groundtruth", action="store_true",
        help="miniworld: exact pose and depth from the simulator (Mode 3A) instead of live "
        "SLAM, i.e. Basalt poses and Fast-FoundationStereo depth (Mode 3B)",
    )
    parser.add_argument(
        "--policy", type=FilePath, help="checkpoint from `train` (2D) or `train_explorer` (3D)"
    )
    parser.add_argument("--rrd", type=FilePath, help="record the episodes to this Rerun file")
    parser.add_argument("--json", type=FilePath, help="write the summary to this file")
    args = parser.parse_args()

    three_d = args.backend == "miniworld"
    default = "miniworld_slam.yaml" if three_d else "minigrid_baseline.yaml"
    config_path = args.config or CONFIG_DIR / default
    config = load_yaml(config_path)
    if three_d and not args.groundtruth:
        config["slam"].update(config["live_slam"])

    warm_up()
    sink = None
    if args.rrd:
        from .viz.rerun_sink import RerunSink

        sink = RerunSink(args.rrd, three_d=three_d)

    # On a large map the plain rules can swap two useless keys forever.
    rules = CommittedExplorer if three_d else HeuristicPolicy
    policy: DecisionPolicy = rules(**config.get("policy", {}))
    if args.policy and three_d:
        import torch

        from .policy.explorer import LearnedExplorer

        torch.set_num_threads(1)  # More threads make some decisions take over 100 ms.
        policy = LearnedExplorer.load(args.policy, **config.get("policy", {}))
    elif args.policy:
        from .policy.learned_policy import LearnedPolicy

        policy = LearnedPolicy.load(args.policy)

    report = {}
    for env_id in ["CubeWorld"] if three_d else args.env:
        if three_d:
            loop = make_miniworld_loop(config, config_path.parent, sink)
        else:
            loop = make_minigrid_loop(env_id, config, sink)
        runner = EpisodeRunner(loop, policy)
        seeds = range(args.seed, args.seed + args.episodes)
        results = []
        for seed in seeds:
            results.append(runner.run(seed, config.get("max_steps")))
            if three_d:
                r = results[-1]
                print(
                    f"seed {seed}: success={r.success} steps={r.steps} "
                    f"collisions={r.collisions} decisions={'>'.join(r.decisions)}", flush=True,
                )
        loop.adapter.close()

        report[env_id] = summarize(results)
        report[env_id]["failed_seeds"] = [s for s, r in zip(seeds, results) if not r.success]
        print(f"{env_id}\n  {json.dumps(report[env_id])}", flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
