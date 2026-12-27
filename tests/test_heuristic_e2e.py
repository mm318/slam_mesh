"""Phase 1 gate: benchmark success, latency, and architectural isolation."""

import ast
from pathlib import Path

import numpy as np
import pytest

from mental_map_agent.nav.config import load_yaml
from mental_map_agent.policy.heuristic_policy import HeuristicPolicy
from mental_map_agent.runner import (
    CONFIG_DIR,
    MINIGRID_BENCHMARKS,
    EpisodeRunner,
    make_minigrid_loop,
    summarize,
    warm_up,
)

SOURCE = Path(__file__).resolve().parent.parent / "src"


@pytest.mark.parametrize("env_id", MINIGRID_BENCHMARKS)
def test_benchmark_gate(env_id):
    config = load_yaml(CONFIG_DIR / "minigrid_baseline.yaml")
    warm_up()
    loop = make_minigrid_loop(env_id, config)
    runner = EpisodeRunner(loop, HeuristicPolicy(**config["policy"]))
    summary = summarize([runner.run(seed) for seed in range(50)])
    assert summary["success_rate"] >= 0.98
    assert summary["oscillations"] == 0
    assert summary["replan_ms_mean"] < 5.0
    assert summary["step_ms_mean"] < 5.0


def test_no_ground_truth_access():
    """Only adapters may see the simulator, and never its full grid."""
    for path in SOURCE.rglob("*.py"):
        tree = ast.parse(path.read_text())
        layer = path.relative_to(SOURCE).parts[0]
        attributes = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imports = {
            (n.module or "") if isinstance(n, ast.ImportFrom) else alias.name
            for n in ast.walk(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom))
            for alias in n.names
        }
        if layer in ("core", "nav", "policy"):
            assert "unwrapped" not in attributes, path
            assert not any(m.split(".")[0] in ("minigrid", "miniworld") for m in imports), path
        if path.name == "minigrid_adapter.py":
            assert not attributes & {"grid", "gen_obs", "agent_sees", "gen_obs_grid"}, path
        if path.name == "miniworld_slam_adapter.py":
            layout = {"rooms", "cells", "doorways", "locked_doorway", "reachable", "entities"}
            objects = {"door", "goal", "goal_room", "key_room", "start_room", "wall_distance"}
            assert not attributes & (layout | objects), path


def test_planning_latency_on_large_2d_grid():
    """A 256x256 replan with inflation and soft costs must stay under 25 ms."""
    import time

    from mental_map_agent.core.candidate import CandidateGenerator
    from mental_map_agent.core.mental_map import AgentState, CellState, MentalMapState
    from mental_map_agent.nav.config import NavConfig

    warm_up()
    state = MentalMapState.empty((256, 256), cell_size=0.1)
    state.occ[8:248, 8:248] = CellState.FREE
    rng = np.random.default_rng(0)
    for x, y in rng.integers(20, 230, size=(120, 2)):
        state.occ[x : x + 6, y : y + 3] = CellState.OBSTACLE
    state.occ[126:131, 126:131] = CellState.FREE
    state.agent = AgentState((128, 128), (12.8, 12.8, 0.0), 0.0, None)
    config = NavConfig(
        connectivity=8, inflate_radius=3, min_passable_radius=2, soft_radius=6,
        soft_weight=1.0, min_frontier_size=8,
    )
    generator = CandidateGenerator(config)
    generator.generate(state)
    elapsed = []
    for _ in range(20):
        started = time.perf_counter()
        plan = generator.generate(state)
        plan.path_to(plan.candidates[0])
        elapsed.append((time.perf_counter() - started) * 1e3)
    assert np.median(elapsed) < 25.0
