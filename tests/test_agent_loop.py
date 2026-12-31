"""Loop behavior that only shows with continuous motion and noisy maps."""

import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from cube_room_agent.adapters.base_adapter import StepOutcome
from cube_room_agent.core.candidate import FRONTIER, GOAL
from cube_room_agent.core.mental_map import (
    AgentState,
    CellState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)
from cube_room_agent.nav.config import NavConfig
from cube_room_agent.nav.controller import FlightController
from cube_room_agent import runner
from cube_room_agent.policy.committed_explorer import CommittedExplorer
from cube_room_agent.policy.heuristic_policy import HeuristicPolicy
from cube_room_agent.runner import NO_TARGET, STUCK, AgentLoop, EpisodeRunner

CELL = 0.08


LEVEL = 12  # Everything happens at the middle of a 24-cell high map.


class FrozenAdapter:
    """Two rooms whose doorway is sealed by leftovers that never clear."""

    localized = True

    def __init__(self, entity=None):
        self.entity = entity
        self.reset()

    def reset(self, seed=None):
        self.state = state = MentalMapState.empty((100, 80, 24), CELL)
        occ = state.occ
        occ[8:62, 8:72] = CellState.OBSTACLE
        occ[10:60, 10:70] = CellState.FREE
        occ[60:63, 8:72] = CellState.OBSTACLE
        occ[60:63, 50:64] = CellState.FREE  # A 14-cell doorway...
        occ[61, 51:64:4] = CellState.OBSTACLE  # ...with bars across it.
        occ[63:80, 20:68] = CellState.FREE
        occ[..., :2] = occ[..., 22:] = CellState.OBSTACLE  # Floor and ceiling.
        if self.entity is not None:
            state.entities[self.entity.grid_pos] = self.entity
        self.place(state.grid_to_world(50, 25, LEVEL), 0.0, 0.0)
        return state

    def place(self, position, yaw, pitch):
        cell = self.state.world_to_grid(*position)
        self.state.agent = AgentState(cell, tuple(position), yaw, 0, pitch_rad=pitch)

    def step(self, action):
        agent, dt = self.state.agent, 0.05
        yaw = math.remainder(agent.yaw_rad + action.yaw_rate * dt, 2 * math.pi)
        c, s = math.cos(yaw), math.sin(yaw)
        velocity = np.array(
            [action.forward * c - action.left * s, action.forward * s + action.left * c, action.up]
        )
        self.state.step_count += 1
        self.place(
            (np.array(agent.world_pos) + velocity * dt).tolist(), yaw,
            agent.pitch_rad + action.pitch_rate * dt,
        )
        return StepOutcome(reward=0.0)


def entity(kind, color, cell):
    return SemanticEntity(kind, color, 0, cell, tuple(CELL * c for c in cell), 0)


def make_loop(entity=None, **overrides):
    settings = dict(
        connectivity=26, inflate_radius=5, min_passable_radius=4, soft_radius=8, soft_weight=1.5,
        min_frontier_size=8, approach_unreachable=True, blacklist_radius=6, blacklist_ttl=400,
        interaction_min_cells=11, interaction_max_cells=13, interaction_max_elevation_deg=60,
        replan_period_steps=20,
    )
    config = NavConfig(**{**settings, **overrides})
    loop = AgentLoop(FrozenAdapter(entity), FlightController(clearance_cells=4), config)
    loop.reset()
    return loop


def test_sealed_frontier_is_viewed_through_the_doorway():
    loop = make_loop()
    plan = loop.plan()
    options = [c for c in plan.candidates if c.kind == FRONTIER]
    assert options
    for option in options:
        stand = (plan.path_to(option) or [loop.state.agent.grid_pos])[-1]
        assert 50 <= stand[1] <= 64, "must stand before the doorway, not behind the wall"


def test_periodic_refresh_does_not_reset_patience():
    loop, policy, reasons = make_loop(), HeuristicPolicy(), []
    for _ in range(600):
        reason = loop.replan_reason()
        if reason is not None:
            plan = loop.plan()
            loop.commit(plan, policy.select(loop.state, plan.candidates), reason)
            reasons.append(reason)
        loop.act()
        if STUCK in reasons:
            break
    assert STUCK in reasons, "a frontier that never resolves must be given up"


def test_solid_goal_is_approached_as_closely_as_the_body_allows():
    loop = make_loop()
    goal = (30, 50, LEVEL)
    loop.state.occ[27:34, 47:54, 9:16] = CellState.OBSTACLE  # The goal is a solid box.
    loop.state.entities[goal] = entity(EntityType.GOAL, 1, goal)
    plan = loop.plan()
    choice = next(c for c in plan.candidates if c.kind == GOAL)
    stand = plan.path_to(choice)[-1]
    body = loop.config.min_passable_radius
    assert math.dist(stand, goal) <= 3 + body + 2


def test_arriving_without_effect_is_eventually_abandoned():
    loop, policy = make_loop(), HeuristicPolicy()
    goal = (50, 40, LEVEL)
    loop.state.entities[goal] = entity(EntityType.GOAL, 1, goal)
    kinds = []
    for _ in range(700):
        reason = loop.replan_reason()
        if reason is not None:
            plan = loop.plan()
            loop.commit(plan, policy.select(loop.state, plan.candidates), reason)
            kinds.append(loop.target.kind if loop.target else None)
        loop.act()
    assert kinds[0] == GOAL
    assert FRONTIER in kinds, "a goal that does not end the episode must not trap the agent"


def test_waiting_after_a_failed_interaction_is_not_a_livelock():
    key = entity(EntityType.KEY, 0, (50, 45, LEVEL))
    loop = make_loop(key, interaction_settle_steps=40)
    result = EpisodeRunner(loop, HeuristicPolicy()).run(max_steps=400)
    assert result.decisions.count("KEY_PICKUP") >= 3, "a miss must be retried"
    assert not result.oscillated


def test_doorway_seen_as_a_sliver_is_still_explored():
    loop = make_loop(approach_unreachable=False)
    occ = loop.state.occ
    occ[60:80, 8:72, 2:22] = CellState.UNKNOWN
    occ[60:63, 8:72, 2:22] = CellState.OBSTACLE
    occ[60:62, 52:63, 7:18] = CellState.FREE  # An 11-cell opening, seen only as
    occ[62, 52:63, 7:18] = CellState.UNKNOWN  # far as the wall is thick.
    choice = next((c for c in loop.plan().candidates if c.kind == FRONTIER), None)
    assert choice is not None
    assert choice.target_cell[0] >= 60


def test_opened_door_that_seals_up_again_is_revisited():
    loop = make_loop()
    state = loop.state
    state.occ[60:80, 8:72, 2:22] = CellState.UNKNOWN
    state.occ[60:63, 8:72, 2:22] = CellState.OBSTACLE  # Nothing on the map hints at a room.
    assert not loop.plan().candidates
    door = (61, 57, LEVEL)
    loop.generator.opened_doors.append(state.grid_to_world(*door))
    plan = loop.plan()
    (choice,) = plan.candidates
    assert choice.target_cell == door

    loop.commit(plan, choice, NO_TARGET)
    for _ in range(400):
        loop.replan_reason()
        loop.act()
    agent = state.agent
    facing = math.atan2(door[1] - agent.grid_pos[1], door[0] - agent.grid_pos[0])
    assert 9 <= math.dist(agent.grid_pos, door) <= 15
    assert abs(agent.pitch_rad) < 0.6
    assert abs(math.remainder(agent.yaw_rad - facing, 2 * math.pi)) < 0.6


def test_opened_door_with_a_way_through_is_not_revisited():
    """Its center as seen can be off by a few cells, too close to the frame to fit."""
    loop = make_loop()
    state = loop.state
    state.occ[60:80, 8:72, 2:22] = CellState.OBSTACLE
    state.occ[60:75, 52:63, 7:18] = CellState.FREE  # A dead end behind the doorway.
    door = (61, 60, LEVEL)
    loop.generator.opened_doors.append(state.grid_to_world(*door))
    plan = loop.plan()
    assert not plan.field.reachable(door) and plan.field.reachable((61, 57, LEVEL))
    assert not plan.candidates


def test_lost_tracking_stops_driving_and_is_not_a_livelock():
    loop = make_loop()
    step, commands, pitches = loop.adapter.step, [], []

    def blind_step(action):
        blind = not loop.adapter.localized
        agent = loop.state.agent
        outcome = step(action)
        if blind:
            commands.append(action)
            # The last known pose goes stale, except for the pitch.
            pitches.append(loop.state.agent.pitch_rad)
            loop.state.agent = replace(agent, pitch_rad=pitches[-1])
        loop.adapter.localized = not 40 <= loop.state.step_count < 160
        if loop.state.step_count == 40:
            loop.state.agent.pitch_rad = 1.2  # Facing a blank ceiling.
        return outcome

    loop.adapter.step = blind_step
    result = EpisodeRunner(loop, HeuristicPolicy()).run(max_steps=250)
    assert result.steps == 250 and not result.oscillated
    assert len(commands) == 120
    assert all(not c.moves and c.yaw_rate != 0 for c in commands)
    assert pitches[0] > 1.0 and min(map(abs, pitches)) < 0.1, "it must look elsewhere"


def test_target_that_keeps_costing_tracking_is_given_up():
    key = entity(EntityType.KEY, 0, (50, 45, LEVEL))
    loop, policy = make_loop(key), HeuristicPolicy()
    step, kinds = loop.adapter.step, []

    def step_near_key(action):
        outcome = step(action)
        near = math.dist(loop.state.agent.grid_pos, key.grid_pos) < 15
        loop.adapter.localized = not (near and loop.state.step_count % 40 < 20)
        return outcome

    loop.adapter.step = step_near_key
    for _ in range(500):
        reason = loop.replan_reason()
        if reason is not None:
            plan = loop.plan()
            loop.commit(plan, policy.select(loop.state, plan.candidates), reason)
            kinds.append(loop.target.kind if loop.target else None)
        loop.act()
    assert kinds[0] == "KEY_PICKUP" and FRONTIER in kinds


def test_unidentified_sighting_is_looked_at_once_exploration_runs_dry():
    loop, policy = make_loop(), HeuristicPolicy()
    state = loop.state
    glimpse = (20, 60, 7)
    state.unidentified = [state.grid_to_world(*glimpse)]
    state.occ[61, 50:64, 2:22] = CellState.FREE  # With the doorway open there is
    targets = {c.target_cell for c in loop.plan().candidates}
    assert targets and glimpse not in targets  # still something to explore.
    state.occ[60:80, 8:72, 2:22] = CellState.OBSTACLE  # Nothing left to explore.
    plan = loop.plan()
    (choice,) = plan.candidates
    assert choice.kind == FRONTIER and choice.target_cell == glimpse

    loop.commit(plan, policy.select(state, plan.candidates), NO_TARGET)
    for _ in range(500):
        if loop.replan_reason() == STUCK:
            break
        loop.act()
    agent = state.agent
    offset = np.array(glimpse) - agent.grid_pos
    level = math.hypot(*offset[:2])
    facing, tilt = math.atan2(offset[1], offset[0]), math.atan2(offset[2], level)
    assert 9 <= np.linalg.norm(offset) <= 15
    assert abs(math.remainder(agent.yaw_rad - facing, 2 * math.pi)) < 0.6
    assert abs(agent.pitch_rad - tilt) < 0.5


def test_tilting_in_place_is_not_a_livelock():
    loop = make_loop()
    ceiling = (50, 25, 21)

    class Tilt(FlightController):
        def next_action(self, state, path, mode, look_at=None):
            return self._turn(state, 0.0, 0.1)

    loop.controller = Tilt()
    loop.state.occ[ceiling] = CellState.UNKNOWN
    result = EpisodeRunner(loop, HeuristicPolicy()).run(max_steps=30)
    assert result.steps == 30 and not result.oscillated


def test_target_survives_growth_of_the_map():
    goal = (30, 50, LEVEL)
    loop = make_loop(entity(EntityType.GOAL, 1, goal))
    plan = loop.plan()
    loop.commit(plan, next(c for c in plan.candidates if c.kind == GOAL), NO_TARGET)
    loop.generator.blacklist.add((40, 40, LEVEL), 0)
    route = [loop.state.grid_to_world(*cell) for cell in loop.path]

    step = loop.adapter.step
    loop.adapter.step = lambda action: (loop.state.ensure_contains((-1, 90, 0)), step(action))[1]
    loop.act()
    assert loop.state.occ.shape == (200, 160, 24)
    assert loop.replan_reason() is None, "nothing changed but the numbering"
    assert loop.target.target_cell == (130, 50, LEVEL)
    assert loop.generator.blacklist.contains((140, 40, LEVEL), 1)
    left = [loop.state.grid_to_world(*cell) for cell in loop.path]
    np.testing.assert_allclose(left, route[-len(left):])


@pytest.mark.parametrize(
    "backend, rules", [("miniworld", CommittedExplorer), ("minigrid", HeuristicPolicy)]
)
def test_without_a_network_the_3d_runner_flies_the_guarded_rules(monkeypatch, backend, rules):
    chosen = []

    class Stop(Exception):
        pass

    def spy(loop, policy):
        chosen.append(type(policy))
        raise Stop

    monkeypatch.setattr(runner, "EpisodeRunner", spy)
    monkeypatch.setattr(runner, "warm_up", lambda: None)
    for make in ("make_miniworld_loop", "make_minigrid_loop"):
        monkeypatch.setattr(runner, make, lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["runner", "--backend", backend])
    with pytest.raises(Stop):
        runner.main()
    assert chosen == [rules]


def test_the_rules_need_no_torch():
    """It is installed only for the learned policies."""
    code = "import sys, cube_room_agent.runner; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
