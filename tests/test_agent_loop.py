"""Loop behavior that only shows with continuous motion and noisy maps."""

import math

from mental_map_agent.adapters.base_adapter import StepOutcome
from mental_map_agent.core.candidate import FRONTIER, GOAL
from mental_map_agent.core.mental_map import (
    AgentState,
    CellState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)
from mental_map_agent.nav.config import NavConfig
from mental_map_agent.nav.controller import MiniWorldController
from mental_map_agent.policy.heuristic_policy import HeuristicPolicy
from mental_map_agent.runner import NO_TARGET, STUCK, AgentLoop, EpisodeRunner

CELL = 0.08


class FrozenAdapter:
    """Two rooms whose doorway is sealed by leftovers that never clear."""

    localized = True

    def __init__(self, entity=None):
        self.entity = entity
        self.reset()

    def reset(self, seed=None):
        self.state = state = MentalMapState.empty((100, 80), CELL)
        state.occ[8:62, 8:72] = CellState.OBSTACLE
        state.occ[10:60, 10:70] = CellState.FREE
        state.occ[60:63, 8:72] = CellState.OBSTACLE
        state.occ[60:63, 50:64] = CellState.FREE  # A 14-cell doorway...
        state.occ[61, 51:64:4] = CellState.OBSTACLE  # ...with specks across it.
        state.occ[63:80, 20:68] = CellState.FREE
        if self.entity is not None:
            state.entities[self.entity.grid_pos] = self.entity
        x, y = state.grid_to_world(50, 25)
        state.agent = AgentState((50, 25), (x, y, 0.0), 0.0, 0)
        return state

    def step(self, action):
        agent, dt = self.state.agent, 0.05
        yaw = math.remainder(agent.yaw_rad + action.yaw_rate * dt, 2 * math.pi)
        x = agent.world_pos[0] + action.forward * math.cos(yaw) * dt
        y = agent.world_pos[1] + action.forward * math.sin(yaw) * dt
        self.state.step_count += 1
        self.state.agent = AgentState(self.state.world_to_grid(x, y), (x, y, 0.0), yaw, 0)
        return StepOutcome(reward=0.0)


def make_loop(entity=None, **overrides):
    settings = dict(
        connectivity=8, inflate_radius=5, min_passable_radius=4, soft_radius=8, soft_weight=1.5,
        min_frontier_size=8, approach_unreachable=True, blacklist_radius=6, blacklist_ttl=400,
        interaction_min_cells=11, interaction_max_cells=13, replan_period_steps=20,
    )
    config = NavConfig(**{**settings, **overrides})
    loop = AgentLoop(FrozenAdapter(entity), MiniWorldController(clearance_cells=4), config)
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
    goal = (30, 50)
    loop.state.occ[27:34, 47:54] = CellState.OBSTACLE  # The goal is a solid box.
    loop.state.entities[goal] = SemanticEntity(EntityType.GOAL, 1, 0, goal, (2.4, 4.0, 0.0), 0)
    plan = loop.plan()
    choice = next(c for c in plan.candidates if c.kind == GOAL)
    stand = plan.path_to(choice)[-1]
    body = loop.config.min_passable_radius
    assert math.dist(stand, goal) <= 3 + body + 2


def test_arriving_without_effect_is_eventually_abandoned():
    loop, policy = make_loop(), HeuristicPolicy()
    goal = (50, 40)
    loop.state.entities[goal] = SemanticEntity(EntityType.GOAL, 1, 0, goal, (4.0, 3.2, 0.0), 0)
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
    key = SemanticEntity(EntityType.KEY, 0, 0, (50, 45), (4.0, 3.6, 0.0), 0)
    loop = make_loop(key, interaction_settle_steps=40)
    result = EpisodeRunner(loop, HeuristicPolicy()).run(max_steps=400)
    assert result.decisions.count("KEY_PICKUP") >= 3, "a miss must be retried"
    assert not result.oscillated


def test_doorway_seen_as_a_sliver_is_still_explored():
    loop = make_loop(approach_unreachable=False)
    occ = loop.state.occ
    occ[60:80, 8:72] = CellState.UNKNOWN
    occ[60:63, 8:52] = occ[60:63, 63:72] = CellState.OBSTACLE  # An 11-cell opening...
    occ[60:62, 52:63] = CellState.FREE  # ...seen only as far as the wall is thick.
    choice = next((c for c in loop.plan().candidates if c.kind == FRONTIER), None)
    assert choice is not None
    assert choice.target_cell[0] >= 60


def test_opened_door_that_seals_up_again_is_revisited():
    loop = make_loop()
    state = loop.state
    state.occ[60:80, 8:72] = CellState.UNKNOWN
    state.occ[60:63, 8:72] = CellState.OBSTACLE  # Nothing on the map hints at a room.
    assert not loop.plan().candidates
    door = (61, 57)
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
    assert abs(math.remainder(agent.yaw_rad - facing, 2 * math.pi)) < 0.6


def test_lost_tracking_stops_driving_and_is_not_a_livelock():
    loop = make_loop()
    step, commands = loop.adapter.step, []

    def blind_step(action):
        blind = not loop.adapter.localized
        agent = loop.state.agent
        outcome = step(action)
        if blind:
            commands.append(action)
            loop.state.agent = agent  # The last known pose goes stale.
        loop.adapter.localized = not 40 <= loop.state.step_count < 100
        return outcome

    loop.adapter.step = blind_step
    result = EpisodeRunner(loop, HeuristicPolicy()).run(max_steps=200)
    assert result.steps == 200 and not result.oscillated
    assert len(commands) == 60
    assert all(c.forward == 0 and c.yaw_rate != 0 for c in commands)


def test_target_that_keeps_costing_tracking_is_given_up():
    key = SemanticEntity(EntityType.KEY, 0, 0, (50, 45), (4.0, 3.6, 0.0), 0)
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
