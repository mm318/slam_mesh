"""Pure pursuit and stuck recovery on ideal kinematics; needs no simulator."""

import math

import numpy as np

from mental_map_agent.core.candidate import NAVIGATE, TOGGLE
from mental_map_agent.core.mental_map import AgentState, CellState, MentalMapState
from mental_map_agent.nav.astar import plan_path
from mental_map_agent.nav.controller import MiniWorldController
from mental_map_agent.nav.inflation import inflate_obstacles

CELL = 0.1
DT = 0.05


def world_with_wall():
    state = MentalMapState.empty((80, 80), CELL)
    state.occ[2:78, 2:78] = CellState.FREE
    state.occ[40:42, 2:60] = CellState.OBSTACLE
    place(state, 2.0, 2.0, 0.0)
    return state


def place(state, x, y, yaw):
    state.agent = AgentState(state.world_to_grid(x, y), (x, y, 0.0), yaw, None)


def drive(state, path, controller, mode=NAVIGATE, steps=1500, frozen=False):
    x, y, _ = state.agent.world_pos
    yaw = state.agent.yaw_rad
    closest = math.inf
    solid = np.argwhere(state.occ == CellState.OBSTACLE) * CELL
    for step in range(steps):
        path = controller.advance(state, path)
        if mode == NAVIGATE and not path:
            break
        if controller.stuck:
            break
        action = controller.next_action(state, path, mode)
        if action.interaction:
            return path, closest, action
        if not frozen:
            yaw += action.yaw_rate * DT
            x += action.forward * math.cos(yaw) * DT
            y += action.forward * math.sin(yaw) * DT
        closest = min(closest, float(np.hypot(*(solid - (x, y)).T).min()))
        place(state, x, y, yaw)
    return path, closest, None


def planned(state, goal):
    inflated = inflate_obstacles(state.occ, 3, state.agent.grid_pos)
    return plan_path(inflated, state.agent.grid_pos, goal, connectivity=8)


def test_reaches_goal_around_wall_with_clearance():
    state = world_with_wall()
    path, closest, _ = drive(state, planned(state, (60, 20)), MiniWorldController())
    assert path == []
    assert math.dist(state.agent.world_pos[:2], (6.0, 2.0)) < 0.2
    assert closest > 0.25


def test_interaction_stops_short_and_faces_target():
    state = world_with_wall()
    target = (38, 20)
    path = [*planned(state, (28, 20)), target]
    path, _, action = drive(state, path, MiniWorldController(), mode=TOGGLE)
    assert path == [target] and action.interaction == TOGGLE
    x, y, _ = state.agent.world_pos
    bearing = math.atan2(2.0 - y, 3.8 - x) - state.agent.yaw_rad
    assert abs(bearing) < 0.1
    assert 0.8 < math.dist((x, y), (3.8, 2.0)) < 1.2


def test_immobile_body_is_reported_stuck_then_backs_off():
    state = world_with_wall()
    controller = MiniWorldController()
    path = planned(state, (60, 20))
    # Already facing along the path, so only forward motion is commanded.
    place(state, 2.0, 2.0, math.atan2(path[8][1] - 20, path[8][0] - 20))
    drive(state, path, controller, frozen=True, steps=100)
    assert controller.stuck
    controller.reset()  # The runner abandons the target...
    action = controller.next_action(state, path, NAVIGATE)
    assert action.forward < 0  # ...but the recovery maneuver still runs.
