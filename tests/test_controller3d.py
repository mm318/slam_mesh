"""Pure pursuit and stuck recovery on ideal kinematics; needs no simulator."""

import math

import numpy as np
import pytest

from mental_map_agent.core.candidate import NAVIGATE, TOGGLE
from mental_map_agent.core.mental_map import AgentState, CellState, MentalMapState
from mental_map_agent.nav.astar import plan_path
from mental_map_agent.nav.controller import FlightController
from mental_map_agent.nav.inflation import inflate_obstacles

CELL = 0.1
DT = 0.05
START = (1.5, 1.5, 0.8)


def world_with_wall():
    """A hall split by a wall that can only be crossed over the top."""
    state = MentalMapState.empty((60, 40, 40), CELL)
    state.occ[2:58, 2:38, 2:38] = CellState.FREE
    state.occ[30:32, :, :24] = CellState.OBSTACLE
    place(state, START, 0.0)
    return state


def place(state, position, yaw, pitch=0.0):
    position = tuple(float(p) for p in position)
    state.agent = AgentState(
        state.world_to_grid(*position), position, yaw, None, pitch_rad=pitch
    )


def fly(state, path, controller, mode=NAVIGATE, steps=1500, frozen=False):
    position, yaw = np.array(state.agent.world_pos), state.agent.yaw_rad
    pitch, closest = state.agent.pitch_rad, math.inf
    solid = np.argwhere(state.occ == CellState.OBSTACLE) * CELL
    for _ in range(steps):
        path = controller.advance(state, path)
        if (mode == NAVIGATE and not path) or controller.stuck:
            break
        action = controller.next_action(state, path, mode)
        if action.interaction:
            return path, closest, action
        if not frozen:
            yaw += action.yaw_rate * DT
            pitch += action.pitch_rate * DT
            ahead = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            aside = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            step = action.forward * ahead + action.left * aside + action.up * np.array([0, 0, 1])
            position = position + step * DT
        closest = min(closest, float(np.linalg.norm(solid - position, axis=1).min()))
        place(state, position, yaw, pitch)
    return path, closest, None


def planned(state, goal):
    inflated = inflate_obstacles(state.occ, 3, state.agent.grid_pos)
    return plan_path(inflated, state.agent.grid_pos, goal, connectivity=26)


def test_reaches_goal_over_the_wall_with_clearance():
    state = world_with_wall()
    path, closest, _ = fly(state, planned(state, (45, 15, 8)), FlightController())
    assert path == []
    assert math.dist(state.agent.world_pos, (4.5, 1.5, 0.8)) < 0.2
    assert closest > 0.25


@pytest.mark.parametrize("up", [1, -1])
def test_flies_straight_up_and_down(up):
    state = world_with_wall()
    place(state, (1.5, 1.5, 2.0 - 1.2 * up), 0.7)
    goal = (15, 15, 20 + 12 * up)
    path, _, _ = fly(state, planned(state, goal), FlightController())
    assert path == []
    assert math.dist(state.agent.world_pos, state.grid_to_world(*goal)) < 0.2
    assert state.agent.pitch_rad * up > 0.8, "the camera must lead the way"


@pytest.mark.parametrize("target", [(28, 15, 8), (18, 15, 17)])
def test_interaction_stops_short_and_faces_target(target):
    state = world_with_wall()
    path = [*planned(state, (18, 15, 8)), target]
    path, _, action = fly(state, path, FlightController(), mode=TOGGLE)
    assert path == [target] and action.interaction == TOGGLE
    offset = np.array(state.grid_to_world(*target)) - state.agent.world_pos
    yaw, pitch = state.agent.yaw_rad, state.agent.pitch_rad
    view = [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)]
    distance = float(np.linalg.norm(offset))
    # The camera cannot tilt further than its limit, so straight up is not exact.
    limit = 0.15 if target[2] == 8 else math.pi / 2 - FlightController().max_pitch_rad + 0.15
    assert math.acos(float(offset @ view) / distance) < limit
    assert 0.7 < distance < 1.2


def test_immobile_body_is_reported_stuck_then_backs_off():
    state = world_with_wall()
    controller = FlightController()
    path = planned(state, (25, 15, 8))  # Straight ahead, so only motion is commanded.
    fly(state, path, controller, frozen=True, steps=100)
    assert controller.stuck
    controller.reset()  # The runner abandons the target...
    action = controller.next_action(state, path, NAVIGATE)
    assert action.forward < 0  # ...but the recovery maneuver still runs.


def test_scan_sees_each_direction_at_different_heights():
    controller, state = FlightController(), world_with_wall()
    yaw = pitch = 0.0
    seen = []
    for _ in range(840):
        action = controller.scan_action(state)
        assert not action.moves
        yaw, pitch = yaw + action.yaw_rate * DT, pitch + action.pitch_rate * DT
        place(state, START, yaw, pitch)
        seen.append((yaw % (2 * math.pi), pitch))
    seen = np.array(seen)
    for direction in np.arange(0.2, 6.2, 0.5):
        heights = seen[np.abs(seen[:, 0] - direction) < 0.1, 1]
        assert np.ptp(heights) > 0.6
