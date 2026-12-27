"""Path execution: one primitive action per control step."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any, Deque, Optional, Protocol, Sequence, Tuple

import numpy as np

from ..core.candidate import (
    DROP,
    NAVIGATE,
    PICKUP,
    TOGGLE,
    line_cells,
    occupied_by_entities,
)
from ..core.mental_map import AgentState, Cell, CellState, MentalMapState
from .astar import Path
from .inflation import touches_solid


class MotionController(Protocol):
    @property
    def stuck(self) -> bool:
        """True once commanded motion has stopped producing progress."""
        ...

    def reset(self) -> None:
        """Forget the previous target's progress."""
        ...

    def advance(self, state: MentalMapState, path: Path) -> Path:
        """Drop the waypoints that have already been reached."""
        ...

    def next_action(
        self,
        state: MentalMapState,
        path: Path,
        interaction_mode: str,
        look_at: Optional[Cell] = None,
    ) -> Any:
        """Primitive action that makes progress along `path`.

        For interactions, `path` ends with the cell to face. `look_at` is the
        unobserved cell to turn towards when a NAVIGATE path is complete.
        """
        ...

    def is_interaction(self, action: Any) -> bool: ...

    def hold_action(self) -> Any:
        """Stay put, e.g. while perception confirms an interaction."""
        ...

    def scan_action(self, state: MentalMapState) -> Any:
        """Look around when no target is available."""
        ...

    def turn_action(self) -> Any:
        """Turn in place without relying on the pose, which may be stale."""
        ...


class GridAction(IntEnum):
    TURN_LEFT = 0
    TURN_RIGHT = 1
    FORWARD = 2
    PICKUP = 3
    DROP = 4
    TOGGLE = 5
    DONE = 6


_INTERACTIONS = {
    PICKUP: GridAction.PICKUP,
    TOGGLE: GridAction.TOGGLE,
    DROP: GridAction.DROP,
}
_HEADINGS = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


class MiniGridController:
    def __init__(self, stuck_timeout_steps: int = 3):
        self.stuck_timeout_steps = stuck_timeout_steps
        self.reset()

    def reset(self) -> None:
        self._blocked_steps = 0
        self._forward_from: Optional[Cell] = None

    @property
    def stuck(self) -> bool:
        return self._blocked_steps >= self.stuck_timeout_steps

    def advance(self, state: MentalMapState, path: Path) -> Path:
        here = state.agent.grid_pos
        if self._forward_from is not None:
            self._blocked_steps = self._blocked_steps + 1 if here == self._forward_from else 0
            self._forward_from = None
        return path[1:] if path and path[0] == here else path

    def next_action(
        self,
        state: MentalMapState,
        path: Path,
        interaction_mode: str,
        look_at: Optional[Cell] = None,
    ) -> GridAction:
        agent = state.agent
        waypoint = path[0] if path else look_at
        if waypoint is None:
            return self.turn_action()

        turn = self._turn_towards(agent, waypoint)
        if turn is not None:
            return turn
        if not path:
            return self.turn_action()
        if interaction_mode != NAVIGATE and len(path) == 1:
            return _INTERACTIONS[interaction_mode]
        self._forward_from = agent.grid_pos
        return GridAction.FORWARD

    def is_interaction(self, action: GridAction) -> bool:
        return action in (GridAction.PICKUP, GridAction.DROP, GridAction.TOGGLE)

    def hold_action(self) -> GridAction:
        return GridAction.DONE  # MiniGrid's no-op.

    def scan_action(self, state: MentalMapState) -> GridAction:
        return self.turn_action()

    def turn_action(self) -> GridAction:
        return GridAction.TURN_RIGHT

    @staticmethod
    def _turn_towards(agent: AgentState, cell: Cell) -> Optional[GridAction]:
        delta = (cell[0] - agent.grid_pos[0], cell[1] - agent.grid_pos[1])
        if delta not in _HEADINGS:
            raise ValueError(f"{cell} is not adjacent to {agent.grid_pos}")
        quarter_turns = (_HEADINGS[delta] - agent.cardinal_dir) % 4
        if quarter_turns == 0:
            return None
        return GridAction.TURN_LEFT if quarter_turns == 3 else GridAction.TURN_RIGHT


@dataclass(frozen=True)
class VelocityCommand:
    """Velocities held for one control step.

    Translation is along the heading, to its left, and straight up, so it does
    not depend on the camera's pitch.
    """

    forward: float = 0.0  # m/s
    left: float = 0.0
    up: float = 0.0
    yaw_rate: float = 0.0  # rad/s, counter-clockwise positive
    pitch_rate: float = 0.0  # rad/s, up positive
    interaction: Optional[str] = None  # PICKUP, TOGGLE, or DROP

    @property
    def moves(self) -> bool:
        return bool(self.forward or self.left or self.up)


class FlightController:
    """Line-of-sight string pulling plus pure pursuit in 3D, with stuck recovery.

    The body can translate in any direction, but the camera leads: it turns
    towards the path first, so the agent sees what it flies into.
    """

    SWEEP_YAW = 0.4
    SWEEP_PITCH = 0.3
    SWEEP_STEPS = 80
    SCAN_PITCH = 0.9  # A scan nods this far up and down...
    # ...once per this many steps: not a divisor of a full turn (280 steps at the
    # default rate), so that every turn sees each direction at another height.
    SCAN_NOD_STEPS = 120

    def __init__(
        self,
        max_speed: float = 0.5,
        max_yaw_rate: float = 0.9,
        max_pitch_rate: float = 0.9,
        max_pitch_rad: float = 1.2,
        turn_gain: float = 2.0,
        lookahead_m: float = 0.6,
        view_ahead_m: float = 1.2,
        turn_in_place_rad: float = 0.6,
        arrival_m: float = 0.12,
        aim_rad: float = 0.08,
        slowdown_m: float = 0.5,
        clearance_cells: int = 3,
        entity_radius: int = 0,
        look_budget_steps: int = 80,
        stuck_window_steps: int = 40,
        stuck_eps_m: float = 0.05,
        recovery_steps: int = 20,
    ):
        self.max_speed = max_speed
        self.max_yaw_rate = max_yaw_rate
        self.max_pitch_rate = max_pitch_rate
        self.max_pitch_rad = max_pitch_rad
        self.turn_gain = turn_gain
        self.lookahead_m = lookahead_m
        self.view_ahead_m = view_ahead_m
        self.turn_in_place_rad = turn_in_place_rad
        self.arrival_m = arrival_m
        self.aim_rad = aim_rad
        self.slowdown_m = slowdown_m
        self.clearance_cells = clearance_cells
        self.entity_radius = entity_radius
        self.look_budget_steps = look_budget_steps
        self.stuck_window_steps = stuck_window_steps
        self.stuck_eps_m = stuck_eps_m
        self.recovery_steps = recovery_steps
        self._recovering = 0
        self._scanned = 0
        self._heading = np.array([1.0, 0.0, 0.0])
        self.reset()

    def reset(self) -> None:
        # `_recovering` survives: the maneuver outlives the abandoned target.
        self._mode = NAVIGATE
        # Pose history while commanded to fly or turn: (x, y, z, yaw, pitch).
        self._history: Deque[Tuple[float, ...]] = deque(maxlen=self.stuck_window_steps)
        self._settled = 0
        self._swept = 0

    @property
    def stuck(self) -> bool:
        if len(self._history) < self.stuck_window_steps:
            return False
        first = self._history[0]
        moved = max(math.dist(pose[:3], first[:3]) for pose in self._history)
        turned = max(
            abs(math.remainder(a - b, 2 * math.pi))
            for pose in self._history
            for a, b in zip(pose[3:], first[3:])
        )
        if moved < self.stuck_eps_m and turned < 0.2:
            self._recovering = self.recovery_steps
            return True
        return False

    def advance(self, state: MentalMapState, path: Path) -> Path:
        """Drop everything up to the last waypoint the body has come close to."""
        # An interaction path ends with the object itself, which is never flown to.
        drivable = len(path) if self._mode == NAVIGATE else len(path) - 1
        if drivable <= 0:
            return path
        points = state.origin_world + np.array(path[:drivable]) * state.cell_size
        distance = np.linalg.norm(points - state.agent.world_pos, axis=1)
        tolerance = np.full(drivable, self.lookahead_m / 2)
        tolerance[-1] = self.arrival_m
        reached = np.flatnonzero(distance <= tolerance)
        return path[reached[-1] + 1 :] if len(reached) else path

    def next_action(
        self,
        state: MentalMapState,
        path: Path,
        interaction_mode: str,
        look_at: Optional[Cell] = None,
    ) -> VelocityCommand:
        self._mode = interaction_mode
        if self._recovering:
            # Back straight off, then turn, to leave whatever is holding us.
            self._recovering -= 1
            if self._recovering > self.recovery_steps // 2:
                return self._fly(state, -0.2 * self._heading)
            return self.turn_action()

        drivable = path if interaction_mode == NAVIGATE else path[:-1]
        if drivable:
            return self._follow(state, drivable)
        if path:
            return self._interact(state, path[0], interaction_mode)
        if look_at is not None:
            return self._sweep(state, look_at)
        return self.scan_action(state)

    def is_interaction(self, action: VelocityCommand) -> bool:
        return action.interaction is not None

    def hold_action(self) -> VelocityCommand:
        return VelocityCommand()

    def scan_action(self, state: MentalMapState) -> VelocityCommand:
        self._scanned += 1
        nod = self.SCAN_PITCH * math.sin(2 * math.pi * self._scanned / self.SCAN_NOD_STEPS)
        return VelocityCommand(
            yaw_rate=self.max_yaw_rate / 2, pitch_rate=self._pitch_rate(state, nod)
        )

    def turn_action(self) -> VelocityCommand:
        return VelocityCommand(yaw_rate=self.max_yaw_rate / 2)

    def _sweep(self, state: MentalMapState, target: Cell) -> VelocityCommand:
        """Face the unknown, then sweep across it until it resolves.

        Varied views also wear away false obstacles left in the map.
        """
        phase = 2 * math.pi * self._swept / self.SWEEP_STEPS
        yaw_error, pitch_error = self._aim(state, state.grid_to_world(*target))
        if self._swept or max(abs(yaw_error), abs(pitch_error)) <= self.aim_rad:
            self._swept += 1
        yaw_error += self.SWEEP_YAW * math.sin(phase)
        pitch = state.agent.pitch_rad + pitch_error + self.SWEEP_PITCH * math.sin(2 * phase)
        return VelocityCommand(
            yaw_rate=self._yaw_rate(yaw_error), pitch_rate=self._pitch_rate(state, pitch)
        )

    def _interact(self, state: MentalMapState, target: Cell, mode: str) -> VelocityCommand:
        yaw_error, pitch_error = self._aim(state, state.grid_to_world(*target))
        if max(abs(yaw_error), abs(pitch_error)) > self.aim_rad:
            self._settled = 0
            return self._turn(state, yaw_error, pitch_error)
        # Hold still briefly so the action happens at the pose just measured.
        self._settled += 1
        if self._settled < 4:
            return VelocityCommand()
        self._settled = 0
        return VelocityCommand(interaction=mode)

    def _follow(self, state: MentalMapState, path: Path) -> VelocityCommand:
        agent = state.agent
        here = np.array(agent.world_pos)
        points = state.origin_world + np.array(path) * state.cell_size
        distance = np.linalg.norm(points - here, axis=1)
        beyond = np.flatnonzero(distance >= self.view_ahead_m)
        errors = self._aim(state, points[beyond[0]] if len(beyond) else points[-1])
        turn = self._turn(state, *errors)

        self._history.append((*agent.world_pos, agent.yaw_rad, agent.pitch_rad))
        error = max(map(abs, errors))
        if error > self.turn_in_place_rad:
            return turn
        course = points[self._pursuit_index(state, path, distance)] - here
        speed = self.max_speed * min(1.0, max(0.2, distance[-1] / self.slowdown_m))
        speed *= max(0.2, 1.0 - error / self.turn_in_place_rad)
        self._heading = course / max(float(np.linalg.norm(course)), 1e-6)
        return self._fly(state, speed * self._heading, turn)

    def _pursuit_index(self, state: MentalMapState, path: Path, distance: np.ndarray) -> int:
        """Farthest path cell within lookahead that a straight line reaches."""
        occ = occupied_by_entities(state, self.entity_radius)
        here = state.agent.grid_pos
        best = 0
        for index, cell in enumerate(path):
            if distance[index] > self.lookahead_m:
                break
            line = line_cells(here, cell)
            if any(occ[c] == CellState.UNKNOWN for c in line) or touches_solid(
                occ, line, self.clearance_cells, here
            ):
                break
            best = index
        return best

    @staticmethod
    def _fly(
        state: MentalMapState, velocity: np.ndarray, turn: Optional[VelocityCommand] = None
    ) -> VelocityCommand:
        """World-frame velocity as a body command, keeping `turn`'s rates."""
        c, s = math.cos(state.agent.yaw_rad), math.sin(state.agent.yaw_rad)
        x, y, z = (float(v) for v in velocity)
        turn = turn or VelocityCommand()
        return replace(turn, forward=c * x + s * y, left=c * y - s * x, up=z)

    def _aim(self, state: MentalMapState, point: Sequence[float]) -> Tuple[float, float]:
        """Yaw and pitch still to turn before the camera points at `point`."""
        agent = state.agent
        dx, dy, dz = (float(p - a) for p, a in zip(point, agent.world_pos))
        level = math.hypot(dx, dy)
        pitch = math.atan2(dz, level) if level or dz else 0.0
        pitch = max(-self.max_pitch_rad, min(self.max_pitch_rad, pitch))
        yaw = 0.0  # Any heading will do for a point straight above or below.
        if level > 0.2 * abs(dz) and level > 1e-6:
            yaw = math.remainder(math.atan2(dy, dx) - agent.yaw_rad, 2 * math.pi)
        return yaw, pitch - agent.pitch_rad

    def _turn(self, state: MentalMapState, yaw_error: float, pitch_error: float) -> VelocityCommand:
        return VelocityCommand(
            yaw_rate=self._yaw_rate(yaw_error),
            pitch_rate=self._pitch_rate(state, state.agent.pitch_rad + pitch_error),
        )

    def _yaw_rate(self, error: float) -> float:
        rate = self.turn_gain * error
        return max(-self.max_yaw_rate, min(self.max_yaw_rate, rate))

    def _pitch_rate(self, state: MentalMapState, pitch: float) -> float:
        pitch = max(-self.max_pitch_rad, min(self.max_pitch_rad, pitch))
        rate = self.turn_gain * (pitch - state.agent.pitch_rad)
        return max(-self.max_pitch_rate, min(self.max_pitch_rate, rate))
