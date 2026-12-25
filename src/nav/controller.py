"""Path execution: one primitive action per control step."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Deque, Optional, Protocol, Tuple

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
from .inflation import inflate_obstacles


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

    def scan_action(self) -> Any:
        """Look around when no target is available."""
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
            return self.scan_action()

        turn = self._turn_towards(agent, waypoint)
        if turn is not None:
            return turn
        if not path:
            return self.scan_action()
        if interaction_mode != NAVIGATE and len(path) == 1:
            return _INTERACTIONS[interaction_mode]
        self._forward_from = agent.grid_pos
        return GridAction.FORWARD

    def is_interaction(self, action: GridAction) -> bool:
        return action in (GridAction.PICKUP, GridAction.DROP, GridAction.TOGGLE)

    def hold_action(self) -> GridAction:
        return GridAction.DONE  # MiniGrid's no-op.

    def scan_action(self) -> GridAction:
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
    """Body-frame velocities held for one control step."""

    forward: float = 0.0  # m/s
    yaw_rate: float = 0.0  # rad/s, counter-clockwise positive
    interaction: Optional[str] = None  # PICKUP, TOGGLE, or DROP


class MiniWorldController:
    """Line-of-sight string pulling plus pure pursuit, with stuck recovery."""

    SWEEP_RAD = 0.4
    SWEEP_STEPS = 80

    def __init__(
        self,
        max_speed: float = 0.5,
        max_yaw_rate: float = 0.9,
        yaw_gain: float = 2.0,
        lookahead_m: float = 0.6,
        turn_in_place_rad: float = 0.5,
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
        self.yaw_gain = yaw_gain
        self.lookahead_m = lookahead_m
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
        self.reset()

    def reset(self) -> None:
        # `_recovering` survives: the maneuver outlives the abandoned target.
        self._mode = NAVIGATE
        # Pose history while commanded to drive or turn: (x, y, yaw).
        self._history: Deque[Tuple[float, float, float]] = deque(maxlen=self.stuck_window_steps)
        self._settled = 0
        self._swept = 0

    @property
    def stuck(self) -> bool:
        if len(self._history) < self.stuck_window_steps:
            return False
        x, y, yaw = self._history[0]
        moved = max(math.hypot(px - x, py - y) for px, py, _ in self._history)
        turned = max(abs(math.remainder(p - yaw, 2 * math.pi)) for _, _, p in self._history)
        if moved < self.stuck_eps_m and turned < 0.2:
            self._recovering = self.recovery_steps
            return True
        return False

    def advance(self, state: MentalMapState, path: Path) -> Path:
        """Drop everything up to the last waypoint the body has come close to."""
        # An interaction path ends with the object itself, which is never driven to.
        drivable = len(path) if self._mode == NAVIGATE else len(path) - 1
        here = state.agent.world_pos
        reached = 0
        for index in range(drivable):
            point = state.grid_to_world(*path[index])
            tolerance = self.arrival_m if index == drivable - 1 else self.lookahead_m / 2
            if math.dist(here[:2], point) <= tolerance:
                reached = index + 1
        return path[reached:]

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
                return VelocityCommand(forward=-0.2)
            return VelocityCommand(yaw_rate=self.max_yaw_rate / 2)

        drivable = path if interaction_mode == NAVIGATE else path[:-1]
        if drivable:
            return self._drive(state, drivable)
        if path:
            return self._interact(state, path[0], interaction_mode)
        if look_at is not None:
            # Face the unknown, then sweep across it until it resolves: varied
            # views also wear away false obstacles left in the map.
            swing = self.SWEEP_RAD * math.sin(2 * math.pi * self._swept / self.SWEEP_STEPS)
            error = self._bearing(state, look_at) + swing
            if self._swept or abs(error) <= self.aim_rad:
                self._swept += 1
            return VelocityCommand(yaw_rate=self._yaw_rate(error))
        return self.scan_action()

    def is_interaction(self, action: VelocityCommand) -> bool:
        return action.interaction is not None

    def hold_action(self) -> VelocityCommand:
        return VelocityCommand()

    def scan_action(self) -> VelocityCommand:
        return VelocityCommand(yaw_rate=self.max_yaw_rate / 2)

    def _interact(self, state: MentalMapState, target: Cell, mode: str) -> VelocityCommand:
        error = self._bearing(state, target)
        if abs(error) > self.aim_rad:
            self._settled = 0
            return VelocityCommand(yaw_rate=self._yaw_rate(error))
        # Hold still briefly so the action happens at the pose just measured.
        self._settled += 1
        if self._settled < 4:
            return VelocityCommand()
        self._settled = 0
        return VelocityCommand(interaction=mode)

    def _drive(self, state: MentalMapState, path: Path) -> VelocityCommand:
        here = state.agent.world_pos[:2]
        goal_x, goal_y = self._pursuit_point(state, path)
        error = math.remainder(
            math.atan2(goal_y - here[1], goal_x - here[0]) - state.agent.yaw_rad, 2 * math.pi
        )
        self._history.append((*here, state.agent.yaw_rad))
        if abs(error) > self.turn_in_place_rad:
            return VelocityCommand(yaw_rate=self._yaw_rate(error))
        remaining = math.dist(here, state.grid_to_world(*path[-1]))
        speed = self.max_speed * min(1.0, max(0.2, remaining / self.slowdown_m))
        speed *= max(0.2, 1.0 - abs(error) / self.turn_in_place_rad)
        return VelocityCommand(forward=speed, yaw_rate=self._yaw_rate(error))

    def _pursuit_point(self, state: MentalMapState, path: Path) -> Tuple[float, float]:
        """Farthest path cell within lookahead that a straight line reaches."""
        occ = inflate_obstacles(
            occupied_by_entities(state, self.entity_radius),
            self.clearance_cells,
            state.agent.grid_pos,
        )
        here, best = state.agent.world_pos[:2], path[0]
        for cell in path:
            if math.dist(here, state.grid_to_world(*cell)) > self.lookahead_m:
                break
            line = line_cells(state.agent.grid_pos, cell)
            if any(occ[c] != CellState.FREE for c in line):
                break
            best = cell
        return state.grid_to_world(*best)

    def _bearing(self, state: MentalMapState, cell: Cell) -> float:
        x, y = state.grid_to_world(*cell)
        ax, ay, _ = state.agent.world_pos
        return math.remainder(math.atan2(y - ay, x - ax) - state.agent.yaw_rad, 2 * math.pi)

    def _yaw_rate(self, error: float) -> float:
        rate = self.yaw_gain * error
        return max(-self.max_yaw_rate, min(self.max_yaw_rate, rate))
