"""MiniGrid's 7x7 egocentric view -> MentalMapState.

Reads the observation, plus odometry (`agent_pos`, `agent_dir`) and gripper
state (`carrying`). The simulator's grid is never touched.
"""

from __future__ import annotations

import math
import re
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

from ..core.mental_map import (
    AgentState,
    CellState,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)
from .base_adapter import StepOutcome

# Indexed by agent direction: 0=E, 1=S, 2=W, 3=N, with +y pointing South.
FWD_VEC = [(1, 0), (0, 1), (-1, 0), (0, -1)]
RIGHT_VEC = [(0, 1), (-1, 0), (0, -1), (1, 0)]

_UNSEEN = OBJECT_TO_IDX["unseen"]
_SOLID = (OBJECT_TO_IDX["wall"], OBJECT_TO_IDX["lava"])
_ENTITY_TYPES = {int(t) for t in EntityType}
_OBJECTIVE = re.compile(r"\b(?:pick up|get) (?:the|a) (\w+) (key|ball|box)\b")


def view_to_world(
    lx: int, ly: int, agent_pos: Tuple[int, int], agent_dir: int, view_size: int = 7
) -> Tuple[int, int]:
    """World cell shown at local view index (lx, ly)."""
    forward = view_size - 1 - ly
    right = lx - view_size // 2
    fx, fy = FWD_VEC[agent_dir]
    rx, ry = RIGHT_VEC[agent_dir]
    return (
        agent_pos[0] + forward * fx + right * rx,
        agent_pos[1] + forward * fy + right * ry,
    )


def stamp_view(
    state: MentalMapState, image: np.ndarray, agent_pos: Tuple[int, int], agent_dir: int
) -> None:
    """Fuse one egocentric observation taken at `agent_pos` facing `agent_dir`."""
    view = image.shape[0]
    for lx in range(view):
        for ly in range(view):
            obj, color, status = (int(v) for v in image[lx, ly])
            # The agent's own tile shows what it carries, not what it stands on.
            if obj == _UNSEEN or (lx == view // 2 and ly == view - 1):
                continue

            world = view_to_world(lx, ly, agent_pos, agent_dir, view)
            cell = state.ensure_contains(state.world_to_grid(*world))

            entity = None
            if obj in _ENTITY_TYPES:
                entity = SemanticEntity(
                    entity_type=EntityType(obj),
                    color=color,
                    state=status,
                    grid_pos=cell,
                    world_pos=(*state.grid_to_world(*cell), 0.0),
                    last_seen_step=state.step_count,
                )

            occupancy = CellState.FREE
            if obj in _SOLID or obj in (EntityType.BALL, EntityType.BOX):
                occupancy = CellState.OBSTACLE
            elif obj == EntityType.DOOR and status != DoorState.OPEN:
                occupancy = CellState.CLOSED_DOOR
            state.observe_cell(cell, occupancy, entity)

    here = state.ensure_contains(state.world_to_grid(*agent_pos))
    state.occ[here] = CellState.FREE
    # Only an (open) door can share the agent's tile.
    underfoot = state.entities.get(here)
    if underfoot is not None and underfoot.entity_type != EntityType.DOOR:
        del state.entities[here]


def parse_objective(mission: str) -> Optional[Tuple[EntityType, int]]:
    """The object a mission asks to pick up; None for "get to the goal"."""
    match = _OBJECTIVE.search(mission)
    if match is None or match[1] not in COLOR_TO_IDX:
        return None
    # DoorKey's "use the key to open the door" names a tool, not an objective,
    # and carries no color, so it does not match.
    return EntityType[match[2].upper()], COLOR_TO_IDX[match[1]]


class MiniGridAdapter:
    localized = True  # Odometry is exact.

    def __init__(self, env: gym.Env, map_size: int = 32):
        self.env = env
        self.map_size = map_size
        self.state = MentalMapState.empty((map_size, map_size))

    def reset(self, seed: Optional[int] = None) -> MentalMapState:
        obs, _ = self.env.reset(seed=seed)
        self.state = MentalMapState.empty((self.map_size, self.map_size))
        self.state.objective = parse_objective(obs["mission"])
        self._fuse(obs)
        return self.state

    def step(self, action: int) -> StepOutcome:
        obs, reward, terminated, truncated, _ = self.env.step(action)
        self.state.step_count += 1
        self._fuse(obs)
        return StepOutcome(float(reward), bool(terminated), bool(truncated))

    def close(self) -> None:
        self.env.close()

    def _fuse(self, obs: dict) -> None:
        body = self.env.unwrapped
        ax, ay = (int(v) for v in body.agent_pos)
        heading = int(body.agent_dir)
        held = body.carrying
        inventory = None
        if held is not None:
            inventory = (EntityType[held.type.upper()], COLOR_TO_IDX[held.color])

        self.state.agent = AgentState(
            grid_pos=self.state.ensure_contains(self.state.world_to_grid(ax, ay)),
            world_pos=(float(ax), float(ay), 0.0),
            yaw_rad=heading * math.pi / 2,
            cardinal_dir=heading,
            inventory=inventory,
        )
        stamp_view(self.state, obs["image"], (ax, ay), heading)
