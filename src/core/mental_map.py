"""Canonical, backend-agnostic map contract.

This is the only state the navigation stack and decision policies may read.
Adapters write it; nothing here knows which simulator or sensor produced it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Iterator, Optional, Tuple

import numpy as np

Cell = Tuple[int, int]


class CellState(IntEnum):
    UNKNOWN = -1
    FREE = 0
    OBSTACLE = 1
    CLOSED_DOOR = 2


class EntityType(IntEnum):
    DOOR = 4
    KEY = 5
    BALL = 6
    BOX = 7
    GOAL = 8


class DoorState(IntEnum):
    OPEN = 0
    CLOSED = 1
    LOCKED = 2


# Objects that physically occupy their cell although `occ` reports it as FREE
# (keys) or that the agent may move out of the way (balls, boxes).
MOVABLE_TYPES = (EntityType.KEY, EntityType.BALL, EntityType.BOX)


@dataclass
class SemanticEntity:
    entity_type: EntityType
    color: int
    state: int
    grid_pos: Cell
    world_pos: Tuple[float, float, float]
    last_seen_step: int
    confidence: float = 1.0


@dataclass
class AgentState:
    grid_pos: Cell
    world_pos: Tuple[float, float, float]
    yaw_rad: float
    cardinal_dir: Optional[int]  # 0=E, 1=S, 2=W, 3=N (None in continuous 3D)
    inventory: Optional[Tuple[EntityType, int]] = None  # (type, color)


@dataclass
class MentalMapState:
    occ: np.ndarray  # shape (W, H), dtype=int8
    cell_size: float  # 1.0 in MiniGrid; e.g. 0.05..0.10 m in 3D
    origin_world_xy: Tuple[float, float]  # world (x, y) of the center of cell (0, 0)
    entities: Dict[Cell, SemanticEntity] = field(default_factory=dict)
    agent: Optional[AgentState] = None
    step_count: int = 0
    # Entity the task instruction asks for, as (type, color); None means "reach
    # any GOAL". Comes from the instruction, never from simulator state.
    objective: Optional[Tuple[EntityType, int]] = None

    @classmethod
    def empty(
        cls,
        shape: Tuple[int, int],
        cell_size: float = 1.0,
        origin_world_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> "MentalMapState":
        occ = np.full(shape, CellState.UNKNOWN, dtype=np.int8)
        return cls(occ=occ, cell_size=cell_size, origin_world_xy=origin_world_xy)

    def world_to_grid(self, wx: float, wy: float) -> Cell:
        ox, oy = self.origin_world_xy
        return (
            math.floor((wx - ox) / self.cell_size + 0.5),
            math.floor((wy - oy) / self.cell_size + 0.5),
        )

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        ox, oy = self.origin_world_xy
        return ox + gx * self.cell_size, oy + gy * self.cell_size

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.occ.shape[0] and 0 <= cell[1] < self.occ.shape[1]

    def cell_state(self, cell: Cell) -> CellState:
        """State of a cell; anything outside the array is unobserved."""
        return CellState(int(self.occ[cell])) if self.in_bounds(cell) else CellState.UNKNOWN

    def iter_entities(self, *types: EntityType) -> Iterator[SemanticEntity]:
        for entity in self.entities.values():
            if not types or entity.entity_type in types:
                yield entity

    def observe_cell(
        self, cell: Cell, state: CellState, entity: Optional[SemanticEntity] = None
    ) -> None:
        """Space-carve one actively observed cell, then write what is there now."""
        self.entities.pop(cell, None)
        self.occ[cell] = state
        if entity is not None:
            self.entities[cell] = entity

    def ensure_contains(self, cell: Cell) -> Cell:
        """Grow by powers of two until `cell` fits; return its (shifted) index.

        World coordinates are unaffected: the origin moves with the array, and
        entity and agent grid indices are rewritten to match.
        """
        if self.in_bounds(cell):
            return cell

        shape = list(self.occ.shape)
        shift = [0, 0]
        index = list(cell)
        for axis in range(2):
            while not 0 <= index[axis] < shape[axis]:
                if index[axis] < 0:
                    shift[axis] += shape[axis]
                    index[axis] += shape[axis]
                shape[axis] *= 2

        grown = np.full(shape, CellState.UNKNOWN, dtype=np.int8)
        w, h = self.occ.shape
        dx, dy = shift
        grown[dx : dx + w, dy : dy + h] = self.occ
        self.occ = grown
        self.origin_world_xy = (
            self.origin_world_xy[0] - dx * self.cell_size,
            self.origin_world_xy[1] - dy * self.cell_size,
        )

        if dx or dy:
            moved: Dict[Cell, SemanticEntity] = {}
            for (x, y), entity in self.entities.items():
                entity.grid_pos = (entity.grid_pos[0] + dx, entity.grid_pos[1] + dy)
                moved[(x + dx, y + dy)] = entity
            self.entities = moved
            if self.agent is not None:
                x, y = self.agent.grid_pos
                self.agent.grid_pos = (x + dx, y + dy)

        return index[0], index[1]
