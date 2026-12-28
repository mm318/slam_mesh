"""Canonical, backend-agnostic map contract.

This is the only state the navigation stack and decision policies may read.
Adapters write it; nothing here knows which simulator or sensor produced it.
Maps have two axes for walking agents or three for flying ones; a cell always
has as many indices as its map has axes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

Cell = Tuple[int, ...]


def shifted(cell: Cell, offset: Cell) -> Cell:
    return tuple(c + d for c, d in zip(cell, offset))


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
    pitch_rad: float = 0.0  # Camera elevation, up positive.


@dataclass
class MentalMapState:
    occ: np.ndarray  # shape (W, H) or (W, H, D), dtype=int8
    cell_size: float  # 1.0 in MiniGrid; e.g. 0.05..0.15 m in 3D
    origin_world: Tuple[float, ...]  # World position of the center of cell (0, 0[, 0]).
    entities: Dict[Cell, SemanticEntity] = field(default_factory=dict)
    agent: Optional[AgentState] = None
    step_count: int = 0
    # Entity the task instruction asks for, as (type, color); None means "reach
    # any GOAL". Comes from the instruction, never from simulator state.
    objective: Optional[Tuple[EntityType, int]] = None
    # World positions where something was glimpsed but not identified.
    unidentified: List[Tuple[float, ...]] = field(default_factory=list)

    @classmethod
    def empty(
        cls,
        shape: Tuple[int, ...],
        cell_size: float = 1.0,
        origin_world: Optional[Tuple[float, ...]] = None,
    ) -> "MentalMapState":
        occ = np.full(shape, CellState.UNKNOWN, dtype=np.int8)
        return cls(occ, cell_size, origin_world or (0.0,) * len(shape))

    @property
    def ndim(self) -> int:
        return self.occ.ndim

    def world_to_grid(self, *point: float) -> Cell:
        """Cell containing a world point given by one coordinate per map axis."""
        return tuple(
            math.floor((p - o) / self.cell_size + 0.5)
            for p, o in zip(point, self.origin_world, strict=True)
        )

    def grid_to_world(self, *cell: int) -> Tuple[float, ...]:
        return tuple(
            o + c * self.cell_size for c, o in zip(cell, self.origin_world, strict=True)
        )

    def in_bounds(self, cell: Cell) -> bool:
        return all(0 <= c < size for c, size in zip(cell, self.occ.shape))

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
        shift = [0] * self.ndim
        index = list(cell)
        for axis in range(self.ndim):
            while not 0 <= index[axis] < shape[axis]:
                if index[axis] < 0:
                    shift[axis] += shape[axis]
                    index[axis] += shape[axis]
                shape[axis] *= 2

        grown = np.full(shape, CellState.UNKNOWN, dtype=np.int8)
        grown[tuple(slice(d, d + n) for d, n in zip(shift, self.occ.shape))] = self.occ
        self.occ = grown
        self._reindex(shift)
        return tuple(index)

    def grow_past_free_edges(self) -> None:
        """Grow wherever free space reaches the edge; there is more to explore there."""
        for axis in range(self.ndim):
            for high in (False, True):
                if (np.take(self.occ, -int(high), axis=axis) == CellState.FREE).any():
                    beyond = [0] * self.ndim
                    beyond[axis] = self.occ.shape[axis] if high else -1
                    self.ensure_contains(tuple(beyond))

    def _reindex(self, shift: Sequence[int]) -> None:
        """Move the origin and every stored index by `shift` cells."""
        self.origin_world = tuple(
            o - d * self.cell_size for o, d in zip(self.origin_world, shift)
        )
        moved: Dict[Cell, SemanticEntity] = {}
        for entity in self.entities.values():
            entity.grid_pos = shifted(entity.grid_pos, shift)
            moved[entity.grid_pos] = entity
        self.entities = moved
        if self.agent is not None:
            self.agent.grid_pos = shifted(self.agent.grid_pos, shift)

    def cropped(self, margin: int = 1) -> Tuple["MentalMapState", Cell]:
        """The known part of the map as its own state, and where it starts.

        Planning cost then follows the explored volume, not the allocated one.
        Entities outside the crop, which nothing can reach, are left out.
        """
        here = self.agent.grid_pos
        known = self.occ != CellState.UNKNOWN
        lo, hi = [], []
        for axis in range(self.ndim):
            others = tuple(a for a in range(self.ndim) if a != axis)
            hits = np.flatnonzero(known.any(axis=others))
            first, last = (hits[0], hits[-1]) if len(hits) else (here[axis], here[axis])
            lo.append(max(int(min(first, here[axis])) - margin, 0))
            hi.append(min(int(max(last, here[axis])) + margin + 1, self.occ.shape[axis]))

        crop = replace(
            self,
            occ=self.occ[tuple(slice(a, b) for a, b in zip(lo, hi))].copy(),
            entities={
                cell: replace(entity)
                for cell, entity in self.entities.items()
                if all(a <= c < b for c, a, b in zip(cell, lo, hi))
            },
            agent=replace(self.agent),
        )
        crop._reindex([-a for a in lo])
        return crop, tuple(lo)
