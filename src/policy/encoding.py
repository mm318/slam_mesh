"""Fixed-size tensors for the learned scorer, built only from MentalMapState."""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

import numpy as np

from ..core.candidate import CANDIDATE_KINDS, GOAL, PICKUP, Candidate
from ..core.mental_map import CellState, DoorState, EntityType, MentalMapState

MAP_SIZE = 32
# unknown, free, wall, closed_door, locked_door, key, goal, agent_pos
MAP_CHANNELS = 8
NUM_COLORS = 6
MAX_CANDIDATES = 32
CANDIDATE_FEATURES = len(CANDIDATE_KINDS) + NUM_COLORS + len(DoorState) + 1 + 4  # = 20
_PATH_SCALE = 32.0
_FRONTIER_SCALE = 16.0


def encode_map(state: MentalMapState) -> np.ndarray:
    """(8, 32, 32) float32, centered on the agent.

    The window doubles until it covers everything known, then each block is
    max-pooled, so small features such as keys survive downsampling.
    """
    if state.ndim != 2:
        raise ValueError("The learned policy reads 2D maps only; use the heuristic policy in 3D")
    ax, ay = state.agent.grid_pos
    known = np.argwhere(state.occ != CellState.UNKNOWN)
    reach = int(np.abs(known - (ax, ay)).max()) if len(known) else 0
    factor = 1
    while reach >= MAP_SIZE // 2 * factor:
        factor *= 2

    size = MAP_SIZE * factor
    window = np.full((size, size), CellState.UNKNOWN, dtype=np.int8)
    ox, oy = ax - size // 2, ay - size // 2
    x0, y0 = max(ox, 0), max(oy, 0)
    x1 = min(ox + size, state.occ.shape[0])
    y1 = min(oy + size, state.occ.shape[1])
    window[x0 - ox : x1 - ox, y0 - oy : y1 - oy] = state.occ[x0:x1, y0:y1]

    planes = np.zeros((MAP_CHANNELS, size, size), dtype=np.float32)
    planes[0] = window == CellState.UNKNOWN
    planes[1] = window == CellState.FREE
    planes[2] = window == CellState.OBSTACLE
    planes[3] = window == CellState.CLOSED_DOOR
    for entity in state.iter_entities():
        x, y = entity.grid_pos[0] - ox, entity.grid_pos[1] - oy
        if entity.entity_type == EntityType.DOOR and entity.state == DoorState.LOCKED:
            planes[3, x, y], planes[4, x, y] = 0.0, 1.0
        elif entity.entity_type == EntityType.KEY:
            planes[5, x, y] = 1.0
        elif entity.entity_type == EntityType.GOAL:
            planes[6, x, y] = 1.0
    planes[7, size // 2, size // 2] = 1.0
    if factor == 1:
        return planes
    blocks = planes.reshape(MAP_CHANNELS, MAP_SIZE, factor, MAP_SIZE, factor)
    return blocks.max(axis=(2, 4))


def encode_candidates(
    state: MentalMapState, candidates: List[Candidate]
) -> Tuple[np.ndarray, np.ndarray]:
    """Padded (MAX_CANDIDATES, F) features and the validity mask."""
    features = np.zeros((MAX_CANDIDATES, CANDIDATE_FEATURES), dtype=np.float32)
    mask = np.zeros(MAX_CANDIDATES, dtype=bool)
    ax, ay = state.agent.grid_pos
    for row, candidate in zip(features, candidates):
        row[CANDIDATE_KINDS.index(candidate.kind)] = 1.0
        offset = len(CANDIDATE_KINDS)
        entity = candidate.entity
        if entity is not None:
            row[offset + entity.color] = 1.0
        offset += NUM_COLORS
        if entity is not None and entity.entity_type == EntityType.DOOR:
            row[offset + entity.state] = 1.0
        offset += len(DoorState)
        if entity is not None and state.agent.inventory is not None:
            row[offset] = state.agent.inventory[1] == entity.color
        row[offset + 1] = (candidate.target_cell[0] - ax) / MAP_SIZE
        row[offset + 2] = (candidate.target_cell[1] - ay) / MAP_SIZE
        row[offset + 3] = candidate.path_len / _PATH_SCALE
        row[offset + 4] = candidate.frontier_size / _FRONTIER_SCALE
    mask[: len(candidates)] = True
    return features, mask


def shortlist(candidates: List[Candidate]) -> List[Candidate]:
    """At most MAX_CANDIDATES, dropping the farthest frontiers first."""
    if len(candidates) <= MAX_CANDIDATES:
        return candidates
    ranked = sorted(candidates, key=lambda c: (c.frontier_size > 0, c.path_len))
    return ranked[:MAX_CANDIDATES]


class OptionFilter:
    """The options worth scoring, tracked across the decisions of one episode.

    Every drop lands on a new cell, so taking and dropping the same object can
    go on forever without any two maps being equal. An object that was put down
    is therefore not offered again until the map or a door has changed. Without
    this memory the scorer would have to infer it, and it sees only the present.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._progress: Tuple = ()
        self._held: Optional[Tuple[EntityType, int]] = None
        self._put_down: Set[Tuple[EntityType, int]] = set()

    def __call__(self, state: MentalMapState, candidates: List[Candidate]) -> List[Candidate]:
        doors = sorted((d.grid_pos, d.state) for d in state.iter_entities(EntityType.DOOR))
        progress = (int((state.occ != CellState.UNKNOWN).sum()), tuple(doors))
        if progress != self._progress:
            self._progress = progress
            self._put_down.clear()
        held = state.agent.inventory
        if held is None and self._held is not None:
            self._put_down.add(self._held)
        self._held = held

        options = [
            c
            for c in candidates
            if c.interaction_mode != PICKUP
            or c.kind == GOAL
            or (c.entity.entity_type, c.entity.color) not in self._put_down
        ]
        return shortlist(options or candidates)
