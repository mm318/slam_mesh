"""Frontier extraction, 8-connected clustering, and the unreachable blacklist."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from numba import njit

from ..core.mental_map import Cell, CellState

_FREE = int(CellState.FREE)
_UNKNOWN = int(CellState.UNKNOWN)


@dataclass(frozen=True)
class Frontier:
    target: Cell  # Member of the cluster closest to its centroid.
    cells: np.ndarray  # (N, 2) grid indices.
    centroid: Tuple[float, float]

    @property
    def size(self) -> int:
        return len(self.cells)


@njit(cache=True)
def _frontier_mask(inflated, occ):
    w, h = occ.shape
    mask = np.zeros((w, h), dtype=np.bool_)
    for x in range(w):
        for y in range(h):
            if inflated[x, y] != _FREE:
                continue
            mask[x, y] = (
                (x > 0 and occ[x - 1, y] == _UNKNOWN)
                or (x + 1 < w and occ[x + 1, y] == _UNKNOWN)
                or (y > 0 and occ[x, y - 1] == _UNKNOWN)
                or (y + 1 < h and occ[x, y + 1] == _UNKNOWN)
            )
    return mask


@njit(cache=True)
def _cluster(mask):
    """8-connected BFS. Returns cells grouped by cluster and each group's end."""
    w, h = mask.shape
    pending = mask.copy()
    cells = np.empty((int(mask.sum()), 2), dtype=np.int64)
    ends = []
    head = tail = 0
    for x0 in range(w):
        for y0 in range(h):
            if not pending[x0, y0]:
                continue
            pending[x0, y0] = False
            cells[tail] = (x0, y0)
            tail += 1
            while head < tail:
                x, y = cells[head]
                head += 1
                for nx in range(max(x - 1, 0), min(x + 2, w)):
                    for ny in range(max(y - 1, 0), min(y + 2, h)):
                        if pending[nx, ny]:
                            pending[nx, ny] = False
                            cells[tail] = (nx, ny)
                            tail += 1
            ends.append(tail)
    return cells, np.array(ends, dtype=np.int64)


def frontier_mask(inflated_occ: np.ndarray, occ: np.ndarray) -> np.ndarray:
    """FREE after inflation, with a 4-connected neighbor never observed."""
    return _frontier_mask(inflated_occ, occ)


def detect_frontiers(
    inflated_occ: np.ndarray, occ: np.ndarray, min_frontier_size: int = 1
) -> List[Frontier]:
    cells, ends = _cluster(_frontier_mask(inflated_occ, occ))
    frontiers = []
    begin = 0
    for end in ends:
        members = cells[begin:end]
        begin = end
        if len(members) < min_frontier_size:
            continue
        centroid = members.mean(axis=0)
        nearest = members[np.argmin(((members - centroid) ** 2).sum(axis=1))]
        frontiers.append(
            Frontier(
                target=(int(nearest[0]), int(nearest[1])),
                cells=members,
                centroid=(float(centroid[0]), float(centroid[1])),
            )
        )
    return frontiers


def unknown_neighbors(occ: np.ndarray, cell: Cell) -> List[Cell]:
    """4-connected neighbors of `cell` that have never been observed."""
    x, y = cell
    w, h = occ.shape
    return [
        (nx, ny)
        for nx, ny in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1))
        if 0 <= nx < w and 0 <= ny < h and occ[nx, ny] == CellState.UNKNOWN
    ]


class FrontierBlacklist:
    """Targets that proved unreachable, ignored within a radius until expiry."""

    def __init__(self, radius_cells: float = 0.0, ttl_steps: int = 50):
        self.radius_cells = radius_cells
        self.ttl_steps = ttl_steps
        self._expiry: Dict[Cell, int] = {}

    def __len__(self) -> int:
        return len(self._expiry)

    def add(self, cell: Cell, step: int) -> None:
        self._expiry[cell] = step + self.ttl_steps

    def contains(self, cell: Cell, step: int) -> bool:
        limit = self.radius_cells**2
        return any(
            step < expiry and (cell[0] - x) ** 2 + (cell[1] - y) ** 2 <= limit
            for (x, y), expiry in self._expiry.items()
        )

    def prune(self, step: int) -> None:
        self._expiry = {c: e for c, e in self._expiry.items() if step < e}

    def clear(self) -> None:
        self._expiry.clear()
