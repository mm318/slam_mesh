"""Frontier extraction, clustering, and the unreachable blacklist."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from numba import njit

from ..core.mental_map import Cell, CellState
from .astar import layered

_FREE = int(CellState.FREE)
_UNKNOWN = int(CellState.UNKNOWN)


@dataclass(frozen=True)
class Frontier:
    target: Cell  # Member of the cluster closest to its centroid.
    cells: np.ndarray  # (N, ndim) grid indices.
    centroid: Tuple[float, ...]

    @property
    def size(self) -> int:
        return len(self.cells)


@njit(cache=True)
def _frontier_mask(inflated, occ):
    w, h, d = occ.shape
    mask = np.zeros((w, h, d), dtype=np.bool_)
    for x in range(w):
        for y in range(h):
            for z in range(d):
                if inflated[x, y, z] != _FREE:
                    continue
                mask[x, y, z] = (
                    (x > 0 and occ[x - 1, y, z] == _UNKNOWN)
                    or (x + 1 < w and occ[x + 1, y, z] == _UNKNOWN)
                    or (y > 0 and occ[x, y - 1, z] == _UNKNOWN)
                    or (y + 1 < h and occ[x, y + 1, z] == _UNKNOWN)
                    or (z > 0 and occ[x, y, z - 1] == _UNKNOWN)
                    or (z + 1 < d and occ[x, y, z + 1] == _UNKNOWN)
                )
    return mask


@njit(cache=True)
def _cluster(mask, reach):
    """BFS over touching cells, corners included.

    A cluster extends at most `reach` cells from its first cell along any axis.
    Returns cells grouped by cluster and each group's end.
    """
    w, h, d = mask.shape
    pending = mask.copy()
    cells = np.empty((int(mask.sum()), 3), dtype=np.int64)
    ends = []
    head = tail = 0
    for x0 in range(w):
        for y0 in range(h):
            for z0 in range(d):
                if not pending[x0, y0, z0]:
                    continue
                pending[x0, y0, z0] = False
                cells[tail] = (x0, y0, z0)
                tail += 1
                while head < tail:
                    x, y, z = cells[head]
                    head += 1
                    for nx in range(max(x - 1, 0), min(x + 2, w)):
                        for ny in range(max(y - 1, 0), min(y + 2, h)):
                            for nz in range(max(z - 1, 0), min(z + 2, d)):
                                if not pending[nx, ny, nz]:
                                    continue
                                if max(abs(nx - x0), abs(ny - y0), abs(nz - z0)) > reach:
                                    continue
                                pending[nx, ny, nz] = False
                                cells[tail] = (nx, ny, nz)
                                tail += 1
                ends.append(tail)
    return cells, np.array(ends, dtype=np.int64)


def cluster_cells(mask: np.ndarray, reach: int = 0) -> List[np.ndarray]:
    """Connected groups of True cells, each (N, ndim); `reach` 0 is unlimited."""
    cells, ends = _cluster(layered(mask), reach or max(mask.shape))
    return np.split(cells[:, : mask.ndim], ends[:-1]) if len(ends) else []


def frontier_mask(inflated_occ: np.ndarray, occ: np.ndarray) -> np.ndarray:
    """FREE after inflation, with a face neighbor never observed."""
    return _frontier_mask(layered(inflated_occ), layered(occ)).reshape(occ.shape)


def detect_frontiers(
    inflated_occ: np.ndarray, occ: np.ndarray, min_frontier_size: int = 1, reach: int = 0
) -> List[Frontier]:
    frontiers = []
    for members in cluster_cells(frontier_mask(inflated_occ, occ), reach):
        if len(members) < min_frontier_size:
            continue
        centroid = members.mean(axis=0)
        nearest = members[np.argmin(((members - centroid) ** 2).sum(axis=1))]
        frontiers.append(
            Frontier(
                target=tuple(int(c) for c in nearest),
                cells=members,
                centroid=tuple(float(c) for c in centroid),
            )
        )
    return frontiers


def unknown_neighbors(occ: np.ndarray, cell: Cell) -> List[Cell]:
    """Face neighbors of `cell` that have never been observed."""
    neighbors = [
        tuple(c + step * (a == axis) for a, c in enumerate(cell))
        for step in (1, -1)
        for axis in range(occ.ndim)
    ]
    return [
        n for n in neighbors
        if all(0 <= c < size for c, size in zip(n, occ.shape)) and occ[n] == CellState.UNKNOWN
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
        return any(
            step < expiry and math.dist(cell, other) <= self.radius_cells
            for other, expiry in self._expiry.items()
        )

    def prune(self, step: int) -> None:
        self._expiry = {c: e for c, e in self._expiry.items() if step < e}

    def clear(self) -> None:
        self._expiry.clear()
