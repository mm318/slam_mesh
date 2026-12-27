"""Agent-footprint handling: hard inflation plus a graded clearance cost."""

from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np
from numba import njit

from ..core.mental_map import Cell, CellState
from .astar import layered

_OBSTACLE = int(CellState.OBSTACLE)
_CLOSED_DOOR = int(CellState.CLOSED_DOOR)


@njit(cache=True)
def _squared_distance(occ, reach):
    """Squared distance to the nearest solid cell, exact up to `reach` cells.

    Larger distances saturate at (reach + 1)^2. One pass per axis: each keeps
    the smallest of the previous pass's values plus the squared offset.
    """
    w, h, d = occ.shape
    far = (reach + 1) ** 2
    along_z = np.full((w, h, d), far, dtype=np.int32)
    for x in range(w):
        for y in range(h):
            for step in (1, -1):
                gap = reach + 1
                for z in range(d) if step == 1 else range(d - 1, -1, -1):
                    solid = occ[x, y, z] == _OBSTACLE or occ[x, y, z] == _CLOSED_DOOR
                    gap = 0 if solid else min(gap + 1, reach + 1)
                    along_z[x, y, z] = min(along_z[x, y, z], gap * gap)

    along_y = along_z.copy()
    for x in range(w):
        for y in range(h):
            for near in range(max(y - reach, 0), min(y + reach + 1, h)):
                offset = (near - y) ** 2
                if offset:
                    for z in range(d):
                        along_y[x, y, z] = min(along_y[x, y, z], along_z[x, near, z] + offset)

    out = along_y.copy()
    for x in range(w):
        for near in range(max(x - reach, 0), min(x + reach + 1, w)):
            offset = (near - x) ** 2
            if offset:
                for y in range(h):
                    for z in range(d):
                        out[x, y, z] = min(out[x, y, z], along_y[near, y, z] + offset)
    return out


def squared_clearance(occ: np.ndarray, reach: int) -> np.ndarray:
    """Squared cells to the nearest solid cell, saturating beyond `reach`."""
    return _squared_distance(layered(occ), reach).reshape(occ.shape)


def inflate_obstacles(
    occ: np.ndarray,
    radius_cells: int,
    agent_pos: Optional[Cell] = None,
    clearance: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dilate solid cells onto FREE cells with a round footprint.

    Shut doors are as solid as walls, so they are dilated too. UNKNOWN and
    CLOSED_DOOR keep their meaning: neither is overwritten, so frontiers and
    door interactions stay visible. The agent's own cell is never turned into
    an obstacle. `clearance` may pass in a `squared_clearance` that reaches at
    least this far.
    """
    inflated = occ.copy()
    if radius_cells <= 0:
        return inflated

    if clearance is None:
        clearance = squared_clearance(occ, radius_cells)
    covered = clearance <= radius_cells**2
    inflated[covered & (occ == CellState.FREE)] = CellState.OBSTACLE

    if agent_pos is not None and inflated[agent_pos] == CellState.OBSTACLE:
        inflated[agent_pos] = CellState.FREE
    return inflated


def soft_cost_map(
    occ: np.ndarray,
    inflated: np.ndarray,
    soft_radius_cells: int,
    soft_weight: float,
    band_penalty: float,
    clearance: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extra A* cost per cell (0 in open space).

    `soft_weight` pushes paths away from walls. `band_penalty` applies to FREE
    cells the full footprint inflation would have blocked. Planning on a grid
    inflated by a smaller radius together with this penalty keeps a doorway that
    inflation seals reachable, at a price, instead of hiding the room behind it.
    """
    cost = np.zeros(occ.shape, dtype=np.float32)
    if soft_radius_cells > 0 and soft_weight > 0:
        if clearance is None:
            clearance = squared_clearance(occ, soft_radius_cells)
        limit = (soft_radius_cells + 1) ** 2
        distance = np.sqrt(np.arange(limit + 1, dtype=np.float32))
        table = soft_weight * (1.0 - distance / (soft_radius_cells + 1))
        cost = table[np.minimum(clearance, limit)]
    cost[(inflated == CellState.OBSTACLE) & (occ == CellState.FREE)] += band_penalty
    return cost


@njit(cache=True)
def _any_solid_near(occ, cells, offsets):
    for x, y, z in cells:
        for dx, dy, dz in offsets:
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < occ.shape[0] and 0 <= ny < occ.shape[1] and 0 <= nz < occ.shape[2]:
                if occ[nx, ny, nz] == _OBSTACLE or occ[nx, ny, nz] == _CLOSED_DOOR:
                    return True
    return False


def touches_solid(
    occ: np.ndarray, cells: Iterable[Cell], radius_cells: float, agent_pos: Optional[Cell] = None
) -> bool:
    """Whether a body of this radius hits something solid at any of `cells`.

    Agrees with `inflate_obstacles`, but costs nothing for the rest of the map:
    unknown cells and the agent's own free cell never count.
    """
    wanted = [
        c for c in cells
        if occ[c] != CellState.UNKNOWN and (c != agent_pos or occ[c] != CellState.FREE)
    ]
    if not wanted:
        return False
    points = np.zeros((len(wanted), 3), dtype=np.int64)
    points[:, : occ.ndim] = wanted
    return bool(_any_solid_near(layered(occ), points, ball(radius_cells, occ.ndim, pad=3)))


def ball(radius_cells: float, ndim: int, pad: int = 0) -> np.ndarray:
    """Offsets of all cells within a radius, padded with zeros to `pad` axes."""
    reach = math.floor(radius_cells)
    grid = np.indices((2 * reach + 1,) * ndim).reshape(ndim, -1).T - reach
    offsets = grid[(grid**2).sum(axis=1) <= radius_cells**2]
    out = np.zeros((len(offsets), max(pad, ndim)), dtype=np.int64)
    out[:, :ndim] = offsets
    return out
