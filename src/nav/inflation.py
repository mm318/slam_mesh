"""Agent-footprint handling: hard inflation plus a graded clearance cost."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import cv2
import numpy as np

from ..core.mental_map import Cell, CellState


@lru_cache(maxsize=32)
def _disk(radius: int) -> np.ndarray:
    span = np.arange(-radius, radius + 1)
    return (span[:, None] ** 2 + span[None, :] ** 2 <= radius * radius).astype(np.uint8)


def _solid(occ: np.ndarray) -> np.ndarray:
    return ((occ == CellState.OBSTACLE) | (occ == CellState.CLOSED_DOOR)).astype(np.uint8)


def inflate_obstacles(
    occ: np.ndarray, radius_cells: int, agent_pos: Optional[Cell] = None
) -> np.ndarray:
    """Dilate solid cells onto FREE cells with a circular footprint.

    Shut doors are as solid as walls, so they are dilated too. UNKNOWN and
    CLOSED_DOOR keep their meaning: neither is overwritten, so frontiers and
    door interactions stay visible. The agent's own cell is never turned into
    an obstacle.
    """
    inflated = occ.copy()
    if radius_cells <= 0:
        return inflated

    covered = cv2.dilate(
        _solid(occ), _disk(radius_cells), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    inflated[(covered > 0) & (occ == CellState.FREE)] = CellState.OBSTACLE

    if agent_pos is not None and inflated[agent_pos] == CellState.OBSTACLE:
        inflated[agent_pos] = CellState.FREE
    return inflated


def clearance_cells(occ: np.ndarray) -> np.ndarray:
    """Distance, in cells, from each cell to the nearest solid cell."""
    clear = 1 - _solid(occ)
    if clear.all():
        return np.full(occ.shape, np.inf, dtype=np.float32)
    return cv2.distanceTransform(clear, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def soft_cost_map(
    occ: np.ndarray,
    inflated: np.ndarray,
    soft_radius_cells: int,
    soft_weight: float,
    band_penalty: float,
) -> np.ndarray:
    """Extra A* cost per cell (0 in open space).

    `soft_weight` pushes paths away from walls. `band_penalty` applies to FREE
    cells the full footprint inflation would have blocked. Planning on a grid
    inflated by a smaller radius together with this penalty keeps a doorway that
    inflation seals reachable, at a price, instead of hiding the room behind it.
    """
    cost = np.zeros(occ.shape, dtype=np.float32)
    if soft_radius_cells > 0 and soft_weight > 0:
        clearance = clearance_cells(occ)
        cost += soft_weight * np.clip(1.0 - clearance / (soft_radius_cells + 1), 0.0, 1.0)
    cost[(inflated == CellState.OBSTACLE) & (occ == CellState.FREE)] += band_penalty
    return cost
