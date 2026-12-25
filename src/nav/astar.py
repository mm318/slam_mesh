"""Grid search: single-pair A* and single-source Dijkstra reachability.

Paths exclude the start cell, so an empty path means "already there" and
`path[0]` is always the next cell to enter or face.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from numba import njit

from ..core.mental_map import Cell, CellState

Path = List[Cell]

_FREE = int(CellState.FREE)
_SQRT2 = 2.0**0.5

# The first four entries are the 4-connected neighborhood.
_DX = np.array([1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
_DY = np.array([0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)


@njit(cache=True)
def _heuristic(dx, dy, connectivity):
    dx, dy = abs(dx), abs(dy)
    if connectivity == 4:
        return float(dx + dy)
    return float(max(dx, dy)) + (_SQRT2 - 1.0) * min(dx, dy)


@njit(cache=True)
def _search(occ, soft, sx, sy, gx, gy, goal_occupied, connectivity, max_cost):
    """Dijkstra, or A* when a goal is given (gx >= 0). Returns (cost, parent)."""
    w, h = occ.shape
    cost = np.full((w, h), np.inf, dtype=np.float64)
    parent = np.full((w, h), -1, dtype=np.int32)
    closed = np.zeros((w, h), dtype=np.bool_)
    directed = gx >= 0

    cost[sx, sy] = 0.0
    heap = [(0.0, sx * h + sy)]
    while heap:
        _, index = heapq.heappop(heap)
        x, y = index // h, index % h
        if closed[x, y]:
            continue
        closed[x, y] = True
        if directed and x == gx and y == gy:
            break

        for k in range(connectivity):
            nx, ny = x + _DX[k], y + _DY[k]
            if not (0 <= nx < w and 0 <= ny < h) or closed[nx, ny]:
                continue
            if occ[nx, ny] != _FREE and not (goal_occupied and nx == gx and ny == gy):
                continue
            step = 1.0
            if k >= 4:
                # A diagonal step sweeps both cardinal neighbors.
                if occ[nx, y] != _FREE or occ[x, ny] != _FREE:
                    continue
                step = _SQRT2

            candidate = cost[x, y] + step * (1.0 + soft[nx, ny])
            if candidate < cost[nx, ny] and candidate <= max_cost:
                cost[nx, ny] = candidate
                parent[nx, ny] = index
                priority = candidate
                if directed:
                    priority += _heuristic(gx - nx, gy - ny, connectivity)
                heapq.heappush(heap, (priority, nx * h + ny))
    return cost, parent


@njit(cache=True)
def _flood(occ, soft, sx, sy, connectivity, max_cost):
    """Dijkstra without a heap. Returns (cost, parent) like `_search`.

    Every step costs at least 1, so no cell in a cost bucket of width 1 can
    improve another one in it: the cells of a bucket are final in any order.
    """
    w, h = occ.shape
    cost = np.full((w, h), np.inf, dtype=np.float64)
    parent = np.full((w, h), -1, dtype=np.int32)
    closed = np.zeros((w, h), dtype=np.bool_)

    # Circular buckets as linked lists. One step spans fewer than `count`.
    count = int(_SQRT2 * (1.0 + soft.max())) + 2
    head = np.full(count, -1, dtype=np.int64)
    link = np.empty(connectivity * w * h + 1, dtype=np.int32)
    node = np.empty(connectivity * w * h + 1, dtype=np.int32)
    cost[sx, sy] = 0.0
    link[0], node[0], head[0] = -1, sx * h + sy, 0
    used, waiting, level = 1, 1, 0

    while waiting:
        entry = head[level % count]
        if entry < 0:
            level += 1
            continue
        head[level % count] = link[entry]
        waiting -= 1
        index = node[entry]
        x, y = index // h, index % h
        if closed[x, y]:
            continue
        closed[x, y] = True

        for k in range(connectivity):
            nx, ny = x + _DX[k], y + _DY[k]
            if not (0 <= nx < w and 0 <= ny < h) or closed[nx, ny] or occ[nx, ny] != _FREE:
                continue
            step = 1.0
            if k >= 4:
                if occ[nx, y] != _FREE or occ[x, ny] != _FREE:
                    continue
                step = _SQRT2
            candidate = cost[x, y] + step * (1.0 + soft[nx, ny])
            if candidate < cost[nx, ny] and candidate <= max_cost:
                cost[nx, ny] = candidate
                parent[nx, ny] = index
                bucket = int(candidate) % count
                link[used], node[used] = head[bucket], nx * h + ny
                head[bucket] = used
                used += 1
                waiting += 1
    return cost, parent


def _soft(occ: np.ndarray, soft_cost_map: Optional[np.ndarray]) -> np.ndarray:
    if soft_cost_map is None:
        return np.zeros(occ.shape, dtype=np.float32)
    return soft_cost_map.astype(np.float32, copy=False)


def _trace(parent: np.ndarray, start: Cell, goal: Cell) -> Path:
    h = parent.shape[1]
    path: Path = []
    cell = goal
    while cell != start:
        path.append(cell)
        index = int(parent[cell])
        cell = (index // h, index % h)
    path.reverse()
    return path


def _inside(occ: np.ndarray, cell: Cell) -> bool:
    return 0 <= cell[0] < occ.shape[0] and 0 <= cell[1] < occ.shape[1]


def _check_connectivity(connectivity: int) -> None:
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, not {connectivity}")


def plan_path(
    occ: np.ndarray,
    start: Cell,
    goal: Cell,
    allow_goal_occupied: bool = False,
    connectivity: int = 4,
    soft_cost_map: Optional[np.ndarray] = None,
) -> Optional[Path]:
    """Shortest path over FREE cells, or None when the goal is unreachable.

    With `allow_goal_occupied`, the goal itself may be a door or obstacle; the
    controller then stops one cell short and faces it.
    """
    _check_connectivity(connectivity)
    if not _inside(occ, start) or not _inside(occ, goal):
        return None
    if start == goal:
        return []
    if occ[goal] != CellState.FREE and not allow_goal_occupied:
        return None

    cost, parent = _search(
        occ, _soft(occ, soft_cost_map), *start, *goal, allow_goal_occupied, connectivity, np.inf
    )
    return _trace(parent, start, goal) if np.isfinite(cost[goal]) else None


@dataclass(frozen=True)
class DistanceField:
    """Exact shortest-path costs from one start to every reachable FREE cell."""

    start: Cell
    cost: np.ndarray
    parent: np.ndarray

    def reachable(self, cell: Cell) -> bool:
        return _inside(self.cost, cell) and bool(np.isfinite(self.cost[cell]))

    def path_to(self, cell: Cell) -> Path:
        if not self.reachable(cell):
            raise ValueError(f"{cell} is not reachable from {self.start}")
        return _trace(self.parent, self.start, cell)


def flood_fill(
    occ: np.ndarray,
    start: Cell,
    connectivity: int = 4,
    soft_cost_map: Optional[np.ndarray] = None,
    max_cost: float = np.inf,
) -> DistanceField:
    """Score every candidate in one pass; reconstruct only the winner's path."""
    _check_connectivity(connectivity)
    soft = _soft(occ, soft_cost_map)
    if connectivity == 8:
        cost, parent = _flood(occ, soft, *start, connectivity, max_cost)
    else:
        # Same costs, and small 2D grids gain nothing from buckets. The heap's
        # tie-breaking happens to need fewer turns, which MiniGrid charges for.
        cost, parent = _search(occ, soft, *start, -1, -1, False, connectivity, max_cost)
    return DistanceField(start, cost, parent)
