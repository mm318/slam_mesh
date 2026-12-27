"""Grid search: single-pair A* and single-source Dijkstra reachability.

Paths exclude the start cell, so an empty path means "already there" and
`path[0]` is always the next cell to enter or face. The kernels are 3D; a 2D
map is a single layer.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from numba import njit

from ..core.mental_map import Cell, CellState

Path = List[Cell]

_FREE = int(CellState.FREE)

# Straight moves come first; ties between equal paths resolve in this order.
_PLANAR = [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)]
_PLANAR_DIAGONAL = [(1, 1, 0), (-1, 1, 0), (-1, -1, 0), (1, -1, 0)]
_STRAIGHT = [*_PLANAR, (0, 0, 1), (0, 0, -1)]
_DIAGONAL = [
    move for move in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, move)) > 1
]
_MOVES = {
    n: np.array(moves, dtype=np.int64)
    for n, moves in {
        4: _PLANAR,
        8: _PLANAR + _PLANAR_DIAGONAL,
        6: _STRAIGHT,
        26: _STRAIGHT + _DIAGONAL,
    }.items()
}
DIMENSIONS = {4: 2, 8: 2, 6: 3, 26: 3}  # Map axes each connectivity is for.


@njit(cache=True)
def _heuristic(dx, dy, dz, diagonal):
    dx, dy, dz = abs(dx), abs(dy), abs(dz)
    if not diagonal:
        return float(dx + dy + dz)
    low, high = min(dx, dy, dz), max(dx, dy, dz)
    middle = dx + dy + dz - low - high
    return high + (2.0**0.5 - 1.0) * middle + (3.0**0.5 - 2.0**0.5) * low


@njit(cache=True, inline="always")
def _sweeps_free(occ, x, y, z, dx, dy, dz):
    """A diagonal step also passes through every cell of the box it spans."""
    if dx and occ[x + dx, y, z] != _FREE:
        return False
    if dy and occ[x, y + dy, z] != _FREE:
        return False
    if dz and occ[x, y, z + dz] != _FREE:
        return False
    if dx and dy and dz:
        return (
            occ[x + dx, y + dy, z] == _FREE
            and occ[x + dx, y, z + dz] == _FREE
            and occ[x, y + dy, z + dz] == _FREE
        )
    return True


@njit(cache=True)
def _search(occ, soft, start, goal, goal_occupied, moves, max_cost):
    """Dijkstra, or A* when a goal is given (goal[0] >= 0).

    Returns each cell's cost and the index of the move that entered it.
    """
    w, h, d = occ.shape
    cost = np.full((w, h, d), np.inf, dtype=np.float64)
    move = np.full((w, h, d), -1, dtype=np.int8)
    closed = np.zeros((w, h, d), dtype=np.bool_)
    gx, gy, gz = goal
    directed = gx >= 0
    count = len(moves)
    diagonal = count in (8, 26)

    sx, sy, sz = start
    cost[sx, sy, sz] = 0.0
    heap = [(0.0, (sx * h + sy) * d + sz)]
    while heap:
        _, index = heapq.heappop(heap)
        x, y, z = index // (h * d), index // d % h, index % d
        if closed[x, y, z]:
            continue
        closed[x, y, z] = True
        if directed and x == gx and y == gy and z == gz:
            break

        for k in range(count):
            dx, dy, dz = moves[k, 0], moves[k, 1], moves[k, 2]
            nx, ny, nz = x + dx, y + dy, z + dz
            if not (0 <= nx < w and 0 <= ny < h and 0 <= nz < d) or closed[nx, ny, nz]:
                continue
            is_goal = nx == gx and ny == gy and nz == gz
            if occ[nx, ny, nz] != _FREE and not (goal_occupied and is_goal):
                continue
            axes = abs(dx) + abs(dy) + abs(dz)
            if axes > 1 and not _sweeps_free(occ, x, y, z, dx, dy, dz):
                continue

            candidate = cost[x, y, z] + axes**0.5 * (1.0 + soft[nx, ny, nz])
            if candidate < cost[nx, ny, nz] and candidate <= max_cost:
                cost[nx, ny, nz] = candidate
                move[nx, ny, nz] = k
                priority = candidate
                if directed:
                    priority += _heuristic(gx - nx, gy - ny, gz - nz, diagonal)
                heapq.heappush(heap, (priority, (nx * h + ny) * d + nz))
    return cost, move


@njit(cache=True)
def _flood(free, soft, start, steps, lengths, sweeps, max_cost):
    """Dijkstra without a heap, on flat grids with a blocked border.

    `steps` are index offsets per move; `sweeps` are those of the cells a
    diagonal move also passes through, 0 if none. Returns each cell's cost and
    the move that entered it. Every step costs at least 1, so no cell in a cost
    bucket of width 1 can improve another one in it: the cells of a bucket are
    final in any order.
    """
    cost = np.full(len(free), np.inf, dtype=np.float64)
    move = np.full(len(free), -1, dtype=np.int8)
    closed = ~free

    # Circular buckets as linked lists. One step spans fewer than `count`.
    count = int(lengths.max() * (1.0 + soft.max())) + 2
    head = np.full(count, -1, dtype=np.int64)
    room = len(steps) * int(free.sum()) + 1
    link = np.empty(room, dtype=np.int32)
    node = np.empty(room, dtype=np.int32)
    cost[start] = 0.0
    link[0], node[0], head[0] = -1, start, 0
    used, waiting, level = 1, 1, 0
    closed[start] = False  # The start may be blocked; it is left, not entered.

    while waiting:
        slot = level % count
        entry = head[slot]
        if entry < 0:
            level += 1
            continue
        head[slot] = link[entry]
        waiting -= 1
        cell = node[entry]
        if closed[cell]:
            continue
        closed[cell] = True
        here = cost[cell]

        for k in range(len(steps)):
            other = cell + steps[k]
            if closed[other]:
                continue
            candidate = here + lengths[k] * (1.0 + soft[other])
            if candidate >= cost[other] or candidate > max_cost:
                continue
            blocked = False
            for i in range(sweeps.shape[1]):
                if sweeps[k, i] == 0:
                    break
                if not free[cell + sweeps[k, i]]:
                    blocked = True
                    break
            if blocked:
                continue
            cost[other] = candidate
            move[other] = k
            bucket = int(candidate) % count
            link[used], node[used] = head[bucket], other
            head[bucket] = used
            used += 1
            waiting += 1
    return cost, move


def _swept(moves: np.ndarray) -> np.ndarray:
    """Per move, the other cells of the box it spans, padded with zero moves."""
    out = np.zeros((len(moves), 6, 3), dtype=np.int64)
    for row, delta in zip(out, moves):
        partial = {tuple(delta * keep) for keep in itertools.product((0, 1), repeat=3)}
        for i, cell in enumerate(sorted(partial - {(0, 0, 0), tuple(delta)})):
            row[i] = cell
    return out


_SWEPT = {n: _swept(moves) for n, moves in _MOVES.items()}


def _bucket_flood(occ, soft, start, connectivity, max_cost):
    """`_flood` on 3D grids; same results as `_search`."""
    moves = _MOVES[connectivity]
    shape = tuple(n + 2 for n in occ.shape)
    strides = np.array([shape[1] * shape[2], shape[2], 1], dtype=np.int64)
    core = (slice(1, -1),) * 3
    free, price = np.zeros(shape, dtype=np.bool_), np.zeros(shape, dtype=np.float32)
    free[core], price[core] = occ == _FREE, soft
    cost, move = _flood(
        free.ravel(), price.ravel(), int((np.array(start) + 1) @ strides), moves @ strides,
        np.sqrt(np.abs(moves).sum(axis=1)), _SWEPT[connectivity] @ strides, max_cost,
    )
    return cost.reshape(shape)[core], move.reshape(shape)[core]


def layered(grid: np.ndarray) -> np.ndarray:
    """A 2D grid as a single 3D layer, contiguous for the kernels."""
    return np.ascontiguousarray(grid.reshape(grid.shape + (1,) * (3 - grid.ndim)))


def _lift(cell: Cell) -> Tuple[int, int, int]:
    x, y, *z = (int(c) for c in cell)
    return x, y, z[0] if z else 0


def _soft(occ: np.ndarray, soft_cost_map: Optional[np.ndarray]) -> np.ndarray:
    if soft_cost_map is None:
        return np.zeros(layered(occ).shape, dtype=np.float32)
    return layered(soft_cost_map.astype(np.float32, copy=False))


def _trace(move: np.ndarray, moves: np.ndarray, start: Cell, goal: Cell) -> Path:
    path: Path = []
    cell = goal
    while cell != start:
        path.append(cell)
        cell = tuple(c - int(d) for c, d in zip(cell, moves[move[cell]]))
    path.reverse()
    return path


def _inside(occ: np.ndarray, cell: Cell) -> bool:
    return all(0 <= c < size for c, size in zip(cell, occ.shape))


def _moves(connectivity: int, ndim: int) -> np.ndarray:
    if DIMENSIONS.get(connectivity) != ndim:
        raise ValueError(f"connectivity {connectivity} does not fit a {ndim}D map")
    return _MOVES[connectivity]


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
    moves = _moves(connectivity, occ.ndim)
    if not _inside(occ, start) or not _inside(occ, goal):
        return None
    if start == goal:
        return []
    if occ[goal] != CellState.FREE and not allow_goal_occupied:
        return None

    cost, move = _search(
        layered(occ), _soft(occ, soft_cost_map), _lift(start), _lift(goal),
        allow_goal_occupied, moves, np.inf,
    )
    if not np.isfinite(cost[_lift(goal)]):
        return None
    return _trace(move.reshape(occ.shape), moves, start, goal)


@dataclass(frozen=True)
class DistanceField:
    """Exact shortest-path costs from one start to every reachable FREE cell."""

    start: Cell
    cost: np.ndarray
    move: np.ndarray  # Index into `moves` of the last step to each cell.
    moves: np.ndarray

    def reachable(self, cell: Cell) -> bool:
        return _inside(self.cost, cell) and bool(np.isfinite(self.cost[cell]))

    def path_to(self, cell: Cell) -> Path:
        if not self.reachable(cell):
            raise ValueError(f"{cell} is not reachable from {self.start}")
        return _trace(self.move, self.moves, self.start, cell)


def flood_fill(
    occ: np.ndarray,
    start: Cell,
    connectivity: int = 4,
    soft_cost_map: Optional[np.ndarray] = None,
    max_cost: float = np.inf,
) -> DistanceField:
    """Score every candidate in one pass; reconstruct only the winner's path."""
    moves = _moves(connectivity, occ.ndim)
    soft = _soft(occ, soft_cost_map)
    if connectivity == 4:
        # Same costs, and small 2D grids gain nothing from buckets. The heap's
        # tie-breaking happens to need fewer turns, which MiniGrid charges for.
        cost, move = _search(
            layered(occ), soft, _lift(start), (-1, -1, -1), False, moves, max_cost
        )
    else:
        cost, move = _bucket_flood(layered(occ), soft, _lift(start), connectivity, max_cost)
    return DistanceField(start, cost.reshape(occ.shape), move.reshape(occ.shape), moves)
