import heapq
import itertools
import math

import numpy as np
import pytest

from mental_map_agent.core.mental_map import CellState
from mental_map_agent.nav.astar import flood_fill, plan_path
from mental_map_agent.nav.inflation import (
    inflate_obstacles,
    soft_cost_map,
    squared_clearance,
    touches_solid,
)


def reference_cost(occ, start, goal, diagonal):
    """Textbook Dijkstra in plain Python, as an oracle."""
    moves = [m for m in itertools.product((-1, 0, 1), repeat=occ.ndim) if any(m)]
    if not diagonal:
        moves = [m for m in moves if sum(map(abs, m)) == 1]

    def sweeps_free(cell, move):
        """Every cell of the box spanned by the move, its end included."""
        box = itertools.product(*({0, d} for d in move))
        cells = [tuple(c + d for c, d in zip(cell, part)) for part in box if any(part)]
        return all(
            all(0 <= c < n for c, n in zip(other, occ.shape)) and occ[other] == 0
            for other in cells
        )

    best, heap = {start: 0.0}, [(0.0, start)]
    while heap:
        cost, cell = heapq.heappop(heap)
        if cell == goal:
            return cost
        if cost > best[cell]:
            continue
        for move in moves:
            if not sweeps_free(cell, move):
                continue
            other = tuple(c + d for c, d in zip(cell, move))
            total = cost + math.hypot(*move)
            if total < best.get(other, math.inf):
                best[other] = total
                heapq.heappush(heap, (total, other))
    return None


def length(start, path):
    cells = [start, *path]
    return sum(math.dist(a, b) for a, b in itertools.pairwise(cells))


@pytest.mark.parametrize(
    "connectivity, shape, density, trials",
    [(4, (15, 12), 0.3, 150), (8, (15, 12), 0.3, 150), (6, (7, 6, 5), 0.4, 60),
     (26, (7, 6, 5), 0.4, 60)],
)
def test_optimal_and_valid_on_random_grids(connectivity, shape, density, trials):
    rng = np.random.default_rng(0)
    solved = 0
    for _ in range(trials):
        occ = (rng.random(shape) < density).astype(np.int8)
        start, goal = (0,) * len(shape), tuple(n - 1 for n in shape)
        occ[start] = occ[goal] = 0
        want = reference_cost(occ, start, goal, diagonal=connectivity in (8, 26))
        path = plan_path(occ, start, goal, connectivity=connectivity)
        field = flood_fill(occ, start, connectivity)
        if want is None:
            assert path is None and not field.reachable(goal)
            continue
        solved += 1
        assert float(field.cost[goal]) == pytest.approx(want)
        for route in (path, field.path_to(goal)):
            assert length(start, route) == pytest.approx(want)
            for a, b in itertools.pairwise([start, *route]):
                steps = [abs(p - q) for p, q in zip(a, b)]
                assert occ[b] == 0 and max(steps) == 1
                assert sum(steps) == 1 or connectivity in (8, 26)
    assert solved > trials // 8


def test_no_corner_cutting():
    occ = np.zeros((3, 3), dtype=np.int8)
    occ[1, 0] = CellState.OBSTACLE
    path = plan_path(occ, (0, 0), (1, 1), connectivity=8)
    assert path == [(0, 1), (1, 1)]
    occ[0, 1] = CellState.OBSTACLE
    assert plan_path(occ, (0, 0), (1, 1), connectivity=8) is None


@pytest.mark.parametrize("blocker", [CellState.CLOSED_DOOR, CellState.OBSTACLE])
def test_allow_goal_occupied(blocker):
    occ = np.zeros((6, 3), dtype=np.int8)
    occ[3, :] = CellState.OBSTACLE
    occ[3, 1] = blocker
    assert plan_path(occ, (0, 1), (3, 1)) is None
    assert plan_path(occ, (0, 1), (3, 1), allow_goal_occupied=True) == [(1, 1), (2, 1), (3, 1)]
    # Only the goal is exempt: nothing passes through the door.
    assert plan_path(occ, (0, 1), (5, 1), allow_goal_occupied=True) is None


def test_unknown_is_not_traversable():
    occ = np.zeros((5, 1), dtype=np.int8)
    occ[2, 0] = CellState.UNKNOWN
    assert plan_path(occ, (0, 0), (4, 0)) is None


def test_trivial_and_invalid_queries():
    occ = np.zeros((3, 3), dtype=np.int8)
    assert plan_path(occ, (1, 1), (1, 1)) == []
    assert plan_path(occ, (1, 1), (9, 1)) is None
    with pytest.raises(ValueError):
        plan_path(occ, (0, 0), (2, 2), connectivity=6)  # Meant for 3D maps.
    with pytest.raises(ValueError):
        plan_path(occ, (0, 0), (2, 2), connectivity=5)


def test_soft_cost_prefers_open_space():
    occ = np.zeros((9, 5), dtype=np.int8)
    soft = np.zeros(occ.shape, dtype=np.float32)
    soft[2:7, 0] = 10.0
    path = plan_path(occ, (0, 0), (8, 0), soft_cost_map=soft)
    assert all(soft[c] == 0 for c in path)


def test_inflation_is_circular_and_preserves_semantics():
    occ = np.zeros((11, 11), dtype=np.int8)
    occ[5, 5] = CellState.OBSTACLE
    occ[5, 6] = CellState.CLOSED_DOOR
    occ[4, 5] = CellState.UNKNOWN
    inflated = inflate_obstacles(occ, 2, agent_pos=(5, 3))
    assert inflated[5, 6] == CellState.CLOSED_DOOR
    assert inflated[4, 5] == CellState.UNKNOWN
    assert inflated[7, 5] == CellState.OBSTACLE and inflated[7, 7] == CellState.FREE
    assert inflated[5, 8] == CellState.OBSTACLE, "a shut door is as solid as a wall"
    assert inflated[5, 3] == CellState.FREE
    assert (inflate_obstacles(occ, 0) == occ).all()


@pytest.mark.parametrize("shape", [(23, 17), (13, 11, 12)])
def test_clearance_is_exact_up_to_its_reach(shape):
    rng = np.random.default_rng(3)
    occ = (rng.random(shape) < 0.01).astype(np.int8) * int(CellState.OBSTACLE)
    occ[(2,) * len(shape)] = CellState.CLOSED_DOOR
    solid = np.argwhere(occ != CellState.FREE)
    cells = np.indices(shape).reshape(len(shape), -1).T
    exact = ((cells[:, None] - solid[None]) ** 2).sum(axis=2).min(axis=1).reshape(shape)
    np.testing.assert_array_equal(squared_clearance(occ, 4), np.minimum(exact, 25))


def test_local_body_check_agrees_with_inflation():
    rng = np.random.default_rng(4)
    occ = rng.choice([-1, 0, 1, 2], p=[0.1, 0.88, 0.01, 0.01], size=(14, 12, 10)).astype(np.int8)
    agent = (7, 6, 5)
    occ[agent] = CellState.FREE
    solid = (CellState.OBSTACLE, CellState.CLOSED_DOOR)
    inflated = inflate_obstacles(occ, 2, agent)
    for cell in np.ndindex(occ.shape):
        assert touches_solid(occ, [cell], 2, agent) == (inflated[cell] in solid)


def test_sealed_doorway_stays_reachable_at_a_cost():
    """Three free cells between door jambs; the footprint radius needs five."""
    occ = np.zeros((21, 15), dtype=np.int8)
    occ[10, :] = CellState.OBSTACLE
    occ[10, 6:9] = CellState.FREE
    start, goal = (3, 7), (17, 7)
    full = inflate_obstacles(occ, 2, start)
    assert plan_path(full, start, goal, connectivity=8) is None

    passable = inflate_obstacles(occ, 1, start)
    soft = soft_cost_map(occ, full, soft_radius_cells=4, soft_weight=1.0, band_penalty=5.0)
    path = plan_path(passable, start, goal, connectivity=8, soft_cost_map=soft)
    assert (10, 7) in path
    assert soft[10, 7] >= 5.0


@pytest.mark.parametrize("connectivity, ndim", [(8, 2), (6, 3), (26, 3)])
def test_bucket_flood_matches_heap_dijkstra(connectivity, ndim):
    from mental_map_agent.nav.astar import _MOVES, _bucket_flood, _search

    rng = np.random.default_rng(1)
    for _ in range(100):
        shape = (*rng.integers(3, 50, 2), 1) if ndim == 2 else tuple(rng.integers(2, 14, 3))
        occ = (rng.random(shape) < rng.uniform(0, 0.45)).astype(np.int8)
        soft = (rng.random(shape) * rng.choice([0, 1, 50])).astype(np.float32)
        start = tuple(int(rng.integers(n)) for n in shape)
        limit = float(rng.choice([np.inf, 12.5]))
        nowhere = (-1, -1, -1)
        expected, _ = _search(occ, soft, start, nowhere, False, _MOVES[connectivity], limit)
        actual, _ = _bucket_flood(occ, soft, start, connectivity, limit)
        np.testing.assert_allclose(actual, expected, atol=1e-9)
