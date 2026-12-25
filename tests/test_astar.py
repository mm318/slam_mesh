import heapq
import itertools
import math

import numpy as np
import pytest

from mental_map_agent.core.mental_map import CellState
from mental_map_agent.nav.astar import flood_fill, plan_path
from mental_map_agent.nav.inflation import clearance_cells, inflate_obstacles, soft_cost_map


def reference_cost(occ, start, goal, connectivity):
    """Textbook Dijkstra in plain Python, as an oracle."""
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if connectivity == 8:
        moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    free = lambda x, y: 0 <= x < occ.shape[0] and 0 <= y < occ.shape[1] and occ[x, y] == 0
    best, heap = {start: 0.0}, [(0.0, start)]
    while heap:
        cost, (x, y) = heapq.heappop(heap)
        if (x, y) == goal:
            return cost
        if cost > best[(x, y)]:
            continue
        for dx, dy in moves:
            if not free(x + dx, y + dy):
                continue
            if dx and dy and not (free(x + dx, y) and free(x, y + dy)):
                continue
            total = cost + math.hypot(dx, dy)
            if total < best.get((x + dx, y + dy), math.inf):
                best[(x + dx, y + dy)] = total
                heapq.heappush(heap, (total, (x + dx, y + dy)))
    return None


def length(start, path):
    cells = [start, *path]
    return sum(math.dist(a, b) for a, b in itertools.pairwise(cells))


@pytest.mark.parametrize("connectivity", [4, 8])
def test_optimal_and_valid_on_random_grids(connectivity):
    rng = np.random.default_rng(0)
    solved = 0
    for _ in range(150):
        occ = (rng.random((15, 12)) < 0.3).astype(np.int8)
        start, goal = (0, 0), (14, 11)
        occ[start] = occ[goal] = 0
        want = reference_cost(occ, start, goal, connectivity)
        path = plan_path(occ, start, goal, connectivity=connectivity)
        field = flood_fill(occ, start, connectivity)
        if want is None:
            assert path is None and not field.reachable(goal)
            continue
        solved += 1
        assert length(start, path) == pytest.approx(want)
        assert float(field.cost[goal]) == pytest.approx(want)
        assert length(start, field.path_to(goal)) == pytest.approx(want)
        for (x0, y0), (x1, y1) in itertools.pairwise([start, *path]):
            assert occ[x1, y1] == 0
            assert max(abs(x1 - x0), abs(y1 - y0)) == 1
            if x0 != x1 and y0 != y1:
                assert connectivity == 8
                assert occ[x1, y0] == 0 and occ[x0, y1] == 0
    assert solved > 20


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
        plan_path(occ, (0, 0), (2, 2), connectivity=6)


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
    assert clearance_cells(occ)[8, 5] == pytest.approx(3.0)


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


def test_bucket_flood_matches_heap_dijkstra():
    from mental_map_agent.nav.astar import _flood, _search

    rng = np.random.default_rng(1)
    for _ in range(100):
        shape = tuple(rng.integers(3, 50, 2))
        occ = (rng.random(shape) < rng.uniform(0, 0.45)).astype(np.int8)
        soft = (rng.random(shape) * rng.choice([0, 1, 50])).astype(np.float32)
        start = tuple(int(rng.integers(n)) for n in shape)
        limit = float(rng.choice([np.inf, 12.5]))
        expected, _ = _search(occ, soft, *start, -1, -1, False, 8, limit)
        actual, _ = _flood(occ, soft, *start, 8, limit)
        np.testing.assert_allclose(actual, expected, atol=1e-9)
