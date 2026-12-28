import numpy as np
import pytest

from mental_map_agent.core.mental_map import CellState
from mental_map_agent.nav.frontiers import (
    FrontierBlacklist,
    detect_frontiers,
    frontier_mask,
    unknown_neighbors,
    unseen_volume,
)
from mental_map_agent.nav.inflation import inflate_obstacles

U, F, W, D = (int(s) for s in (-1, 0, 1, 2))


def grid(rows):
    """Rows are y, characters are x: '?' unknown, '.' free, '#' wall, 'D' door."""
    code = {"?": U, ".": F, "#": W, "D": D}
    return np.array([[code[c] for c in row] for row in rows], dtype=np.int8).T


def test_frontier_definition_is_4_connected():
    occ = grid(["#####", "#...#", "#..?#", "#####"])
    assert {tuple(c) for c in np.argwhere(frontier_mask(occ, occ))} == {(3, 1), (2, 2)}


def test_diagonal_cells_form_one_cluster():
    occ = grid(["#####", "#...#", "#..?#", "#####"])
    frontiers = detect_frontiers(occ, occ)
    assert len(frontiers) == 1 and frontiers[0].size == 2


def test_separate_openings_are_separate_clusters():
    occ = grid(["??#######??", "?.........?", "??#######??"])
    assert sorted(f.target for f in detect_frontiers(occ, occ)) == [(1, 1), (9, 1)]


def test_target_is_a_member_even_when_centroid_is_not():
    # A U-shaped frontier whose centroid lies on a wall.
    occ = grid(
        ["?????????",
         "?.......?",
         "?.#####.?",
         "?.#####.?",
         "?.#####.?",
         "?#######?"]
    )
    (frontier,) = detect_frontiers(occ, occ)
    centroid = tuple(round(c) for c in frontier.centroid)
    assert occ[centroid] == CellState.OBSTACLE
    assert occ[frontier.target] == CellState.FREE
    assert frontier.target in {tuple(c) for c in frontier.cells}


def test_min_size_prunes_slivers():
    occ = grid(["#?#####", "#.....?", "#.....?", "#.....?", "#######"])
    assert [f.size for f in detect_frontiers(occ, occ, 1)] == [1, 3]
    assert [f.size for f in detect_frontiers(occ, occ, 2)] == [3]


def test_doors_and_inflated_cells_are_not_frontiers():
    occ = grid(["#######", "#....D?", "#######"])
    assert detect_frontiers(occ, occ) == []
    occ = grid(["#####", "#...?", "#...?", "#...?", "#####"])
    inflated = inflate_obstacles(occ, 1)
    (frontier,) = detect_frontiers(inflated, occ)
    assert frontier.size == 1 and frontier.target == (3, 2)


def test_unknown_neighbors_respects_bounds():
    occ = grid(["?.", ".."])
    assert unknown_neighbors(occ, (1, 0)) == [(0, 0)]
    assert unknown_neighbors(occ, (1, 1)) == []


def test_blacklist_radius_and_expiry():
    blacklist = FrontierBlacklist(radius_cells=2, ttl_steps=10)
    blacklist.add((5, 5), step=100)
    assert blacklist.contains((5, 5), 100)
    assert blacklist.contains((5, 7), 109)
    assert not blacklist.contains((5, 8), 100)
    assert not blacklist.contains((5, 5), 110)
    blacklist.prune(110)
    assert len(blacklist) == 0


def test_blacklist_clear():
    blacklist = FrontierBlacklist(ttl_steps=10)
    blacklist.add((1, 1), 0)
    blacklist.clear()
    assert not blacklist.contains((1, 1), 0)


def test_frontiers_and_unknown_neighbors_in_3d():
    occ = np.full((7, 7, 7), W, dtype=np.int8)
    occ[1:6, 1:6, 1:6] = F
    occ[3, 3, 6] = U  # A hole in the ceiling.
    (frontier,) = detect_frontiers(occ, occ)
    assert frontier.target == (3, 3, 5) and frontier.size == 1
    assert unknown_neighbors(occ, frontier.target) == [(3, 3, 6)]


def test_reach_splits_large_frontiers_without_losing_cells():
    occ = np.full((40, 9, 9), F, dtype=np.int8)
    occ[:, :, 8] = U
    (whole,) = detect_frontiers(occ, occ)
    parts = detect_frontiers(occ, occ, reach=6)
    assert len(parts) > 1 and sum(p.size for p in parts) == whole.size
    assert all(np.ptp(p.cells, axis=0).max() <= 12 for p in parts)


@pytest.mark.parametrize("ndim", [2, 3])
def test_unseen_volume_prefers_an_opening_to_a_leftover_corner(ndim):
    occ = np.full((40,) * ndim, CellState.UNKNOWN, dtype=np.int8)
    room = (slice(5, 26),) * ndim
    occ[room] = CellState.OBSTACLE
    occ[(slice(6, 25),) * ndim] = CellState.FREE
    middle = (15,) * ndim
    assert unseen_volume(occ, middle, 29, 15) == 0, "closed room"

    corner = occ.copy()
    corner[(slice(6, 9),) * ndim] = CellState.UNKNOWN  # Hidden, but walled in.
    pocket = unseen_volume(corner, (10,) * ndim, 29, 15)
    assert 0 < pocket <= 3**ndim * 2

    opening = occ.copy()
    opening[(25, *(slice(12, 19),) * (ndim - 1))] = CellState.FREE
    beyond = unseen_volume(opening, (24, *middle[1:]), 29, 15)
    assert beyond > 10 * pocket


@pytest.mark.parametrize("ndim", [2, 3])
def test_unseen_volume_measures_cells_up_to_the_assumed_depth(ndim):
    occ = np.full((9,) * ndim, CellState.UNKNOWN, dtype=np.int8)
    for depth in (10, 14):  # Beyond the grid is unknown as well.
        volume = np.pi * depth**2 if ndim == 2 else 4 / 3 * np.pi * depth**3
        assert unseen_volume(occ, (4,) * ndim, 40, depth) == pytest.approx(volume, rel=0.2)
