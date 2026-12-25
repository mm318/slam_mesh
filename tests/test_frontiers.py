import numpy as np

from mental_map_agent.core.mental_map import CellState
from mental_map_agent.nav.frontiers import (
    FrontierBlacklist,
    detect_frontiers,
    frontier_mask,
    unknown_neighbors,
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
