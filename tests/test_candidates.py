"""Candidate generation and priority rules that the benchmarks rarely isolate."""

import numpy as np
import pytest

from cube_room_agent.core import candidate as c
from cube_room_agent.core.mental_map import (
    AgentState,
    CellState,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)
from cube_room_agent.nav.config import NavConfig, load_yaml
from cube_room_agent.policy.heuristic_policy import HeuristicPolicy
from cube_room_agent.runner import CONFIG_DIR

RED, GREEN, BLUE = 0, 1, 2


def room(width=9, height=7, agent=(2, 3), inventory=None):
    state = MentalMapState.empty((width, height))
    state.occ[:] = CellState.OBSTACLE
    state.occ[1:-1, 1:-1] = CellState.FREE
    state.agent = AgentState(agent, (*map(float, agent), 0.0), 0.0, 0, inventory)
    return state


def put(state, kind, color, cell, status=0):
    state.entities[cell] = SemanticEntity(kind, color, status, cell, (*cell, 0.0), 0)
    if kind in (EntityType.BALL, EntityType.BOX):
        state.occ[cell] = CellState.OBSTACLE
    if kind == EntityType.DOOR:
        state.occ[cell] = CellState.FREE if status == 0 else CellState.CLOSED_DOOR


def decide(state, policy=None):
    plan = c.CandidateGenerator(NavConfig()).generate(state)
    return (policy or HeuristicPolicy()).select(state, plan.candidates), plan


def test_paths_go_around_keys():
    state = room(height=5, agent=(2, 2))
    put(state, EntityType.KEY, RED, (4, 2))
    put(state, EntityType.GOAL, GREEN, (6, 2))
    choice, plan = decide(state)
    assert choice.kind == c.GOAL
    assert (4, 2) not in plan.path_to(choice)


def test_locked_door_needs_matching_key():
    state = room(inventory=(EntityType.KEY, BLUE))
    put(state, EntityType.DOOR, RED, (8, 3), DoorState.LOCKED)
    assert c.DOOR_OPEN_ACTION not in {x.kind for x in decide(state)[1].candidates}
    state.agent.inventory = (EntityType.KEY, RED)
    choice, plan = decide(state)
    assert choice.kind == c.DOOR_OPEN_ACTION and choice.interaction_mode == c.TOGGLE
    assert plan.path_to(choice)[-2:] == [(7, 3), (8, 3)]


def test_prefers_key_for_known_locked_door():
    state = room()
    put(state, EntityType.DOOR, RED, (8, 3), DoorState.LOCKED)
    put(state, EntityType.KEY, BLUE, (2, 1))
    put(state, EntityType.KEY, RED, (6, 5))
    choice, _ = decide(state)
    assert choice.kind == c.KEY_PICKUP and choice.entity.color == RED


def test_swaps_mismatched_key():
    state = room(inventory=(EntityType.KEY, BLUE))
    put(state, EntityType.DOOR, RED, (8, 3), DoorState.LOCKED)
    put(state, EntityType.KEY, RED, (6, 5))
    choice, _ = decide(state)
    assert choice.kind == c.DROP_KEY and choice.interaction_mode == c.DROP


def test_drop_avoids_doors_and_corridors():
    # Room | one-cell corridor | room, with a door at the corridor's far end.
    state = room(width=13, agent=(5, 3), inventory=(EntityType.KEY, BLUE))
    state.occ[4:8, :] = CellState.OBSTACLE
    state.occ[4:8, 3] = CellState.FREE
    put(state, EntityType.DOOR, RED, (0, 3), DoorState.LOCKED)
    put(state, EntityType.KEY, RED, (10, 1))
    choice, plan = decide(state)
    assert choice.kind == c.DROP_KEY
    x, y = choice.target_cell
    assert not 4 <= x < 8, "dropped inside the corridor"
    assert (x, y) not in ((3, 3), (8, 3)), "dropped across a corridor mouth"
    assert (x, y) != (1, 3), "dropped in front of the door"
    assert not c.is_choke_point(plan.occ, choice.target_cell)


def test_choke_points():
    occ = np.ones((7, 7), dtype=np.int8)
    occ[1:6, 1:3] = occ[1:6, 4:6] = CellState.FREE
    occ[3, 3] = CellState.FREE
    assert c.is_choke_point(occ, (3, 3))
    assert c.is_choke_point(occ, (3, 2))
    assert not c.is_choke_point(occ, (1, 1))


def test_obstructed_door_is_cleared_before_fetching_its_key():
    state = room()
    put(state, EntityType.DOOR, RED, (8, 3), DoorState.LOCKED)
    put(state, EntityType.BALL, GREEN, (7, 3))
    put(state, EntityType.KEY, RED, (2, 1))
    choice, _ = decide(state)
    assert choice.kind == c.CLEAR_BLOCKER and choice.target_cell == (7, 3)
    # Holding the key already: the only way on is to free the hand again.
    state.entities.pop((2, 1))
    state.agent.inventory = (EntityType.KEY, RED)
    assert decide(state)[0].kind == c.DROP_KEY


def test_key_in_front_of_a_shut_door_is_moved_first():
    state = room()
    put(state, EntityType.DOOR, RED, (8, 3), DoorState.LOCKED)
    put(state, EntityType.KEY, BLUE, (7, 3))
    put(state, EntityType.KEY, RED, (2, 1))
    choice, _ = decide(state)
    assert choice.kind == c.KEY_PICKUP and choice.target_cell == (7, 3)


def test_recovery_does_not_pick_the_same_key_up_again():
    """A useless key in hand, another one plugging the only (open) doorway."""
    policy = HeuristicPolicy()
    state = room(width=13, inventory=(EntityType.KEY, BLUE))
    state.occ[6, :] = CellState.OBSTACLE
    put(state, EntityType.DOOR, GREEN, (6, 3), DoorState.OPEN)
    put(state, EntityType.KEY, RED, (5, 3))
    put(state, EntityType.GOAL, GREEN, (10, 3))
    choice, _ = decide(state, policy)
    assert choice.kind == c.DROP_KEY
    state.agent.inventory = None
    put(state, EntityType.KEY, BLUE, choice.target_cell)
    choice, _ = decide(state, policy)
    assert choice.kind == c.KEY_PICKUP and choice.entity.color == RED


def test_pickup_objective_needs_free_hands():
    state = room(inventory=(EntityType.KEY, RED))
    state.objective = (EntityType.BALL, BLUE)
    put(state, EntityType.BALL, BLUE, (6, 3))
    assert decide(state)[0].kind == c.DROP_KEY
    state.agent.inventory = None
    choice, _ = decide(state)
    assert choice.kind == c.GOAL and choice.interaction_mode == c.PICKUP


def test_frontier_hysteresis_resists_small_changes():
    policy = HeuristicPolicy(stickiness=0.15)
    near = c.Candidate(c.FRONTIER, (2, 2), 10, c.NAVIGATE, frontier_size=4)
    far = c.Candidate(c.FRONTIER, (20, 2), 11, c.NAVIGATE, frontier_size=4)
    state = room()
    assert policy.select(state, [near, far]) is near
    near.path_len, far.path_len = 11, 10
    assert policy.select(state, [near, far]) is near
    far.path_len = 6
    assert policy.select(state, [near, far]) is far


def test_unseen_volume_outweighs_frontier_size():
    state = room()
    broad = c.Candidate(c.FRONTIER, (2, 2), 10, c.NAVIGATE, frontier_size=90, unseen=20.0)
    narrow = c.Candidate(c.FRONTIER, (20, 2), 10, c.NAVIGATE, frontier_size=9, unseen=9000.0)
    assert HeuristicPolicy().select(state, [broad, narrow]) is narrow
    broad.unseen = narrow.unseen = None  # Without an estimate, size decides.
    assert HeuristicPolicy().select(state, [broad, narrow]) is broad


@pytest.mark.parametrize("yaw, pitch, ahead", [(0.0, 0.0, "east"), (np.pi / 2, 0.0, "north"),
                                               (np.pi, 0.0, "west"), (0.0, 1.2, "above")])
def test_turning_cost_favors_what_lies_ahead(yaw, pitch, ahead):
    state = MentalMapState.empty((41,) * 3)
    state.agent = AgentState((20,) * 3, (20.0,) * 3, yaw, None, pitch_rad=pitch)
    cells = {"east": (30, 20, 20), "north": (20, 30, 20), "west": (10, 20, 20),
             "above": (24, 20, 30)}
    options = [c.Candidate(c.FRONTIER, cell, 10, c.NAVIGATE, frontier_size=9)
               for cell in cells.values()]
    assert HeuristicPolicy(turn_cost=4.6).select(state, options).target_cell == cells[ahead]


def test_generator_estimates_unseen_volume_only_when_asked():
    state = room()
    state.occ[6, 3] = CellState.UNKNOWN
    for view_range, estimated in ((0, False), (8, True)):
        config = NavConfig(view_range_cells=view_range, unseen_depth_cells=4)
        frontiers = [x for x in c.CandidateGenerator(config).generate(state).candidates
                     if x.kind == c.FRONTIER]
        assert frontiers and all((x.unseen is not None) == estimated for x in frontiers)


def test_blacklisted_targets_are_withheld():
    state = room()
    put(state, EntityType.KEY, RED, (6, 3))
    generator = c.CandidateGenerator(NavConfig(blacklist_ttl=5))
    generator.blacklist.add((6, 3), step=0)
    assert generator.generate(state).candidates == []
    state.step_count = 5
    assert [x.kind for x in generator.generate(state).candidates] == [c.KEY_PICKUP]


def flying_with_a_key(*rooms):
    """Rooms of the 3D world, given as slices of free cells, and the agent in the first."""
    config = NavConfig.from_dict(load_yaml(CONFIG_DIR / "miniworld_slam.yaml")["nav"])
    state = MentalMapState.empty((90, 50, 50), 0.12)
    state.occ[:] = CellState.OBSTACLE
    for room in rooms:
        state.occ[room] = CellState.FREE
    start = (24, 25, 25)
    state.agent = AgentState(start, state.grid_to_world(*start), 0.0, 0, (EntityType.KEY, 4))
    return state, c.CandidateGenerator(config)


def test_a_key_is_put_down_where_the_body_still_fits_past_it():
    """In front of an open doorway it sealed the room behind, and nothing said so."""
    state, generator = flying_with_a_key(
        np.s_[10:40, 12:38, 10:40], np.s_[43:73, 10:40, 10:40], np.s_[40:43, 20:30, 20:30]
    )
    beyond = (58, 25, 25)
    plan = generator.generate(state)
    (drop,) = [x for x in plan.candidates if x.kind == c.DROP_KEY]
    state.entities[drop.target_cell] = SemanticEntity(
        EntityType.KEY, 4, 0, drop.target_cell, state.grid_to_world(*drop.target_cell), 0
    )
    plan = generator.generate(state)
    assert plan.field.reachable(tuple(a - b for a, b in zip(beyond, plan.offset)))
    # The best place left where nothing is that roomy.
    state, generator = flying_with_a_key(np.s_[20:40, 17:33, 17:33])
    assert [x.kind for x in generator.generate(state).candidates] == [c.DROP_KEY]
