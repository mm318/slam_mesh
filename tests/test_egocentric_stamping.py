"""The 7x7 projection must agree with the world in all four orientations."""

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import pytest
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

from mental_map_agent.adapters.minigrid_adapter import (
    FWD_VEC,
    RIGHT_VEC,
    MiniGridAdapter,
    parse_objective,
    stamp_view,
    view_to_world,
)
from mental_map_agent.core.mental_map import (
    AgentState,
    CellState,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)

EMPTY, WALL, DOOR, KEY = (OBJECT_TO_IDX[n] for n in ("empty", "wall", "door", "key"))
RED, BLUE = COLOR_TO_IDX["red"], COLOR_TO_IDX["blue"]


def synthetic_world(size=21):
    """An asymmetric world, so any mirror or rotation error moves something."""
    world = np.zeros((size, size, 3), dtype=np.uint8)
    world[..., 0] = EMPTY
    rng = np.random.default_rng(3)
    world[rng.random((size, size)) < 0.25] = (WALL, 0, 0)
    world[12, 9] = (KEY, RED, 0)
    world[9, 13] = (DOOR, BLUE, DoorState.LOCKED)
    world[7, 10] = (DOOR, RED, DoorState.OPEN)
    world[11, 6] = (DOOR, RED, DoorState.CLOSED)
    world[10, 10] = (EMPTY, 0, 0)
    return world


def observe(world, pos, heading, unseen=()):
    """Independent renderer: rotates a world crop instead of using FWD_VEC."""
    x, y = pos
    # On an [x, y] array with +y South, North already points along -ly; each
    # step back from North (3) needs one more quarter turn.
    crop = world[x - 6 : x + 7, y - 6 : y + 7]
    turned = np.rot90(crop, k=3 - heading, axes=(0, 1))
    view = turned[3:10, 0:7].copy()
    for cell in unseen:
        view[cell] = 0
    return view


@pytest.mark.parametrize("heading", range(4))
def test_vectors_are_right_handed(heading):
    # With +y South, turning right from `heading` gives the next direction.
    assert RIGHT_VEC[heading] == FWD_VEC[(heading + 1) % 4]


@pytest.mark.parametrize("heading", range(4))
def test_stamped_cells_match_world(heading):
    world, pos = synthetic_world(), (10, 10)
    state = MentalMapState.empty((21, 21))
    stamp_view(state, observe(world, pos, heading), pos, heading)

    expected_state = {EMPTY: CellState.FREE, KEY: CellState.FREE, WALL: CellState.OBSTACLE}
    stamped = np.argwhere(state.occ != CellState.UNKNOWN)
    assert len(stamped) == 49
    for x, y in stamped:
        obj, color, status = world[x, y]
        if obj == DOOR:
            want = CellState.FREE if status == DoorState.OPEN else CellState.CLOSED_DOOR
        else:
            want = expected_state[obj]
        assert state.occ[x, y] == want, (x, y)
        if obj in (KEY, DOOR):
            entity = state.entities[(x, y)]
            assert (entity.entity_type, entity.color, entity.state) == (obj, color, status)
        else:
            assert (x, y) not in state.entities

    # The view extends six cells forward, three to each side, none behind.
    fx, fy = FWD_VEC[heading]
    ahead = [(x - 10) * fx + (y - 10) * fy for x, y in stamped]
    assert min(ahead) == 0 and max(ahead) == 6


@pytest.mark.parametrize("heading", range(4))
def test_agrees_with_minigrid(heading):
    """Ground truth is used here by the test only, never by the adapter."""
    env = gym.make("MiniGrid-DoorKey-16x16-v0")
    checked = 0
    for seed in range(5):
        env.reset(seed=seed)
        body = env.unwrapped
        body.agent_dir = heading
        state = MentalMapState.empty((16, 16))
        stamp_view(state, body.gen_obs()["image"], tuple(body.agent_pos), heading)
        for x, y in np.argwhere(state.occ != CellState.UNKNOWN):
            truth = body.grid.get(int(x), int(y))
            solid = truth is not None and truth.type == "wall"
            door = truth is not None and truth.type == "door"
            want = CellState.OBSTACLE if solid else CellState.CLOSED_DOOR if door else CellState.FREE
            assert state.occ[x, y] == want
            checked += 1
    assert checked > 50


def test_view_to_world_front_cell():
    for heading, (fx, fy) in enumerate(FWD_VEC):
        assert view_to_world(3, 6, (4, 4), heading) == (4, 4)
        assert view_to_world(3, 5, (4, 4), heading) == (4 + fx, 4 + fy)


def test_unseen_cells_stay_unknown_and_keep_memory():
    world, pos = synthetic_world(), (10, 10)
    state = MentalMapState.empty((21, 21))
    hidden = view_to_world(2, 3, pos, 0)
    state.occ[hidden] = CellState.OBSTACLE
    never = view_to_world(4, 2, pos, 0)
    stamp_view(state, observe(world, pos, 0, unseen=[(2, 3), (4, 2)]), pos, 0)
    assert state.occ[hidden] == CellState.OBSTACLE
    assert state.occ[never] == CellState.UNKNOWN


def test_space_carving_removes_picked_up_key():
    world, pos = synthetic_world(), (10, 10)
    state = MentalMapState.empty((21, 21))
    stamp_view(state, observe(world, pos, 0), pos, 0)
    assert state.entities[(12, 9)].entity_type == EntityType.KEY
    world[12, 9] = (EMPTY, 0, 0)
    stamp_view(state, observe(world, pos, 0), pos, 0)
    assert (12, 9) not in state.entities and state.occ[12, 9] == CellState.FREE


def test_carried_object_is_not_an_entity():
    """MiniGrid draws the carried object on the agent's own tile."""
    env = gym.make("MiniGrid-DoorKey-8x8-v0")
    adapter = MiniGridAdapter(env)
    adapter.reset(seed=0)
    from minigrid.core.world_object import Key

    env.unwrapped.carrying = Key("yellow")
    adapter.step(0)
    assert adapter.state.agent.inventory == (EntityType.KEY, COLOR_TO_IDX["yellow"])
    assert adapter.state.agent.grid_pos not in adapter.state.entities


def test_map_growth_preserves_world_coordinates():
    state = MentalMapState.empty((8, 8), cell_size=0.5, origin_world=(1.0, 2.0))
    state.occ[3, 4] = CellState.OBSTACLE
    state.entities[(3, 4)] = SemanticEntity(
        EntityType.BALL, RED, 0, (3, 4), (2.5, 4.0, 0.0), last_seen_step=0
    )
    before = state.grid_to_world(3, 4)
    assert state.ensure_contains((-1, 9)) == (7, 9)
    assert state.occ.shape == (16, 16)
    moved = state.world_to_grid(*before)
    assert state.occ[moved] == CellState.OBSTACLE
    assert state.entities[moved].grid_pos == moved


def test_map_grows_only_where_free_space_reaches_the_edge():
    state = MentalMapState.empty((8, 8, 8))
    state.occ[2:6, 2:6, 2:6] = CellState.FREE
    state.occ[:, 0] = CellState.OBSTACLE  # A wall at the edge hides nothing.
    state.grow_past_free_edges()
    assert state.occ.shape == (8, 8, 8)
    state.occ[0, 4, 4] = state.occ[4, 4, 7] = CellState.FREE
    state.grow_past_free_edges()
    assert state.occ.shape == (16, 8, 16)
    assert state.occ[8, 4, 4] == state.occ[12, 4, 7] == CellState.FREE


def test_world_grid_round_trip():
    state = MentalMapState.empty((40, 30), cell_size=0.1, origin_world=(-2.0, -1.5))
    for cell in [(0, 0), (7, 3), (39, 29)]:
        assert state.world_to_grid(*state.grid_to_world(*cell)) == cell


def test_objective_parsing():
    assert parse_objective("pick up the blue ball") == (EntityType.BALL, BLUE)
    assert parse_objective("use the key to open the door and then get to the goal") is None
    assert parse_objective("traverse the rooms to get to the goal") is None


def test_cropped_map_keeps_world_positions_in_3d():
    state = MentalMapState.empty((20, 20, 20), cell_size=0.5, origin_world=(-5.0, -5.0, -5.0))
    state.occ[8:12, 9:12, 10:12] = CellState.FREE
    spot = state.grid_to_world(9, 10, 11)
    state.agent = AgentState((9, 10, 11), spot, 0.0, None)
    key = SemanticEntity(EntityType.KEY, 0, 0, (10, 10, 10), state.grid_to_world(10, 10, 10), 0)
    state.entities[key.grid_pos] = key
    crop, offset = state.cropped()
    assert crop.occ.shape == (6, 5, 4) and offset == (7, 8, 9)
    assert crop.grid_to_world(*crop.agent.grid_pos) == spot
    ((cell, entity),) = crop.entities.items()
    assert entity.grid_pos == cell and crop.grid_to_world(*cell) == key.world_pos
    assert key.grid_pos == (10, 10, 10), "the original must not move"
