"""The learned decisions in 3D and the ray-cast world they are trained in."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("miniworld")
pytest.importorskip(
    "cube_room_agent.adapters._slam_bridge", reason="C++ bridge not built", exc_type=ImportError
)

from cube_room_agent.core.candidate import (  # noqa: E402
    DOOR_OPEN_ACTION,
    DROP,
    DROP_KEY,
    FRONTIER,
    GOAL,
    KEY_PICKUP,
    NAVIGATE,
    PICKUP,
    TOGGLE,
    Candidate,
)
from cube_room_agent.core.mental_map import (  # noqa: E402
    AgentState,
    CellState,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)
from cube_room_agent.adapters.semantics import COLOR_INDEX  # noqa: E402
from cube_room_agent.envs.cube_world import middle  # noqa: E402
from cube_room_agent.nav.config import load_yaml  # noqa: E402
from cube_room_agent.nav.controller import VelocityCommand  # noqa: E402
from cube_room_agent.policy.explorer import (  # noqa: E402
    BLOCK,
    KINDS,
    MAX_OPTIONS,
    OPTION_FEATURES,
    PLANES,
    SIDE,
    CommittedExplorer,
    ExplorerNet,
    Foresight,
    LearnedExplorer,
    as_batch,
    encode,
    shortlist,
)
from cube_room_agent.policy.heuristic_policy import HeuristicPolicy  # noqa: E402
from cube_room_agent.runner import EpisodeRunner, make_miniworld_loop, warm_up  # noqa: E402
from cube_room_agent.train_explorer import CONFIG, ExplorationEnv  # noqa: E402

torch.set_num_threads(1)  # As the runner does; small networks gain nothing from more.
CFG = load_yaml(CONFIG)
# Eight cells with one locked door, one that no key fits, and one useless key: every
# kind of decision in a tenth of the time that the full cube takes.
SMALL = {
    **CFG,
    "env": {
        "room_size": 3.6, "cells_per_side": 2, "merged_rooms": 1,
        "locked_doors": 1, "decoy_doors": 1, "decoy_keys": 1,
    },
    "slam": {**CFG["slam"], "map_cells": 128},
}
RED, BLUE, YELLOW = 0, 2, 4


@pytest.fixture(scope="module")
def loop():
    warm_up()
    loop = make_miniworld_loop(SMALL, raycast=True)
    yield loop
    loop.adapter.close()


@pytest.fixture(scope="module")
def cube():
    """The full world, for tests that play no whole episode."""
    loop = make_miniworld_loop(CFG, raycast=True)
    yield loop
    loop.adapter.close()


def sample_state():
    state = MentalMapState.empty((60, 60, 60), 0.12)
    state.occ[20:40, 20:40, 20:40] = CellState.FREE
    state.agent = AgentState((30, 30, 30), (3.6, 3.6, 3.6), 0.4, None, None, 0.1)
    return state


def frontiers(count=6, seed=0):
    rng = np.random.default_rng(seed)
    cells = rng.integers(20, 40, (count, 3)).tolist()
    return [
        Candidate(FRONTIER, tuple(c), 5 + 3 * i, NAVIGATE, None, 20 + i, 500.0 * (i + 1))
        for i, c in enumerate(cells)
    ]


def thing(kind, color, cell, state=0):
    return SemanticEntity(kind, color, state, cell, tuple(0.12 * c for c in cell), 0)


def locks_state(held=None):
    """A red door with its key, a blue door without one, and a yellow key without a door.

    Returns the state and one candidate per thing to do about them.
    """
    state = sample_state()
    state.agent.inventory = held and (EntityType.KEY, held - 1)
    goal = thing(EntityType.GOAL, 1, (38, 22, 30))
    red, blue = (
        thing(EntityType.DOOR, c, cell, DoorState.LOCKED)
        for c, cell in ((RED, (39, 30, 30)), (BLUE, (30, 39, 30)))
    )
    keys = [thing(EntityType.KEY, RED, (22, 30, 25)), thing(EntityType.KEY, YELLOW, (30, 22, 35))]
    keys = [k for k in keys if held is None or k.color != held - 1]
    for entity in (goal, red, blue, *keys):
        state.entities[entity.grid_pos] = entity
    options = {GOAL: Candidate(GOAL, goal.grid_pos, 14, NAVIGATE, goal)}
    if held is None:
        options[KEY_PICKUP] = Candidate(KEY_PICKUP, keys[0].grid_pos, 12, PICKUP, keys[0])
        options["loose"] = Candidate(KEY_PICKUP, keys[1].grid_pos, 8, PICKUP, keys[1])
    else:
        options[DROP_KEY] = Candidate(DROP_KEY, (31, 31, 31), 1, DROP)
        if held - 1 == RED:
            options[DOOR_OPEN_ACTION] = Candidate(DOOR_OPEN_ACTION, red.grid_pos, 9, TOGGLE, red)
    return state, options


def test_an_untrained_explorer_is_the_heuristic():
    learned, rules = (
        LearnedExplorer(ExplorerNet(), **CFG["policy"]), CommittedExplorer(**CFG["policy"])
    )
    chosen = set()
    for seed in range(6):
        options = frontiers(seed=seed)
        for held in (None, 1 + RED, 1 + YELLOW):
            state, things = locks_state(held)
            for left_out in (set(), {GOAL}, {GOAL, DOOR_OPEN_ACTION}, set(things)):
                offered = options + [c for k, c in things.items() if k not in left_out]
                for policy in (learned, rules):
                    policy.reset()
                choice = learned.select(state, offered)
                assert choice is rules.select(state, offered)
                chosen.add(choice.kind)
    assert {GOAL, DOOR_OPEN_ACTION, KEY_PICKUP, FRONTIER} <= chosen


def test_a_choice_stands_until_the_map_has_grown():
    """Deciding afresh each time could alternate between two frontiers forever."""

    class Fickle(CommittedExplorer):
        def decide(self, state, options):
            return next(c for c in options if not self.is_active(c.target_cell))

    policy, state = Fickle(**CFG["policy"]), sample_state()
    near, far = [
        Candidate(FRONTIER, cell, 10, NAVIGATE, frontier_size=20, unseen=500.0)
        for cell in ((22, 30, 30), (38, 30, 30))
    ]
    first = policy.select(state, [near, far])
    assert all(policy.select(state, [near, far]) is first for _ in range(5))
    state.occ[40:50, 20:40, 20:40] = CellState.FREE
    second = policy.select(state, [near, far])
    assert second is not first
    assert policy.select(state, [first]) is first, "a frontier that is gone frees the choice"


def test_what_came_to_nothing_waits_for_its_turn():
    """Trained policies used to return to the same useless frontier forever."""
    policy, state = CommittedExplorer(**CFG["policy"]), sample_state()
    policy.decide = lambda state, options: options[0]
    options = [
        Candidate(FRONTIER, cell, 10, NAVIGATE, frontier_size=20, unseen=500.0)
        for cell in ((22, 30, 30), (38, 30, 30), (30, 38, 30))
    ]
    first, second, third = options
    assert policy.select(state, options) is first
    # Each is blacklisted after a visit, but only until the next one is reached.
    assert policy.select(state, [second, third]) is second
    assert policy.select(state, [first, third]) is third
    # A lone option is taken however often it failed, and does not reset the others.
    assert policy.select(state, [first]) is first
    assert policy.select(state, [second, third]) is second
    assert policy.select(state, options) is second, "it stands while it is on offer"
    assert policy.select(state, [first, third]) is third
    state.occ[40:50, 20:40, 20:40] = CellState.FREE
    assert policy.select(state, options) is first, "news gives every option a new chance"


def test_a_choice_that_gets_no_closer_does_not_stand_forever():
    """The key in hand stayed there while the agent kept looking at a sealed frontier."""
    policy = CommittedExplorer(**CFG["policy"])
    policy.decide = lambda state, options: options[0]
    state, things = locks_state(1 + YELLOW)
    sealed = Candidate(FRONTIER, (38, 38, 38), 40, NAVIGATE, frontier_size=20, unseen=500.0)
    chosen = []
    for step in range(0, 600, 40):
        state.step_count = step
        sealed.path_len = max(40 - step // 4, 0)
        chosen.append(policy.select(state, [sealed, things[DROP_KEY]]).kind)
    assert chosen[:9] == [FRONTIER] * 9, "it stands while the agent flies there and looks"
    assert chosen[-1] == DROP_KEY


class Likes(torch.nn.Module):
    """A correction that wants one kind of option, whatever the rules say."""

    def __init__(self, kind):
        super().__init__()
        self.column = KINDS.index(kind) - len(KINDS) - 8  # Two for each of four landmarks.

    def forward(self, features):
        return 1e3 * features[..., self.column :][..., :1]


@pytest.mark.parametrize("kind", KINDS)
def test_one_network_decides_about_every_kind_of_option(kind):
    policy = LearnedExplorer(ExplorerNet(), **CFG["policy"])
    policy.net.correct = Likes(kind)
    state, things = locks_state(1 + RED if kind in (DOOR_OPEN_ACTION, DROP_KEY) else None)
    assert policy.select(state, [*frontiers(), *things.values()]).kind == kind


def test_a_key_that_was_put_down_waits_for_news():
    """Otherwise a policy without memory could pick it up and drop it forever."""
    policy = CommittedExplorer(**CFG["policy"])
    policy.decide = lambda state, options: next(
        (c for c in options if c.kind in (KEY_PICKUP, DROP_KEY)), options[0]
    )
    holding, in_hand = locks_state(1 + YELLOW)
    assert policy.select(holding, [*frontiers(), in_hand[DROP_KEY]]).kind == DROP_KEY
    state, things = locks_state()
    both = [*frontiers(), things["loose"], things[KEY_PICKUP]]
    assert policy.select(state, both) is things[KEY_PICKUP]
    assert policy.select(state, [*frontiers(), things["loose"]]).kind == FRONTIER
    assert policy.select(state, [things["loose"]]) is things["loose"], "nothing else is left"
    state.occ[40:50, 20:40, 20:40] = CellState.FREE
    assert policy.select(state, [*frontiers(), things["loose"]]).kind == KEY_PICKUP


def test_a_key_that_was_put_down_does_not_wait_for_useless_frontiers():
    """It may lie in the very doorway that keeps the agent from them."""
    policy = CommittedExplorer(**CFG["policy"])
    holding, in_hand = locks_state(1 + YELLOW)
    policy.select(holding, [in_hand[DROP_KEY]])
    state, things = locks_state()
    one, other = [
        Candidate(FRONTIER, cell, 5, NAVIGATE, frontier_size=20, unseen=500.0)
        for cell in ((22, 38, 38), (38, 38, 38))
    ]
    # The blacklist hides either while the agent is on its way to the other.
    chosen = [policy.select(state, [f, things["loose"]]) for f in (one, other, one)]
    assert chosen[0] is one and chosen[1] is other and chosen[2] is things["loose"]


def test_a_key_is_put_down_only_for_another():
    policy = CommittedExplorer(**CFG["policy"])
    policy.decide = lambda state, options: next(
        (c for c in options if c.kind == DROP_KEY), options[0]
    )
    state, things = locks_state(1 + YELLOW)
    options = [*frontiers(), things[DROP_KEY]]
    assert policy.select(state, options).kind == DROP_KEY
    policy.reset()
    del state.entities[(22, 30, 25)]  # The other key.
    assert policy.select(state, options).kind == FRONTIER


def test_the_correction_can_overrule_the_heuristic():
    """A network that likes only long paths must pick the longest."""
    state, net = sample_state(), ExplorerNet()
    options = frontiers()
    policy = LearnedExplorer(net, **CFG["policy"])
    listed, scores = shortlist(policy, state, options)
    batch = as_batch(encode(policy, state, listed, scores))

    class Longest(torch.nn.Module):
        def forward(self, _):
            return 1e3 * batch["options"][..., 5:6]

    net.correct = Longest()
    assert policy.select(state, options).path_len == max(c.path_len for c in options)


def test_foresight_teaches_the_encoder_and_leaves_its_target_alone():
    net = ExplorerNet()
    foresight = Foresight(net)
    maps = torch.randint(0, 256, (4, PLANES, SIDE, SIDE, SIDE), dtype=torch.uint8)
    batch = {
        "map": maps, "options": torch.randn(4, MAX_OPTIONS, OPTION_FEATURES),
        "blocks": torch.zeros(4, MAX_OPTIONS, dtype=torch.long),
    }
    z, each = net.look(batch)
    alive = torch.tensor([1.0, 1.0, 0.0, 1.0])
    later = maps.flip(0)
    loss = foresight(z, each[:, 0], maps, later, alive)
    loss.backward()
    assert net.local[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in foresight.target.parameters())
    # What follows the end of an episode is another world: nothing to learn from.
    later[2] = 0
    assert torch.allclose(foresight(z, each[:, 0], maps, later, alive), loss)
    assert foresight(z, each[:, 0], maps, later, torch.zeros(4)) == 0

    before = foresight.target[0][0].weight.clone()
    with torch.no_grad():
        net.local[0].weight += 1.0
    foresight.follow(net, momentum=0.9)
    assert torch.allclose(foresight.target[0][0].weight, before + 0.1, atol=1e-5)


def test_map_blocks_are_centered_on_the_agent_and_count_cells():
    state = sample_state()
    policy = HeuristicPolicy(**CFG["policy"])
    options, scores = shortlist(policy, state, frontiers())
    planes = encode(policy, state, options, scores)["map"].astype(float) / 255
    middle_block = (SIDE // 2,) * 3
    assert planes[(1, *middle_block)] == 1  # Free around the agent...
    assert planes[0, 0, 0, 0] == 1  # ...and nothing known far away.
    assert planes[:4].sum(axis=0) == pytest.approx(np.ones((SIDE,) * 3), abs=0.02)
    assert planes[1].sum() * BLOCK**3 == pytest.approx(20**3, rel=0.01)


def test_more_options_than_slots_keeps_the_best_and_everything_but_frontiers():
    policy = HeuristicPolicy(**CFG["policy"])
    state, things = locks_state()
    del things[GOAL], things[KEY_PICKUP]
    options = [*frontiers(MAX_OPTIONS + 10), *things.values()]
    listed, scores = shortlist(policy, state, options)
    assert len(listed) == MAX_OPTIONS and listed[0] is policy.advise(state, options)
    assert things["loose"] in listed
    assert (np.diff(scores) <= 0).all()
    assert encode(policy, state, listed, scores)["mask"].all()


def test_raycast_map_never_contradicts_the_world(loop):
    """Known cells agree with the true walls, wherever the agent has looked."""
    adapter = loop.adapter
    result = EpisodeRunner(loop, HeuristicPolicy(**CFG["policy"])).run(5, 400)
    assert result.collisions == 0
    occ, env = adapter.state.occ, adapter.env
    rng = np.random.default_rng(0)
    for value in (CellState.FREE, CellState.OBSTACLE):
        cells = np.argwhere(occ == value)
        for cell in cells[rng.choice(len(cells), 300)]:
            point = adapter._to_world @ adapter.state.grid_to_world(*cell) + adapter._shift
            distance = env.wall_distance(point)
            distance = min([distance, *(
                abs(env._entity_distance(e, point)) for e in env.entities if e is not env.agent
            )])
            if value == CellState.FREE:
                assert distance > 0.02
            else:
                assert distance < 0.04 + 0.06 * math.sqrt(3) + 1e-6


def test_raycast_exploration_matches_the_tsdf_pipeline(loop):
    """The same policy takes about as long in both, or training would mislead."""
    real = make_miniworld_loop(SMALL)
    policy = HeuristicPolicy(**CFG["policy"])
    steps = {
        name: [EpisodeRunner(which, policy).run(seed, 4000) for seed in (3, 5)]
        for name, which in (("raycast", loop), ("tsdf", real))
    }
    real.adapter.close()
    assert all(r.success for results in steps.values() for r in results)
    totals = {name: sum(r.steps for r in results) for name, results in steps.items()}
    assert totals["raycast"] == pytest.approx(totals["tsdf"], rel=0.25)


def test_exploration_env_charges_every_step_and_bounds_the_shortest_finish(loop):
    env = ExplorationEnv(loop, CFG["policy"], 6000)
    observation = env.reset(np.random.default_rng(3))
    charged = -env.steps * 1e-3
    shortest = -observation["oracle"][0] * 1000
    done, kinds = False, set()
    while not done:
        assert observation["mask"].sum() >= 2  # Paused only where there is a choice.
        kinds.add(env.policy.options[0].kind)
        observation, reward, done, info = env.step(0)
        charged += reward
    assert kinds >= {KEY_PICKUP, DOOR_OPEN_ACTION, GOAL, FRONTIER}
    assert info["success"] and charged == pytest.approx(-info["steps"] * 1e-3)
    # The arm reaches 1.4 m, so three legs can each end that much early.
    assert info["steps"] >= shortest - 3 * 1.4 / 0.5 * 20


def test_ground_truth_never_reaches_the_choice():
    state, net = sample_state(), ExplorerNet()
    policy = HeuristicPolicy(**CFG["policy"])
    observation = encode(policy, state, *shortlist(policy, state, frontiers()))
    assert "oracle" not in observation
    torch.nn.init.normal_(net.correct[-1].weight)
    plain, _ = net(as_batch(observation))
    for oracle in (np.zeros(4, np.float32), np.float32([-3, -1, 1, 1])):
        informed, _ = net(as_batch({**observation, "oracle": oracle}))
        assert torch.equal(plain.logits, informed.logits)


def take_first_key(env):
    """Puts the key of the first locked door in the agent's hand; returns the door."""
    door = next(d for d in env.doors if d.doorway is env.locked[0])
    key = next(k for k in env.keys if k.color == door.color)
    env.entities.remove(key)
    env.agent.carrying = key
    return door


def test_opened_door_clears_from_the_raycast_map(loop):
    adapter = loop.adapter
    adapter.reset(5)
    env = adapter.env
    door = take_first_key(env)
    # Face the door from the near side.
    axis = door.doorway.axis
    near = min(door.doorway.rooms, key=env.region_of.__getitem__)
    normal = np.eye(3)[axis] * np.sign((env.rooms[near].center - middle(door))[axis])
    env.agent.pos = middle(door) + normal * 1.1
    toward = -normal
    if axis == 1:
        env.agent.dir, env.pitch = 0.0, math.copysign(math.radians(75), toward[1])
        env.agent.pos = middle(door) - env.view_direction * 1.1
    else:
        env.agent.dir, env.pitch = math.atan2(-toward[2], toward[0]), 0.0
    for _ in range(60):
        adapter.step(VelocityCommand())
    cell = adapter.state.world_to_grid(*((middle(door) - adapter._shift) @ adapter._to_world))
    around = tuple(slice(c - 1, c + 2) for c in cell)
    assert (adapter.state.occ[around] == CellState.CLOSED_DOOR).any()
    adapter.step(VelocityCommand(interaction="TOGGLE"))
    for _ in range(80):
        adapter.step(VelocityCommand())
    assert door not in env.entities
    assert (adapter.state.occ[around] == CellState.FREE).all()
    color = COLOR_INDEX[door.color]
    assert color not in {d.color for d in adapter.state.iter_entities(EntityType.DOOR)}


@pytest.mark.parametrize("seed", range(4))
def test_shortest_finish_counts_down_as_doors_are_opened(cube, seed):
    adapter, env = cube.adapter, cube.adapter.env
    adapter.reset(seed)
    rest, first, holding, doors = adapter.shortest_finish()
    assert 0 < first < rest < 10000 and not holding and 1 <= doors <= len(env.locked)
    take_first_key(env)
    after = adapter.shortest_finish()
    assert after[0] <= rest + 1e-3 or not after[2]  # Carrying a key never costs a detour.
    for doorway in env.locked:
        for thing in [e for e in env.entities if getattr(e, "color", None) == doorway.color]:
            env.entities.remove(thing)
    env.agent.carrying = None
    rest, first, holding, doors = adapter.shortest_finish()
    assert 0 < first == rest and not holding and doors == 0


def test_frame_of_a_door_does_not_make_its_sighting_partial(loop):
    """Seed 9 has its door in a floor, seen at an angle; aiming needs its true center."""
    result = EpisodeRunner(loop, HeuristicPolicy(**CFG["policy"])).run(9, 4000)
    assert result.success and result.collisions == 0


def test_shortest_finish_covers_rooms_beyond_the_initial_map(cube):
    """Opposite corners seen at an angle can be farther apart than half the map."""
    adapter = cube.adapter
    adapter.reset(57)
    env = adapter.env
    places = np.abs([adapter._place_of(e) for e in (env.goal, *env.keys, *env.doors)])
    assert places.max() > -adapter.state.origin_world[0]
    rest, first, _, _ = adapter.shortest_finish()
    assert 0 < first < rest < 5000


def test_hidden_arrays_follow_when_the_map_grows(loop):
    adapter = loop.adapter
    adapter.reset(5)
    state = adapter.state
    before, known = state.occ.copy(), adapter._crossings.copy()
    state.ensure_contains((-3, 40, 130))
    adapter._integrated_pose = None
    for _ in range(8):
        adapter.step(VelocityCommand())
    shape = state.occ.shape
    assert shape == (256, 128, 256) == adapter._crossings.shape == adapter._solid.shape
    moved = np.s_[128:256, :, :128]
    assert (adapter._crossings[moved] >= known).all()
    assert ((state.occ[moved] == before) | (before == CellState.UNKNOWN)).mean() > 0.999
    assert (state.occ[:128] == CellState.UNKNOWN).all()


def test_the_map_grows_with_the_flight(loop):
    policy = HeuristicPolicy(**CFG["policy"])
    result = EpisodeRunner(loop, policy).run(0, 4000)
    assert result.success and result.collisions == 0
    assert max(loop.state.occ.shape) == 2 * SMALL["slam"]["map_cells"]
