"""The learned frontier choice in 3D and the ray-cast world it trains in."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("miniworld")
pytest.importorskip(
    "mental_map_agent.adapters._slam_bridge", reason="C++ bridge not built", exc_type=ImportError
)

from mental_map_agent.core.candidate import FRONTIER, KEY_PICKUP, NAVIGATE, PICKUP  # noqa: E402
from mental_map_agent.core.candidate import Candidate  # noqa: E402
from mental_map_agent.core.mental_map import (  # noqa: E402
    AgentState,
    CellState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)
from mental_map_agent.envs.cube_world import ColoredKey, middle  # noqa: E402
from mental_map_agent.nav.config import load_yaml  # noqa: E402
from mental_map_agent.nav.controller import VelocityCommand  # noqa: E402
from mental_map_agent.policy.explorer import (  # noqa: E402
    BLOCK,
    MAX_FRONTIERS,
    SIDE,
    CommittedExplorer,
    ExplorerNet,
    Foresight,
    LearnedExplorer,
    as_batch,
    encode,
    shortlist,
)
from mental_map_agent.policy.heuristic_policy import HeuristicPolicy  # noqa: E402
from mental_map_agent.runner import EpisodeRunner, make_miniworld_loop, warm_up  # noqa: E402
from mental_map_agent.train_explorer import CONFIG, ExplorationEnv  # noqa: E402

CFG = load_yaml(CONFIG)


@pytest.fixture(scope="module")
def loop():
    warm_up()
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


def test_an_untrained_explorer_is_the_heuristic():
    state = sample_state()
    learned, rules = (
        LearnedExplorer(ExplorerNet(), **CFG["policy"]), CommittedExplorer(**CFG["policy"])
    )
    for seed in range(20):
        options = frontiers(seed=seed)
        assert learned.select(state, options) is rules.select(state, options)


def test_a_choice_stands_until_the_map_has_grown():
    """Deciding afresh each time could alternate between two frontiers forever."""

    class Fickle(CommittedExplorer):
        def decide(self, state, frontiers):
            return next(c for c in frontiers if not self.is_active(c.target_cell))

    policy, state = Fickle(**CFG["policy"]), sample_state()
    near, far = [
        Candidate(FRONTIER, cell, 10, NAVIGATE, frontier_size=20, unseen=500.0)
        for cell in ((22, 30, 30), (38, 30, 30))
    ]
    first = policy.select(state, [near, far])
    assert all(policy.select(state, [near, far]) is first for _ in range(5))
    state.occ[40:42, 20:40, 20:40] = CellState.FREE
    second = policy.select(state, [near, far])
    assert second is not first
    assert policy.select(state, [first]) is first, "a frontier that is gone frees the choice"


def test_rules_still_come_first():
    state = sample_state()
    key = SemanticEntity(EntityType.KEY, 2, 0, (25, 25, 25), (3.0, 3.0, 3.0), 0)
    state.entities[key.grid_pos] = key
    pickup = Candidate(KEY_PICKUP, key.grid_pos, 60, PICKUP, key)
    policy = LearnedExplorer(ExplorerNet(), **CFG["policy"])
    assert policy.select(state, [*frontiers(), pickup]) is pickup


def test_the_correction_can_overrule_the_heuristic():
    """A network that likes only long paths must pick the longest."""
    state, net = sample_state(), ExplorerNet()
    options = frontiers()
    policy = LearnedExplorer(net, **CFG["policy"])
    listed, scores = shortlist(policy, state, options)
    batch = as_batch(encode(policy, state, listed, scores))

    class Longest(torch.nn.Module):
        def forward(self, _):
            return 1e3 * batch["frontiers"][..., 5:6]

    net.correct = Longest()
    assert policy.select(state, options).path_len == max(c.path_len for c in options)


def test_foresight_teaches_the_encoder_and_leaves_its_target_alone():
    net = ExplorerNet()
    foresight = Foresight(net)
    maps = torch.randint(0, 256, (4, 6, SIDE, SIDE, SIDE), dtype=torch.uint8)
    batch = {
        "map": maps, "frontiers": torch.randn(4, MAX_FRONTIERS, 21),
        "blocks": torch.zeros(4, MAX_FRONTIERS, dtype=torch.long),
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


def test_more_frontiers_than_slots_keeps_the_best():
    state, policy = sample_state(), HeuristicPolicy(**CFG["policy"])
    options = frontiers(MAX_FRONTIERS + 10)
    listed, scores = shortlist(policy, state, options)
    assert len(listed) == MAX_FRONTIERS and listed[0] is policy.explore(state, options)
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
    real = make_miniworld_loop(CFG)
    policy = HeuristicPolicy(**CFG["policy"])
    steps = {
        name: [EpisodeRunner(which, policy).run(seed, 4000) for seed in (107, 100)]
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
    done = False
    while not done:
        assert observation["mask"].sum() >= 2  # Paused only where there is a choice.
        observation, reward, done, info = env.step(0)
        charged += reward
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


def test_opened_door_clears_from_the_raycast_map(loop):
    adapter = loop.adapter
    adapter.reset(5)
    env = adapter.env
    door = env.door
    key = next(e for e in env.entities if isinstance(e, ColoredKey))
    env.entities.remove(key)
    env.agent.carrying = key
    # Face the door from the near side.
    axis = env.locked_doorway.axis
    side = 1.0 if env.goal_room.index[axis] == 0 else -1.0
    normal = np.eye(3)[axis] * side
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
    assert not list(adapter.state.iter_entities(EntityType.DOOR))


def test_shortest_finish_survives_an_early_pickup(loop):
    """The key can be in hand before the first choice between frontiers."""
    adapter = loop.adapter
    adapter.reset(6)
    env = adapter.env
    key = next(e for e in env.entities if isinstance(e, ColoredKey))
    env.entities.remove(key)
    env.agent.carrying = key
    rest, first, carrying, opened = adapter.shortest_finish()
    assert carrying and not opened and 0 < first < rest < 5000


def test_frame_of_a_door_does_not_make_its_sighting_partial(loop):
    """Seed 202 has its door in a floor, seen at an angle; aiming needs its true center."""
    result = EpisodeRunner(loop, HeuristicPolicy(**CFG["policy"])).run(202, 4000)
    assert result.success and result.collisions == 0


@pytest.mark.parametrize("seed", [8203, 8475])
def test_shortest_finish_covers_rooms_beyond_the_initial_map(loop, seed):
    """Opposite corners seen at an angle can be farther apart than half the map."""
    adapter = loop.adapter
    adapter.reset(seed)
    places = np.abs(list(adapter._places.values()))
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


def test_goal_beyond_the_initial_map_is_still_found(loop):
    policy = HeuristicPolicy(**CFG["policy"])
    result = EpisodeRunner(loop, policy).run(8475, 3000)
    assert result.success and result.collisions == 0
    assert max(loop.state.occ.shape) == 2 * CFG["slam"]["map_cells"]
