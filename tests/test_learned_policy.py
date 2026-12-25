"""Phase 2 plumbing: encodings, the macro-step environment, and the scorer."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mental_map_agent.core.candidate import (  # noqa: E402
    CANDIDATE_KINDS,
    FRONTIER,
    KEY_PICKUP,
    NAVIGATE,
    PICKUP,
    Candidate,
)
from mental_map_agent.core.mental_map import (  # noqa: E402
    AgentState,
    CellState,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)
from mental_map_agent.envs.multi_key_rooms import MultiKeyRoomsEnv  # noqa: E402
from mental_map_agent.macro_env import MacroStepEnv  # noqa: E402
from mental_map_agent.policy.encoding import (  # noqa: E402
    CANDIDATE_FEATURES,
    MAX_CANDIDATES,
    OptionFilter,
    encode_candidates,
    encode_map,
    shortlist,
)
from mental_map_agent.policy.heuristic_policy import HeuristicPolicy  # noqa: E402
from mental_map_agent.policy.learned_policy import CandidateScorer, LearnedPolicy  # noqa: E402
from mental_map_agent.runner import EpisodeRunner  # noqa: E402
from mental_map_agent.train import make_loop  # noqa: E402


def sample_state(size=20, agent=(4, 5)):
    state = MentalMapState.empty((size, size))
    state.occ[2:10, 2:10] = CellState.FREE
    state.occ[9, 5] = CellState.CLOSED_DOOR
    state.agent = AgentState(agent, (*agent, 0.0), 0.0, 0, (EntityType.KEY, 2))
    door = SemanticEntity(EntityType.DOOR, 2, DoorState.LOCKED, (9, 5), (9, 5, 0), 0)
    state.entities[(9, 5)] = door
    return state, door


def test_candidate_features_match_the_specified_layout():
    assert CANDIDATE_FEATURES == 20
    state, door = sample_state()
    features, mask = encode_candidates(
        state, [Candidate("DOOR_OPEN_ACTION", (9, 5), 8, "TOGGLE", door)]
    )
    row = features[0]
    assert row[CANDIDATE_KINDS.index("DOOR_OPEN_ACTION")] == 1 and row[:6].sum() == 1
    assert row[6 + 2] == 1 and row[12 + DoorState.LOCKED] == 1 and row[15] == 1
    assert row[16] == pytest.approx(5 / 32) and row[17] == 0
    assert mask.sum() == 1


@pytest.mark.parametrize("size", [20, 100])
def test_map_encoding_is_agent_centered_and_downsamples(size):
    state, _ = sample_state(size)
    if size == 100:
        state.occ[90, 5] = CellState.OBSTACLE  # Forces a coarser window.
    planes = encode_map(state)
    assert planes.shape == (8, 32, 32)
    assert planes[7, 16, 16] == 1 and planes[7].sum() == 1
    assert planes[4].sum() == 1 and planes[3].sum() == 0  # Locked, not merely closed.
    assert planes[2].any() == (size == 100)


def test_shortlist_never_drops_task_candidates():
    frontiers = [Candidate("FRONTIER", (i, 0), i, "NAVIGATE", frontier_size=3) for i in range(50)]
    goal = Candidate("GOAL", (0, 0), 99, "NAVIGATE")
    kept = shortlist([*frontiers, goal])
    assert len(kept) == MAX_CANDIDATES and goal in kept


def test_masked_candidates_have_zero_probability():
    model = CandidateScorer(jepa=True)
    mask = torch.zeros(3, MAX_CANDIDATES, dtype=torch.bool)
    mask[0, :4] = mask[1, :1] = True
    policy, value, z = model(
        torch.rand(3, 8, 32, 32), torch.rand(3, MAX_CANDIDATES, CANDIDATE_FEATURES), mask
    )
    assert torch.allclose(policy.probs[:2].sum(1), torch.ones(2))
    assert (policy.probs[:2][~mask[:2]] == 0).all()
    assert value.shape == (3,) and z.shape == (3, 128)


def test_jepa_target_gets_no_gradient_but_tracks_the_encoder():
    model = CandidateScorer(jepa=True)
    maps = torch.rand(4, 8, 32, 32)
    loss = model.jepa_loss(model.encoder(maps), torch.rand(4, CANDIDATE_FEATURES), maps)
    loss.backward()
    assert all(p.grad is None for p in model.target_encoder.parameters())
    assert any(p.grad is not None for p in model.encoder.parameters())
    slow = next(model.target_encoder.parameters())
    with torch.no_grad():
        next(model.encoder.parameters()).add_(1.0)
    before = slow.clone()
    model.update_target(0.9)
    assert torch.allclose(slow, before + 0.1, atol=1e-5)


def test_macro_env_follows_the_gym_contract():
    env = MacroStepEnv(make_loop())
    rng = np.random.default_rng(0)
    finished = 0
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            assert env.observation_space.contains(obs)
            obs, reward, terminated, truncated, info = env.step(rng.integers(obs["mask"].sum()))
            total += reward
            done = terminated or truncated
        expected = float(info["success"]) - 0.002 * info["primitive_steps"]
        assert total == pytest.approx(expected)
        finished += info["success"]
    assert finished >= 4


def test_layouts_are_solvable_and_seeded():
    first, second = MultiKeyRoomsEnv(), MultiKeyRoomsEnv()
    first.reset(seed=11)
    second.reset(seed=11)
    assert first.grid == second.grid
    runner = EpisodeRunner(make_loop(), HeuristicPolicy())
    results = [runner.run(seed) for seed in range(100)]
    assert sum(r.success for r in results) >= 99


def test_untrained_policy_never_livelocks():
    """The repeat guard must break greedy cycles even with random weights."""
    torch.manual_seed(0)
    runner = EpisodeRunner(make_loop(), LearnedPolicy(CandidateScorer()))
    results = [runner.run(seed) for seed in range(10)]
    assert sum(r.oscillated for r in results) == 0


def test_dropped_object_is_not_offered_until_something_changes():
    state = MentalMapState.empty((12, 12))
    state.occ[1:9, 1:9] = CellState.FREE
    red = (EntityType.KEY, 0)
    entity = SemanticEntity(*red, 0, (3, 3), (3.0, 3.0, 0.0), 0)
    take = Candidate(KEY_PICKUP, (3, 3), 2, PICKUP, entity)
    explore = Candidate(FRONTIER, (8, 8), 9, NAVIGATE, None, 4)
    options = OptionFilter()

    def offered(held):
        state.agent = AgentState((5, 5), (5.0, 5.0, 0.0), 0.0, 0, held)
        return options(state, [take, explore])

    assert take in offered(None)
    offered(red)
    assert take not in offered(None)
    state.occ[9, 1:9] = CellState.FREE  # New ground: the key may matter again.
    assert take in offered(None)
