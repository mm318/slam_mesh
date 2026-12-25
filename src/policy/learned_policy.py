"""Phase 2: PPO candidate scorer with an optional macro-step JEPA head."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from ..core.candidate import Candidate
from ..core.mental_map import CellState, MentalMapState
from .encoding import (
    CANDIDATE_FEATURES,
    MAP_CHANNELS,
    MAP_SIZE,
    OptionFilter,
    encode_candidates,
    encode_map,
)

LATENT = 128
# Returns are 1 minus a few hundredths of time penalty. The critic predicts the
# deviation from 1 in units of this scale, so its targets have order-one spread.
VALUE_SCALE = 0.05


class MapEncoder(nn.Module):
    """E_theta: map tensor -> global latent z."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(MAP_CHANNELS, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * (MAP_SIZE // 8) ** 2, LATENT),
            nn.LayerNorm(LATENT),
        )

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        return self.layers(maps)


def _mlp(inputs: int, outputs: int, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, outputs),
    )


class CandidateScorer(nn.Module):
    def __init__(self, jepa: bool = False):
        super().__init__()
        self.encoder = MapEncoder()
        self.scorer = _mlp(LATENT + CANDIDATE_FEATURES, 1)
        self.critic = _mlp(LATENT + CANDIDATE_FEATURES, 1)
        nn.init.orthogonal_(self.scorer[-1].weight, 0.01)
        nn.init.zeros_(self.scorer[-1].bias)

        self.predictor: Optional[nn.Module] = None
        if jepa:
            self.predictor = _mlp(LATENT + CANDIDATE_FEATURES, LATENT, hidden=256)
            self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)

    def forward(
        self, maps: torch.Tensor, candidates: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[Categorical, torch.Tensor, torch.Tensor]:
        """Policy over candidates, state value, and the map latent."""
        z = self.encoder(maps)
        # Score only real candidates; most padded slots are empty.
        row, _ = mask.nonzero(as_tuple=True)
        scores = self.scorer(torch.cat([z[row], candidates[mask]], dim=-1)).squeeze(-1)
        logits = torch.full(mask.shape, float("-inf"), dtype=scores.dtype)
        logits = logits.masked_scatter(mask, scores)
        weights = mask / mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = (candidates * weights[..., None]).sum(dim=1)
        value = 1.0 + VALUE_SCALE * self.critic(torch.cat([z, pooled], dim=-1)).squeeze(-1)
        # A finished episode has no candidates; keep its distribution defined.
        logits = torch.where(mask.any(dim=1, keepdim=True), logits, torch.zeros_like(logits))
        return Categorical(logits=logits), value, z

    def jepa_loss(
        self, z: torch.Tensor, chosen: torch.Tensor, next_maps: torch.Tensor
    ) -> torch.Tensor:
        """Cosine distance between predicted and EMA-encoded next map latents."""
        with torch.no_grad():
            target = self.target_encoder(next_maps)
        predicted = self.predictor(torch.cat([z, chosen], dim=-1))
        return 1.0 - F.cosine_similarity(predicted, target, dim=-1).mean()

    @torch.no_grad()
    def update_target(self, momentum: float = 0.99) -> None:
        for slow, fast in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            slow.lerp_(fast, 1.0 - momentum)


class LearnedPolicy:
    """Drop-in DecisionPolicy; navigation and candidate generation are untouched.

    The scorer is memoryless, so a greedy choice that changes nothing would be
    repeated forever. Choices already made in an identical situation are
    therefore skipped, and once all have been made the pick is random.
    """

    def __init__(self, model: CandidateScorer, greedy: bool = True):
        self.model = model.eval()
        self.greedy = greedy
        self._filter = OptionFilter()
        self.reset()

    @classmethod
    def load(cls, path: Union[str, Path], greedy: bool = True) -> "LearnedPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = CandidateScorer(jepa=checkpoint["jepa"])
        model.load_state_dict(checkpoint["model"])
        return cls(model, greedy)

    def reset(self) -> None:
        self._filter.reset()
        self._tried: Set[Tuple] = set()

    @staticmethod
    def _situation(state: MentalMapState, candidate: Candidate) -> Tuple:
        entities = sorted((cell, e.entity_type, e.state) for cell, e in state.entities.items())
        return (
            state.agent.grid_pos,
            state.agent.inventory,
            int((state.occ != CellState.UNKNOWN).sum()),
            tuple(entities),
            candidate.kind,
            candidate.target_cell,
        )

    @torch.no_grad()
    def select(
        self, map_state: MentalMapState, candidates: List[Candidate]
    ) -> Optional[Candidate]:
        options = self._filter(map_state, candidates)
        if not options:
            return None
        features, mask = encode_candidates(map_state, options)
        policy, _, _ = self.model(
            torch.from_numpy(encode_map(map_state))[None],
            torch.from_numpy(features)[None],
            torch.from_numpy(mask)[None],
        )
        logits = policy.logits[0, : len(options)]
        fresh = torch.tensor([self._situation(map_state, c) not in self._tried for c in options])
        if not fresh.any():
            index = torch.randint(len(options), ())
        else:
            logits = logits.masked_fill(~fresh, float("-inf"))
            index = logits.argmax() if self.greedy else Categorical(logits=logits).sample()
        choice = options[int(index)]
        self._tried.add(self._situation(map_state, choice))
        return choice
