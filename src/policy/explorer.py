"""Learned frontier choice for flying agents.

Rules still decide about goals, doors, and keys. Among frontiers, a network
corrects the score of `HeuristicPolicy`; untrained, it makes the same choices.
It reads nothing but `MentalMapState` and the candidates.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit
from torch.distributions import Categorical

from ..core.candidate import Candidate
from ..core.mental_map import CellState, DoorState, EntityType, MentalMapState
from ..nav.frontiers import unseen_volume
from .heuristic_policy import HeuristicPolicy

# The map as the network sees it: SIDE^3 blocks of BLOCK^3 cells around the agent.
BLOCK, SIDE = 5, 24
PLANES = 6  # Unknown, free, obstacle, closed door, key, goal.
MAX_FRONTIERS = 32
FRONTIER_FEATURES = 21
GLOBAL_FEATURES = 13
ORACLE_FEATURES = 4  # Seen by the critic during training only.

LATENT, EMBEDDED = 128, 64  # Of the whole map, and of each frontier.

_LENGTH = 32.0  # Cells; scales positions and path lengths to order one.
_LANDMARKS = (EntityType.DOOR, EntityType.KEY)

Observation = Dict[str, np.ndarray]


@njit(cache=True)
def _block_counts(occ, corner, block, side):
    """Cells per state in each block; beyond the array everything is unknown."""
    counts = np.zeros((4, side, side, side), dtype=np.int32)
    counts[0] = block**3
    for x in range(max(corner[0], 0), min(corner[0] + side * block, occ.shape[0])):
        i = (x - corner[0]) // block
        for y in range(max(corner[1], 0), min(corner[1] + side * block, occ.shape[1])):
            j = (y - corner[1]) // block
            for z in range(max(corner[2], 0), min(corner[2] + side * block, occ.shape[2])):
                state = occ[x, y, z]
                if state >= 0:
                    k = (z - corner[2]) // block
                    counts[state + 1, i, j, k] += 1
                    counts[0, i, j, k] -= 1
    return counts


def _encode_map(state: MentalMapState) -> np.ndarray:
    """(PLANES, SIDE, SIDE, SIDE) uint8: how much of each block is what."""
    corner = np.array(state.agent.grid_pos) - SIDE * BLOCK // 2
    planes = np.zeros((PLANES, SIDE, SIDE, SIDE), dtype=np.uint8)
    planes[:4] = _block_counts(state.occ, corner, BLOCK, SIDE) * 255 // BLOCK**3
    for entity in state.iter_entities(EntityType.KEY, EntityType.GOAL):
        block = (np.array(entity.grid_pos) - corner) // BLOCK
        if ((block >= 0) & (block < SIDE)).all():
            planes[(4 if entity.entity_type == EntityType.KEY else 5, *block)] = 255
    return planes


def shortlist(
    policy: HeuristicPolicy, state: MentalMapState, frontiers: List[Candidate]
) -> Tuple[List[Candidate], np.ndarray]:
    """The best frontiers by the heuristic, best first, and their log scores."""
    scores = np.array([policy.utility(state, c) for c in frontiers])
    order = np.argsort(-scores, kind="stable")[:MAX_FRONTIERS]
    return [frontiers[i] for i in order], np.log(np.maximum(scores[order], 1e-6))


def encode(
    policy: HeuristicPolicy,
    state: MentalMapState,
    frontiers: List[Candidate],
    log_scores: np.ndarray,
) -> Observation:
    agent = state.agent
    here = np.array(agent.grid_pos, dtype=float)
    known = {
        kind: next((np.array(e.grid_pos, float) for e in state.iter_entities(kind)), None)
        for kind in _LANDMARKS
    }
    c, s = math.cos(agent.yaw_rad), math.sin(agent.yaw_rad)

    rows = np.zeros((MAX_FRONTIERS, FRONTIER_FEATURES), dtype=np.float32)
    blocks = np.zeros(MAX_FRONTIERS, dtype=np.int64)
    coarse = SIDE // 2  # The feature volume has half the resolution of the input.
    for index, (row, frontier) in enumerate(zip(rows, frontiers)):
        cell = frontier.target_cell
        d = np.array(cell) - here
        yaw = math.remainder(math.atan2(d[1], d[0]) - agent.yaw_rad, 2 * math.pi)
        pitch = math.atan2(d[2], math.hypot(d[0], d[1])) - agent.pitch_rad
        active = policy.is_active(cell)
        near = unseen_volume(state.occ, cell, 12, 4)
        far = unseen_volume(state.occ, cell, 40, 40)
        row[:15] = (
            *(d / _LENGTH), (c * d[0] + s * d[1]) / _LENGTH, (c * d[1] - s * d[0]) / _LENGTH,
            frontier.path_len / _LENGTH, math.log1p(frontier.path_len) / 4,
            abs(yaw) / math.pi, pitch / math.pi,
            math.log1p(frontier.frontier_size) / 6, math.log1p(frontier.unseen or 0.0) / 10,
            math.log1p(near) / 8, math.log1p(far) / 12, float(active),
            float(frontier.frontier_size == 0),
        )
        row[15] = log_scores[index] - log_scores[0]
        row[16] = index / MAX_FRONTIERS
        for column, kind in enumerate(_LANDMARKS):
            if known[kind] is not None:
                row[17 + 2 * column] = 1.0
                row[18 + 2 * column] = np.linalg.norm(np.array(cell) - known[kind]) / _LENGTH
        i, j, k = np.clip((d + SIDE * BLOCK // 2) // (2 * BLOCK), 0, coarse - 1).astype(int)
        blocks[index] = (i * coarse + j) * coarse + k

    mask = np.zeros(MAX_FRONTIERS, dtype=bool)
    mask[: len(frontiers)] = True
    seen = {e.entity_type for e in state.iter_entities()}
    locked = any(d.state == DoorState.LOCKED for d in state.iter_entities(EntityType.DOOR))
    volume = float((state.occ != CellState.UNKNOWN).sum()) * state.cell_size**3
    summary = np.array(
        [
            agent.inventory is not None, locked, EntityType.KEY in seen, EntityType.GOAL in seen,
            state.step_count / 2000.0, volume / 400.0, agent.pitch_rad, c, s,
            len(frontiers) / MAX_FRONTIERS, len(state.unidentified) / 4.0,
            log_scores[0] + 4.0, frontiers[0].path_len / _LENGTH,
        ],
        dtype=np.float32,
    )
    return {
        "map": _encode_map(state), "frontiers": rows, "blocks": blocks, "mask": mask,
        "summary": summary,
    }


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, outputs),
    )


class ExplorerNet(nn.Module):
    """Scores frontiers from the map around each of them, and one another."""

    # Weight of the heuristic's log score at the start. High enough to follow
    # it closely, low enough that sampling still tries the runners-up.
    TRUST = 8.0

    def __init__(self) -> None:
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv3d(PLANES, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(24, 32, 3, padding=1), nn.ReLU(),
        )
        self.whole = nn.Sequential(
            nn.Conv3d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(48, 64, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * (SIDE // 8) ** 3, LATENT), nn.LayerNorm(LATENT),
        )
        self.embed = nn.Sequential(
            nn.Linear(32 + FRONTIER_FEATURES, 96), nn.ReLU(), nn.Linear(96, EMBEDDED),
            nn.LayerNorm(EMBEDDED),
        )
        context = LATENT + 2 * EMBEDDED + GLOBAL_FEATURES
        # What matters about a frontier depends on the situation, so the context
        # weights the features of each one instead of being appended to them.
        self.focus = nn.Linear(context, EMBEDDED)
        self.correct = _mlp(2 * EMBEDDED + FRONTIER_FEATURES, 128, 1)
        self.critic = _mlp(context + ORACLE_FEATURES, 128, 1)
        self.trust = nn.Parameter(torch.tensor(math.log(self.TRUST)))
        for head in (self.correct, self.critic):  # No correction before training.
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[Categorical, torch.Tensor]:
        """Choice among the frontiers and, given "oracle", the steps left / 1000."""
        return self.judge(batch, *self.look(batch))

    def look(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Latents of the whole map and of each frontier."""
        volume = self.local(batch["map"].float() / 255.0)
        places = batch["blocks"][:, None].expand(-1, volume.shape[1], -1)
        around = volume.flatten(2).gather(2, places).transpose(1, 2)
        return self.whole(volume), self.embed(torch.cat([around, batch["frontiers"]], dim=-1))

    def judge(
        self, batch: Dict[str, torch.Tensor], z: torch.Tensor, each: torch.Tensor
    ) -> Tuple[Categorical, torch.Tensor]:
        mask, rows = batch["mask"], batch["frontiers"]
        weight = mask[..., None]
        mean = (each * weight).sum(1) / weight.sum(1).clamp(min=1)
        most = each.masked_fill(~weight, -1e9).amax(1)
        context = torch.cat([z, mean, most, batch["summary"]], dim=-1)

        # Only differences between frontiers matter: compare each to their mean.
        contrast = each - mean[:, None]
        focused = contrast * self.focus(context)[:, None]
        correction = self.correct(torch.cat([contrast, focused, rows], dim=-1)).squeeze(-1)
        logits = self.trust.exp() * rows[..., 15] + correction
        choice = Categorical(logits=logits.masked_fill(~mask, -1e9))
        if "oracle" not in batch:
            return choice, torch.zeros(len(mask))
        oracle = batch["oracle"]
        # Start from the shortest solution; the critic learns the detours.
        value = oracle[:, 0] + self.critic(torch.cat([context, oracle], dim=-1)).squeeze(-1)
        return choice, value


class Foresight(nn.Module):
    """Macro-step JEPA: predicts how the map's latent changes by the next decision.

    An auxiliary training loss that teaches the map encoder what going to a
    frontier reveals. The policy itself never uses it. Targets come from a slow
    copy of the encoder, without gradients. They are the change and not the next
    latent itself, which repeating the present one already predicts within 0.014
    of cosine distance, against 0.36 for unrelated maps.
    """

    def __init__(self, net: ExplorerNet) -> None:
        super().__init__()
        self.predictor = _mlp(LATENT + EMBEDDED, 256, LATENT)
        self.target = copy.deepcopy(nn.Sequential(net.local, net.whole)).requires_grad_(False)

    def forward(
        self, z: torch.Tensor, chosen: torch.Tensor, maps: torch.Tensor, next_maps: torch.Tensor,
        alive: torch.Tensor,
    ) -> torch.Tensor:
        """Mean cosine distance, over the decisions that have a successor."""
        now, later = self.target(torch.cat([maps, next_maps]).float() / 255.0).chunk(2)
        target = later - now
        predicted = self.predictor(torch.cat([z, chosen], dim=-1))
        distance = 1.0 - F.cosine_similarity(predicted, target, dim=-1)
        return (distance * alive).sum() / alive.sum().clamp(min=1)

    @torch.no_grad()
    def follow(self, net: ExplorerNet, momentum: float = 0.99) -> None:
        fast = nn.Sequential(net.local, net.whole).parameters()
        for slow, quick in zip(self.target.parameters(), fast):
            slow.lerp_(quick, 1.0 - momentum)


def as_batch(observation: Observation) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.asarray(v))[None] for k, v in observation.items()}


class CommittedExplorer(HeuristicPolicy):
    """The heuristic's rules, with its choice among frontiers left to `decide`.

    A choice stands until the map has grown by NEWS cells. One that depends only
    on the present state can otherwise alternate between two frontiers forever,
    turning from one to the other without reaching either.
    """

    NEWS = 200

    def reset(self) -> None:
        super().reset()
        self._known = 0  # Cells, when `decide` was last asked.

    def explore(self, state: MentalMapState, frontiers: List[Candidate]) -> Optional[Candidate]:
        if len(frontiers) == 1:
            return frontiers[0]
        known = int((state.occ != CellState.UNKNOWN).sum())
        if known - self._known < self.NEWS:
            current = [c for c in frontiers if self.is_active(c.target_cell)]
            if current:
                return min(
                    current, key=lambda c: math.dist(c.target_cell, self._active_frontier)
                )
        self._known = known
        return self.decide(state, frontiers)

    def decide(self, state: MentalMapState, frontiers: List[Candidate]) -> Optional[Candidate]:
        return super().explore(state, frontiers)


class LearnedExplorer(CommittedExplorer):
    """The heuristic's rules with a learned choice among frontiers."""

    def __init__(self, net: ExplorerNet, **heuristic: Any):
        super().__init__(**heuristic)
        self.net = net.eval()

    @classmethod
    def load(cls, path: Union[str, Path], **heuristic: Any) -> "LearnedExplorer":
        net = ExplorerNet()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["explorer"])
        return cls(net, **heuristic)

    @torch.no_grad()
    def decide(self, state: MentalMapState, frontiers: List[Candidate]) -> Optional[Candidate]:
        options, scores = shortlist(self, state, frontiers)
        choice, _ = self.net(as_batch(encode(self, state, options, scores)))
        return options[int(choice.logits[0].argmax())]
