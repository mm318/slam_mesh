"""Learned decisions for flying agents: what to do next, and where.

One network ranks everything the agent could do now: go to the goal, open a door,
fetch a key, put one down, or head for a frontier. It learns a correction to the
rules of `HeuristicPolicy`; untrained, it makes the same choices. It reads nothing
but `MentalMapState` and the candidates.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit
from torch.distributions import Categorical

from ..core.candidate import (
    DOOR_OPEN_ACTION,
    DROP_KEY,
    FRONTIER,
    GOAL,
    KEY_PICKUP,
    Candidate,
)
from ..core.mental_map import CellState, EntityType, MentalMapState
from ..nav.frontiers import unseen_volume
from .heuristic_policy import HeuristicPolicy

KINDS = (GOAL, DOOR_OPEN_ACTION, KEY_PICKUP, DROP_KEY, FRONTIER)
# The map as the network sees it: SIDE^3 blocks of BLOCK^3 cells around the agent,
# enough to hold the whole cube from anywhere in it.
BLOCK, SIDE = 6, 32
# Unknown, free, obstacle, closed door, goal, keys that fit a known door, other
# keys, doors whose key is known.
PLANES = 8
MAX_OPTIONS = 32
PLACES = 4  # Landmarks that each option is related to.
OPTION_FEATURES = 19 + len(KINDS) + 2 * PLACES
GLOBAL_FEATURES = 21
ORACLE_FEATURES = 4  # Seen by the critic during training only.
_SCORE = 15  # The column with the rules' log score.

LATENT, EMBEDDED = 128, 64  # Of the whole map, and of each option.

_LENGTH = 32.0  # Cells; scales positions and path lengths to order one.

# Log scores of options that are not frontiers, whose best has 0: high for what the
# rules choose, low for the rest. Nothing is ever ruled out.
_CHOSEN = {GOAL: 0.8, DOOR_OPEN_ACTION: 0.5, KEY_PICKUP: 0.35, DROP_KEY: 0.35}
_PASSED_OVER = -0.5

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


class _Locks:
    """The known doors and keys, matched by color, and the key in hand."""

    def __init__(self, state: MentalMapState):
        def places(kind: EntityType) -> Dict[int, np.ndarray]:
            return {e.color: np.array(e.grid_pos, float) for e in state.iter_entities(kind)}

        self.doors, self.keys = places(EntityType.DOOR), places(EntityType.KEY)
        held = state.agent.inventory
        self.held = None if held is None else held[1]
        self.goal = list(places(EntityType.GOAL).values())
        self.fitting = [c for c in self.keys if c in self.doors]
        self.loose = [c for c in self.keys if c not in self.doors]
        self.keyless = [c for c in self.doors if c not in self.keys and c != self.held]
        self.openable = [c for c in self.doors if c in self.keys or c == self.held]

    def landmarks(self) -> List[List[np.ndarray]]:
        """The held key's door, doors in search of a key, the reverse, and the goal."""
        own = [self.doors[self.held]] if self.held in self.doors else []
        return [
            own, [self.doors[c] for c in self.keyless], [self.keys[c] for c in self.loose],
            self.goal,
        ]


def _encode_map(state: MentalMapState, locks: _Locks) -> np.ndarray:
    """(PLANES, SIDE, SIDE, SIDE) uint8: how much of each block is what."""
    corner = np.array(state.agent.grid_pos) - SIDE * BLOCK // 2
    planes = np.zeros((PLANES, SIDE, SIDE, SIDE), dtype=np.uint8)
    planes[:4] = _block_counts(state.occ, corner, BLOCK, SIDE) * 255 // BLOCK**3
    for plane, places in enumerate(
        (
            locks.goal, [locks.keys[c] for c in locks.fitting],
            [locks.keys[c] for c in locks.loose], [locks.doors[c] for c in locks.openable],
        ),
        start=4,
    ):
        for place in places:
            block = ((place - corner) // BLOCK).astype(int)
            if ((block >= 0) & (block < SIDE)).all():
                planes[(plane, *block)] = 255
    return planes


def shortlist(
    policy: HeuristicPolicy, state: MentalMapState, options: Sequence[Candidate]
) -> Tuple[List[Candidate], np.ndarray]:
    """The options in the order that the rules prefer, and their log scores.

    If there are too many, the least attractive frontiers are left out.
    """
    advice = policy.advise(state, list(options))
    worth = {id(c): policy.utility(state, c) for c in options if c.kind == FRONTIER}
    best = max(worth.values(), default=0.0) or 1.0  # Second looks are worth nothing.
    scores = [
        math.log(max(worth[id(c)] / best, 0.05)) if c.kind == FRONTIER
        else _CHOSEN[c.kind] if c is advice else _PASSED_OVER
        for c in options
    ]
    kept = sorted(range(len(options)), key=lambda i: (options[i].kind == FRONTIER, -scores[i]))
    kept = sorted(kept[:MAX_OPTIONS], key=lambda i: -scores[i])
    return [options[i] for i in kept], np.array([scores[i] for i in kept])


def encode(
    policy: HeuristicPolicy,
    state: MentalMapState,
    options: Sequence[Candidate],
    log_scores: np.ndarray,
) -> Observation:
    agent, locks = state.agent, _Locks(state)
    here = np.array(agent.grid_pos, dtype=float)
    landmarks = locks.landmarks()
    c, s = math.cos(agent.yaw_rad), math.sin(agent.yaw_rad)

    rows = np.zeros((MAX_OPTIONS, OPTION_FEATURES), dtype=np.float32)
    blocks = np.zeros(MAX_OPTIONS, dtype=np.int64)
    coarse = SIDE // 2  # The feature volume has half the resolution of the input.
    for index, (row, option) in enumerate(zip(rows, options)):
        cell, color = option.target_cell, None if option.entity is None else option.entity.color
        d = np.array(cell) - here
        yaw = math.remainder(math.atan2(d[1], d[0]) - agent.yaw_rad, 2 * math.pi)
        pitch = math.atan2(d[2], math.hypot(d[0], d[1])) - agent.pitch_rad
        exploring = option.kind == FRONTIER
        near = unseen_volume(state.occ, cell, 12, 4) if exploring else 0.0
        far = unseen_volume(state.occ, cell, 40, 40) if exploring else 0.0
        row[:_SCORE] = (
            *(d / _LENGTH), (c * d[0] + s * d[1]) / _LENGTH, (c * d[1] - s * d[0]) / _LENGTH,
            option.path_len / _LENGTH, math.log1p(option.path_len) / 4,
            abs(yaw) / math.pi, pitch / math.pi,
            math.log1p(option.frontier_size) / 6, math.log1p(option.unseen or 0.0) / 10,
            math.log1p(near) / 8, math.log1p(far) / 12,
            float(exploring and policy.is_active(cell)),
            float(exploring and option.frontier_size == 0),
        )
        row[_SCORE] = log_scores[index]
        row[16] = index / MAX_OPTIONS
        if option.kind == KEY_PICKUP and color in locks.doors:
            row[17] = 1.0
            row[18] = np.linalg.norm(locks.doors[color] - cell) / _LENGTH
        elif option.kind == DROP_KEY:
            row[17] = float(locks.held in locks.doors)
        row[19 + KINDS.index(option.kind)] = 1.0
        for column, places in enumerate(landmarks):
            if places:
                gap = min(float(np.linalg.norm(place - cell)) for place in places)
                start = 19 + len(KINDS) + 2 * column
                row[start : start + 2] = 1.0, gap / _LENGTH
        i, j, k = np.clip((d + SIDE * BLOCK // 2) // (2 * BLOCK), 0, coarse - 1).astype(int)
        blocks[index] = (i * coarse + j) * coarse + k

    mask = np.zeros(MAX_OPTIONS, dtype=bool)
    mask[: len(options)] = True
    planes = _encode_map(state, locks)
    known = planes[0] < 255
    extent = []  # How far the known space reaches each way: the cube has an end.
    for axis in range(3):
        hits = np.flatnonzero(known.any(axis=tuple(a for a in range(3) if a != axis)))
        extent += [hits[0] / SIDE - 0.5, hits[-1] / SIDE - 0.5]
    volume = float((state.occ != CellState.UNKNOWN).sum()) * state.cell_size**3
    summary = np.array(
        [
            locks.held is not None, locks.held in locks.doors, bool(locks.goal),
            len(locks.doors) / 4, len(locks.fitting) / 4, len(locks.loose) / 4,
            len(locks.keyless) / 4,
            state.step_count / 8000.0, volume / 1000.0, agent.pitch_rad, c, s,
            len(options) / MAX_OPTIONS, len(state.unidentified) / 4.0,
            min(c.path_len for c in options) / _LENGTH, *extent,
        ],
        dtype=np.float32,
    )
    return {
        "map": planes, "options": rows, "blocks": blocks, "mask": mask, "summary": summary,
    }


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, outputs),
    )


class ExplorerNet(nn.Module):
    """Scores options from the map around each of them, and one another."""

    # Weight of the rules' log score at the start. High enough to follow them
    # closely, low enough that sampling still tries the runners-up.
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
            nn.Linear(32 + OPTION_FEATURES, 96), nn.ReLU(), nn.Linear(96, EMBEDDED),
            nn.LayerNorm(EMBEDDED),
        )
        context = LATENT + 2 * EMBEDDED + GLOBAL_FEATURES
        # What matters about an option depends on the situation, so the context
        # weights the features of each one instead of being appended to them.
        self.focus = nn.Linear(context, EMBEDDED)
        self.correct = _mlp(2 * EMBEDDED + OPTION_FEATURES, 128, 1)
        self.critic = _mlp(context + ORACLE_FEATURES, 128, 1)
        self.trust = nn.Parameter(torch.tensor(math.log(self.TRUST)))
        for head in (self.correct, self.critic):  # No correction before training.
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[Categorical, torch.Tensor]:
        """Choice among the options and, given "oracle", the steps left / 1000."""
        return self.judge(batch, *self.look(batch))

    def look(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Latents of the whole map and of each option."""
        volume = self.local(batch["map"].float() / 255.0)
        places = batch["blocks"][:, None].expand(-1, volume.shape[1], -1)
        around = volume.flatten(2).gather(2, places).transpose(1, 2)
        return self.whole(volume), self.embed(torch.cat([around, batch["options"]], dim=-1))

    def judge(
        self, batch: Dict[str, torch.Tensor], z: torch.Tensor, each: torch.Tensor
    ) -> Tuple[Categorical, torch.Tensor]:
        mask, rows = batch["mask"], batch["options"]
        weight = mask[..., None]
        mean = (each * weight).sum(1) / weight.sum(1).clamp(min=1)
        most = each.masked_fill(~weight, -1e9).amax(1)
        context = torch.cat([z, mean, most, batch["summary"]], dim=-1)

        # Only differences between options matter: compare each to their mean.
        contrast = each - mean[:, None]
        focused = contrast * self.focus(context)[:, None]
        correction = self.correct(torch.cat([contrast, focused, rows], dim=-1)).squeeze(-1)
        logits = self.trust.exp() * rows[..., _SCORE] + correction
        choice = Categorical(logits=logits.masked_fill(~mask, -1e9))
        if "oracle" not in batch:
            return choice, torch.zeros(len(mask))
        oracle = batch["oracle"]
        # Start from the shortest solution; the critic learns the detours.
        value = oracle[:, 0] + self.critic(torch.cat([context, oracle], dim=-1)).squeeze(-1)
        return choice, value


class Foresight(nn.Module):
    """Macro-step JEPA: predicts how the map's latent changes by the next decision.

    An auxiliary training loss that teaches the map encoder what an option
    reveals. The policy itself never uses it. Targets come from a slow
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
    """Leaves every choice to `decide`, and sees to it that they lead somewhere.

    A choice stands until the map has grown by NEWS cells, an object came or went, the
    agent has not come closer to it for PATIENCE steps, or it is no longer on offer. One
    that depends only on the present state can otherwise alternate between two options
    forever without reaching either.

    For the same reason an option that came to nothing waits until every other one on
    offer was tried as often, and putting a key down counts as trying it in vain. All
    start afresh once there is such news or a door opened.
    """

    NEWS = 3000  # 5 m^3. Asking more often gained nothing and triples the decisions.
    NOTHING = 200  # Fewer new cells than this mean that a choice came to nothing.
    PATIENCE = 200  # Longer than looking around at the target takes.

    def reset(self) -> None:
        super().reset()
        self._known = 0  # Cells, when `decide` was last asked.
        self._closest: Tuple[float, int] = (math.inf, 0)  # Path length, and at which step.
        self._situation: Tuple = ()
        self._active: Optional[Tuple[str, Tuple[float, ...]]] = None  # Kind and place.
        self._vain: List[Tuple[str, Tuple[float, ...]]] = []  # Choices that came to nothing.
        self._held: Optional[int] = None
        self._put_down: Counter = Counter()  # Keys, by color.
        self._progress: Tuple[int, Tuple[int, ...]] = (0, ())

    def select(
        self, map_state: MentalMapState, candidates: List[Candidate]
    ) -> Optional[Candidate]:
        known = int((map_state.occ != CellState.UNKNOWN).sum())
        self._follow_keys(map_state, known)
        choice = None
        if candidates:
            choice = self._standing(map_state, candidates, known)
            if choice is None:
                if (
                    self._active is not None and known - self._known < self.NOTHING
                    and self._situation == self._inventory_of(map_state)
                ):
                    self._vain.append(self._active)
                self._known = known
                self._closest = (math.inf, map_state.step_count)
                options = self._least_tried(map_state, candidates)
                choice = options[0] if len(options) == 1 else self.decide(map_state, options)
        self._situation = self._inventory_of(map_state)
        self._note(map_state, choice)
        return choice

    def decide(self, state: MentalMapState, options: List[Candidate]) -> Candidate:
        """Which of these options (at least two) to go for."""
        return self.advise(state, options) or options[0]

    def _note(self, state: MentalMapState, choice: Optional[Candidate]) -> None:
        super()._note(state, choice)
        self._active = choice and (choice.kind, state.grid_to_world(*choice.target_cell))

    @staticmethod
    def _inventory_of(state: MentalMapState) -> Tuple:
        """What is in hand and which objects are known, wherever they are."""
        objects = sorted((int(e.entity_type), e.color) for e in state.iter_entities())
        return state.agent.inventory, tuple(objects)

    def _follow_keys(self, state: MentalMapState, known: int) -> None:
        doors = tuple(sorted(d.color for d in state.iter_entities(EntityType.DOOR)))
        if doors != self._progress[1] or known - self._progress[0] >= self.NEWS:
            self._progress = known, doors
            self._put_down.clear()
            self._vain.clear()
        held = state.agent.inventory
        color = None if held is None else held[1]
        if color is None and self._held is not None:
            self._put_down[self._held] += 1
        self._held = color

    def _standing(
        self, state: MentalMapState, options: List[Candidate], known: int
    ) -> Optional[Candidate]:
        """The last choice, if nothing has happened since that could change it."""
        news = known - self._known >= self.NEWS or self._situation != self._inventory_of(state)
        if self._active is None or news:
            return None
        same = [
            (math.dist(state.grid_to_world(*c.target_cell), self._active[1]), i)
            for i, c in enumerate(options) if self._matches(state, c, self._active)
        ]
        if not same:
            return None
        choice = options[min(same)[1]]
        if choice.path_len < self._closest[0]:
            self._closest = choice.path_len, state.step_count
        # The only frontier left is offered again however often it was given up.
        late = state.step_count - self._closest[1] > self.PATIENCE
        return None if late else choice

    def _matches(
        self, state: MentalMapState, option: Candidate, past: Tuple[str, Tuple[float, ...]]
    ) -> bool:
        """Whether an option is an earlier choice again, allowing for map jitter."""
        kind, place = past
        # There is one place to put something down, and it follows the agent.
        reach = math.inf if kind == DROP_KEY else self.same_frontier_cells * state.cell_size
        return (
            option.kind == kind
            and math.dist(state.grid_to_world(*option.target_cell), place) <= reach
        )

    def _least_tried(self, state: MentalMapState, options: List[Candidate]) -> List[Candidate]:
        """The options that came to nothing the least often."""
        keys = [self._put_down[e.color] for e in state.iter_entities(EntityType.KEY)]

        def tries(option: Candidate) -> float:
            if option.kind == DROP_KEY:  # Worth as much as the key that it makes way for.
                return min(keys, default=math.inf)
            count = sum(self._matches(state, option, past) for past in self._vain)
            return count + (option.kind == KEY_PICKUP and self._put_down[option.entity.color])

        counts = [tries(c) for c in options]
        return [c for c, count in zip(options, counts) if count == min(counts)]


class LearnedExplorer(CommittedExplorer):
    """Every decision by one network."""

    def __init__(self, net: ExplorerNet, **heuristic: Any):
        super().__init__(**heuristic)
        self.net = net.eval()

    @classmethod
    def load(cls, path: Union[str, Path], **heuristic: Any) -> "LearnedExplorer":
        net = ExplorerNet()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["explorer"])
        return cls(net, **heuristic)

    @torch.no_grad()
    def decide(self, state: MentalMapState, options: List[Candidate]) -> Candidate:
        listed, scores = shortlist(self, state, options)
        choice, _ = self.net(as_batch(encode(self, state, listed, scores)))
        return listed[int(choice.logits[0].argmax())]
