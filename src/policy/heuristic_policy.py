"""Phase 1 baseline: strict priorities over reachable candidates."""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, List, Optional, Set, Tuple

from ..core.candidate import (
    CLEAR_BLOCKER,
    DOOR_OPEN_ACTION,
    DROP_KEY,
    FRONTIER,
    GOAL,
    KEY_PICKUP,
    TOGGLE,
    Candidate,
)
from ..core.mental_map import (
    MOVABLE_TYPES,
    Cell,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)


def _nearest(candidates: Iterable[Candidate]) -> Optional[Candidate]:
    return min(candidates, key=lambda c: (c.path_len, c.target_cell), default=None)


class HeuristicPolicy:
    def __init__(
        self,
        alpha: float = 0.5,
        epsilon: float = 1.0,
        stickiness: float = 0.15,
        same_frontier_cells: float = 2.0,
        max_moves_per_blocker: int = 3,
        turn_cost: float = 0.0,
    ):
        self.alpha = alpha
        self.epsilon = epsilon
        self.stickiness = stickiness
        self.same_frontier_cells = same_frontier_cells
        self.max_moves_per_blocker = max_moves_per_blocker
        self.turn_cost = turn_cost
        self.reset()

    def reset(self) -> None:
        self._active_frontier: Optional[Cell] = None
        self._moves: Counter = Counter()
        # Put down by deadlock recovery to free the hand for something else.
        self._set_aside: Optional[Tuple[EntityType, int]] = None

    def select(
        self, map_state: MentalMapState, candidates: List[Candidate]
    ) -> Optional[Candidate]:
        choice = self.advise(map_state, candidates)
        self._note(map_state, choice)
        return choice

    def _note(self, state: MentalMapState, choice: Optional[Candidate]) -> None:
        """Remember what was chosen."""
        self._active_frontier = (
            choice.target_cell if choice is not None and choice.kind == FRONTIER else None
        )
        if choice is not None and choice.kind in (CLEAR_BLOCKER, KEY_PICKUP):
            self._moves[self._identity(choice.entity)] += 1

    def utility(self, state: MentalMapState, frontier: Candidate) -> float:
        gain = frontier.frontier_size if frontier.unseen is None else frontier.unseen
        cost = frontier.path_len + self._turn_towards(state, frontier.target_cell)
        value = gain**self.alpha / (cost + self.epsilon)
        if self.is_active(frontier.target_cell):
            value *= 1.0 + self.stickiness
        return value

    def is_active(self, cell: Cell) -> bool:
        """Whether `cell` belongs to the frontier chosen last, allowing for map jitter."""
        return (
            self._active_frontier is not None
            and math.dist(cell, self._active_frontier) <= self.same_frontier_cells
        )

    def _turn_towards(self, state: MentalMapState, cell: Cell) -> float:
        """Path cells the agent could cover while turning to face `cell`."""
        agent = state.agent
        if not self.turn_cost or cell == agent.grid_pos:
            return 0.0
        dx, dy, *rest = (float(b - a) for a, b in zip(agent.grid_pos, cell))
        yaw = abs(math.remainder(math.atan2(dy, dx) - agent.yaw_rad, 2 * math.pi))
        pitch = abs(math.atan2(rest[0], math.hypot(dx, dy)) - agent.pitch_rad) if rest else 0.0
        return self.turn_cost * max(yaw, pitch)

    def explore(self, state: MentalMapState, frontiers: List[Candidate]) -> Optional[Candidate]:
        """Which of the frontiers (at least one) to head for."""
        return max(frontiers, key=lambda c: (self.utility(state, c), c.target_cell))

    def advise(self, state: MentalMapState, candidates: List[Candidate]) -> Optional[Candidate]:
        """What the rules would do."""
        by_kind = {kind: [c for c in candidates if c.kind == kind] for kind in
                   (GOAL, DOOR_OPEN_ACTION, KEY_PICKUP, FRONTIER, DROP_KEY, CLEAR_BLOCKER)}
        drop = _nearest(by_kind[DROP_KEY])

        # 1. Goal. A pickup objective within reach needs free hands first.
        if by_kind[GOAL]:
            return _nearest(by_kind[GOAL])
        if drop is not None and drop.entity is not None:
            return drop

        # 2. Doors that can be opened right now.
        if by_kind[DOOR_OPEN_ACTION]:
            return _nearest(by_kind[DOOR_OPEN_ACTION])

        # 3. Keys.
        carried = state.agent.inventory
        locked = {
            d.color for d in state.iter_entities(EntityType.DOOR) if d.state == DoorState.LOCKED
        }
        if carried is None:
            # Clear an obstructed locked door before fetching its key: moving
            # the obstruction needs the same single hand the key would occupy.
            # A key can itself be what stands in front of a shut door.
            keys = by_kind[KEY_PICKUP]
            needed = {c.entity.color for c in keys} & locked
            obstruction = self._door_blocker(
                state, by_kind[CLEAR_BLOCKER], needed
            ) or self._door_blocker(state, keys, None)
            if obstruction is not None:
                return obstruction
            others = [c for c in keys if self._identity(c.entity) != self._set_aside]
            if self._set_aside is not None and others:
                self._set_aside = None
                return _nearest(others)
            if keys:
                return _nearest([c for c in keys if c.entity.color in locked] or keys)
        elif carried[0] != EntityType.KEY:
            if drop is not None:
                return drop
        elif carried[1] not in locked and drop is not None:
            wanted = [k for k in state.iter_entities(EntityType.KEY) if k.color in locked]
            if wanted:
                return drop

        # 4. Explore.
        if by_kind[FRONTIER]:
            return self.explore(state, by_kind[FRONTIER])

        # 5. Deadlock recovery.
        return self._recover(state, by_kind[CLEAR_BLOCKER], drop)

    def _recover(
        self,
        state: MentalMapState,
        blockers: List[Candidate],
        drop: Optional[Candidate],
    ) -> Optional[Candidate]:
        blockers = [
            c for c in blockers
            if self._moves[self._identity(c.entity)] < self.max_moves_per_blocker
        ]
        boxes = [c for c in blockers if c.interaction_mode == TOGGLE]
        if boxes:
            return _nearest(boxes)
        obstruction = self._door_blocker(state, blockers, None)
        if obstruction is not None:
            return obstruction
        if blockers:
            return _nearest(blockers)
        # Everything left to move needs a free hand.
        has_movable = any(
            self._moves[self._identity(e)] < self.max_moves_per_blocker
            for e in state.iter_entities(*MOVABLE_TYPES)
        )
        if drop is None or not has_movable:
            return None
        self._set_aside = state.agent.inventory
        return drop

    def _door_blocker(
        self,
        state: MentalMapState,
        blockers: List[Candidate],
        colors: Optional[Set[int]],
    ) -> Optional[Candidate]:
        """Nearest blocker touching a shut door (of one of `colors`, if given)."""
        doors = [
            d.grid_pos
            for d in state.iter_entities(EntityType.DOOR)
            if d.state != DoorState.OPEN and (colors is None or d.color in colors)
        ]
        return _nearest(
            c
            for c in blockers
            if self._moves[self._identity(c.entity)] < self.max_moves_per_blocker
            and any(
                sum(abs(a - b) for a, b in zip(c.target_cell, door)) == 1 for door in doors
            )
        )

    @staticmethod
    def _identity(entity: SemanticEntity):
        return entity.entity_type, entity.color
