"""The guard that keeps flying agents from going in circles, whoever decides.

`CommittedExplorer` itself decides by the rules of `HeuristicPolicy`; the network
in `explorer.py` replaces that part and nothing else.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import List, Optional, Tuple

from ..core.candidate import DROP_KEY, KEY_PICKUP, Candidate
from ..core.mental_map import CellState, EntityType, MentalMapState
from .heuristic_policy import HeuristicPolicy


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
