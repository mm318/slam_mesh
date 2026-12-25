"""Turns a MentalMapState into the reachable options a DecisionPolicy ranks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

import numpy as np

from ..nav.astar import DistanceField, Path, flood_fill
from ..nav.config import NavConfig
from ..nav.frontiers import Frontier, FrontierBlacklist, detect_frontiers
from ..nav.inflation import inflate_obstacles, soft_cost_map
from .mental_map import (
    MOVABLE_TYPES,
    Cell,
    CellState,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
)

GOAL = "GOAL"
DOOR_OPEN_ACTION = "DOOR_OPEN_ACTION"
KEY_PICKUP = "KEY_PICKUP"
FRONTIER = "FRONTIER"
DROP_KEY = "DROP_KEY"  # Puts down whatever is carried, key or not.
CLEAR_BLOCKER = "CLEAR_BLOCKER"  # Opens a box or picks up a ball.
CANDIDATE_KINDS = (GOAL, DOOR_OPEN_ACTION, KEY_PICKUP, FRONTIER, DROP_KEY, CLEAR_BLOCKER)

NAVIGATE = "NAVIGATE"
PICKUP = "PICKUP"
TOGGLE = "TOGGLE"
DROP = "DROP"

_CARDINALS = ((1, 0), (0, 1), (-1, 0), (0, -1))
# The 8-neighborhood in circular order, for the local connectivity test.
_RING = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


@dataclass
class Candidate:
    kind: str
    target_cell: Cell
    path_len: int
    interaction_mode: str
    entity: Optional[SemanticEntity] = None
    frontier_size: int = 0


@dataclass
class Plan:
    """One replan's geometry, kept so only the winning path is reconstructed."""

    occ: np.ndarray  # Map occupancy plus cells held by movable objects.
    inflated: np.ndarray
    field: DistanceField
    frontiers: List[Frontier]
    candidates: List[Candidate] = field(default_factory=list)
    # Where to stand for each candidate, by index.
    stands: List[Cell] = field(default_factory=list)

    def path_to(self, candidate: Candidate) -> Path:
        """Path to the candidate; interactions end with the cell to face."""
        index = next(i for i, c in enumerate(self.candidates) if c is candidate)
        path = self.field.path_to(self.stands[index])
        if candidate.interaction_mode != NAVIGATE:
            path.append(candidate.target_cell)
        return path


def occupied_by_entities(state: MentalMapState, radius: int = 0) -> np.ndarray:
    """Occupancy in which keys, balls, and boxes block the space they hold.

    `state.occ` reports a key's cell as FREE (it is not structure), but neither
    simulator lets the agent walk through one.
    """
    occ = state.occ.copy()
    for entity in state.iter_entities(*MOVABLE_TYPES):
        x, y = entity.grid_pos
        for nx in range(max(x - radius, 0), min(x + radius + 1, occ.shape[0])):
            for ny in range(max(y - radius, 0), min(y + radius + 1, occ.shape[1])):
                inside = (nx - x) ** 2 + (ny - y) ** 2 <= radius * radius
                if inside and occ[nx, ny] == CellState.FREE:
                    occ[nx, ny] = CellState.OBSTACLE
    return occ


def is_choke_point(occ: np.ndarray, cell: Cell) -> bool:
    """True if blocking `cell` could disconnect the free space around it.

    Covers cells between two opposite walls (corridors, doorways) and any cell
    whose free neighbors are only joined through it. Unknown counts as blocked.
    """

    def free(dx: int, dy: int) -> bool:
        x, y = cell[0] + dx, cell[1] + dy
        inside = 0 <= x < occ.shape[0] and 0 <= y < occ.shape[1]
        return inside and occ[x, y] == CellState.FREE

    east, south, west, north = (free(dx, dy) for dx, dy in _CARDINALS)
    if (not east and not west) or (not north and not south):
        return True

    # A diagonal only links its cardinals; alone it is not a 4-connected exit.
    ring = [free(dx, dy) for dx, dy in _RING]
    for i in range(1, 8, 2):
        ring[i] = ring[i] and ring[i - 1] and ring[(i + 1) % 8]
    exits = sum(ring[i] and not ring[i - 1] for i in range(8))
    return exits > 1


class CandidateGenerator:
    def __init__(self, config: NavConfig, blacklist: Optional[FrontierBlacklist] = None):
        self.config = config
        self.blacklist = blacklist or FrontierBlacklist(
            config.blacklist_radius, config.blacklist_ttl
        )
        # World positions of doors this agent has opened.
        self.opened_doors: List[Tuple[float, float]] = []
        reach = math.floor(config.interaction_max_cells)
        self._stand_offsets = [
            (dx, dy)
            for dx in range(-reach, reach + 1)
            for dy in range(-reach, reach + 1)
            if config.interaction_min_cells <= math.hypot(dx, dy) <= config.interaction_max_cells
        ]

    def reset(self) -> None:
        self.blacklist.clear()
        self.opened_doors.clear()

    def generate(self, state: MentalMapState) -> Plan:
        assert state.agent is not None, "the adapter must report a pose before planning"
        cfg = self.config
        start = state.agent.grid_pos
        occ = occupied_by_entities(state, cfg.entity_radius)
        inflated = inflate_obstacles(occ, cfg.inflate_radius, start)

        passable, soft = inflated, None
        if cfg.inflate_radius > 0:
            passable = inflate_obstacles(occ, cfg.min_passable_radius, start)
            soft = soft_cost_map(
                occ, inflated, cfg.soft_radius, cfg.soft_weight, cfg.band_penalty
            )
        reach = flood_fill(passable, start, cfg.connectivity, soft)

        self.blacklist.prune(state.step_count)
        frontiers = detect_frontiers(inflated, state.occ, cfg.min_frontier_size)
        plan = Plan(occ=occ, inflated=inflated, field=reach, frontiers=frontiers)
        self._add_entities(state, plan)
        self._add_frontiers(state, plan, passable)
        if state.agent.inventory is not None:
            self._add_drop(state, plan)
        return plan

    def _add(
        self,
        state: MentalMapState,
        plan: Plan,
        kind: str,
        mode: str,
        target: Cell,
        stand: Optional[Cell],
        entity: Optional[SemanticEntity] = None,
        frontier_size: int = 0,
    ) -> None:
        if stand is None or self.blacklist.contains(target, state.step_count):
            return
        steps = round(float(plan.field.cost[stand])) + (mode != NAVIGATE)
        plan.candidates.append(Candidate(kind, target, steps, mode, entity, frontier_size))
        plan.stands.append(stand)

    def _stand_near(self, plan: Plan, target: Cell) -> Optional[Cell]:
        """Cheapest reachable cell to interact from, with a clear line to target."""
        cost = plan.field.cost
        best, best_cost = None, math.inf
        for dx, dy in self._stand_offsets:
            cell = (target[0] + dx, target[1] + dy)
            if not plan.field.reachable(cell) or cost[cell] >= best_cost:
                continue
            if self.config.interaction_max_cells > 1 and not _clear_line(plan.occ, cell, target):
                continue
            best, best_cost = cell, cost[cell]
        return best

    def _closest_to(self, plan: Plan, target: Cell) -> Optional[Cell]:
        """Reachable cell nearest to a solid goal that has a clear line to it.

        Arriving is the whole task, and the known position is only the side seen
        so far, so keeping an interaction distance could stop short.
        """
        reach = math.floor(self.config.interaction_max_cells)
        x0, y0 = max(target[0] - reach, 0), max(target[1] - reach, 0)
        window = plan.field.cost[x0 : target[0] + reach + 1, y0 : target[1] + reach + 1]
        cells = np.argwhere(np.isfinite(window)) + (x0, y0)
        distance = np.hypot(*(cells - target).T)
        cost = plan.field.cost[tuple(cells.T)]
        for index in np.lexsort((cost, distance)):
            cell = (int(cells[index][0]), int(cells[index][1]))
            if distance[index] <= reach and _clear_line(plan.occ, cell, target):
                return cell
        return None

    def _add_entities(self, state: MentalMapState, plan: Plan) -> None:
        inventory = state.agent.inventory
        for entity in state.iter_entities():
            kind = entity.entity_type
            cell = entity.grid_pos

            if state.objective == (kind, entity.color):
                # Offered only with free hands; _add_drop handles the other case.
                if inventory is None:
                    stand = self._stand_near(plan, cell)
                    self._add(state, plan, GOAL, PICKUP, cell, stand, entity)
            elif kind == EntityType.GOAL:
                if state.objective is None:
                    stand = cell if plan.field.reachable(cell) else self._closest_to(plan, cell)
                    self._add(state, plan, GOAL, NAVIGATE, cell, stand, entity)
            elif kind == EntityType.DOOR:
                has_key = inventory == (EntityType.KEY, entity.color)
                if entity.state == DoorState.CLOSED or (
                    entity.state == DoorState.LOCKED and has_key
                ):
                    stand = self._stand_near(plan, cell)
                    self._add(state, plan, DOOR_OPEN_ACTION, TOGGLE, cell, stand, entity)
            elif kind == EntityType.KEY and inventory is None:
                self._add(
                    state, plan, KEY_PICKUP, PICKUP, cell, self._stand_near(plan, cell), entity
                )
            elif kind == EntityType.BOX or (kind == EntityType.BALL and inventory is None):
                mode = TOGGLE if kind == EntityType.BOX else PICKUP
                stand = self._stand_near(plan, cell)
                self._add(state, plan, CLEAR_BLOCKER, mode, cell, stand, entity)

    def _add_frontiers(self, state: MentalMapState, plan: Plan, passable: np.ndarray) -> None:
        sealed = self._add_reachable_frontiers(state, plan, plan.frontiers)
        cfg = self.config

        def exploring() -> bool:
            return any(c.kind == FRONTIER for c in plan.candidates)

        if not exploring() and cfg.approach_unreachable:
            # A door that was opened yet cannot be passed is a mapping artifact,
            # and with its room never seen nothing else on the map points there.
            # Size 0 marks a second look rather than a frontier.
            for position in self.opened_doors:
                cell = state.world_to_grid(*position)
                if not plan.field.reachable(cell):
                    stand = self._stand_near(plan, cell)
                    self._add(state, plan, FRONTIER, NAVIGATE, cell, stand)

        if not exploring() and cfg.inflate_radius > cfg.min_passable_radius:
            # A doorway glimpsed at an angle may be all that is left to explore,
            # too tight for comfort or too short to stand out from noise.
            narrow = detect_frontiers(passable, state.occ, max(1, cfg.min_frontier_size // 3))
            self._add_reachable_frontiers(state, plan, narrow)
            plan.frontiers.extend(narrow)

        if not exploring() and cfg.approach_unreachable and sealed:
            through = self._route_through_barriers(state, plan)
            for frontier in sealed:
                stand = state.agent.grid_pos
                for cell in through.path_to(frontier.target):
                    if not plan.field.reachable(cell):
                        break
                    stand = cell
                self._add(
                    state, plan, FRONTIER, NAVIGATE, frontier.target, stand,
                    frontier_size=frontier.size,
                )

    def _add_reachable_frontiers(
        self, state: MentalMapState, plan: Plan, frontiers: List[Frontier]
    ) -> List[Frontier]:
        """Offer each frontier with a reachable cell; return the others."""
        sealed: List[Frontier] = []
        for frontier in frontiers:
            target = frontier.target
            if not plan.field.reachable(target):
                reachable = [c for c in map(tuple, frontier.cells) if plan.field.reachable(c)]
                if not reachable:
                    sealed.append(frontier)
                    continue
                cx, cy = frontier.centroid
                target = min(reachable, key=lambda c: (c[0] - cx) ** 2 + (c[1] - cy) ** 2)
                target = (int(target[0]), int(target[1]))
            self._add(
                state, plan, FRONTIER, NAVIGATE, target, target, frontier_size=frontier.size
            )
        return sealed

    def _route_through_barriers(self, state: MentalMapState, plan: Plan) -> DistanceField:
        """Distances as if structure could be crossed at a price per cell.

        The cheapest route leaves the reachable area at the thinnest barrier:
        leftovers in a doorway rather than the wall next to it.
        """
        price = np.zeros(plan.occ.shape, np.float32)
        price[plan.inflated != CellState.FREE] = 2.0
        price[plan.occ == CellState.UNKNOWN] = 10.0
        price[(plan.occ == CellState.OBSTACLE) | (plan.occ == CellState.CLOSED_DOOR)] = 50.0
        return flood_fill(
            np.zeros_like(plan.occ), state.agent.grid_pos, self.config.connectivity, price
        )

    def _add_drop(self, state: MentalMapState, plan: Plan) -> None:
        """Offer the cheapest safe place to put down the carried object.

        `entity` names the reachable objective that dropping would unlock.
        """
        doors = [d.grid_pos for d in state.iter_entities(EntityType.DOOR)]
        cost = plan.field.cost
        xs, ys = np.nonzero(np.isfinite(cost))
        order = np.argsort(cost[xs, ys], kind="stable")
        offsets: Iterable[Tuple[int, int]] = _CARDINALS
        if self.config.drop_radius:
            reach = round(self.config.interaction_max_cells)
            offsets = [(reach * dx, reach * dy) for dx, dy in _CARDINALS]

        for index in order:
            stand = (int(xs[index]), int(ys[index]))
            for dx, dy in offsets:
                cell = (stand[0] + dx, stand[1] + dy)
                if cell == state.agent.grid_pos or not self._can_drop(state, plan.occ, cell, doors):
                    continue
                if self.blacklist.contains(cell, state.step_count):
                    continue
                unlocked = next(
                    (
                        e
                        for e in state.iter_entities()
                        if state.objective == (e.entity_type, e.color)
                        and self._stand_near(plan, e.grid_pos) is not None
                    ),
                    None,
                )
                self._add(state, plan, DROP_KEY, DROP, cell, stand, unlocked)
                return

    def _can_drop(
        self, state: MentalMapState, occ: np.ndarray, cell: Cell, doors: List[Cell]
    ) -> bool:
        radius = self.config.drop_radius
        x, y = cell
        if not (
            radius <= x < occ.shape[0] - radius and radius <= y < occ.shape[1] - radius
        ) or cell in state.entities:
            return False
        if any(abs(x - dx) + abs(y - dy) <= 1 + 2 * radius for dx, dy in doors):
            return False
        if radius:
            around = occ[x - radius : x + radius + 1, y - radius : y + radius + 1]
            return bool((around == CellState.FREE).all())
        return occ[cell] == CellState.FREE and not is_choke_point(occ, cell)


def line_cells(a: Cell, b: Cell) -> List[Cell]:
    """Grid cells sampled along the segment from `a` to `b`, inclusive."""
    count = max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2
    if count == 0:
        return [a]
    return [
        (round(a[0] + (b[0] - a[0]) * i / count), round(a[1] + (b[1] - a[1]) * i / count))
        for i in range(count + 1)
    ]


def _clear_line(occ: np.ndarray, stand: Cell, target: Cell) -> bool:
    """No structure between stand and target, ignoring the target's own body."""
    cells = line_cells(stand, target)
    blocked = [occ[c] in (CellState.OBSTACLE, CellState.UNKNOWN) for c in cells]
    # The target itself may be solid (door, box): allow one contiguous blocked
    # run, but only if it reaches the target cell.
    first = next((i for i, b in enumerate(blocked) if b), len(cells))
    reach = max(2, len(cells) // 2)
    return first >= len(cells) - reach
