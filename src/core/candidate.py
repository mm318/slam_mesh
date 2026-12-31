"""Turns a MentalMapState into the reachable options a DecisionPolicy ranks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple

import numpy as np

from ..nav.astar import DIMENSIONS, DistanceField, Path, flood_fill
from ..nav.config import NavConfig
from ..nav.frontiers import Frontier, FrontierBlacklist, detect_frontiers, unseen_volume
from ..nav.inflation import ball, inflate_obstacles, soft_cost_map, squared_clearance
from .mental_map import (
    MOVABLE_TYPES,
    Cell,
    CellState,
    DoorState,
    EntityType,
    MentalMapState,
    SemanticEntity,
    shifted,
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
    unseen: Optional[float] = None  # Unknown cells in view from a frontier, if estimated.


@dataclass
class Plan:
    """One replan's geometry, kept so only the winning path is reconstructed.

    Grids and `stands` cover the part of the map that starts at `offset`;
    candidates, frontiers, and paths use the map's own cells.
    """

    occ: np.ndarray  # Map occupancy plus cells held by movable objects.
    inflated: np.ndarray
    field: DistanceField
    frontiers: List[Frontier]
    offset: Cell
    candidates: List[Candidate] = field(default_factory=list)
    # Where to stand for each candidate, by index.
    stands: List[Cell] = field(default_factory=list)

    def path_to(self, candidate: Candidate) -> Path:
        """Path to the candidate; interactions end with the cell to face."""
        index = next(i for i, c in enumerate(self.candidates) if c is candidate)
        path = [shifted(c, self.offset) for c in self.field.path_to(self.stands[index])]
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
        held = ball(radius, occ.ndim) + entity.grid_pos
        held = tuple(held[((held >= 0) & (held < occ.shape)).all(axis=1)].T)
        occ[held] = np.where(occ[held] == CellState.FREE, CellState.OBSTACLE, occ[held])
    return occ


def is_choke_point(occ: np.ndarray, cell: Cell) -> bool:
    """True if blocking `cell` of a 2D map could disconnect the space around it.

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
        self.opened_doors: List[Tuple[float, ...]] = []
        self.ndim = DIMENSIONS[config.connectivity]
        offsets = ball(config.interaction_max_cells, self.ndim)
        distance = np.linalg.norm(offsets, axis=1)
        aimable = distance >= config.interaction_min_cells
        if self.ndim == 3:
            steepest = math.sin(math.radians(config.interaction_max_elevation_deg))
            aimable &= np.abs(offsets[:, 2]) <= steepest * distance + 1e-9
        self._stand_offsets = offsets[aimable]

    def reset(self) -> None:
        self.blacklist.clear()
        self.opened_doors.clear()

    def generate(self, state: MentalMapState) -> Plan:
        assert state.agent is not None, "the adapter must report a pose before planning"
        self.blacklist.prune(state.step_count)
        offset = (0,) * state.ndim
        if state.ndim == 3:
            state, offset = state.cropped()
        plan = self._plan(state, offset)

        # Everything below works in cropped cells; callers use the map's own.
        if any(offset):
            for candidate in plan.candidates:
                candidate.target_cell = shifted(candidate.target_cell, offset)
            for entity in state.entities.values():
                entity.grid_pos = shifted(entity.grid_pos, offset)
            plan.frontiers = [
                Frontier(shifted(f.target, offset), f.cells + offset, shifted(f.centroid, offset))
                for f in plan.frontiers
            ]
        return plan

    def _plan(self, state: MentalMapState, offset: Cell) -> Plan:
        cfg = self.config
        start = state.agent.grid_pos
        occ = occupied_by_entities(state, cfg.entity_radius)
        passable = inflated = occ
        soft = None
        if cfg.inflate_radius > 0:
            clearance = squared_clearance(occ, max(cfg.inflate_radius, cfg.soft_radius))
            inflated = inflate_obstacles(occ, cfg.inflate_radius, start, clearance)
            passable = inflate_obstacles(occ, cfg.min_passable_radius, start, clearance)
            soft = soft_cost_map(
                occ, inflated, cfg.soft_radius, cfg.soft_weight, cfg.band_penalty, clearance
            )
        reach = flood_fill(passable, start, cfg.connectivity, soft)

        frontiers = detect_frontiers(
            inflated, state.occ, cfg.min_frontier_size, cfg.frontier_reach
        )
        plan = Plan(occ, inflated, reach, frontiers, offset)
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
        if stand is None or self._blacklisted(state, plan, target):
            return
        steps = round(float(plan.field.cost[stand])) + (mode != NAVIGATE)
        cfg = self.config
        unseen = None
        if frontier_size and cfg.view_range_cells:
            unseen = unseen_volume(
                state.occ, stand, cfg.view_range_cells, cfg.unseen_depth_cells
            )
        plan.candidates.append(
            Candidate(kind, target, steps, mode, entity, frontier_size, unseen)
        )
        plan.stands.append(stand)

    def _blacklisted(self, state: MentalMapState, plan: Plan, cell: Cell) -> bool:
        return self.blacklist.contains(shifted(cell, plan.offset), state.step_count)

    def _stand_near(self, plan: Plan, target: Cell) -> Optional[Cell]:
        """Cheapest reachable cell to interact from, with a clear line to target."""
        cells = self._stand_offsets + target
        cells = cells[((cells >= 0) & (cells < plan.occ.shape)).all(axis=1)]
        cost = plan.field.cost[tuple(cells.T)]
        for index in np.argsort(cost, kind="stable"):
            if not np.isfinite(cost[index]):
                return None
            cell = tuple(int(c) for c in cells[index])
            if self.config.interaction_max_cells <= 1 or _clear_line(plan.occ, cell, target):
                return cell
        return None

    def _closest_to(self, plan: Plan, target: Cell) -> Optional[Cell]:
        """Reachable cell nearest to a solid goal that has a clear line to it.

        Arriving is the whole task, and the known position is only the side seen
        so far, so keeping an interaction distance could stop short.
        """
        reach = math.floor(self.config.interaction_max_cells)
        low = [max(c - reach, 0) for c in target]
        window = plan.field.cost[tuple(slice(a, c + reach + 1) for a, c in zip(low, target))]
        cells = np.argwhere(np.isfinite(window)) + low
        distance = np.linalg.norm(cells - target, axis=1)
        cost = plan.field.cost[tuple(cells.T)]
        for index in np.lexsort((cost, distance)):
            cell = tuple(int(c) for c in cells[index])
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
            for position in self.opened_doors:
                cell = state.world_to_grid(*position)
                if state.in_bounds(cell) and not self._passable(plan, cell):
                    self._add_second_look(state, plan, cell)

        if not exploring():
            # Space can be fully mapped by views that only clipped an object.
            for position in state.unidentified:
                cell = state.world_to_grid(*position)
                if state.in_bounds(cell):
                    self._add_second_look(state, plan, cell)

        if not exploring() and cfg.inflate_radius > cfg.min_passable_radius:
            # A doorway glimpsed at an angle may be all that is left to explore,
            # too tight for comfort or too short to stand out from noise.
            narrow = detect_frontiers(
                passable, state.occ, max(1, cfg.min_frontier_size // 3), cfg.frontier_reach
            )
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

    def _passable(self, plan: Plan, doorway: Cell) -> bool:
        """Whether a way leads through a doorway with its center about here.

        In a tight one the center itself may be too close to the frame. If something
        filled the doorway, no cell within the body's radius could be reached.
        """
        cells = ball(self.config.min_passable_radius, len(doorway)) + doorway
        cells = cells[((cells >= 0) & (cells < plan.occ.shape)).all(axis=1)]
        return bool(np.isfinite(plan.field.cost[tuple(cells.T)]).any())

    def _add_second_look(self, state: MentalMapState, plan: Plan, cell: Cell) -> None:
        """Offer to look at a known cell again; size 0 tells it from a frontier."""
        stand = self._stand_near(plan, cell) or self._closest_to(plan, cell)
        self._add(state, plan, FRONTIER, NAVIGATE, cell, stand)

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
                target = min(reachable, key=lambda c: math.dist(c, frontier.centroid))
                target = tuple(int(c) for c in target)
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
        # Straight moves are precise enough here and far cheaper in 3D.
        connectivity = 6 if state.ndim == 3 else self.config.connectivity
        return flood_fill(np.zeros_like(plan.occ), state.agent.grid_pos, connectivity, price)

    def _add_drop(self, state: MentalMapState, plan: Plan) -> None:
        """Offer the cheapest safe place to put down the carried object.

        `entity` names the reachable objective that dropping would unlock.
        """
        places = self._open_places if self.config.drop_radius else self._places_off_the_way
        for stand, cell in places(state, plan):
            if cell == state.agent.grid_pos or self._blacklisted(state, plan, cell):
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

    def _places_off_the_way(
        self, state: MentalMapState, plan: Plan
    ) -> Iterator[Tuple[Cell, Cell]]:
        """Where to stand and the cell next to it to fill, cheapest first."""
        doors = [d.grid_pos for d in state.iter_entities(EntityType.DOOR)]
        level = (0,) * (state.ndim - 2)  # Objects are put down straight ahead.
        stands = np.argwhere(np.isfinite(plan.field.cost))
        for index in np.argsort(plan.field.cost[tuple(stands.T)], kind="stable"):
            stand = tuple(int(c) for c in stands[index])
            for dx, dy in _CARDINALS:
                cell = shifted(stand, (dx, dy, *level))
                if self._can_drop(state, plan.occ, cell, doors):
                    yield stand, cell

    @staticmethod
    def _can_drop(state: MentalMapState, occ: np.ndarray, cell: Cell, doors: List[Cell]) -> bool:
        inside = all(0 <= c < size for c, size in zip(cell, occ.shape))
        if not inside or cell in state.entities:
            return False
        if any(sum(abs(c - d) for c, d in zip(cell, door)) <= 1 for door in doors):
            return False
        return occ[cell] == CellState.FREE and not is_choke_point(occ, cell)

    def _open_places(self, state: MentalMapState, plan: Plan) -> Iterator[Tuple[Cell, Cell]]:
        """The same for an object of many cells: places with `drop_radius` cells of free
        space around them, or the most there is.
        """
        cfg = self.config
        reach = round(cfg.interaction_max_cells)
        solid = np.where(plan.occ == CellState.FREE, CellState.FREE, CellState.OBSTACLE)
        for door in state.iter_entities(EntityType.DOOR):
            solid[door.grid_pos] = CellState.OBSTACLE
        room = squared_clearance(solid, cfg.drop_radius)
        # The way there from the stand has to be free as well.
        cells = np.argwhere(room > (reach - cfg.min_passable_radius) ** 2)

        level = (0,) * (state.ndim - 2)
        ahead = np.array([(reach * dx, reach * dy, *level) for dx, dy in _CARDINALS])
        stands = (cells[:, None] - ahead).reshape(-1, state.ndim)
        cells = np.repeat(cells, len(ahead), axis=0)
        inside = ((stands >= 0) & (stands < solid.shape)).all(axis=1)
        inside[inside] = np.isfinite(plan.field.cost[tuple(stands[inside].T)])
        cells, stands = cells[inside], stands[inside]
        if not len(cells):
            return
        space = room[tuple(cells.T)]
        best = space == space.max()
        cells, stands = cells[best], stands[best]
        for index in np.argsort(plan.field.cost[tuple(stands.T)], kind="stable"):
            yield tuple(int(c) for c in stands[index]), tuple(int(c) for c in cells[index])


def line_cells(a: Cell, b: Cell) -> List[Cell]:
    """Grid cells sampled along the segment from `a` to `b`, inclusive."""
    count = max(abs(q - p) for p, q in zip(a, b)) * 2
    if count == 0:
        return [a]
    return [
        tuple(round(p + (q - p) * i / count) for p, q in zip(a, b)) for i in range(count + 1)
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
