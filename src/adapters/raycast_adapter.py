"""CubeWorld mapped by casting rays at its true walls: a fast stand-in for training.

Rendering and TSDF fusion take most of a simulated step. This adapter replaces
only those two. Layouts, flight, the first look around, object confirmation, and
everything downstream of the map are those of `MiniWorldSLAMAdapter`, and just as
there, a cell becomes known only once enough rays have crossed it.

Use it to train. Measure results on the TSDF pipeline.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import numpy as np
from numba import njit

from ..core.mental_map import CellState, EntityType
from ..envs.cube_world import ColoredKey, middle
from ..nav.astar import flood_fill
from ..nav.inflation import inflate_obstacles
from .miniworld_slam_adapter import MiniWorldSLAMAdapter, _Frame
from .semantics import COLOR_INDEX, GREEN, Detection

_FREE, _OBSTACLE = int(CellState.FREE), int(CellState.OBSTACLE)


@njit(cache=True)
def _nearest_hit(eye, ray, low, high, centers, turns, halves):
    """Multiple of `ray` at which it first meets a wall quad or an upright box."""
    best = np.inf
    for q in range(len(low)):
        # Quads are flat along exactly one axis.
        axis = 0
        while axis < 2 and low[q, axis] != high[q, axis]:
            axis += 1
        if ray[axis] == 0.0:
            continue
        t = (low[q, axis] - eye[axis]) / ray[axis]
        if not 1e-6 < t < best:
            continue
        inside = True
        for other in range(3):
            if other != axis:
                p = eye[other] + t * ray[other]
                inside = inside and low[q, other] <= p <= high[q, other]
        if inside:
            best = t
    for b in range(len(centers)):
        c, s = np.cos(turns[b]), np.sin(turns[b])
        ex, ey, ez = eye[0] - centers[b, 0], eye[1] - centers[b, 1], eye[2] - centers[b, 2]
        start = (c * ex - s * ez, ey, s * ex + c * ez)
        along = (c * ray[0] - s * ray[2], ray[1], s * ray[0] + c * ray[2])
        enter, leave = 0.0, np.inf
        for axis in range(3):
            if along[axis] == 0.0:
                if abs(start[axis]) > halves[b, axis]:
                    leave = -1.0
                continue
            a = (-halves[b, axis] - start[axis]) / along[axis]
            z = (halves[b, axis] - start[axis]) / along[axis]
            enter, leave = max(enter, min(a, z)), min(leave, max(a, z))
        if 1e-6 < enter <= leave:
            best = min(best, enter)
    return best


@njit(cache=True)
def _see(
    occ, solid, crossings, needed, eye, rays, eye_cell, ray_cells, near, far, carve, boxes, quads
):
    """Cast every ray and label the cells that enough rays have crossed by now.

    Rays have unit depth along the camera axis, so hits are z-depths. As with
    depth images, rays that end beyond `far` only clear the way up to `carve`.
    """
    low, high = quads
    centers, turns, halves = boxes
    for i in range(len(rays)):
        depth = _nearest_hit(eye, rays[i], low, high, centers, turns, halves)
        if depth < near:
            continue
        step = ray_cells[i]
        length = np.sqrt((step**2).sum())
        # A little past the hit, into the cell that holds the surface.
        reach = depth * length + 0.3 if depth <= far else carve * length
        count = int(reach * 2) + 1
        previous = (-1, -1, -1)
        for k in range(count):
            t = k / (2 * length)
            x = int(np.floor(eye_cell[0] + t * step[0] + 0.5))
            y = int(np.floor(eye_cell[1] + t * step[1] + 0.5))
            z = int(np.floor(eye_cell[2] + t * step[2] + 0.5))
            if (x, y, z) == previous:
                continue
            previous = (x, y, z)
            if not (0 <= x < occ.shape[0] and 0 <= y < occ.shape[1] and 0 <= z < occ.shape[2]):
                break
            if crossings[x, y, z] < needed:
                crossings[x, y, z] += 1
                if crossings[x, y, z] == needed:
                    occ[x, y, z] = _OBSTACLE if solid[x, y, z] else _FREE


@njit(cache=True)
def _mark_surfaces(
    votes, centers, turns, halves, to_world, shift, cell, origin, voxels, band
):
    """Vote for the voxels within `band` of the surface of upright boxes."""
    offsets = np.zeros(voxels.shape)  # Of a cell's voxels, in simulator axes.
    for v in range(len(voxels)):
        for i in range(3):
            for j in range(3):  # Written out because numba's `@` needs SciPy.
                offsets[v, i] += to_world[i, j] * voxels[v, j]
    near = band + cell
    for b in range(len(centers)):
        c, s = np.cos(turns[b]), np.sin(turns[b])
        half = halves[b]
        lo, hi = np.zeros(3, np.int64), np.zeros(3, np.int64)
        for i in range(3):
            middle = extent = 0.0
            for j in range(3):
                middle += to_world[j, i] * (centers[b, j] - shift[j])
                # Boxes turn about the simulator's y axis only.
                side = half[1] if j == 1 else abs(c) * half[j] + abs(s) * half[2 - j]
                extent += abs(to_world[j, i]) * side
            lo[i] = max(int(np.floor((middle - extent - near - origin[i]) / cell)), 0)
            hi[i] = min(
                int(np.ceil((middle + extent + near - origin[i]) / cell)) + 1, votes.shape[i]
            )
        for x in range(lo[0], hi[0]):
            for y in range(lo[1], hi[1]):
                for z in range(lo[2], hi[2]):
                    px, py, pz = x * cell + origin[0], y * cell + origin[1], z * cell + origin[2]
                    dx, dy, dz = (
                        to_world[0, 0] * px + to_world[0, 1] * py + to_world[0, 2] * pz
                        + shift[0] - centers[b, 0],
                        to_world[1, 0] * px + to_world[1, 1] * py + to_world[1, 2] * pz
                        + shift[1] - centers[b, 1],
                        to_world[2, 0] * px + to_world[2, 1] * py + to_world[2, 2] * pz
                        + shift[2] - centers[b, 2],
                    )
                    if abs(_box_distance(dx, dy, dz, c, s, half)) > near:
                        continue
                    for v in range(len(voxels)):
                        distance = _box_distance(
                            dx + offsets[v, 0], dy + offsets[v, 1], dz + offsets[v, 2], c, s, half
                        )
                        if abs(distance) < band:
                            votes[x, y, z] |= 1 << v


@njit(cache=True)
def _box_distance(dx, dy, dz, c, s, half):
    """Signed distance from an offset to an upright box around the origin."""
    x = abs(c * dx - s * dz) - half[0]
    y = abs(dy) - half[1]
    z = abs(s * dx + c * dz) - half[2]
    outside = np.sqrt(max(x, 0.0) ** 2 + max(y, 0.0) ** 2 + max(z, 0.0) ** 2)
    return outside + min(max(x, y, z), 0.0)


@njit(cache=True)
def _enough_votes(votes, needed):
    out = np.zeros(votes.shape, dtype=np.bool_)
    for index in np.ndindex(votes.shape):
        bits, count = votes[index], 0
        while bits:
            bits &= bits - 1
            count += 1
        out[index] = count >= needed
    return out


class RayCastAdapter(MiniWorldSLAMAdapter):
    # One ray per this many pixels each way, and the crossings that make a cell
    # known. Together they match how fast the TSDF map of the same views grows.
    RAY_STRIDE = 12
    CROSSINGS = 5

    def _bootstrap(self) -> None:
        self._map_from_simulator(self.env.camera_pose())
        low, high = self.env._solid_low, self.env._solid_high
        self._quads = (np.ascontiguousarray(low), np.ascontiguousarray(high))
        self._crossings = np.zeros(self.state.occ.shape, dtype=np.uint8)
        self._build_walls()
        self._routes: Dict[Tuple[int, ...], np.ndarray] = {}  # For `shortest_finish`.
        super()._bootstrap()

    def _build_walls(self) -> None:
        self._origin = np.array(self.state.origin_world)
        self._walls = self._wall_votes(self.state.occ.shape, self._origin)
        self._build_solid()

    def _follow_growth(self) -> None:
        """The map grows when the agent leaves it; keep the hidden arrays aligned."""
        if self.state.occ.shape == self._crossings.shape:
            return
        old = self._crossings
        moved = (self._origin - self.state.origin_world) / self.config.cell_size
        self._crossings = np.zeros(self.state.occ.shape, dtype=np.uint8)
        self._crossings[
            tuple(slice(d, d + n) for d, n in zip(np.rint(moved).astype(int), old.shape))
        ] = old
        self._build_walls()

    def _map_from_simulator(self, camera: np.ndarray) -> None:
        """Rotation and shift that take map coordinates to the simulator's."""
        pose = self._truth(camera)
        self._to_world = camera[:3, :3] @ pose[:3, :3].T
        self._shift = camera[:3, 3] - self._to_world @ pose[:3, 3]

    def _build_solid(self) -> None:
        """Cells that the TSDF would call obstacles once their surface was seen."""
        self._box_arrays = _as_arrays([self.env.goal, *self.env.shut_doors])
        votes = self._walls.copy()
        self._vote(votes, self._origin, *self._box_arrays)
        self._solid = _enough_votes(votes, self.config.min_obstacle_voxels)

    def _wall_votes(self, shape: Tuple[int, ...], origin: np.ndarray) -> np.ndarray:
        low, high = self._quads
        votes = np.zeros(shape, dtype=np.int64)
        self._vote(votes, origin, (low + high) / 2, np.zeros(len(low)), (high - low) / 2)
        return votes

    def _vote(
        self, votes: np.ndarray, origin: np.ndarray, centers: np.ndarray, turns: np.ndarray,
        halves: np.ndarray,
    ) -> None:
        """Mark the voxels near the surfaces of these boxes, one bit per voxel."""
        cfg = self.config
        per_side = round(cfg.cell_size / cfg.voxel_size)
        ticks = ((np.arange(per_side) + 0.5) / per_side - 0.5) * cfg.cell_size
        voxels = np.array(list(itertools.product(ticks, repeat=3)))
        _mark_surfaces(
            votes, centers, turns, halves, self._to_world, self._shift, cfg.cell_size,
            origin, voxels, cfg.obstacle_band,
        )

    def _interact(self, kind: str) -> None:
        self._follow_growth()
        shut = len(self.env.shut_doors)
        super()._interact(kind)
        if len(self.env.shut_doors) < shut:
            before = self._solid
            self._build_solid()
            # Known as solid until enough new rays have passed through.
            self._crossings[before & ~self._solid] = 0

    def _capture(self, need_images: bool) -> None:
        pose = self._truth(self.env.camera_pose())
        self._frames.append(_Frame(self._time_ns(), None, None, None, pose))

    def _integrate(self, frame: _Frame) -> None:
        self._follow_growth()
        cfg = self.config
        stride, k = self.RAY_STRIDE, self.intrinsics
        # Shift the sampling lattice each time so sparse rays cover everything.
        phase = self.integrations * 53 % stride**2
        cols, rows = np.meshgrid(
            np.arange(phase % stride, self.rig.width, stride),
            np.arange(phase // stride, self.rig.height, stride),
        )
        pixels = np.stack([cols.ravel(), rows.ravel(), np.ones(cols.size)])
        rays = (frame.pose[:3, :3] @ np.linalg.inv(k) @ pixels).T
        eye = frame.pose[:3, 3]
        _see(
            self.state.occ, self._solid, self._crossings, self.CROSSINGS,
            self._to_world @ eye + self._shift, rays @ self._to_world.T,
            (eye - self.state.origin_world) / cfg.cell_size, rays / cfg.cell_size,
            *cfg.depth_range, cfg.carve_range, self._box_arrays, self._quads,
        )
        self.integrations += 1

        for window in self._door_windows():  # Labels follow the doors known now.
            window[window == CellState.CLOSED_DOOR] = CellState.OBSTACLE
        view = _RayView(self, frame.pose)
        self.tracker.update(view, self._detect(view), self.state.step_count)
        self.tracker.write_entities(self.state)
        self._mark_doors()

    # --- For the critic ---------------------------------------------------

    def shortest_finish(self) -> Tuple[float, float, bool, int]:
        """Control steps to finish, and to the next objective, if all were known.

        With them come whether the first door's key is in hand already and how many
        doors that solution still opens. Ground truth: for value estimates while
        training, never for a decision.
        """
        env = self.env
        here, goal = np.array(self.state.agent.world_pos), self._place_of(env.goal)
        doors = {d.color: self._place_of(d) for d in env.shut_doors}
        keys = {k.color: self._place_of(k) for k in env.keys}
        regions = {c: env.region_of[env.room_near(self._to_simulator(p))] for c, p in keys.items()}
        # Doors lead from an earlier region to region i + 1.
        leads = {
            d.color: (min(env.region_of[r] for r in d.rooms), i + 1)
            for i, d in enumerate(env.locked)
        }
        goal_region = env.region_of[env.goal_room.index]

        def best(
            point: np.ndarray, inside: FrozenSet[int], held: Optional[str],
            keys: Dict[str, np.ndarray],
        ) -> Tuple[float, float, bool, int]:
            if goal_region in inside:
                rest = self._steps(goal, point)
                return rest, rest, False, 0
            options = []
            for color, (near, far) in leads.items():
                if near not in inside or far in inside:
                    continue
                door = doors[color]
                if held == color:
                    first = self._steps(door, point)
                    leg, left = first, keys
                elif color in keys and regions[color] in inside:
                    first = self._steps(keys[color], point)
                    leg = first + self._steps(door, keys[color])
                    left = {c: p for c, p in keys.items() if c != color}
                    if held is not None:  # Put down here, in case it is needed later.
                        left[held] = point
                else:
                    continue
                rest, _, _, count = best(door, inside | {far}, None, left)
                options.append((leg + rest, first, held == color, count + 1))
            return min(options, default=(math.inf, math.inf, False, 0))

        inside = {0}
        for near, far in (leads[d.color] for d in env.locked if d.color not in doors):
            inside |= {far}
        held = None if env.agent.carrying is None else env.agent.carrying.color
        if held is not None:
            regions[held] = env.region_of[env.room_near(self._to_simulator(here))]
        return best(here, frozenset(inside), held if held in leads else None, keys)

    def _place_of(self, entity: Any) -> np.ndarray:
        """Where it is, in map coordinates."""
        return (middle(entity) - self._shift) @ self._to_world

    def _to_simulator(self, point: np.ndarray) -> np.ndarray:
        return self._to_world @ point + self._shift

    def _steps(self, target: np.ndarray, point: np.ndarray) -> float:
        """Control steps between two places if every door with a key stood open.

        Distances are kept per target, so that should be the one that stays put.
        """
        cell_size = self.config.cell_size
        if not self._routes:
            # A grid of its own that covers every room, wherever the map ends.
            low, high = self._quads[0].min(axis=0), self._quads[1].max(axis=0)
            corners = np.array(list(itertools.product(*zip(low, high)))) - self._shift
            corners = corners @ self._to_world
            self._route_origin = corners.min(axis=0) - 2 * cell_size
            size = np.ceil((corners.max(axis=0) - self._route_origin) / cell_size).astype(int) + 3
            votes = self._wall_votes(tuple(size), self._route_origin)
            decoys = [d for d in self.env.doors if d.doorway in self.env.decoys]
            self._vote(votes, self._route_origin, *_as_arrays(decoys))
            solid = _enough_votes(votes, self.config.min_obstacle_voxels)
            self._route_grid = np.where(solid, CellState.OBSTACLE, CellState.FREE).astype(np.int8)
        cell = self._route_cell(target)
        if cell not in self._routes:
            free = inflate_obstacles(self._route_grid, 3, cell)
            self._routes[cell] = flood_fill(free, cell, 26).cost.astype(np.float32)
        around = tuple(slice(max(c - 4, 0), c + 5) for c in self._route_cell(point))
        speed = 0.5 / self.config.control_rate_hz / cell_size
        return min(float(self._routes[cell][around].min()), 1000.0) / speed

    def _route_cell(self, point: np.ndarray) -> Tuple[int, ...]:
        index = (point - self._route_origin) / self.config.cell_size + 0.5
        return tuple(int(c) for c in np.floor(index))

    # --- Objects ----------------------------------------------------------

    def _detect(self, view: "_RayView") -> List[Detection]:
        """What `ColorShapeDetector` would report, judged from surface samples."""
        found = [self._sight(view, e) for e in self.env.entities if e is not self.env.agent]
        return [d for d in found if d is not None]

    def _sight(self, view: "_RayView", entity: Any) -> Optional[Detection]:
        if not view.may_see(middle(entity), 1.0):
            return None
        if isinstance(entity, ColoredKey):
            half = np.full(3, entity.height / 2) * (0.6, 1.0, 0.6)
            points = middle(entity) + np.array(list(itertools.product((-1, 1), repeat=3))) * half
        else:
            points = _surface_samples(entity)
        # A box hides its own far side; that is not a partial view of it.
        facing = np.ones(len(points), dtype=bool)
        if not isinstance(entity, ColoredKey):
            facing = view.faces(points, entity)
        seen = view.sees(points) & facing
        if seen.sum() < 2:
            return None
        # Like the detector, disregard occluders just in front, such as the frame
        # that a door sits in.
        complete = bool(view.sees(points[facing], self.detector.occluder_gap_m).all())
        shown = (points[seen] - self._shift) @ self._to_world  # Back to the map frame.
        low, high = shown.min(axis=0), shown.max(axis=0)
        sides = np.sort(np.ptp(points[seen], axis=0))[::-1]

        detector, kind = self.detector, None
        color = GREEN if entity is self.env.goal else COLOR_INDEX[entity.color]
        if entity is self.env.goal:
            kind = EntityType.GOAL
        elif isinstance(entity, ColoredKey):
            kind = EntityType.KEY if complete else None
        elif sides[0] >= detector.door_size_m[0] and sides[1] >= detector.door_size_m[1]:
            kind = EntityType.DOOR
        return Detection(kind, color, (low + high) / 2, float((high - low).max()), complete)


def _as_arrays(boxes: List[Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centers, headings, and half sizes of upright boxes."""
    return (
        np.array([middle(e) for e in boxes]).reshape(-1, 3),
        np.array([float(e.dir) for e in boxes]),
        np.array([np.asarray(e.size, float) / 2 for e in boxes]).reshape(-1, 3),
    )


def _surface_samples(entity: Any, per_side: int = 7) -> np.ndarray:
    """Points on the faces of an upright box, in simulator coordinates.

    A flat panel fills its doorway, so only its two large faces can ever show.
    """
    ticks = np.linspace(-0.97, 0.97, per_side)
    points = []
    size = np.asarray(entity.size, float)
    axes = [int(size.argmin())] if size.min() < size.max() / 4 else range(3)
    for axis in axes:
        for side in (-1.0, 1.0):
            grid = np.array(list(itertools.product(ticks, repeat=2)))
            points.append(np.insert(grid, axis, side, axis=1))
    local = np.concatenate(points) * np.asarray(entity.size, float) / 2
    c, s = math.cos(entity.dir), math.sin(entity.dir)
    x, y, z = local.T
    return middle(entity) + np.stack([c * x + s * z, y, -s * x + c * z], axis=1)


class _RayView:
    """The parts of `CameraView` that object tracking uses, without an image."""

    def __init__(self, adapter: RayCastAdapter, pose: np.ndarray):
        self.adapter = adapter
        self.pose = pose
        self.eye = adapter._to_world @ pose[:3, 3] + adapter._shift
        self.camera = adapter._to_world @ pose[:3, :3]  # Camera axes, simulator frame.

    def _project(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, z = ((points - self.eye) @ self.camera).T
        k = self.adapter.intrinsics
        depth = np.where(z > 1e-6, z, np.nan)
        return k[0, 0] * x / depth + k[0, 2], k[1, 1] * y / depth + k[1, 2], z

    def _clear(self, point: np.ndarray, slack: float) -> bool:
        """No surface more than `slack` in front of the point."""
        ray = point - self.eye
        hit = _nearest_hit(self.eye, ray, *self.adapter._quads, *self.adapter._box_arrays)
        return hit >= 1.0 - slack / max(float(np.linalg.norm(ray)), 1e-9)

    def may_see(self, center: np.ndarray, radius: float) -> bool:
        """Quick test that rules out most things that are not in view."""
        z = float((center - self.eye) @ self.camera[:, 2])
        return -radius < z < self.adapter.config.depth_range[1] + radius

    def sees(
        self, points: np.ndarray, slack: float = 0.03, border_px: int = 2
    ) -> np.ndarray:
        u, v, z = self._project(points)
        rig, limits = self.adapter.rig, self.adapter.config.depth_range
        with np.errstate(invalid="ignore"):
            inside = (
                (u >= border_px) & (u < rig.width - border_px)
                & (v >= border_px) & (v < rig.height - border_px)
                & (z > limits[0]) & (z < limits[1])
            )
        for index in np.flatnonzero(inside):
            inside[index] = self._clear(points[index], slack)
        return inside

    def faces(self, points: np.ndarray, entity: Any) -> np.ndarray:
        """Which surface samples of a box point towards the camera."""
        center = middle(entity)
        c, s = math.cos(entity.dir), math.sin(entity.dir)

        def local(p: np.ndarray) -> np.ndarray:
            x, y, z = (p - center).T
            return np.stack([c * x - s * z, y, s * x + c * z], axis=-1)

        samples = local(points) / (np.asarray(entity.size, float) / 2)
        eye = local(self.eye) / (np.asarray(entity.size, float) / 2)
        axis = np.abs(samples).argmax(axis=1)
        side = samples[np.arange(len(samples)), axis]
        return eye[axis] * np.sign(side) > 1.0

    def exposes(
        self, point: np.ndarray, margin_px: int, slack: float, max_range_m: float
    ) -> bool:
        target = self.adapter._to_world @ point + self.adapter._shift
        u, v, z = (float(a[0]) for a in self._project(target[None]))
        rig = self.adapter.rig
        return (
            0.3 < z < max_range_m
            and margin_px <= u < rig.width - margin_px
            and margin_px <= v < rig.height - margin_px
            and self._clear(target, slack)
        )
