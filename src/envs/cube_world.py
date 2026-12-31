"""3D MiniWorld task in a 3x3x3 cube of rooms, for a flying agent.

Reach the goal behind locked doors. Each takes the key of its color, the agent can
carry one key at a time, and some doors and keys have no counterpart. Rooms connect
through square openings at random places on the walls, floors, and ceilings they
share. MiniWorld itself only knows single-story floor plans and walking agents, so
the geometry, collisions, and motion live here; it contributes rendering, textures,
and models.

Coordinates follow MiniWorld: x and z are horizontal and y is up. The cube is
centered on the origin.
"""

from __future__ import annotations

import itertools
import math
from ctypes import POINTER, c_float
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pyglet

# Render through EGL so no window or X server is needed; must precede any
# pyglet.gl import, which miniworld performs.
pyglet.options["headless"] = True

from miniworld.entity import COLORS, Box, Key  # noqa: E402
from miniworld.miniworld import TEX_DENSITY, MiniWorldEnv  # noqa: E402
from miniworld.objmesh import ObjMesh  # noqa: E402
from miniworld.opengl import Texture  # noqa: E402
from miniworld.utils import get_file_path  # noqa: E402
from pyglet.gl import (  # noqa: E402
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_COMPONENT,
    GL_FLOAT,
    GL_FRAMEBUFFER,
    GL_LIGHT0,
    GL_MODELVIEW,
    GL_NORMALIZE,
    GL_PACK_ALIGNMENT,
    GL_POSITION,
    GL_PROJECTION,
    GL_QUADS,
    GLfloat,
    glBegin,
    glBindFramebuffer,
    glCallList,
    glClear,
    glClearColor,
    glClearDepth,
    glColor3f,
    glEnable,
    glEnd,
    glLightfv,
    glLoadIdentity,
    glMatrixMode,
    glNormal3f,
    glPixelStorei,
    glReadPixels,
    glTexCoord2f,
    gluLookAt,
    gluPerspective,
    glVertex3f,
)

COLORS.update(orange=np.array([1.0, 0.5, 0.0]), cyan=np.array([0.0, 1.0, 1.0]),
              pink=np.array([1.0, 0.0, 0.6]))
# Grey is indistinguishable from the walls and green is reserved for the goal.
LOCK_COLORS = ("red", "blue", "purple", "yellow", "orange", "cyan", "pink")
_Z_NEAR, _Z_FAR = 0.05, 50.0
_UP = np.array([0.0, 1.0, 0.0])
_FLOOR_TEXTURE, _WALL_TEXTURE, _CEILING_TEXTURE = "asphalt", "rock", "stucco"

Cell = Tuple[int, int, int]
Face = Tuple[Cell, int, int]  # A cell, an axis, and its low (0) or high (1) side.
# Cells along each side of a merged room, before turning it; pairs are most common.
_PRISMS = ((1, 1, 2), (1, 1, 2), (1, 1, 3), (1, 2, 2))


@dataclass(frozen=True)
class RigConfig:
    width: int = 640
    height: int = 480
    fov_y_deg: float = 60.0
    baseline_m: float = 0.1
    max_pitch_deg: float = 75.0
    imu_rate_hz: int = 200

    @property
    def intrinsics(self) -> np.ndarray:
        focal = self.height / 2 / math.tan(math.radians(self.fov_y_deg) / 2)
        return np.array(
            [[focal, 0, self.width / 2], [0, focal, self.height / 2], [0, 0, 1]], dtype=float
        )


@dataclass(frozen=True, eq=False)
class Doorway:
    """A square hole through a wall, open or filled by a locked panel."""

    face: Face  # Of the first room.
    rooms: Tuple[int, ...]  # Both sides; just one if the wall is an outer one.
    center: np.ndarray
    color: Optional[str] = None  # Of the panel, if locked.

    @property
    def axis(self) -> int:
        return self.face[1]


class CubeRoom:
    """A box of one or more cells, with the part of `Room` that MiniWorldEnv uses."""

    def __init__(self, index: int, cells: Sequence[Cell], low: np.ndarray, high: np.ndarray):
        self.index = index
        self.cells = tuple(cells)
        self.low, self.high = low, high
        self.quads: List[Tuple[str, np.ndarray, np.ndarray]] = []  # Texture, normal, corners.

    @property
    def center(self) -> np.ndarray:
        return (self.low + self.high) / 2

    min_x = property(lambda self: self.low[0])
    max_x = property(lambda self: self.high[0])
    min_z = property(lambda self: self.low[2])
    max_z = property(lambda self: self.high[2])

    def point_inside(self, point: np.ndarray) -> bool:
        return bool(np.all(point > self.low) and np.all(point < self.high))

    def add_quad(self, low: np.ndarray, high: np.ndarray, axis: int, facing: int) -> None:
        """Rectangle spanning low..high, flat along `axis`, seen from `facing`."""
        if axis == 1:
            texture = _FLOOR_TEXTURE if facing > 0 else _CEILING_TEXTURE
        else:
            texture = _WALL_TEXTURE
        u, v = (a for a in range(3) if a != axis)
        corners = np.array([low, low, high, high])
        corners[1, u], corners[3, u] = high[u], low[u]
        normal = np.zeros(3)
        normal[axis] = facing
        # Counter-clockwise from the visible side, or culling hides it.
        if np.cross(corners[1] - corners[0], corners[2] - corners[0]) @ normal < 0:
            corners = corners[::-1]
        self.quads.append((texture, normal, corners))

    def _render(self) -> None:
        # A light in the middle of each room; one for all would sit behind most walls.
        glLightfv(GL_LIGHT0, GL_POSITION, (GLfloat * 4)(*self.center, 1.0))
        glColor3f(1, 1, 1)
        for name, normal, corners in self.quads:
            texture = Texture.get(name)
            texture.bind()
            across = [a for a in range(3) if normal[a] == 0]
            if normal[0]:
                across.reverse()  # Keep wall textures upright on both wall axes.
            scale = TEX_DENSITY / np.array([texture.width, texture.height])
            glBegin(GL_QUADS)
            glNormal3f(*normal)
            for corner in corners:
                glTexCoord2f(*(corner[across] * scale))
                glVertex3f(*corner)
            glEnd()


class ColoredKey(Key):
    """MiniWorld's key, which it has in only some of the lock colors."""

    _meshes: Dict[str, ObjMesh] = {}

    def __init__(self, color: str):
        super().__init__("yellow")  # All its models have the same shape.
        self.color = color
        if color not in self._meshes:
            mesh = ObjMesh(get_file_path("meshes", "key_yellow", "obj"))
            for part in mesh.vlists:
                part.colors = np.tile(COLORS[color], part.get_size()).tolist()
            self._meshes[color] = mesh
        self.mesh = self._meshes[color]


class DoorPanel(Box):
    """What fills a locked doorway until its key opens it."""

    def __init__(self, doorway: Doorway, side: float, thickness: float):
        size = np.full(3, side)
        size[doorway.axis] = thickness
        super().__init__(doorway.color, size=size)
        self.doorway = doorway


def middle(entity: Any) -> np.ndarray:
    """MiniWorld positions entities by the middle of their underside."""
    return entity.pos + _UP * entity.height / 2


class CubeWorld(MiniWorldEnv):
    """A cube of n^3 cells; some neighbors are merged into one longer room.

    The rooms form regions, connected inside but separated by walls. One locked
    door leads from each region to a further one, so together they form a tree. The
    agent starts at its root, and the goal is in any other region. Every key lies
    where it can be reached without opening its own door or a later one, so every
    layout can be solved, but doors that lead away from the goal need no opening.

    Decoy doors have no key anywhere. They look the same, in the walls between
    rooms or in outer walls, with nothing behind them. Decoy keys fit no door.
    """

    AGENT_RADIUS = 0.25
    WALL = 0.2
    DOORWAY = 1.2
    PANEL = 0.1  # Thickness of a locked door.
    REACH = 1.4  # Interaction range, and how close counts as reaching the goal.
    PUT_DOWN = 1.0  # How far ahead a key is put down.
    AIM = math.radians(20)
    MAX_ACCEL = 1.0  # m/s^2
    MAX_TURN_ACCEL = 3.0  # rad/s^2

    def __init__(
        self,
        rig: RigConfig = RigConfig(),
        room_size: float = 3.6,
        cells_per_side: int = 3,
        merged_rooms: int = 5,
        door_probability: float = 0.3,
        locked_doors: int = 3,
        decoy_doors: int = 2,
        decoy_keys: int = 2,
        **kwargs: Any,
    ):
        if room_size < 3.0:
            raise ValueError("room_size must be at least 3 m to keep objects clear of the doors")
        if cells_per_side < 2:
            raise ValueError("cells_per_side must be at least 2")
        if not 0 <= door_probability <= 1:
            raise ValueError("door_probability must be in [0, 1]")
        if locked_doors < 1 or min(merged_rooms, decoy_doors, decoy_keys) < 0:
            raise ValueError("locked_doors must be positive and the other counts not negative")
        if locked_doors + decoy_doors + decoy_keys > len(LOCK_COLORS):
            raise ValueError(f"doors and decoy keys need {len(LOCK_COLORS)} colors at most")
        self.rig = rig
        self.room_size = room_size
        self.cells_per_side = cells_per_side
        self.merged_rooms = merged_rooms
        self.door_probability = door_probability
        self.locked_doors = locked_doors
        self.decoy_doors = decoy_doors
        self.decoy_keys = decoy_keys
        super().__init__(obs_width=rig.width, obs_height=rig.height, **kwargs)

    # --- Layout -----------------------------------------------------------

    def _gen_world(self) -> None:
        rng = self.np_random
        self.rooms: List[CubeRoom] = self._merge_cells()
        self.room_at = {cell: room.index for room in self.rooms for cell in room.cells}
        walls = self._shared_walls()
        self.region_of, borders = self._draw_regions(walls)

        colors = [str(c) for c in rng.permutation(LOCK_COLORS)]
        self._holes: Dict[Face, Doorway] = {}
        self.openings = [self._cut(walls[pair]) for pair in self._draw_openings(walls)]
        # In an order in which they can be opened; door i leads into region i + 1.
        self.locked = [self._cut(walls[pair], colors.pop()) for pair in borders]
        self.decoys = [self._cut(self._spare_walls(), colors.pop())
                       for _ in range(self.decoy_doors)]
        self._build_walls()

        def region(*wanted: int) -> List[CubeRoom]:
            return [r for r in self.rooms if self.region_of[r.index] in wanted]

        self.start_room = self._draw(region(0))
        self.goal_room = self._draw(region(int(rng.integers(1, self.locked_doors + 1))))
        self.doors = [DoorPanel(d, self.DOORWAY, self.PANEL) for d in (*self.locked, *self.decoys)]
        for door in self.doors:
            self._place(door, door.doorway.center, heading=0.0)

        free = [r for r in self.rooms if r not in (self.start_room, self.goal_room)] or self.rooms
        self.key_rooms: Dict[str, CubeRoom] = {}
        for index, doorway in enumerate(self.locked):
            near = [r for r in region(*range(index + 1)) if r in free]
            self.key_rooms[doorway.color] = self._draw(near or region(0))
        for _ in range(self.decoy_keys):
            self.key_rooms[colors.pop()] = self._draw(free)
        for color, room in self.key_rooms.items():
            self._place_clear(ColoredKey(color), room)
        self.goal = Box("green", size=0.5)
        self._place_clear(self.goal, self.goal_room)

        self.agent.radius = self.AGENT_RADIUS
        self.agent.height = 0.0  # Its position is the camera, not a floor point.
        self._place_clear(self.agent, self.start_room)

    def _draw(self, options: Sequence[Any]) -> Any:
        return options[int(self.np_random.integers(len(options)))]

    def _merge_cells(self) -> List[CubeRoom]:
        """Every cell in exactly one room, up to `merged_rooms` of them longer."""
        rng, n = self.np_random, self.cells_per_side
        taken: Dict[Cell, List[Cell]] = {}
        merged = 0
        for _ in range(20 * self.merged_rooms):
            shape = np.minimum(rng.permutation(self._draw(_PRISMS)), n)
            corner = rng.integers(0, n - shape + 1)
            cells = [tuple(int(c) for c in corner + d) for d in np.ndindex(*shape)]
            if merged < self.merged_rooms and not any(c in taken for c in cells):
                taken.update({c: cells for c in cells})
                merged += 1
        rooms: List[CubeRoom] = []
        for cell in itertools.product(range(n), repeat=3):
            cells = taken.get(cell, [cell])
            if cell == cells[0]:
                half = self.room_size / 2
                low, high = self._middle_of(cells[0]) - half, self._middle_of(cells[-1]) + half
                rooms.append(CubeRoom(len(rooms), cells, low, high))
        return rooms

    def _middle_of(self, cell: Sequence[float]) -> np.ndarray:
        offset = np.asarray(cell, float) - (self.cells_per_side - 1) / 2
        return offset * (self.room_size + self.WALL)

    def _faces(self) -> Iterator[Tuple[Face, Optional[Cell]]]:
        """Each piece of wall between two cells once, and those of the outside.

        With it comes the cell on its other side, if there is one.
        """
        n = self.cells_per_side
        for cell in itertools.product(range(n), repeat=3):
            for axis in range(3):
                beyond = tuple(c + (a == axis) for a, c in enumerate(cell))
                yield (cell, axis, 1), beyond if beyond[axis] < n else None
                if cell[axis] == 0:
                    yield (cell, axis, 0), None

    def _shared_walls(self) -> Dict[Tuple[int, int], List[Face]]:
        """Where neighboring rooms touch, by the numbers of the two rooms."""
        walls: Dict[Tuple[int, int], List[Face]] = {}
        for face, beyond in self._faces():
            if beyond is not None and self.room_at[beyond] != self.room_at[face[0]]:
                pair = sorted((self.room_at[face[0]], self.room_at[beyond]))
                walls.setdefault(tuple(pair), []).append(face)
        return walls

    def _draw_regions(self, walls) -> Tuple[Dict[int, int], List[Tuple[int, int]]]:
        """Connected groups of rooms, and the pair of rooms at each locked door.

        Region i + 1 is entered from one of the regions 0..i, at pair i.
        """
        count = self.locked_doors + 1
        if len(self.rooms) < count + 1:
            raise ValueError("too few rooms for this many locked doors")
        neighbors: Dict[int, List[int]] = {}
        for a, b in walls:
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
        while True:
            seeds = self.np_random.permutation(len(self.rooms))[:count]
            group = {int(room): i for i, room in enumerate(seeds)}
            while len(group) < len(self.rooms):
                # The first one grows fastest: it has the start and most keys.
                i = max(int(self.np_random.integers(-1, count)), 0)
                edge = [b for a, g in group.items() if g == i
                        for b in neighbors[a] if b not in group]
                if edge:
                    group[self._draw(edge)] = i
            if sum(g == 0 for g in group.values()) >= 2:  # Not only the start room.
                break

        order, borders = [0], []
        while len(order) < count:
            a, b = self._draw([p for p in walls if (group[p[0]] in order) != (group[p[1]] in order)])
            order.append(group[b] if group[a] in order else group[a])
            borders.append((a, b))
        return {room: order.index(g) for room, g in group.items()}, borders

    def _draw_openings(self, walls) -> List[Tuple[int, int]]:
        """Pairs of rooms that connect every region, and some more within each."""
        within = [p for p in walls if self.region_of[p[0]] == self.region_of[p[1]]]
        group = {room.index: room.index for room in self.rooms}
        chosen = []
        for index in self.np_random.permutation(len(within)):
            a, b = within[index]
            joins = group[a] != group[b]
            if joins:
                old = group[b]
                group = {room: group[a] if g == old else g for room, g in group.items()}
            if joins or self.np_random.random() < self.door_probability:
                chosen.append((a, b))
        return chosen

    def _spare_walls(self) -> List[Face]:
        """Walls without a hole: outer ones half of the time, else between rooms."""
        outer = self.np_random.random() < 0.5
        return [
            face for face, beyond in self._faces()
            if face not in self._holes and (
                beyond is None if outer
                else beyond is not None and self.room_at[beyond] != self.room_at[face[0]]
            )
        ]

    def _cut(self, options: List[Face], color: Optional[str] = None) -> Doorway:
        """A doorway anywhere on one of these walls that keeps a narrow frame."""
        face = self._draw(options)
        cell, axis, side = face
        limit = self.room_size / 2 - self.DOORWAY / 2 - 0.15
        center = self._middle_of(cell) + self.np_random.uniform(-limit, limit, size=3)
        across = np.array(cell, float)
        across[axis] += side - 0.5  # Halfway to the next cell, inside the wall.
        center[axis] = self._middle_of(across)[axis]
        other = tuple(c + (2 * side - 1) * (a == axis) for a, c in enumerate(cell))
        rooms = tuple(self.room_at[c] for c in (cell, other) if c in self.room_at)
        doorway = Doorway(face, rooms, center, color)
        self._holes[face] = doorway
        self._holes[other, axis, 1 - side] = doorway  # The same wall from behind.
        return doorway

    def _build_walls(self) -> None:
        """Wall quads with their openings, and the same quads as solid boxes."""
        for room in self.rooms:
            first, last = room.cells[0], room.cells[-1]
            for (cell, axis, side), facing in (
                ((c, a, s), 1 - 2 * s) for c in room.cells for a in range(3) for s in (0, 1)
            ):
                if cell[axis] != (last if side else first)[axis]:
                    continue  # Open space inside a merged room.
                # The cells of a merged room split its walls in the middle.
                low = np.where(np.equal(cell, first), room.low,
                               self._middle_of(np.subtract(cell, 0.5)))
                high = np.where(np.equal(cell, last), room.high,
                                self._middle_of(np.add(cell, 0.5)))
                low[axis] = high[axis] = (room.high if side else room.low)[axis]
                for part_low, part_high in self._around(
                    low, high, axis, self._holes.get((cell, axis, side))
                ):
                    room.add_quad(part_low, part_high, axis, facing)
        for door in {id(d): d for d in self._holes.values()}.values():
            # The four faces through the thickness of the wall.
            low, high = door.center - self.DOORWAY / 2, door.center + self.DOORWAY / 2
            low[door.axis] = door.center[door.axis] - self.WALL / 2
            high[door.axis] = door.center[door.axis] + self.WALL / 2
            for axis in range(3):
                if axis == door.axis:
                    continue
                for facing, side in ((1, low), (-1, high)):
                    a, b = low.copy(), high.copy()
                    a[axis] = b[axis] = side[axis]
                    self.rooms[door.rooms[0]].add_quad(a, b, axis, facing)
        corners = np.array([quad[2] for room in self.rooms for quad in room.quads])
        self._solid_low, self._solid_high = corners.min(axis=1), corners.max(axis=1)

    def _around(self, low, high, axis: int, door: Optional[Doorway]):
        """The rectangle low..high, or the four pieces that frame its opening."""
        if door is None:
            return [(low, high)]
        u, v = (a for a in range(3) if a != axis)
        hole_low, hole_high = door.center - self.DOORWAY / 2, door.center + self.DOORWAY / 2
        pieces = []
        for (u0, u1), (v0, v1) in (
            ((low[u], hole_low[u]), (low[v], high[v])),
            ((hole_high[u], high[u]), (low[v], high[v])),
            ((hole_low[u], hole_high[u]), (low[v], hole_low[v])),
            ((hole_low[u], hole_high[u]), (hole_high[v], high[v])),
        ):
            a, b = low.copy(), high.copy()
            a[u], b[u], a[v], b[v] = u0, u1, v0, v1
            pieces.append((a, b))
        return pieces

    def _place(self, entity: Any, center: np.ndarray, heading: Optional[float] = None) -> None:
        self.place_entity(entity, pos=center - _UP * entity.height / 2, dir=heading)

    def _place_clear(self, entity: Any, room: CubeRoom, margin: float = 0.7) -> None:
        """Random spot, at any height, away from walls, doorways, and other entities."""
        doors = np.array([d.center for d in self._holes.values()])
        others = [middle(e) for e in self.entities if not isinstance(e, DoorPanel)]
        for _ in range(10000):
            spot = self.np_random.uniform(room.low + margin, room.high - margin)
            clear_of_doors = np.linalg.norm(doors - spot, axis=1).min() >= 1.1
            if clear_of_doors and all(np.linalg.norm(spot - o) >= 0.9 for o in others):
                self._place(entity, spot)
                return
        raise RuntimeError("could not place an entity")

    def _gen_static_data(self) -> None:
        # Walls are complete once `_gen_world` returns, and `_collides` knows
        # them. MiniWorld only needs to see that this has run.
        self.wall_segs = np.zeros((1, 2, 3))
        for name in (_FLOOR_TEXTURE, _WALL_TEXTURE, _CEILING_TEXTURE):
            Texture.get(name)  # Cannot load once the display list is recording.

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        self.pitch = 0.0
        self._velocity = np.zeros(3)
        self._turn_rates = np.zeros(2)  # Yaw and pitch.
        self.collisions = 0
        self._in_contact = False
        return super().reset(seed=seed, options=options)

    # --- Motion -----------------------------------------------------------

    def simulate(
        self,
        forward: float = 0.0,
        left: float = 0.0,
        up: float = 0.0,
        yaw_rate: float = 0.0,
        pitch_rate: float = 0.0,
    ) -> None:
        """Advance one IMU period towards the commanded velocities.

        Translation is relative to the heading and independent of the pitch.
        """
        dt = 1.0 / self.rig.imu_rate_hz
        rates = self._turn_rates
        limit = self.MAX_TURN_ACCEL * dt
        self._turn_rates = rates + np.clip(np.array([yaw_rate, pitch_rate]) - rates, -limit, limit)
        yaw_step, pitch_step = (rates + self._turn_rates) / 2 * dt

        heading = self.agent.dir + yaw_step / 2
        ahead = np.array([math.cos(heading), 0.0, -math.sin(heading)])
        aside = np.array([-math.sin(heading), 0.0, -math.cos(heading)])
        change = forward * ahead + left * aside + up * _UP - self._velocity
        length = float(np.linalg.norm(change))
        change *= min(1.0, self.MAX_ACCEL * dt / max(length, 1e-12))
        step = (self._velocity + change / 2) * dt
        self._velocity = self._velocity + change

        self.agent.dir += yaw_step
        most = math.radians(self.rig.max_pitch_deg)
        self.pitch += pitch_step
        if abs(self.pitch) > most:
            self.pitch = math.copysign(most, self.pitch)
            self._turn_rates[1] = 0.0

        contact = bool(np.any(step)) and self._collides(self.agent.pos + step)
        if contact:
            self._velocity = np.zeros(3)
            self.collisions += not self._in_contact
        else:
            self.agent.pos = self.agent.pos + step
        self._in_contact = contact

    def wall_distance(self, point: np.ndarray) -> float:
        """From a point to the nearest wall, floor, ceiling, or doorway edge."""
        gap = np.maximum(np.maximum(self._solid_low - point, point - self._solid_high), 0.0)
        return float(np.sqrt((gap**2).sum(axis=1).min()))

    def _collides(self, pos: np.ndarray) -> bool:
        if self.wall_distance(pos) < self.agent.radius:
            return True
        return any(
            self._entity_distance(entity, pos) < self.agent.radius
            for entity in self.entities if entity is not self.agent
        )

    @staticmethod
    def _entity_distance(entity: Any, pos: np.ndarray) -> float:
        """To the surface of a box, or of a ball around a key's grip."""
        if isinstance(entity, ColoredKey):
            return float(np.linalg.norm(middle(entity) - pos)) - entity.height / 2
        c, s = math.cos(entity.dir), math.sin(entity.dir)
        x, y, z = pos - middle(entity)
        local = np.array([c * x - s * z, y, s * x + c * z])
        return float(np.linalg.norm(np.maximum(np.abs(local) - entity.size / 2, 0.0)))

    @property
    def is_moving(self) -> bool:
        return bool(np.abs(self._velocity).max() > 1e-6 or np.abs(self._turn_rates).max() > 1e-6)

    # --- Interaction ------------------------------------------------------

    @property
    def view_direction(self) -> np.ndarray:
        return self.agent.dir_vec * math.cos(self.pitch) + _UP * math.sin(self.pitch)

    def _aimed_at(self, target: np.ndarray, distance: float) -> bool:
        offset = target - self.agent.pos
        along = float(self.view_direction @ offset) / max(float(np.linalg.norm(offset)), 1e-9)
        return distance <= self.REACH and along >= math.cos(self.AIM)

    def pickup(self) -> bool:
        if self.agent.carrying is not None:
            return False
        keys = [(float(np.linalg.norm(middle(e) - self.agent.pos)), e) for e in self.keys]
        for distance, key in sorted(keys, key=lambda item: item[0]):
            if self._aimed_at(middle(key), distance):
                self.entities.remove(key)
                self.agent.carrying = key
                return True
        return False

    def toggle(self) -> bool:
        """Open the door of the carried key's color, which leaves the key in it."""
        for door in self.shut_doors:
            if (
                self.agent.carrying is not None and door.color == self.agent.carrying.color
                and self._aimed_at(middle(door), self._entity_distance(door, self.agent.pos))
            ):
                self.entities.remove(door)
                self.agent.carrying = None
                return True
        return False

    def room_near(self, point: np.ndarray) -> int:
        """Number of the room that contains the point, or the nearest one."""
        gaps = [np.maximum(np.maximum(r.low - point, point - r.high), 0.0) for r in self.rooms]
        return int(np.argmin([(gap**2).sum() for gap in gaps]))

    @property
    def shut_doors(self) -> List[DoorPanel]:
        return [e for e in self.entities if isinstance(e, DoorPanel)]

    @property
    def keys(self) -> List[ColoredKey]:
        """All that nobody holds and no lock has kept."""
        return [e for e in self.entities if isinstance(e, ColoredKey)]

    def drop(self) -> bool:
        """Leave the key hanging in the air one meter ahead."""
        key = self.agent.carrying
        if key is None:
            return False
        path = [self.agent.pos + self.agent.dir_vec * d for d in np.linspace(0.2, self.PUT_DOWN, 9)]
        if min(map(self.wall_distance, path)) < key.height / 2:
            return False
        key.pos = path[-1] - _UP * key.height / 2
        self.entities.append(key)
        self.agent.carrying = None
        return True

    @property
    def at_goal(self) -> bool:
        distance = float(np.linalg.norm(middle(self.goal) - self.agent.pos))
        return distance <= self.REACH and self.goal_room.point_inside(self.agent.pos)

    # --- Sensors ----------------------------------------------------------

    def camera_pose(self) -> np.ndarray:
        """Left camera to world, OpenCV axes (x right, y down, z forward), Y-up world."""
        forward, right = self.view_direction, self.agent.right_vec
        pose = np.eye(4)
        pose[:3, 0] = right
        pose[:3, 1] = np.cross(forward, right)
        pose[:3, 2] = forward
        pose[:3, 3] = self.agent.pos
        return pose

    def _render_static(self) -> None:
        # Surfaces that face the light must not wash out: the detector goes by
        # color. Scaled models need their normals renormalized for that too.
        self.light_color = [0.5, 0.5, 0.5]
        glEnable(GL_NORMALIZE)
        super()._render_static()

    def _render_world(self, frame_buffer, render_agent):
        glCallList(1)
        # Light objects from the camera; the display list left the light in the
        # last room it drew.
        glLightfv(GL_LIGHT0, GL_POSITION, (GLfloat * 4)(*self.agent.pos, 1.0))
        for entity in self.entities:
            if entity is not self.agent:
                entity.render()
        return frame_buffer.resolve()

    def render_camera(self, pose: np.ndarray, with_depth: bool = False):
        """RGB image, plus metric z-depth when requested, from one draw call."""
        self.shadow_window.switch_to()
        buffer = self.obs_fb
        buffer.bind()
        glClearColor(*self.sky_color, 1.0)
        glClearDepth(1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(self.rig.fov_y_deg, buffer.width / buffer.height, _Z_NEAR, _Z_FAR)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        eye, forward, down = pose[:3, 3], pose[:3, 2], pose[:3, 1]
        gluLookAt(*eye, *(eye + forward), *(-down))
        image = np.ascontiguousarray(self._render_world(buffer, render_agent=False))
        if not with_depth:
            return image, None

        raw = np.empty((buffer.height, buffer.width), dtype=np.float32)
        glBindFramebuffer(GL_FRAMEBUFFER, buffer.final_fbo)
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        glReadPixels(
            0, 0, buffer.width, buffer.height, GL_DEPTH_COMPONENT, GL_FLOAT,
            raw.ctypes.data_as(POINTER(c_float)),
        )
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        clip = raw[::-1] * 2.0 - 1.0
        depth = 2 * _Z_FAR * _Z_NEAR / (_Z_FAR + _Z_NEAR - clip * (_Z_FAR - _Z_NEAR))
        return image, np.ascontiguousarray(depth)

    def stereo_pose(self, left: np.ndarray) -> np.ndarray:
        right = left.copy()
        right[:3, 3] += self.rig.baseline_m * left[:3, 0]
        return right
