"""3D MiniWorld task in a 2x2x2 cube of rooms, for a flying agent.

Find the key, open the locked door, reach the goal. Rooms connect through square
openings at random places on the walls, floors, and ceilings they share. MiniWorld
itself only knows single-story floor plans and walking agents, so the geometry,
collisions, and motion live here; it contributes rendering, textures, and models.

Coordinates follow MiniWorld: x and z are horizontal and y is up. The cube is
centered on the origin.
"""

from __future__ import annotations

import itertools
import math
from ctypes import POINTER, c_float
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pyglet

# Render through EGL so no window or X server is needed; must precede any
# pyglet.gl import, which miniworld performs.
pyglet.options["headless"] = True

from miniworld.entity import Box, Key  # noqa: E402
from miniworld.miniworld import TEX_DENSITY, MiniWorldEnv  # noqa: E402
from miniworld.opengl import Texture  # noqa: E402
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

# Grey is indistinguishable from the walls and green is reserved for the goal.
LOCK_COLORS = ("red", "blue", "purple", "yellow")
_Z_NEAR, _Z_FAR = 0.05, 50.0
_UP = np.array([0.0, 1.0, 0.0])
_FLOOR_TEXTURE, _WALL_TEXTURE, _CEILING_TEXTURE = "asphalt", "rock", "stucco"

RoomIndex = Tuple[int, int, int]
CELLS: Tuple[RoomIndex, ...] = tuple(itertools.product((0, 1), repeat=3))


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


@dataclass(frozen=True)
class Doorway:
    """An opening between two rooms that are neighbors along `axis`."""

    rooms: Tuple[RoomIndex, RoomIndex]
    axis: int
    center: np.ndarray


class CubeRoom:
    """One room of the cube, with the part of `Room` that MiniWorldEnv uses."""

    def __init__(self, index: RoomIndex, low: np.ndarray, high: np.ndarray):
        self.index = index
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
    def __init__(self, color: str):
        super().__init__(color)
        self.color = color


def middle(entity: Any) -> np.ndarray:
    """MiniWorld positions entities by the middle of their underside."""
    return entity.pos + _UP * entity.height / 2


class CubeWorld(MiniWorldEnv):
    """Eight equal rooms; the goal room opens only through one locked door.

    Every other shared wall has an opening with `door_probability`. Rooms that
    end up cut off are never given the agent, a key, or the goal.
    """

    AGENT_RADIUS = 0.25
    WALL = 0.2
    DOORWAY = 1.2
    PANEL = 0.1  # Thickness of the locked door.
    REACH = 1.4  # Interaction range, and how close counts as reaching the goal.
    AIM = math.radians(20)
    MAX_ACCEL = 1.0  # m/s^2
    MAX_TURN_ACCEL = 3.0  # rad/s^2

    def __init__(
        self,
        rig: RigConfig = RigConfig(),
        room_size: float = 3.6,
        door_probability: float = 0.5,
        distractor_keys: int = 0,
        **kwargs: Any,
    ):
        if room_size < 3.0:
            raise ValueError("room_size must be at least 3 m to keep objects clear of the doors")
        if not 0 < door_probability <= 1:
            raise ValueError("door_probability must be in (0, 1]")
        if not 0 <= distractor_keys < len(LOCK_COLORS):
            raise ValueError(f"distractor_keys must be in 0..{len(LOCK_COLORS) - 1}")
        self.rig = rig
        self.room_size = room_size
        self.door_probability = door_probability
        self.distractor_keys = distractor_keys
        super().__init__(obs_width=rig.width, obs_height=rig.height, **kwargs)

    # --- Layout -----------------------------------------------------------

    def _gen_world(self) -> None:
        rng = self.np_random
        pitch = self.room_size + self.WALL
        half = np.full(3, self.room_size / 2)
        self.cells: Dict[RoomIndex, CubeRoom] = {}
        for index in CELLS:
            center = (np.array(index) - 0.5) * pitch
            self.cells[index] = CubeRoom(index, center - half, center + half)
        self.rooms = list(self.cells.values())

        openings, locked, self.reachable = self._draw_connections()
        self.doorways = [self._place_doorway(a, b) for a, b in openings]
        self.locked_doorway = self._place_doorway(*locked)
        self._build_walls()

        # The goal room is a dead end, so the key can only be on this side.
        side = sorted(self.reachable - {self._goal_index})
        start, key = (side[i] for i in rng.permutation(len(side))[:2])
        self.start_room, self.key_room = self.cells[start], self.cells[key]
        self.goal_room = self.cells[self._goal_index]

        colors = list(rng.permutation(LOCK_COLORS))
        self.lock_color = str(colors.pop())
        size = np.full(3, self.DOORWAY)
        size[self.locked_doorway.axis] = self.PANEL
        self.door = Box(self.lock_color, size=size)
        self._place(self.door, self.locked_doorway.center, heading=0.0)

        self._place_clear(ColoredKey(self.lock_color), self.key_room)
        for _ in range(self.distractor_keys):
            room = self.cells[side[rng.integers(len(side))]]
            self._place_clear(ColoredKey(str(colors.pop())), room)
        self.goal = Box("green", size=0.5)
        self._place_clear(self.goal, self.goal_room)

        self.agent.radius = self.AGENT_RADIUS
        self.agent.height = 0.0  # Its position is the camera, not a floor point.
        self._place_clear(self.agent, self.start_room)

    def _draw_connections(self):
        """Random openings, the locked connection, and the rooms they reach."""
        rng = self.np_random
        shared = [
            (a, b) for a, b in itertools.combinations(CELLS, 2)
            if sum(abs(p - q) for p, q in zip(a, b)) == 1
        ]
        while True:
            self._goal_index = CELLS[rng.integers(len(CELLS))]
            around_goal = [pair for pair in shared if self._goal_index in pair]
            locked = around_goal[rng.integers(len(around_goal))]
            openings = [
                pair for pair in shared
                if pair not in around_goal and rng.random() < self.door_probability
            ]
            entrance = locked[0] if locked[1] == self._goal_index else locked[1]
            reached = self._connected(entrance, openings)
            if len(reached) >= 2:  # Separate rooms for the agent and the key.
                return openings, locked, reached | {self._goal_index}

    @staticmethod
    def _connected(start: RoomIndex, openings) -> Set[RoomIndex]:
        reached, waiting = {start}, [start]
        while waiting:
            here = waiting.pop()
            for pair in openings:
                if here in pair:
                    other = pair[0] if pair[1] == here else pair[1]
                    if other not in reached:
                        reached.add(other)
                        waiting.append(other)
        return reached

    def _place_doorway(self, a: RoomIndex, b: RoomIndex) -> Doorway:
        """Anywhere on the shared wall that keeps a narrow frame at its edges."""
        axis = next(i for i in range(3) if a[i] != b[i])
        room = self.cells[a]
        limit = self.room_size / 2 - self.DOORWAY / 2 - 0.15
        center = room.center + self.np_random.uniform(-limit, limit, size=3)
        center[axis] = 0.0  # The cube is centered on its inner walls.
        return Doorway((a, b), axis, center)

    def _build_walls(self) -> None:
        """Wall quads with their openings, and the same quads as solid boxes."""
        doorways = [*self.doorways, self.locked_doorway]
        for room in self.rooms:
            for axis, facing in itertools.product(range(3), (1, -1)):
                low, high = room.low.copy(), room.high.copy()
                low[axis] = high[axis] = room.low[axis] if facing > 0 else room.high[axis]
                door = next(
                    (
                        d for d in doorways
                        if d.axis == axis and room.index in d.rooms
                        and (room.index[axis] == 1) == (facing > 0)
                    ),
                    None,
                )
                for part_low, part_high in self._around(low, high, axis, door):
                    room.add_quad(part_low, part_high, axis, facing)
        for door in doorways:  # The four faces through the thickness of the wall.
            low, high = door.center - self.DOORWAY / 2, door.center + self.DOORWAY / 2
            low[door.axis], high[door.axis] = -self.WALL / 2, self.WALL / 2
            for axis in range(3):
                if axis == door.axis:
                    continue
                for facing, side in ((1, low), (-1, high)):
                    a, b = low.copy(), high.copy()
                    a[axis] = b[axis] = side[axis]
                    self.cells[door.rooms[0]].add_quad(a, b, axis, facing)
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
        doors = [d.center for d in (*self.doorways, self.locked_doorway)]
        others = [middle(e) for e in self.entities if e is not self.door]
        for _ in range(10000):
            spot = self.np_random.uniform(room.low + margin, room.high - margin)
            clear_of_doors = all(np.linalg.norm(spot - d) >= 1.1 for d in doors)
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
        keys = [
            (float(np.linalg.norm(middle(e) - self.agent.pos)), e)
            for e in self.entities if isinstance(e, ColoredKey)
        ]
        for distance, key in sorted(keys, key=lambda item: item[0]):
            if self._aimed_at(middle(key), distance):
                self.entities.remove(key)
                self.agent.carrying = key
                return True
        return False

    def toggle(self) -> bool:
        door, carried = self.door, self.agent.carrying
        if door not in self.entities or carried is None or carried.color != self.lock_color:
            return False
        if not self._aimed_at(middle(door), self._entity_distance(door, self.agent.pos)):
            return False
        self.entities.remove(door)
        return True

    def drop(self) -> bool:
        """Leave the key hanging in the air one meter ahead."""
        key = self.agent.carrying
        if key is None:
            return False
        path = [self.agent.pos + self.agent.dir_vec * d for d in np.linspace(0.2, 1.0, 9)]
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
