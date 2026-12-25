"""3D MiniWorld task: find the key, open the locked door, reach the goal.

Adds what a stereo-inertial rig needs on top of MiniWorld: a calibrated stereo
pair, float depth, and smooth continuous motion simulated at the IMU rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import pyglet

# Render through EGL so no window or X server is needed; must precede any
# pyglet.gl import, which miniworld performs.
pyglet.options["headless"] = True

from ctypes import POINTER, c_float  # noqa: E402

from miniworld.entity import Box, Key  # noqa: E402
from miniworld.math import intersect_circle_segs  # noqa: E402
from miniworld.miniworld import MiniWorldEnv  # noqa: E402
from pyglet.gl import (  # noqa: E402
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_COMPONENT,
    GL_FLOAT,
    GL_FRAMEBUFFER,
    GL_MODELVIEW,
    GL_PACK_ALIGNMENT,
    GL_PROJECTION,
    glBindFramebuffer,
    glClear,
    glClearColor,
    glClearDepth,
    glLoadIdentity,
    glMatrixMode,
    glPixelStorei,
    glReadPixels,
    gluLookAt,
    gluPerspective,
)

# Grey is indistinguishable from the walls and green is reserved for the goal.
LOCK_COLORS = ("red", "blue", "purple", "yellow")
_Z_NEAR, _Z_FAR = 0.05, 50.0
_UP = np.array([0.0, 1.0, 0.0])


@dataclass(frozen=True)
class RigConfig:
    width: int = 640
    height: int = 480
    fov_y_deg: float = 60.0
    baseline_m: float = 0.1
    camera_height_m: float = 1.2
    camera_pitch_deg: float = -20.0
    imu_rate_hz: int = 200

    @property
    def intrinsics(self) -> np.ndarray:
        focal = self.height / 2 / math.tan(math.radians(self.fov_y_deg) / 2)
        return np.array(
            [[focal, 0, self.width / 2], [0, focal, self.height / 2], [0, 0, 1]], dtype=float
        )


class ColoredKey(Key):
    def __init__(self, color: str):
        super().__init__(color)
        self.color = color


class LockedDoor(Box):
    """A colored panel filling a doorway; `size` is (x, height, z) extents."""

    def distance_to(self, pos: np.ndarray) -> float:
        dx = max(abs(pos[0] - self.pos[0]) - self.size[0] / 2, 0.0)
        dz = max(abs(pos[2] - self.pos[2]) - self.size[2] / 2, 0.0)
        return math.hypot(dx, dz)


class KeyDoorWorld(MiniWorldEnv):
    """Hub room with an open doorway to the key room and a locked goal room."""

    AGENT_RADIUS = 0.25
    WALL = 0.2
    DOORWAY = 1.2
    DOOR_HEIGHT = 2.0
    REACH = 1.4  # Interaction range, and how close counts as reaching the goal.
    AIM = math.radians(20)
    MAX_ACCEL = 1.0  # m/s^2
    MAX_YAW_ACCEL = 3.0  # rad/s^2

    def __init__(self, rig: RigConfig = RigConfig(), distractor_keys: int = 0, **kwargs: Any):
        self.rig = rig
        self.distractor_keys = distractor_keys
        super().__init__(obs_width=rig.width, obs_height=rig.height, **kwargs)

    # --- Layout -----------------------------------------------------------

    def _gen_world(self) -> None:
        rng = self.np_random
        self._doorways: List[Tuple[float, float]] = []
        textures = dict(
            wall_tex="rock", floor_tex="asphalt", ceil_tex="stucco", wall_height=2.6
        )
        half_x, half_z = rng.uniform(1.9, 2.4, size=2)
        self.hub = self.add_rect_room(-half_x, half_x, -half_z, half_z, **textures)

        sides = rng.permutation(4)[:2]
        self.key_room, _ = self._attach(sides[0], half_x, half_z, textures)
        self.goal_room, doorway = self._attach(sides[1], half_x, half_z, textures)

        colors = list(rng.permutation(LOCK_COLORS))
        self.lock_color = str(colors.pop())
        along_x = sides[1] % 2 == 1
        panel = (self.DOORWAY, self.DOOR_HEIGHT, 0.1)
        self.door = LockedDoor(self.lock_color, size=panel if along_x else panel[::-1])
        self.place_entity(self.door, pos=np.array([doorway[0], 0.0, doorway[1]]), dir=0.0)

        self._place_clear(ColoredKey(self.lock_color), self.key_room, margin=0.7)
        for _ in range(self.distractor_keys):
            self._place_clear(ColoredKey(str(colors.pop())), self.hub, margin=0.7)
        self.goal = Box("green", size=0.5)
        self._place_clear(self.goal, self.goal_room, margin=0.7)

        self.agent.radius = self.AGENT_RADIUS
        self._place_clear(self.agent, self.hub, margin=0.6)

    def _attach(self, side: int, half_x: float, half_z: float, textures: dict):
        """Add a room beyond hub side 0=E, 1=N(-z), 2=W, 3=S(+z), with a doorway."""
        rng = self.np_random
        depth = rng.uniform(3.4, 4.2)
        lateral = half_z if side % 2 == 0 else half_x
        sign = 1.0 if side in (0, 3) else -1.0
        near = (half_x if side % 2 == 0 else half_z) + self.WALL
        limit = lateral - self.DOORWAY / 2 - 0.3
        center = rng.uniform(-limit, limit)
        lo, hi = sorted((sign * near, sign * (near + depth)))
        span = (center - self.DOORWAY / 2, center + self.DOORWAY / 2)
        door_line = sign * (near - self.WALL / 2)
        if side % 2 == 0:
            room = self.add_rect_room(lo, hi, -lateral, lateral, **textures)
            self.connect_rooms(
                self.hub, room, min_z=span[0], max_z=span[1], max_y=self.DOOR_HEIGHT
            )
            doorway = (door_line, center)
        else:
            room = self.add_rect_room(-lateral, lateral, lo, hi, **textures)
            self.connect_rooms(
                self.hub, room, min_x=span[0], max_x=span[1], max_y=self.DOOR_HEIGHT
            )
            doorway = (center, door_line)
        self._doorways.append(doorway)
        return room, doorway

    def _place_clear(self, entity, room, margin: float) -> None:
        """Random spot away from walls, doorways, and other entities."""
        for _ in range(1000):
            x = self.np_random.uniform(room.min_x + margin, room.max_x - margin)
            z = self.np_random.uniform(room.min_z + margin, room.max_z - margin)
            if any(math.hypot(x - dx, z - dz) < 1.1 for dx, dz in self._doorways):
                continue
            if any(
                math.hypot(x - e.pos[0], z - e.pos[2]) < 0.9
                for e in self.entities
                if not isinstance(e, LockedDoor)
            ):
                continue
            self.place_entity(entity, pos=np.array([x, 0.0, z]))
            return
        raise RuntimeError("could not place an entity")

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        self._forward_speed = self._yaw_rate = 0.0
        self.collisions = 0
        self._in_contact = False
        return super().reset(seed=seed, options=options)

    # --- Motion -----------------------------------------------------------

    def simulate(self, forward: float, yaw_rate: float) -> None:
        """Advance one IMU period towards the commanded body velocities."""
        dt = 1.0 / self.rig.imu_rate_hz
        before = self._forward_speed, self._yaw_rate
        self._forward_speed += float(
            np.clip(forward - self._forward_speed, -self.MAX_ACCEL * dt, self.MAX_ACCEL * dt)
        )
        self._yaw_rate += float(
            np.clip(yaw_rate - self._yaw_rate, -self.MAX_YAW_ACCEL * dt, self.MAX_YAW_ACCEL * dt)
        )
        speed = (before[0] + self._forward_speed) / 2
        turn = (before[1] + self._yaw_rate) / 2 * dt

        heading = self.agent.dir + turn / 2
        step = speed * dt * np.array([math.cos(heading), 0.0, -math.sin(heading)])
        self.agent.dir += turn
        contact = bool(np.any(step)) and self._collides(self.agent.pos + step)
        if contact:
            self._forward_speed = 0.0
            self.collisions += not self._in_contact
        else:
            self.agent.pos = self.agent.pos + step
        self._in_contact = contact

    def _collides(self, pos: np.ndarray) -> bool:
        radius = self.agent.radius
        flat = np.array([pos[0], 0.0, pos[2]])
        if intersect_circle_segs(flat, radius, self.wall_segs):
            return True
        for entity in self.entities:
            if entity is self.agent:
                continue
            if isinstance(entity, LockedDoor):
                if entity.distance_to(pos) < radius:
                    return True
            elif math.hypot(pos[0] - entity.pos[0], pos[2] - entity.pos[2]) < (
                radius + entity.radius
            ):
                return True
        return False

    @property
    def is_moving(self) -> bool:
        return abs(self._forward_speed) > 1e-6 or abs(self._yaw_rate) > 1e-6

    # --- Interaction ------------------------------------------------------

    def _aimed_at(self, pos: np.ndarray, distance: float) -> bool:
        offset = pos - self.agent.pos
        bearing = math.atan2(-offset[2], offset[0]) - self.agent.dir
        bearing = math.remainder(bearing, 2 * math.pi)
        return distance <= self.REACH and abs(bearing) <= self.AIM

    def pickup(self) -> bool:
        if self.agent.carrying is not None:
            return False
        keys: List[Tuple[float, ColoredKey]] = [
            (float(np.linalg.norm(e.pos - self.agent.pos)), e)
            for e in self.entities
            if isinstance(e, ColoredKey)
        ]
        for distance, key in sorted(keys, key=lambda item: item[0]):
            if self._aimed_at(key.pos, distance):
                self.entities.remove(key)
                self.agent.carrying = key
                return True
        return False

    def toggle(self) -> bool:
        door = self.door
        carried = self.agent.carrying
        if door not in self.entities or carried is None or carried.color != self.lock_color:
            return False
        if not self._aimed_at(door.pos, door.distance_to(self.agent.pos)):
            return False
        self.entities.remove(door)
        return True

    def drop(self) -> bool:
        key = self.agent.carrying
        if key is None:
            return False
        spot = self.agent.pos + self.agent.dir_vec
        if intersect_circle_segs(spot, key.radius, self.wall_segs):
            return False
        key.pos = spot
        self.entities.append(key)
        self.agent.carrying = None
        return True

    @property
    def at_goal(self) -> bool:
        distance = float(np.linalg.norm(self.goal.pos - self.agent.pos))
        return distance <= self.REACH and self.goal_room.point_inside(self.agent.pos)

    # --- Sensors ----------------------------------------------------------

    def camera_pose(self) -> np.ndarray:
        """Left camera to world, OpenCV axes (x right, y down, z forward), Y-up world."""
        pitch = math.radians(self.rig.camera_pitch_deg)
        forward = self.agent.dir_vec * math.cos(pitch) + _UP * math.sin(pitch)
        right = self.agent.right_vec
        pose = np.eye(4)
        pose[:3, 0] = right
        pose[:3, 1] = np.cross(forward, right)
        pose[:3, 2] = forward
        pose[:3, 3] = self.agent.pos + _UP * self.rig.camera_height_m
        return pose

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
