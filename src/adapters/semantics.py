"""2D color/shape detections lifted into persistent map entities.

The TSDF stores geometry only, so object identity is tracked separately: detect
in the left image, unproject through metric depth, associate in world space.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np

from ..core.mental_map import DoorState, EntityType, MentalMapState, SemanticEntity

# MiniGrid color indices, with OpenCV hue ranges (0..179).
RED, GREEN, BLUE, PURPLE, YELLOW = 0, 1, 2, 3, 4
_HUES = {
    RED: ((0, 9), (171, 179)),
    YELLOW: ((22, 38),),
    GREEN: ((48, 75),),
    BLUE: ((110, 126),),
    PURPLE: ((127, 150),),
}


@dataclass
class Detection:
    entity_type: EntityType
    color: int
    position: np.ndarray  # World xyz of the visible part's center.
    footprint: np.ndarray  # (N, 2) world xy samples.
    complete: bool  # Not cut off by the image border.


@dataclass
class CameraView:
    """One registered RGB-D frame in the map's floor-at-zero, Z-up world."""

    rgb: np.ndarray
    depth: np.ndarray
    pose: np.ndarray
    intrinsics: np.ndarray

    def unproject(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        z = self.depth[rows, cols].astype(np.float64)
        k = self.intrinsics
        points = np.stack([(cols - k[0, 2]) * z / k[0, 0], (rows - k[1, 2]) * z / k[1, 1], z])
        return (self.pose[:3, :3] @ points).T + self.pose[:3, 3]

    def exposes(
        self, point: np.ndarray, margin_px: int, slack: float, max_range_m: float
    ) -> bool:
        """True if nothing hides `point` and an object there could not be missed.

        Points beyond `max_range_m` never qualify: the detector itself is blind
        out there, so not detecting something is no evidence of its absence.
        """
        x, y, z = self.pose[:3, :3].T @ (point - self.pose[:3, 3])
        if not 0.3 < z < max_range_m:
            return False
        k = self.intrinsics
        u, v = round(k[0, 0] * x / z + k[0, 2]), round(k[1, 1] * y / z + k[1, 2])
        height, width = self.depth.shape
        if not (margin_px <= u < width - margin_px and margin_px <= v < height - margin_px):
            return False
        patch = self.depth[v - 2 : v + 3, u - 2 : u + 3]
        patch = patch[patch > 0]
        return len(patch) > 0 and float(np.median(patch)) > z - slack


class ColorShapeDetector:
    """Saturated single-hue blobs, classified by metric height.

    A colored panel is a door locked with that color; the environment has no
    other cue for lock state, and an opened door is simply gone.
    """

    def __init__(
        self,
        min_pixels: int = 60,
        min_saturation: int = 90,
        min_value: int = 40,
        max_range_m: float = 5.0,
        door_height_m: float = 0.8,
        key_height_m: float = 0.4,
    ):
        self.min_pixels = min_pixels
        self.lower = (min_saturation, min_value)
        self.max_range_m = max_range_m
        self.door_height_m = door_height_m
        self.key_height_m = key_height_m

    def __call__(self, view: CameraView) -> List[Detection]:
        hsv = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV)
        detections = []
        for color, ranges in _HUES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in ranges:
                mask |= cv2.inRange(hsv, (low, *self.lower), (high, 255, 255))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for index in range(1, count):
                if stats[index, cv2.CC_STAT_AREA] < self.min_pixels:
                    continue
                detection = self._lift(view, labels, stats[index], index, color)
                if detection is not None:
                    detections.append(detection)
        return detections

    def _lift(
        self, view: CameraView, labels: np.ndarray, stat: np.ndarray, index: int, color: int
    ) -> Optional[Detection]:
        x, y, w, h = (int(v) for v in stat[:4])
        rows, cols = np.nonzero(labels[y : y + h, x : x + w] == index)
        if len(rows) > 2000:
            keep = np.linspace(0, len(rows) - 1, 2000).astype(int)
            rows, cols = rows[keep], cols[keep]
        rows, cols = rows + y, cols + x
        depth = view.depth[rows, cols]
        valid = (depth > 0) & (depth < self.max_range_m)
        if valid.sum() < max(10, 0.3 * len(rows)):
            return None
        points = view.unproject(rows[valid], cols[valid])

        # Silhouette pixels mix in background depth; robust extents ignore them.
        top = float(np.percentile(points[:, 2], 95))
        if top > self.door_height_m:
            kind = EntityType.DOOR
        elif color == GREEN:
            kind = EntityType.GOAL
        elif top < self.key_height_m:
            kind = EntityType.KEY
        else:
            return None

        low, high = np.percentile(points[:, :2], [3, 97], axis=0)
        inside = ((points[:, :2] >= low) & (points[:, :2] <= high)).all(axis=1)
        center = np.array([*(low + high) / 2, float(np.median(points[:, 2]))])
        height, width = view.depth.shape
        complete = x > 1 and x + w < width - 1
        if kind != EntityType.DOOR:
            complete = complete and y > 1 and y + h < height - 1
        return Detection(kind, color, center, points[inside, :2], complete)


@dataclass
class _Track:
    entity_type: EntityType
    color: int
    position: np.ndarray
    extent: float
    complete: bool
    hits: int = 1
    misses: int = 0
    last_seen_step: int = 0


class SemanticTracker:
    """Nearest-neighbor association with N-frame confirmation and removal."""

    def __init__(
        self,
        gate_m: float = 0.35,
        door_gate_m: float = 0.9,
        persistence: int = 3,
        absence_range_m: float = 3.5,
    ):
        self.absence_range_m = absence_range_m
        self.gate_m = gate_m
        self.door_gate_m = door_gate_m
        self.persistence = persistence
        self.tracks: List[_Track] = []

    def reset(self) -> None:
        self.tracks.clear()

    def update(self, view: CameraView, detections: List[Detection], step: int) -> None:
        matched: Set[int] = set()
        for detection in detections:
            track = self._match(detection)
            extent = float(np.ptp(detection.footprint, axis=0).max())
            if track is None:
                track = _Track(
                    detection.entity_type, detection.color, detection.position, extent,
                    detection.complete,
                )
                self.tracks.append(track)
            else:
                if id(track) not in matched:
                    track.hits += 1
                # A clipped or occluded sighting has a biased center; keep the
                # best full one and only refine it with comparable sightings.
                better = detection.complete >= track.complete and extent >= 0.8 * track.extent
                if better:
                    track.position = detection.position
                    track.extent = max(track.extent, extent)
                    track.complete = detection.complete
            matched.add(id(track))
            track.misses = 0
            track.last_seen_step = step

        for track in self.tracks:
            if id(track) not in matched and view.exposes(
                track.position, 30, 0.3, self.absence_range_m
            ):
                track.misses += 1
        self.tracks = [t for t in self.tracks if t.misses < self.persistence]

    def _match(self, detection: Detection) -> Optional[_Track]:
        gate = self.door_gate_m if detection.entity_type == EntityType.DOOR else self.gate_m
        nearest, best = None, gate
        for track in self.tracks:
            if (track.entity_type, track.color) != (detection.entity_type, detection.color):
                continue
            distance = math.dist(track.position[:2], detection.position[:2])
            if distance <= best:
                nearest, best = track, distance
        return nearest

    def forget_nearest(self, entity_type: EntityType, color: int, xy: Tuple[float, float]) -> None:
        """The gripper took this object, so its last sighting is obsolete."""
        same = [t for t in self.tracks if (t.entity_type, t.color) == (entity_type, color)]
        if same:
            gone = min(same, key=lambda t: math.dist(t.position[:2], xy))
            self.tracks = [t for t in self.tracks if t is not gone]

    def write_entities(self, state: MentalMapState) -> None:
        """Replace the map's entities with the confirmed tracks."""
        state.entities.clear()
        for track in self.tracks:
            if track.hits < self.persistence:
                continue
            cell = state.world_to_grid(*track.position[:2])
            if not state.in_bounds(cell):
                continue
            locked = DoorState.LOCKED if track.entity_type == EntityType.DOOR else 0
            state.entities[cell] = SemanticEntity(
                entity_type=track.entity_type,
                color=track.color,
                state=int(locked),
                grid_pos=cell,
                world_pos=tuple(float(v) for v in track.position),
                last_seen_step=track.last_seen_step,
                confidence=min(1.0, track.hits / 10),
            )
