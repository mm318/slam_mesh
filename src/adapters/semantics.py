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

# MiniGrid's color indices, and more after its last one, 5 for grey.
RED, GREEN, BLUE, PURPLE, YELLOW, ORANGE, CYAN, PINK = 0, 1, 2, 3, 4, 6, 7, 8
COLOR_INDEX = {
    "red": RED, "green": GREEN, "blue": BLUE, "purple": PURPLE, "yellow": YELLOW,
    "orange": ORANGE, "cyan": CYAN, "pink": PINK,
}
_HUES = {  # OpenCV hue ranges (0..179).
    RED: ((0, 8), (173, 179)),
    ORANGE: ((10, 20),),
    YELLOW: ((24, 38),),
    GREEN: ((48, 75),),
    CYAN: ((82, 98),),
    BLUE: ((110, 126),),
    PURPLE: ((127, 148),),
    PINK: ((152, 170),),
}


@dataclass
class Detection:
    entity_type: Optional[EntityType]  # None if too little shows to tell.
    color: int
    position: np.ndarray  # World xyz of the visible part's center.
    extent: float  # Longest side of the visible part's world bounding box.
    complete: bool  # Neither cut off by the image border nor partly hidden.


@dataclass
class CameraView:
    """One registered RGB-D frame in the map's Z-up world."""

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
    """Saturated single-hue blobs, classified by metric size.

    Size does not depend on where an object is or which way it faces, so it
    works for doors in floors and ceilings too. A colored panel is a door locked
    with that color; the environment has no other cue for lock state, and an
    opened door is simply gone.
    """

    def __init__(
        self,
        min_pixels: int = 60,
        min_saturation: int = 90,
        min_value: int = 40,
        max_range_m: float = 5.0,
        door_size_m: Tuple[float, float] = (0.8, 0.55),
        door_thickness_m: float = 0.25,
        max_size_m: float = 1.8,
        key_size_m: Tuple[float, float] = (1.0, 0.5),
        key_min_m: float = 0.45,
        occluder_gap_m: float = 0.25,
    ):
        self.min_pixels = min_pixels
        self.lower = (min_saturation, min_value)
        self.max_range_m = max_range_m
        # Longest and second longest sides: at least this for doors, at most
        # this for keys.
        self.door_size_m = door_size_m
        self.door_thickness_m = door_thickness_m
        # Nothing is larger, across the corners of a door. A sliver at the border of
        # the image can seem to be, as many of its pixels have the background's depth.
        self.max_size_m = max_size_m
        self.key_size_m = key_size_m
        # A key pointing at the camera shows only its tip, 0.4 m from its center.
        self.key_min_m = key_min_m
        self.occluder_gap_m = occluder_gap_m

    def __call__(self, view: CameraView) -> List[Detection]:
        hsv = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV)
        detections: List[Detection] = []
        for color, ranges in _HUES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in ranges:
                mask |= cv2.inRange(hsv, (low, *self.lower), (high, 255, 255))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for index in range(1, count):
                if stats[index, cv2.CC_STAT_AREA] < self.min_pixels:
                    continue
                for blob in self._split(view, labels, stats[index], index):
                    detection = self._lift(view, *blob, color)
                    if detection is not None:
                        detections.append(detection)
        return detections

    def _split(
        self, view: CameraView, labels: np.ndarray, stat: np.ndarray, index: int
    ) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        """Separate objects of one color that overlap in the image, such as a
        key in front of its door, where the depth jumps between neighbors.

        Returns (labels, stats, index) per object.
        """
        x, y, w, h = (int(v) for v in stat[:4])
        window = np.s_[y : y + h, x : x + w]
        depth = np.where(labels[window] == index, view.depth[window], 0.0)
        known = depth > 0
        # Pixels sit at even coordinates and the links between them at odd ones.
        graph = np.zeros((2 * h - 1, 2 * w - 1), dtype=np.uint8)
        graph[::2, ::2] = known
        for links, a, b in (
            (np.s_[::2, 1::2], np.s_[:, :-1], np.s_[:, 1:]),
            (np.s_[1::2, ::2], np.s_[:-1], np.s_[1:]),
        ):
            graph[links] = known[a] & known[b] & (np.abs(depth[a] - depth[b]) < self.occluder_gap_m)
        _, parts = cv2.connectedComponents(graph, connectivity=4)
        parts = parts[::2, ::2]
        sizes = np.bincount(parts.ravel())
        large = [i for i in range(1, len(sizes)) if sizes[i] >= self.min_pixels]
        if len(large) < 2:
            return [(labels, stat, index)]
        whole = np.zeros_like(labels)
        whole[window] = parts
        return [
            (whole, np.array([bx + x, by + y, bw, bh]), i)
            for i in large
            for bx, by, bw, bh in [cv2.boundingRect((parts == i).astype(np.uint8))]
        ]

    def _lift(
        self, view: CameraView, labels: np.ndarray, stat: np.ndarray, index: int, color: int
    ) -> Optional[Detection]:
        x, y, w, h = (int(v) for v in stat[:4])
        blob = (labels[y : y + h, x : x + w] == index).astype(np.uint8)
        # Outline pixels have the object's color but often the background's
        # depth, and make up much of a thin object. Measure without them.
        core = cv2.erode(blob, np.ones((3, 3), np.uint8), borderValue=0)
        rows, cols = np.nonzero(core if core.sum() >= self.min_pixels // 2 else blob)
        if len(rows) > 2000:
            keep = np.linspace(0, len(rows) - 1, 2000).astype(int)
            rows, cols = rows[keep], cols[keep]
        rows, cols = rows + y, cols + x
        depth = view.depth[rows, cols]
        valid = (depth > 0) & (depth < self.max_range_m)
        if valid.sum() < max(10, 0.3 * len(rows)):
            return None
        points = view.unproject(rows[valid], cols[valid])

        height, width = view.depth.shape
        inside = x > 1 and y > 1 and x + w < width - 1 and y + h < height - 1
        complete = inside and not self._occluded(view, labels, stat, index, depth[valid])

        longest, middle, thickness = self._sides(points)
        if longest > self.max_size_m:
            return None
        flat = thickness <= self.door_thickness_m
        kind = None  # Possibly just a corner of a door.
        if color == GREEN:
            kind = EntityType.GOAL
        elif flat and longest >= self.door_size_m[0] and middle >= self.door_size_m[1]:
            kind = EntityType.DOOR
        elif (
            complete and self.key_min_m <= longest <= self.key_size_m[0]
            and middle <= self.key_size_m[1]
        ):
            kind = EntityType.KEY

        # Silhouette pixels mix in background depth; robust extents ignore them.
        low, high = np.percentile(points, [3, 97], axis=0)
        return Detection(kind, color, (low + high) / 2, float((high - low).max()), complete)

    @staticmethod
    def _sides(points: np.ndarray) -> np.ndarray:
        """Sides of the points' oriented bounding box, longest first."""
        centered = points - np.median(points, axis=0)
        near = np.abs(centered).max(axis=1) < 3 * np.median(np.abs(centered).max(axis=1)) + 1e-6
        _, axes = np.linalg.eigh(np.cov(centered[near].T))
        low, high = np.percentile(centered @ axes, [3, 97], axis=0)
        return np.sort(high - low)[::-1]

    def _occluded(
        self, view: CameraView, labels: np.ndarray, stat: np.ndarray, index: int, depth: np.ndarray
    ) -> bool:
        """Whether something closer to the camera touches the blob's outline."""
        x, y, w, h = (int(v) for v in stat[:4])
        pad = 4
        window = np.s_[max(y - pad, 0) : y + h + pad, max(x - pad, 0) : x + w + pad]
        blob = (labels[window] == index).astype(np.uint8)
        ring = cv2.dilate(blob, np.ones((2 * pad + 1,) * 2, np.uint8)) > blob
        around = view.depth[window][ring]
        closer = (around > 0) & (around < np.percentile(depth, 5) - self.occluder_gap_m)
        return float(closer.mean()) > 0.03 if len(around) else False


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


@dataclass
class _Glimpse:
    """Something too clipped, hidden, or oddly sized to identify so far."""

    color: int
    position: np.ndarray
    misses: int = 0
    full_views: int = 0  # Places from which it was seen whole and not recognized.
    seen_from: Optional[np.ndarray] = None  # The last of them.


class SemanticTracker:
    """Nearest-neighbor association with N-frame confirmation and removal."""

    def __init__(
        self,
        gate_m: float = 0.35,
        door_gate_m: float = 0.9,
        persistence: int = 3,
        absence_range_m: float = 3.5,
        glimpse_gate_m: float = 1.0,
    ):
        self.glimpse_gate_m = glimpse_gate_m
        self.absence_range_m = absence_range_m
        self.gate_m = gate_m
        self.door_gate_m = door_gate_m
        self.persistence = persistence
        self.tracks: List[_Track] = []
        self.glimpses: List[_Glimpse] = []

    def reset(self) -> None:
        self.tracks.clear()
        self.glimpses.clear()

    def update(self, view: CameraView, detections: List[Detection], step: int) -> None:
        matched: Set[int] = set()
        for detection in detections:
            if detection.entity_type is None:
                # Not enough to tell what it is, but enough to show that an
                # object of this color known to be here has not gone away.
                near = [
                    t for t in self.tracks
                    if t.color == detection.color
                    and math.dist(t.position, detection.position) <= self.gate_m + t.extent / 2
                ]
                for track in near:
                    matched.add(id(track))
                    track.misses = 0
                if not near:
                    matched.add(id(self._glimpse(detection, view.pose[:3, 3])))
                continue
            track = self._match(detection)
            extent = detection.extent
            if track is None:
                track = _Track(
                    detection.entity_type, detection.color, detection.position, extent,
                    detection.complete,
                )
                self.tracks.append(track)
            else:
                if id(track) not in matched:
                    track.hits += 1
                # A clipped or occluded sighting has a biased center, so the
                # first full one replaces it whatever their sizes. After that
                # only comparable sightings refine the position.
                if detection.complete and not track.complete:
                    track.position, track.extent, track.complete = detection.position, extent, True
                elif detection.complete == track.complete and extent >= 0.8 * track.extent:
                    track.position = detection.position
                    track.extent = max(track.extent, extent)
            matched.add(id(track))
            track.misses = 0
            track.last_seen_step = step

        for track in self.tracks:
            if id(track) not in matched and view.exposes(
                track.position, 30, 0.3, self.absence_range_m
            ):
                track.misses += 1
        self.tracks = [t for t in self.tracks if t.misses < self.persistence]

        for glimpse in self.glimpses:
            if id(glimpse) not in matched and view.exposes(
                glimpse.position, 30, 0.3, self.absence_range_m
            ):
                glimpse.misses += 1
        self.glimpses = [
            g for g in self.glimpses
            if g.misses < self.persistence
            and not any(
                t.hits >= self.persistence
                and t.color == g.color
                and math.dist(t.position, g.position) <= self.glimpse_gate_m
                for t in self.tracks
            )
        ]

    def _glimpse(self, detection: Detection, eye: np.ndarray) -> _Glimpse:
        """Remember an unidentified sighting, or refresh the one already there."""
        for glimpse in self.glimpses:
            if (
                glimpse.color == detection.color
                and math.dist(glimpse.position, detection.position) <= self.glimpse_gate_m
            ):
                break
        else:
            glimpse = _Glimpse(detection.color, detection.position)
            self.glimpses.append(glimpse)
        glimpse.position = detection.position
        glimpse.misses = 0
        # Another look from the same place cannot settle what it is.
        moved = glimpse.seen_from is None or math.dist(eye, glimpse.seen_from) > self.gate_m
        if detection.complete and moved:
            glimpse.full_views += 1
            glimpse.seen_from = eye.copy()
        return glimpse

    def _match(self, detection: Detection) -> Optional[_Track]:
        gate = self.door_gate_m if detection.entity_type == EntityType.DOOR else self.gate_m
        nearest, best = None, gate
        for track in self.tracks:
            if (track.entity_type, track.color) != (detection.entity_type, detection.color):
                continue
            distance = math.dist(track.position, detection.position)
            if distance <= best:
                nearest, best = track, distance
        return nearest

    def forget_nearest(self, entity_type: EntityType, color: int, point: np.ndarray) -> None:
        """The gripper took this object, so its last sighting is obsolete."""
        same = [t for t in self.tracks if (t.entity_type, t.color) == (entity_type, color)]
        if same:
            gone = min(same, key=lambda t: math.dist(t.position, point))
            self.tracks = [t for t in self.tracks if t is not gone]

    def remember(
        self, entity_type: EntityType, color: int, position: np.ndarray, extent: float, step: int
    ) -> None:
        """The gripper put this object here, whether or not it can be recognized."""
        self.tracks.append(
            _Track(entity_type, color, position, extent, True, self.persistence, 0, step)
        )

    def write_entities(self, state: MentalMapState) -> None:
        """Replace the map's entities with the confirmed tracks.

        Glimpses and tracks still short of confirmation are worth another look.
        """
        doubtful = [g for g in self.glimpses if g.full_views < 2 * self.persistence]
        doubtful += [t for t in self.tracks if t.hits < self.persistence]
        state.unidentified = [tuple(float(v) for v in d.position) for d in doubtful]
        state.entities.clear()
        for track in self.tracks:
            if track.hits < self.persistence:
                continue
            cell = state.world_to_grid(*track.position)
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
