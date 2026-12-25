"""3D MiniWorld -> MentalMapState through a live TSDF and projected semantics.

Pose and depth sources are independent, explicit choices:

* Mode 3A: ``pose_source="ground_truth"``, ``depth_source="simulator"``.
* Mode 3B: ``pose_source="basalt"``, ``depth_source="neural"``. The adapter then
  uses only stereo images, IMU, and gripper feedback.

Both produce the same world frame: Z-up, floor at z=0, origin below the first
camera, +X along its initial heading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..core.mental_map import (
    AgentState,
    CellState,
    EntityType,
    MentalMapState,
)
from ..nav.controller import VelocityCommand
from .base_adapter import StepOutcome
from .semantics import CameraView, ColorShapeDetector, SemanticTracker

_COLOR_INDEX = {"red": 0, "green": 1, "blue": 2, "purple": 3, "yellow": 4}
# Rotates the simulator's Y-up world into the map's Z-up world.
_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


@dataclass(frozen=True)
class SlamConfig:
    pose_source: str = "ground_truth"  # or "basalt"
    depth_source: str = "simulator"  # or "neural"

    # Companion pipeline settings (Basalt and Fast-FoundationStereo) and the
    # compiled-model cache. Used only by the live sources.
    companion_config: str = "../../slam_mesh/params/habitat-sim/pipeline.yaml"
    migraphx_cache: str = "../build/migraphx-cache"
    pose_timeout_ms: int = 2000
    # Up close a door panel shows too few features to track. Poses stay usable
    # for control, never for mapping, on inertial data alone for this long: 5 s,
    # enough to finish an approach. Drift stayed under 3 cm in simulation.
    coast_steps: int = 100
    coast_max_speed: float = 1.0

    control_rate_hz: int = 20  # Also the stereo rate.
    map_every: int = 4  # Control steps per depth integration and slice.
    # Skip integration while the camera has barely moved...
    min_translation_m: float = 0.05
    min_rotation_deg: float = 3.0
    # ...but never go longer than this many opportunities without one.
    max_skipped: int = 3
    # Integrations forced after an interaction, to observe its effect.
    refresh_after_interaction: int = 8

    cell_size: float = 0.08
    map_cells: int = 256
    voxel_size: float = 0.04
    sdf_trunc: float = 0.12
    max_weight: float = 12.0  # Low, so removed objects carve out quickly.
    min_weight: float = 3.0
    obstacle_band: float = 0.04
    # Flying-pixel filters: obstacle voxels per column, cells per component.
    min_obstacle_voxels: int = 3
    min_obstacle_cells: int = 4
    slice_z: Tuple[float, float] = (0.15, 1.35)
    pixel_stride: int = 6
    depth_range: Tuple[float, float] = (0.25, 5.0)

    warmup_steps: int = 20  # Stationary, for gravity initialization.
    scan_yaw_rate: float = 0.8  # Initial full turn; 0 disables it.

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "SlamConfig":
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown SLAM settings: {sorted(unknown)}")
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
        return cls(**values)


@dataclass
class _Frame:
    timestamp_ns: int
    left: np.ndarray
    right: Optional[np.ndarray]
    depth: Optional[np.ndarray]
    pose: Optional[np.ndarray]


def align_world(first_camera: np.ndarray) -> np.ndarray:
    """Yaw and translation that put the first camera at the origin, facing +X."""
    forward = first_camera[:3, 2]
    yaw = math.atan2(forward[1], forward[0])
    c, s = math.cos(-yaw), math.sin(-yaw)
    out = np.eye(4)
    out[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    out[:3, 3] = -out[:3, :3] @ first_camera[:3, 3]
    return out


def despeckle(occ: np.ndarray, min_cells: int) -> np.ndarray:
    """Free the obstacle components smaller than `min_cells` (flying pixels).

    This is an area opening. A structuring-element opening would also erase
    walls, which are only about two cells thick in the slice.
    """
    obstacle = (occ == CellState.OBSTACLE).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(obstacle, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < min_cells
    small[0] = False  # Background.
    out = occ.copy()
    out[small[labels]] = CellState.FREE
    return out


class MiniWorldSLAMAdapter:
    def __init__(self, env: Any, config: SlamConfig, config_dir: Path):
        if config.pose_source not in ("ground_truth", "basalt"):
            raise ValueError("pose_source must be ground_truth or basalt")
        if config.depth_source not in ("simulator", "neural"):
            raise ValueError("depth_source must be simulator or neural")
        try:
            from . import _slam_bridge
        except ImportError as error:
            raise RuntimeError(
                "The SLAM bridge is not built; see README.md, 'Build the 3D bridge'"
            ) from error

        self.bridge = _slam_bridge
        self.env = env
        self.config = config
        self.rig = env.rig
        self.intrinsics = env.rig.intrinsics
        self.volume = _slam_bridge.TsdfVolume(
            config.voxel_size, config.sdf_trunc, True, config.max_weight
        )
        self.detector = ColorShapeDetector(max_range_m=config.depth_range[1])
        self.tracker = SemanticTracker()
        self.sink: Optional[Any] = None

        self.live = config.pose_source == "basalt"
        self.pipeline = None
        self.neural = None
        self.session = None
        if self.live or config.depth_source == "neural":
            self.pipeline = self._pipeline_config(config_dir)
        if config.depth_source == "neural":
            self.neural = _slam_bridge.NeuralDepth(self.pipeline)

    def _pipeline_config(self, config_dir: Path):
        pipeline = self.bridge.PipelineConfig.load(
            str((config_dir / self.config.companion_config).resolve())
        )
        camera, k = pipeline.camera, self.intrinsics
        camera.width, camera.height = self.rig.width, self.rig.height
        camera.fx, camera.fy, camera.cx, camera.cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        camera.baseline = self.rig.baseline_m
        camera.rate = self.config.control_rate_hz
        camera.z_min, camera.z_max = self.config.depth_range
        pipeline.imu_rate = self.rig.imu_rate_hz
        pipeline.cache_dir = str((config_dir / self.config.migraphx_cache).resolve())
        pipeline.validate()
        return pipeline

    @property
    def collisions(self) -> int:
        """Body contacts so far; read by the evaluation harness only."""
        return self.env.collisions

    # --- Episode ----------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> MentalMapState:
        cfg = self.config
        self.env.reset(seed=seed)
        self.volume.clear()
        self.tracker.reset()
        if self.session is not None:
            self.session.finish()
        if self.live:
            self.session = self.bridge.SlamSession(self.pipeline)

        self._ticks = 0  # IMU periods since the episode began.
        self._frames: Deque[_Frame] = Deque(maxlen=8)
        self._alignment: Optional[np.ndarray] = None
        self._pose: Optional[np.ndarray] = None
        self._integrated_pose: Optional[np.ndarray] = None
        self._skipped = 0
        self._refresh = 0
        self._visited: List[Tuple[float, float]] = []
        self.localized = True
        self._unhealthy = 0  # Consecutive poses that failed the health check.
        self.tracking_lost_steps = 0
        self.integrations = 0

        half = cfg.map_cells // 2 * cfg.cell_size
        self.state = MentalMapState.empty(
            (cfg.map_cells, cfg.map_cells), cfg.cell_size, (-half, -half)
        )
        self._bootstrap()
        self.state.step_count = 0
        return self.state

    def _bootstrap(self) -> None:
        """Hold still for VIO initialization, then look around once."""
        for _ in range(max(self.config.warmup_steps, 2)):
            self._control_step(0.0, 0.0)
        if self.config.scan_yaw_rate:
            duration = 2 * math.pi / self.config.scan_yaw_rate
            for _ in range(round(duration * self.config.control_rate_hz)):
                self._control_step(0.0, self.config.scan_yaw_rate)
            for _ in range(self.config.control_rate_hz // 2):
                self._control_step(0.0, 0.0)
        if self._pose is None:
            raise RuntimeError("The pose source produced no estimate during warm-up")

    def step(self, action: VelocityCommand) -> StepOutcome:
        if action.interaction is not None:
            self._interact(action.interaction)
        self._control_step(action.forward, action.yaw_rate)
        done = self.env.at_goal
        return StepOutcome(reward=float(done), terminated=done)

    def close(self) -> None:
        if self.session is not None:
            self.session.finish()
        self.env.close()

    def _interact(self, kind: str) -> None:
        self._refresh = self.config.refresh_after_interaction
        before = self._inventory()
        {"PICKUP": self.env.pickup, "TOGGLE": self.env.toggle, "DROP": self.env.drop}[kind]()
        held = self._inventory()
        if held is not None and before is None:
            x, y, _ = self.state.agent.world_pos
            yaw = self.state.agent.yaw_rad
            self.tracker.forget_nearest(*held, (x + math.cos(yaw), y + math.sin(yaw)))

    def _inventory(self) -> Optional[Tuple[EntityType, int]]:
        """Gripper feedback."""
        held = self.env.agent.carrying
        return None if held is None else (EntityType.KEY, _COLOR_INDEX[held.color])

    # --- Perception -------------------------------------------------------

    def _control_step(self, forward: float, yaw_rate: float) -> None:
        cfg = self.config
        for _ in range(self.rig.imu_rate_hz // cfg.control_rate_hz):
            self.env.simulate(forward, yaw_rate)
            self._ticks += 1
            if self.session is not None:
                self.session.add_pose(self._time_ns(), self.env.camera_pose())

        self.state.step_count += 1
        mapping = self.state.step_count % cfg.map_every == 0
        self._capture(need_images=mapping)
        frame = self._localize()
        if self._pose is None or not self.localized:
            return
        self._update_agent()
        if self.sink is not None:
            self.sink.log_camera(self._pose)
        if mapping and frame is not None:
            self._map(frame)

    def _time_ns(self) -> int:
        return self._ticks * 1_000_000_000 // self.rig.imu_rate_hz

    def _capture(self, need_images: bool) -> None:
        camera = self.env.camera_pose()
        simulated_depth = self.config.depth_source == "simulator"
        if not (need_images or self.live):
            self._frames.append(_Frame(self._time_ns(), None, None, None, self._truth(camera)))
            return
        left, depth = self.env.render_camera(camera, with_depth=simulated_depth)
        right = None
        if self.live or not simulated_depth:
            right, _ = self.env.render_camera(self.env.stereo_pose(camera))
        pose = None if self.live else self._truth(camera)
        self._frames.append(_Frame(self._time_ns(), left, right, depth, pose))
        if self.live:
            self.session.add_stereo(self._time_ns(), left[..., ::-1], right[..., ::-1])

    def _truth(self, camera: np.ndarray) -> np.ndarray:
        """Mode 3A pose, expressed in the same frame VIO would report."""
        pose = np.eye(4)
        pose[:3, :3] = _Z_UP @ camera[:3, :3]
        pose[:3, 3] = _Z_UP @ camera[:3, 3]
        if self._alignment is None:
            self._alignment = align_world(pose)
        return self._above_floor(self._alignment @ pose)

    def _above_floor(self, pose: np.ndarray) -> np.ndarray:
        """The known mounting height turns camera-relative z into height."""
        out = pose.copy()
        out[2, 3] += self.rig.camera_height_m
        return out

    def _localize(self) -> Optional[_Frame]:
        """Newest frame whose pose is good enough to fuse, if any.

        `_pose` and `localized` also cover brief dropouts, for control only.
        """
        if not self.live:
            self._pose = self._frames[-1].pose
            return self._frames[-1]
        if len(self._frames) < 2:
            return None

        # The newest frame still lacks IMU lookahead, so ask for the one before.
        wanted = self._frames[-2].timestamp_ns
        estimate = self.session.wait_pose(wanted, self.config.pose_timeout_ms)
        if estimate is None:
            self.localized = False
            return None
        self._unhealthy = 0 if estimate.healthy else self._unhealthy + 1
        self.tracking_lost_steps += not estimate.healthy
        self.localized = estimate.healthy or (
            self._unhealthy <= self.config.coast_steps
            and bool(np.isfinite(estimate.pose).all())
            and estimate.speed <= self.config.coast_max_speed
        )
        if self.localized:
            self._pose = self._above_floor(estimate.pose)
        if not estimate.healthy:
            return None
        for frame in self._frames:
            if frame.timestamp_ns == estimate.timestamp_ns:
                frame.pose = self._pose
                return frame
        return None

    def _update_agent(self) -> None:
        x, y = float(self._pose[0, 3]), float(self._pose[1, 3])
        forward = self._pose[:3, 2]
        cell = self.state.ensure_contains(self.state.world_to_grid(x, y))
        self.state.agent = AgentState(
            grid_pos=cell,
            world_pos=(x, y, 0.0),
            yaw_rad=math.atan2(forward[1], forward[0]),
            cardinal_dir=None,
            inventory=self._inventory(),
        )
        last = self._visited[-1] if self._visited else None
        if last is None or math.dist(last, (x, y)) > self.config.cell_size / 2:
            self._visited.append((x, y))
        self._stamp_visited()

    def _should_integrate(self, pose: np.ndarray) -> bool:
        cfg = self.config
        if self._integrated_pose is None or self._skipped >= cfg.max_skipped:
            return True
        if self._refresh > 0:
            self._refresh -= 1
            return True
        delta = np.linalg.inv(self._integrated_pose) @ pose
        angle = math.acos(float(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1)))
        return (
            float(np.linalg.norm(delta[:3, 3])) >= cfg.min_translation_m
            or math.degrees(angle) >= cfg.min_rotation_deg
        )

    def _map(self, frame: _Frame) -> None:
        cfg = self.config
        if not self._should_integrate(frame.pose):
            self._skipped += 1
            return
        self._skipped = 0
        self._integrated_pose = frame.pose
        if self.neural is not None:
            frame.depth = self.neural.estimate(frame.left[..., ::-1], frame.right[..., ::-1])

        # Shift the sampling lattice each time so sparse rays cover everything.
        phase = self.integrations % (cfg.pixel_stride**2)
        self.volume.integrate(
            frame.depth, self.intrinsics, frame.pose, *cfg.depth_range, cfg.pixel_stride,
            (phase // cfg.pixel_stride, phase % cfg.pixel_stride),
        )
        self.integrations += 1

        self._slice()
        view = CameraView(frame.left, frame.depth, frame.pose, self.intrinsics)
        detections = self.detector(view)
        self.tracker.update(view, detections, self.state.step_count)
        self.tracker.write_entities(self.state)
        self._mark_doors()
        if self.sink is not None:
            mesh = (None, None)
            if self.integrations % 5 == 0:
                mesh = self.volume.mesh(cfg.min_weight)
            self.sink.log_world(self.intrinsics, frame.left, *mesh)

    def _slice(self) -> None:
        cfg = self.config
        cells = self.volume.slice(
            *cfg.slice_z, self.state.origin_world_xy, cfg.cell_size, self.state.occ.shape,
            cfg.min_weight, cfg.obstacle_band, cfg.min_obstacle_voxels,
        )
        self.state.occ = despeckle(cells, cfg.min_obstacle_cells)
        self._stamp_visited()

    def _stamp_visited(self) -> None:
        """Ground the body has stood on is free, whatever the slice says."""
        radius = self.env.AGENT_RADIUS / self.config.cell_size
        reach = math.floor(radius)
        span = np.arange(-reach, reach + 1)
        dx, dy = np.meshgrid(span, span, indexing="ij")
        disk = np.stack([dx, dy], axis=-1)[dx**2 + dy**2 <= radius**2]
        origin = np.array(self.state.origin_world_xy)
        centers = np.floor((np.array(self._visited) - origin) / self.config.cell_size + 0.5)
        cells = (centers[:, None] + disk[None]).reshape(-1, 2).astype(int)
        inside = ((cells >= 0) & (cells < self.state.occ.shape)).all(axis=1)
        self.state.occ[tuple(cells[inside].T)] = CellState.FREE

    def _mark_doors(self) -> None:
        """Label the obstacle cells that belong to a detected door panel."""
        occ = self.state.occ
        for track in self.tracker.tracks:
            if track.entity_type != EntityType.DOOR or track.hits < self.tracker.persistence:
                continue
            x, y = self.state.world_to_grid(*track.position[:2])
            reach = math.ceil((track.extent / 2 + self.config.sdf_trunc) / self.config.cell_size)
            region = np.s_[max(x - reach, 0) : x + reach + 1, max(y - reach, 0) : y + reach + 1]
            window = occ[region]
            window[window == CellState.OBSTACLE] = CellState.CLOSED_DOOR
