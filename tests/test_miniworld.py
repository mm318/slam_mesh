"""Phase 3: TSDF slicing, projected semantics, and the 3D task (Mode 3A)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("miniworld")
bridge = pytest.importorskip(
    "mental_map_agent.adapters._slam_bridge", reason="C++ bridge not built", exc_type=ImportError
)

from mental_map_agent.adapters.miniworld_slam_adapter import (  # noqa: E402
    MiniWorldSLAMAdapter,
    SlamConfig,
    _Frame,
    align_world,
    despeckle,
)
from mental_map_agent.adapters.semantics import (  # noqa: E402
    CameraView,
    ColorShapeDetector,
    Detection,
    SemanticTracker,
)
from mental_map_agent.core.mental_map import (  # noqa: E402
    CellState,
    EntityType,
    MentalMapState,
)
from mental_map_agent.envs.keydoor_world import KeyDoorWorld  # noqa: E402
from mental_map_agent.nav.config import load_yaml  # noqa: E402
from mental_map_agent.policy.heuristic_policy import HeuristicPolicy  # noqa: E402
from mental_map_agent.runner import (  # noqa: E402
    CONFIG_DIR,
    EpisodeRunner,
    make_miniworld_loop,
    warm_up,
)

K = np.array([[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]])
# Camera at height 1 m looking along +X: x right = -Y, y down = -Z.
FORWARD = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.0], [0, 0, 0, 1]], dtype=float)


def carve(volume, distance, times=6):
    depth = np.full((240, 320), distance, dtype=np.float32)
    for _ in range(times):
        volume.integrate(depth, K, FORWARD, 0.1, 6.0, 2)


def slice_occ(volume, **overrides):
    options = dict(
        z_min=0.3, z_max=1.7, origin=(-1.0, -3.0), cell_size=0.1, shape=(60, 60),
        min_weight=3.0, obstacle_band=0.04,
    )
    return volume.slice(**{**options, **overrides})


def test_slice_separates_free_obstacle_unknown():
    volume = bridge.TsdfVolume(0.05, 0.15, True, 20.0)
    carve(volume, 2.0)
    occ = slice_occ(volume)
    row = occ[:, 30]  # y = 0, straight ahead; cell x maps to world x = -1 + 0.1 x.
    assert (row[12:28] == CellState.FREE).all()
    assert row[30] == CellState.OBSTACLE
    assert (row[33:] == CellState.UNKNOWN).all() and (row[:9] == CellState.UNKNOWN).all()


def test_removed_geometry_is_carved_out():
    volume = bridge.TsdfVolume(0.05, 0.15, True, 12.0)
    carve(volume, 2.0, times=60)
    carve(volume, 4.0, times=6)
    occ = slice_occ(volume)
    assert (occ[12:46, 30] == CellState.FREE).all()
    assert occ[50, 30] == CellState.OBSTACLE


def test_slab_excludes_floor():
    volume = bridge.TsdfVolume(0.05, 0.15, True, 20.0)
    rows = np.arange(240)[:, None].repeat(320, axis=1)
    with np.errstate(divide="ignore"):
        depth = np.where(rows > 121, 200.0 / (rows - 120), 0).astype(np.float32)
    for _ in range(6):
        volume.integrate(depth, K, FORWARD, 0.1, 5.0, 1)
    assert (slice_occ(volume, z_min=0.3) != CellState.OBSTACLE).all()
    assert (slice_occ(volume, z_min=-0.1) == CellState.OBSTACLE).any()


def test_despeckle_keeps_thin_walls():
    occ = np.zeros((20, 20), dtype=np.int8)
    occ[5, :] = CellState.OBSTACLE
    occ[12, 12] = occ[12, 13] = CellState.OBSTACLE
    cleaned = despeckle(occ, 4)
    assert (cleaned[5] == CellState.OBSTACLE).all()
    assert (cleaned[12] == CellState.FREE).all()


def test_align_world_only_changes_yaw_and_origin():
    env = KeyDoorWorld()
    env.reset(seed=4)
    rotate = np.eye(4)
    rotate[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    camera = rotate @ env.camera_pose()
    aligned = align_world(camera) @ camera
    assert np.allclose(aligned[:3, 3], 0)
    assert aligned[1, 2] == pytest.approx(0) and aligned[0, 2] > 0
    assert aligned[2, 2] == pytest.approx(camera[2, 2])  # Pitch survives.


def test_detector_and_tracker_locate_objects():
    env = KeyDoorWorld()
    env.reset(seed=1)
    detector, tracker = ColorShapeDetector(), SemanticTracker()
    rotate = np.eye(4)
    rotate[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    targets = {EntityType.DOOR: env.door, EntityType.GOAL: env.goal}
    for kind, entity in targets.items():
        # Stand 1.8 m away from the target, looking straight at it.
        side = env.hub if kind == EntityType.DOOR else env.goal_room
        middle = np.array([(side.min_x + side.max_x) / 2, 0, (side.min_z + side.max_z) / 2])
        away = middle - entity.pos
        env.agent.pos = entity.pos + away / np.linalg.norm(away) * 1.8
        env.agent.dir = math.atan2(away[2], -away[0])
        camera = env.camera_pose()
        rgb, depth = env.render_camera(camera, with_depth=True)
        view = CameraView(rgb, depth, rotate @ camera, env.rig.intrinsics)
        for step in range(3):
            tracker.update(view, detector(view), step)
        track = next(t for t in tracker.tracks if t.entity_type == kind)
        truth = (entity.pos[0], -entity.pos[2])
        assert math.dist(track.position[:2], truth) < 0.4

    state = MentalMapState.empty((256, 256), 0.08, (-10.24, -10.24))
    tracker.write_entities(state)
    assert {e.entity_type for e in state.iter_entities()} == set(targets)


def test_absence_counts_only_within_detection_range():
    intrinsics, blank = K, np.zeros((240, 320, 3), dtype=np.uint8)
    door = Detection(
        EntityType.DOOR, 0, np.array([3.0, 0.0, 1.0]), np.array([[3.0, -0.5], [3.0, 0.5]]), True
    )

    def look(tracker, back_off):
        pose = FORWARD.copy()
        pose[0, 3] = -back_off
        view = CameraView(blank, np.full((240, 320), 9.0, dtype=np.float32), pose, intrinsics)
        for step in range(5):
            tracker.update(view, [], step)

    for back_off, survives in ((0.0, False), (2.5, True)):
        tracker = SemanticTracker()
        far = CameraView(blank, np.ones((240, 320), dtype=np.float32), FORWARD, intrinsics)
        for step in range(3):
            tracker.update(far, [door], step)
        look(tracker, back_off)
        assert bool(tracker.tracks) == survives


def test_key_door_goal_with_ground_truth_pose_and_depth():
    config = load_yaml(CONFIG_DIR / "miniworld_slam.yaml")
    warm_up()
    loop = make_miniworld_loop(config)
    result = EpisodeRunner(loop, HeuristicPolicy(**config["policy"])).run(3, config["max_steps"])
    assert result.success and result.collisions == 0
    kinds = [k for k in result.decisions if k not in ("FRONTIER", "NONE")]
    assert kinds.index("KEY_PICKUP") < kinds.index("DOOR_OPEN_ACTION") < kinds.index("GOAL")
    # Both removals must have been carved out of the map.
    remaining = {e.entity_type for e in loop.state.iter_entities()}
    assert not remaining & {EntityType.KEY, EntityType.DOOR}
    assert not (loop.state.occ == CellState.CLOSED_DOOR).any()
    assert np.mean(result.replan_ms) < 25.0


def test_unhealthy_poses_steer_briefly_but_are_never_fused():
    adapter = object.__new__(MiniWorldSLAMAdapter)
    adapter.config = SlamConfig(pose_source="basalt", coast_steps=3)
    adapter.live, adapter.rig = True, SimpleNamespace(camera_height_m=1.2)
    adapter._pose, adapter._unhealthy, adapter.tracking_lost_steps = None, 0, 0
    adapter._frames = [_Frame(t, None, None, None, None) for t in (1, 2)]

    def localize(healthy, x=0.0, speed=0.1):
        pose = np.eye(4)
        pose[0, 3] = x
        estimate = SimpleNamespace(healthy=healthy, pose=pose, speed=speed, timestamp_ns=1)
        adapter.session = SimpleNamespace(wait_pose=lambda *_: estimate)
        return adapter._localize()

    assert localize(True, 1.0) is adapter._frames[0]
    for x in (1.1, 1.2, 1.3):
        assert localize(False, x) is None
        assert adapter.localized and adapter._pose[0, 3] == x
    assert localize(False, 1.4) is None
    assert not adapter.localized and adapter._pose[0, 3] == 1.3
    assert localize(True, 1.5) is not None and adapter.localized
    assert localize(False, 9.0, speed=5.0) is None and not adapter.localized
    assert adapter.tracking_lost_steps == 5
