"""Phase 3: the cube world, TSDF occupancy, projected semantics, and the 3D task (Mode 3A)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("miniworld")
bridge = pytest.importorskip(
    "cube_room_agent.adapters._slam_bridge", reason="C++ bridge not built", exc_type=ImportError
)

from cube_room_agent.adapters.miniworld_slam_adapter import (  # noqa: E402
    MiniWorldSLAMAdapter,
    SlamConfig,
    _Frame,
    align_world,
    despeckle,
)
from cube_room_agent.adapters.semantics import (  # noqa: E402
    CameraView,
    ColorShapeDetector,
    Detection,
    SemanticTracker,
)
from cube_room_agent.core.mental_map import (  # noqa: E402
    AgentState,
    CellState,
    EntityType,
    MentalMapState,
)
from cube_room_agent.envs.cube_world import CELLS, ColoredKey, CubeWorld, middle  # noqa: E402
from cube_room_agent.nav.config import load_yaml  # noqa: E402
from cube_room_agent.policy.heuristic_policy import HeuristicPolicy  # noqa: E402
from cube_room_agent import runner  # noqa: E402
from cube_room_agent.runner import (  # noqa: E402
    CONFIG_DIR,
    EpisodeRunner,
    make_miniworld_loop,
    warm_up,
)

K = np.array([[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]])
# Camera at height 1 m looking along +X: x right = -Y, y down = -Z.
Z_UP = np.eye(4)
Z_UP[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # From the simulator's Y-up world.
FORWARD = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.0], [0, 0, 0, 1]], dtype=float)


def carve(volume, distance, times=6):
    depth = np.full((240, 320), distance, dtype=np.float32)
    for _ in range(times):
        volume.integrate(depth, K, FORWARD, 0.1, 6.0, 2)


def occupancy(volume, **overrides):
    options = dict(
        origin=(-1.0, -3.0, -1.0), cell_size=0.1, shape=(60, 60, 30), min_weight=3.0,
        obstacle_band=0.04, min_obstacle_voxels=2, min_observed_voxels=3,
    )
    return volume.occupancy(**{**options, **overrides})


def test_occupancy_separates_free_obstacle_unknown():
    volume = bridge.TsdfVolume(0.05, 0.15, True, 20.0)
    carve(volume, 2.0)
    occ = occupancy(volume)
    row = occ[:, 30, 20]  # Straight ahead; cell x maps to world x = -1 + 0.1 x.
    assert (row[13:28] == CellState.FREE).all()
    assert CellState.OBSTACLE in row[29:32]
    assert (row[33:] == CellState.UNKNOWN).all() and (row[:9] == CellState.UNKNOWN).all()
    # The view is a cone: 1 m ahead it spans 1.2 m of height, not the whole map.
    column = occ[20, 30]
    assert (column[16:25] == CellState.FREE).all()
    assert column[12] == column[28] == CellState.UNKNOWN


def test_removed_geometry_is_carved_out():
    volume = bridge.TsdfVolume(0.05, 0.15, True, 12.0)
    carve(volume, 2.0, times=60)
    carve(volume, 4.0, times=6)
    row = occupancy(volume)[:, 30, 20]
    assert (row[13:46] == CellState.FREE).all()
    assert CellState.OBSTACLE in row[49:52]


def test_surfaces_out_of_range_still_clear_the_way_to_them():
    """An opened door must vanish even if the wall behind it is too far to map."""
    far = np.full((240, 320), 7.0, dtype=np.float32)
    rows = {}
    for carve_to in (0.0, 4.0):
        volume = bridge.TsdfVolume(0.05, 0.15, True, 12.0)
        carve(volume, 2.0, times=60)
        for _ in range(8):
            volume.integrate(far, K, FORWARD, 0.1, 5.0, 2, carve_to=carve_to)
        rows[carve_to] = occupancy(volume)[:, 30, 20]
    assert CellState.OBSTACLE in rows[0.0][29:32]
    assert (rows[4.0][13:48] == CellState.FREE).all()
    assert (rows[4.0][52:] == CellState.UNKNOWN).all()  # Nothing is claimed beyond.
    with pytest.raises(ValueError, match="carve_to"):
        volume.integrate(far, K, FORWARD, 0.1, 5.0, 2, carve_to=6.0)


def test_opened_door_leaves_a_passable_doorway():
    """Seeds whose doorway used to stay blocked, with the goal in plain view."""
    warm_up()
    config = load_yaml(CONFIG_DIR / "miniworld_slam.yaml")
    loop = make_miniworld_loop(config)
    policy = HeuristicPolicy(**{**config["policy"], "alpha": 0.5})
    result = EpisodeRunner(loop, policy).run(110, 3000)
    loop.adapter.close()
    opening = result.decisions.index("DOOR_OPEN_ACTION")
    after = result.decisions[opening:]
    assert result.success and result.collisions == 0
    assert set(after) <= {"DOOR_OPEN_ACTION", "GOAL"}


def test_despeckle_keeps_thin_walls():
    occ = np.zeros((20, 20, 20), dtype=np.int8)
    occ[5] = CellState.OBSTACLE
    occ[12, 12, 12:14] = CellState.OBSTACLE
    cleaned = despeckle(occ, 4)
    assert (cleaned[5] == CellState.OBSTACLE).all()
    assert (cleaned[12] == CellState.FREE).all()


@pytest.fixture(scope="module")
def world():
    env = CubeWorld()
    yield env
    env.close()


def free_path(env, room, doorway):
    """Straight line from a room's center through one of its doorways."""
    beyond = doorway.center + (doorway.center - room.center) * 0.3
    lead = doorway.center.copy()
    lead[doorway.axis] = room.center[doorway.axis]
    return [np.linspace(a, b, 40) for a, b in ((lead, doorway.center), (doorway.center, beyond))]


def test_layouts_are_solvable_and_never_use_sealed_rooms(world):
    sealed = vertical = 0
    offsets = []
    for seed in range(60):
        world.reset(seed=seed)
        assert len(world.rooms) == 8 and world.reachable <= set(CELLS)
        sealed += len(world.reachable) < 8
        (key,) = [e for e in world.entities if isinstance(e, ColoredKey)]
        assert world.start_room.point_inside(world.agent.pos)
        assert world.key_room.point_inside(middle(key))
        assert world.goal_room.point_inside(middle(world.goal))
        used = {world.start_room.index, world.key_room.index, world.goal_room.index}
        assert len(used) == 3

        # Reached without the locked door: the start and the key, not the goal.
        openings = [d.rooms for d in world.doorways]
        side = world._connected(world.start_room.index, openings)
        assert world.key_room.index in side and world.goal_room.index not in side
        assert side | {world.goal_room.index} == world.reachable
        assert world.locked_doorway.rooms[0] in world.reachable
        assert world.locked_doorway.rooms[1] in world.reachable

        for door in (*world.doorways, world.locked_doorway):
            a, b = door.rooms
            assert sum(abs(p - q) for p, q in zip(a, b)) == 1 and a[door.axis] != b[door.axis]
            vertical += door.axis == 1
            lateral = np.delete(door.center - world.cells[a].center, door.axis)
            assert (np.abs(lateral) <= world.room_size / 2 - world.DOORWAY / 2).all()
            offsets.append(lateral)
    assert 0 < sealed < 60 and vertical > 60
    assert (np.ptp(offsets, axis=0) > 1.5).all(), "doors must move around on the wall"


def test_seed_fixes_the_layout(world):
    def layout(seed):
        world.reset(seed=seed)
        doors = [d.center for d in (*world.doorways, world.locked_doorway)]
        return np.concatenate([world.agent.pos, middle(world.goal), *doors])

    first, other = layout(5), layout(6)
    np.testing.assert_array_equal(layout(5), first)
    assert not np.array_equal(first, other)


def test_openings_are_passable_and_everything_else_is_solid(world):
    radius = world.AGENT_RADIUS
    for seed in range(10):
        world.reset(seed=seed)
        world.entities = [world.door]
        for door in world.doorways:
            for leg in free_path(world, world.cells[door.rooms[0]], door):
                assert min(map(world.wall_distance, leg)) > radius
        assert world._collides(world.locked_doorway.center)
        walls = {frozenset(d.rooms) for d in (*world.doorways, world.locked_doorway)}
        for a in CELLS:
            for axis in range(3):
                b = tuple(1 - c if i == axis else c for i, c in enumerate(a))
                if frozenset((a, b)) not in walls:
                    middle_of_wall = world.cells[a].center.copy()
                    middle_of_wall[axis] = 0.0
                    assert world._collides(middle_of_wall)


def test_flies_along_every_axis_and_stops_at_walls(world):
    world.reset(seed=0)
    world.entities = []
    world.agent.pos, world.agent.dir = world.start_room.center.copy(), 0.0
    for command, axis, sign in (
        (dict(forward=0.5), 0, 1), (dict(left=0.5), 2, -1), (dict(up=0.5), 1, 1),
        (dict(up=-0.5), 1, -1),
    ):
        before = world.agent.pos.copy()
        for _ in range(200):
            world.simulate(**command)
        for _ in range(200):
            world.simulate()
        moved = world.agent.pos - before
        assert moved[axis] * sign == pytest.approx(0.5, abs=0.05)
        assert np.abs(np.delete(moved, axis)).max() < 1e-6
        assert not world.is_moving and world.collisions == 0

    # Up into a corner of the ceiling, where no opening reaches.
    world.agent.pos = world.start_room.high - [0.4, 0.6, 0.4]
    for _ in range(1000):
        world.simulate(up=0.5)
    assert world.collisions >= 1
    assert world.wall_distance(world.agent.pos) >= world.AGENT_RADIUS


def test_pitch_is_limited_and_moves_the_camera_only(world):
    world.reset(seed=0)
    before = world.agent.pos.copy()
    for _ in range(2000):
        world.simulate(pitch_rate=1.0)
    assert math.degrees(world.pitch) == pytest.approx(world.rig.max_pitch_deg)
    pose = world.camera_pose()
    assert pose[1, 2] == pytest.approx(math.sin(world.pitch))
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1.0)
    np.testing.assert_allclose(world.agent.pos, before)


def test_align_world_only_changes_yaw_and_origin(world):
    world.reset(seed=4)
    world.pitch = 0.4
    camera = Z_UP @ world.camera_pose()
    aligned = align_world(camera) @ camera
    assert np.allclose(aligned[:3, 3], 0)
    assert aligned[1, 2] == pytest.approx(0) and aligned[0, 2] > 0
    assert aligned[2, 2] == pytest.approx(math.sin(0.4))


def look_from(env, position, target):
    """The registered view from `position` towards `target`."""
    offset = target - position
    env.agent.pos = position
    env.agent.dir = math.atan2(-offset[2], offset[0])
    env.pitch = math.atan2(offset[1], math.hypot(offset[0], offset[2]))
    camera = env.camera_pose()
    rgb, depth = env.render_camera(camera, with_depth=True)
    return CameraView(rgb, depth, Z_UP @ camera, env.rig.intrinsics)


@pytest.mark.parametrize("seed", range(6))
def test_detector_and_tracker_locate_objects_at_any_height(world, seed):
    world.reset(seed=seed)
    (key,) = [e for e in world.entities if isinstance(e, ColoredKey)]
    door = world.locked_doorway
    outside = next(r for r in door.rooms if r != world.goal_room.index)
    targets = {
        EntityType.DOOR: (world.door, world.cells[outside]),
        EntityType.GOAL: (world.goal, world.goal_room),
        EntityType.KEY: (key, world.key_room),
    }
    detector, tracker = ColorShapeDetector(), SemanticTracker()
    for kind, (entity, room) in targets.items():
        # From 1.8 m away towards the middle of the room, looking straight at it.
        away = room.center - middle(entity)
        away = away if np.linalg.norm(away) > 0.3 else np.array([1.0, 0.2, 0.3])
        spot = middle(entity) + away / np.linalg.norm(away) * 1.8
        view = look_from(world, spot, middle(entity))
        for step in range(3):
            tracker.update(view, detector(view), step)
        track = next(t for t in tracker.tracks if t.entity_type == kind)
        assert math.dist(track.position, Z_UP[:3, :3] @ middle(entity)) < 0.35

    state = MentalMapState.empty((160,) * 3, 0.08, (-6.4,) * 3)
    tracker.write_entities(state)
    assert {e.entity_type for e in state.iter_entities()} == set(targets)
    assert not state.unidentified


def test_clipped_key_is_remembered_but_not_identified(world):
    world.reset(seed=0)
    (key,) = [e for e in world.entities if isinstance(e, ColoredKey)]
    world.entities = [key]
    key.pos = world.start_room.center.copy()
    detector, tracker = ColorShapeDetector(), SemanticTracker()
    state = MentalMapState.empty((160,) * 3, 0.08, (-6.4,) * 3)
    spot = middle(key) + [0.0, 0.0, 1.2]

    def look(target, frames):
        view = look_from(world, spot, target)
        for step in range(frames):
            tracker.update(view, detector(view), step)
        tracker.write_entities(state)

    look(middle(key) + [0.0, 0.7, 0.0], 5)  # The image border cuts through it.
    assert not state.entities and len(state.unidentified) == 1
    assert math.dist(state.unidentified[0], Z_UP[:3, :3] @ middle(key)) < 0.5
    look(middle(key), 1)
    assert not state.entities and state.unidentified, "one full view is not enough"
    look(middle(key), 2)
    assert [e.entity_type for e in state.iter_entities()] == [EntityType.KEY]
    assert not state.unidentified
    look(middle(key) + [0.0, 0.7, 0.0], 10)  # A partial view is no sign of absence.
    assert [e.entity_type for e in state.iter_entities()] == [EntityType.KEY]
    world.entities = []
    look(middle(key), 5)
    assert not state.entities


@pytest.mark.parametrize("seed", range(6))
def test_key_in_front_of_its_door_is_not_merged_with_it(world, seed):
    world.reset(seed=seed)
    (key,) = [e for e in world.entities if isinstance(e, ColoredKey)]
    outside = next(r for r in world.locked_doorway.rooms if r != world.goal_room.index)
    door = middle(world.door)
    away = world.cells[outside].center - door
    away /= np.linalg.norm(away)
    key.pos = key.pos + door + 1.1 * away - middle(key)
    world.entities = [key, world.door]
    detections = ColorShapeDetector()(look_from(world, door + 2.2 * away, door))
    (found,) = [d for d in detections if d.entity_type == EntityType.KEY]
    assert found.complete and math.dist(found.position, Z_UP[:3, :3] @ middle(key)) < 0.25
    # The key hides the middle of the door, so what shows are parts of the panel.
    parts = [Z_UP[:3, :3].T @ d.position - door for d in detections if d is not found]
    assert parts and all(np.abs(p).max() < 0.65 for p in parts)
    assert all(abs(p[world.locked_doorway.axis]) < 0.1 for p in parts)
    assert not any(d.complete for d in detections if d is not found)


def test_full_sighting_replaces_a_larger_partial_one():
    view = CameraView(
        np.zeros((240, 320, 3), dtype=np.uint8), np.ones((240, 320), dtype=np.float32), FORWARD, K
    )
    tracker = SemanticTracker()
    true_center = np.array([3.0, 0.0, 1.0])
    partial = Detection(EntityType.DOOR, 0, true_center + [0.0, 0.7, 0.0], 1.86, False)
    whole = Detection(EntityType.DOOR, 0, true_center, 1.2, True)
    for step, detection in enumerate([partial, partial, partial, whole, partial]):
        tracker.update(view, [detection], step)
    (track,) = tracker.tracks
    assert track.complete and np.allclose(track.position, true_center)


def test_absence_counts_only_within_detection_range():
    intrinsics, blank = K, np.zeros((240, 320, 3), dtype=np.uint8)
    door = Detection(EntityType.DOOR, 0, np.array([3.0, 0.0, 1.0]), 1.0, True)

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


# The locked door is in a wall, then in a floor or ceiling.
@pytest.mark.parametrize("seed", [105, 107])
def test_key_door_goal_with_ground_truth_pose_and_depth(seed):
    config = load_yaml(CONFIG_DIR / "miniworld_slam.yaml")
    warm_up()
    loop = make_miniworld_loop(config)
    result = EpisodeRunner(loop, HeuristicPolicy(**config["policy"])).run(seed, config["max_steps"])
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
    adapter.live = True
    adapter._pose, adapter._unhealthy, adapter.tracking_lost_steps = None, 0, 0
    adapter._frames = [_Frame(t, None, None, None, None) for t in (1, 2)]
    adapter.state = MentalMapState.empty((4,) * 3)
    adapter.state.agent = AgentState((0,) * 3, (0.0,) * 3, 0.0, None, pitch_rad=1.2)

    def localize(healthy, x=0.0, speed=0.1):
        pose = FORWARD.copy()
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
    assert adapter.state.agent.pitch_rad == 0, "gravity still tells the pitch"
    assert localize(True, 1.5) is not None and adapter.localized
    assert localize(False, 9.0, speed=5.0) is None and not adapter.localized
    assert adapter.tracking_lost_steps == 5


@pytest.mark.parametrize(
    "flags, sources",
    [([], ("basalt", "neural")), (["--groundtruth"], ("ground_truth", "simulator"))],
)
def test_runner_uses_live_slam_unless_told_otherwise(monkeypatch, flags, sources):
    class Stop(Exception):
        pass

    def make_loop(config, *_):
        slam = SlamConfig.from_dict(config["slam"])
        assert (slam.pose_source, slam.depth_source) == sources
        raise Stop

    monkeypatch.setattr(runner, "make_miniworld_loop", make_loop)
    monkeypatch.setattr("sys.argv", ["runner", "--backend", "miniworld", *flags])
    with pytest.raises(Stop):
        runner.main()


def test_live_slam_needs_a_bridge_built_with_it(monkeypatch):
    monkeypatch.delattr(bridge, "SlamSession", raising=False)
    env = CubeWorld()
    with pytest.raises(RuntimeError, match="--groundtruth"):
        MiniWorldSLAMAdapter(env, SlamConfig(pose_source="basalt"), CONFIG_DIR)
