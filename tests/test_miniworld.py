"""Phase 3: the cube world, TSDF occupancy, projected semantics, and the 3D task (Mode 3A)."""

import itertools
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
    COLOR_INDEX,
    GREEN,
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
from cube_room_agent.envs.cube_world import LOCK_COLORS, CubeWorld, middle  # noqa: E402
from cube_room_agent.nav.config import load_yaml  # noqa: E402
from cube_room_agent.nav.controller import VelocityCommand  # noqa: E402
from cube_room_agent.policy.committed_explorer import CommittedExplorer  # noqa: E402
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


def small_config(decoys):
    """Eight cells and one locked door: whole episodes in a fraction of the steps."""
    config = load_yaml(CONFIG_DIR / "miniworld_slam.yaml")
    config["env"] = {
        "cells_per_side": 2, "merged_rooms": 1,
        "locked_doors": 1, "decoy_doors": decoys, "decoy_keys": decoys,
    }
    return config


def test_opened_door_leaves_a_passable_doorway():
    """The goal is in plain view behind this door, so nothing else is worth a look."""
    warm_up()
    config = small_config(decoys=0)
    loop = make_miniworld_loop(config)
    policy = HeuristicPolicy(**{**config["policy"], "alpha": 0.5})
    result = EpisodeRunner(loop, policy).run(10, 3000)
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


def free_path(env, doorway):
    """Straight line from the middle of a cell through its doorway."""
    lead = doorway.center.copy()
    lead[doorway.axis] = env._middle_of(doorway.face[0])[doorway.axis]
    beyond = doorway.center + (doorway.center - lead) * 0.3
    return [np.linspace(a, b, 40) for a, b in ((lead, doorway.center), (doorway.center, beyond))]


def rooms_reached(env, opened):
    """Numbers of the rooms open to the agent once these locked doors are."""
    reached, before = {env.start_room.index}, 0
    while len(reached) > before:
        before = len(reached)
        for door in (*env.openings, *opened):
            if reached & set(door.rooms):
                reached |= set(door.rooms)
    return reached


def test_layouts_are_solvable_in_the_order_of_their_doors(world):
    vertical = outer = 0
    offsets, needed = [], set()
    for seed in range(60):
        world.reset(seed=seed)
        cells = [c for room in world.rooms for c in room.cells]
        assert len(cells) == len(set(cells)) == 27 and len(world.rooms) < 27
        for room in world.rooms:  # Merged cells form a box.
            sides = np.ptp(room.cells, axis=0) + 1
            assert np.prod(sides) == len(room.cells)
            assert np.allclose(room.high - room.low, sides * 3.8 - 0.2)
        assert world.start_room.point_inside(world.agent.pos)
        assert world.goal_room.point_inside(middle(world.goal))

        opened = []
        assert world.goal_room.index not in rooms_reached(world, opened)
        for door in world.locked:
            reached = rooms_reached(world, opened)
            assert world.key_rooms[door.color].index in reached and set(door.rooms) & reached
            assert not set(door.rooms) <= reached, "a way around the lock"
            opened.append(door)
        assert len(rooms_reached(world, opened)) == len(world.rooms)
        needed.add(min(
            count for count in range(1, 4) for some in itertools.combinations(world.locked, count)
            if world.goal_room.index in rooms_reached(world, some)
        ))

        for door in (*world.openings, *world.locked, *world.decoys):
            vertical += door.axis == 1
            outer += len(door.rooms) == 1
            lateral = np.delete(door.center - world._middle_of(door.face[0]), door.axis)
            assert (np.abs(lateral) <= world.room_size / 2 - world.DOORWAY / 2).all()
            offsets.append(lateral)
        assert all(len(door.rooms) == 2 for door in (*world.openings, *world.locked))
    assert vertical > 60 and 30 < outer < 90 and len(needed) > 1
    assert (np.ptp(offsets, axis=0) > 1.5).all(), "doors must move around on the wall"


def test_some_keys_and_doors_have_no_counterpart(world):
    for seed in range(20):
        world.reset(seed=seed)
        keys = [key.color for key in world.keys]
        assert len(set(keys)) == len(keys) == 5 and len(world.doors) == 5
        assert {d.color for d in world.locked} < set(keys)
        assert not {d.color for d in world.decoys} & set(keys)
        assert set(keys) | {d.color for d in world.doors} == set(LOCK_COLORS)


def test_impossible_worlds_are_refused():
    for wrong in (dict(locked_doors=0), dict(locked_doors=5, decoy_doors=3), dict(room_size=2.0)):
        with pytest.raises(ValueError):
            CubeWorld(**wrong)


def test_a_key_opens_only_its_door_and_stays_in_it(world):
    world.reset(seed=0)
    door, other = world.doors[:2]
    key = next(k for k in world.keys if k.color == door.color)
    wrong = next(k for k in world.keys if k.color not in (door.color, other.color))

    def face_door():
        axis = door.doorway.axis
        away = np.eye(3)[axis] * np.sign(
            world._middle_of(door.doorway.face[0])[axis] - middle(door)[axis]
        )
        look_from(world, middle(door) + away * 0.9 + 0.35 * np.eye(3)[(axis + 1) % 3], middle(door))

    for held, opens in ((None, False), (wrong, False), (key, True)):
        world.agent.carrying = held
        face_door()
        assert world.toggle() == opens and (door in world.shut_doors) != opens
        assert world.agent.carrying is (None if opens else held)
    assert other in world.shut_doors and not world.toggle()


def test_seed_fixes_the_layout(world):
    def layout(seed):
        world.reset(seed=seed)
        doors = [d.center for d in (*world.openings, *world.locked, *world.decoys)]
        return np.concatenate([world.agent.pos, middle(world.goal), *map(middle, world.keys), *doors])

    first, other = layout(5), layout(6)
    np.testing.assert_array_equal(layout(5), first)
    assert not np.array_equal(first[:6], other[:6])


def test_openings_are_passable_and_everything_else_is_solid(world):
    radius = world.AGENT_RADIUS
    for seed in range(10):
        world.reset(seed=seed)
        world.entities = list(world.doors)
        for door in world.openings:
            for leg in free_path(world, door):
                assert min(map(world.wall_distance, leg)) > radius
        assert all(world._collides(door.center) for door in (*world.locked, *world.decoys))
        for (cell, axis, side), beyond in world._faces():
            inner = beyond is not None and world.room_at[cell] == world.room_at[beyond]
            across = np.array(cell, float)
            across[axis] += side - 0.5
            if (cell, axis, side) not in world._holes:
                assert world._collides(world._middle_of(across)) != inner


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
    targets = [(d, EntityType.DOOR, world._middle_of(d.doorway.face[0])) for d in world.doors]
    targets += [(k, EntityType.KEY, world.key_rooms[k.color].center) for k in world.keys]
    targets += [(world.goal, EntityType.GOAL, world.goal_room.center)]
    detector, tracker = ColorShapeDetector(), SemanticTracker()
    for entity, kind, inside in targets:
        # From 1.8 m away towards the middle of the room, looking straight at it,
        # and from both sides: a key seen edge-on or end-on is not recognized.
        away = inside - middle(entity)
        away = away if np.linalg.norm(away) > 0.3 else np.array([1.0, 0.2, 0.3])
        away /= np.linalg.norm(away)
        side = np.cross(away, np.eye(3)[np.abs(away).argmin()])
        for direction in (away, away + 0.7 * side, away - 0.7 * side):
            spot = middle(entity) + direction / np.linalg.norm(direction) * 1.8
            view = look_from(world, spot, middle(entity))
            for step in range(3):
                tracker.update(view, detector(view), step)
        color = COLOR_INDEX[entity.color]
        track = next(t for t in tracker.tracks if (t.entity_type, t.color) == (kind, color))
        assert math.dist(track.position, Z_UP[:3, :3] @ middle(entity)) < 0.35

    state = MentalMapState.empty((160,) * 3, 0.08, (-6.4,) * 3)
    tracker.write_entities(state)
    found = {(e.entity_type, e.color) for e in state.iter_entities()}
    assert found == {(kind, COLOR_INDEX[e.color]) for e, kind, _ in targets}


def test_a_key_pointing_at_the_camera_is_not_put_in_the_wrong_place(world):
    """Its tip alone once passed for the whole key, 0.4 m too close, and the agent then
    thought that it was stuck inside of it."""
    world.reset(seed=5)
    key, detector = world.keys[0], ColorShapeDetector()
    world.entities = [key]
    key.pos = world.start_room.center.copy()
    recognized = 0
    for turn in np.linspace(0, 2 * math.pi, 16, endpoint=False):
        key.dir = turn
        for distance in (0.9, 1.1, 1.5, 2.0):
            view = look_from(world, middle(key) - [distance, 0.0, 0.0], middle(key))
            for found in detector(view):
                if found.entity_type == EntityType.KEY:
                    recognized += 1
                    assert math.dist(found.position, Z_UP[:3, :3] @ middle(key)) < 0.2
    assert recognized >= 40


def test_a_sliver_at_the_image_border_is_no_door():
    """Its outline has the background's depth, which made it seem metres wide."""
    rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
    rgb[120:180, :4] = (213, 213, 0)
    depth = np.full((480, 640), 4.8, dtype=np.float32)
    depth[120:180:2, :4] = 1.5  # Mixed too finely to be told apart by depth.
    intrinsics = np.array([[320.0, 0, 320], [0, 320.0, 240], [0, 0, 1]])
    found = ColorShapeDetector()(CameraView(rgb, depth, FORWARD, intrinsics))
    assert not found


def test_looking_twice_from_one_place_does_not_settle_what_it_is():
    intrinsics = np.array([[320.0, 0, 320], [0, 320.0, 240], [0, 0, 1]])
    tip = Detection(None, 0, np.array([1.5, 0.0, 1.0]), 0.3, True)
    state = MentalMapState.empty((160,) * 3, 0.08, (-6.4,) * 3)
    tracker = SemanticTracker()

    def look(offset, frames):
        pose = FORWARD.copy()
        pose[1, 3] += offset
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        view = CameraView(blank, np.full((480, 640), 1.5, dtype=np.float32), pose, intrinsics)
        for step in range(frames):
            tracker.update(view, [tip], step)
        tracker.write_entities(state)

    look(0.0, 40)
    assert len(state.unidentified) == 1
    for offset in range(1, 6):
        look(0.5 * offset, 1)
    assert not state.unidentified, "seen from everywhere, it is nothing the agent knows"


def test_the_agent_knows_where_it_put_a_key_that_it_cannot_recognize():
    warm_up()
    loop = make_miniworld_loop(small_config(decoys=0))
    adapter, env = loop.adapter, loop.adapter.env
    adapter.reset(2)
    key = env.keys[0]
    env.entities.remove(key)
    env.agent.carrying = key
    env.agent.pos = env.start_room.center - env.agent.dir_vec * 0.5
    for _ in range(30):
        adapter.step(VelocityCommand())
    key.dir = env.agent.dir + math.pi / 2  # It will point at the camera.
    adapter.step(VelocityCommand(interaction="DROP"))
    for _ in range(100):
        adapter.step(VelocityCommand())
    assert env.agent.carrying is None
    color = COLOR_INDEX[key.color]
    (found,) = [e for e in adapter.state.iter_entities(EntityType.KEY) if e.color == color]
    pose, camera = adapter._truth(env.camera_pose()), env.camera_pose()
    seen = camera[:3, :3].T @ (middle(key) - camera[:3, 3])
    assert math.dist(found.world_pos, pose[:3, :3] @ seen + pose[:3, 3]) < 0.15
    adapter.close()


def test_nothing_is_mistaken_for_an_object_of_another_color(world):
    """Seven colors leave little room between their hues."""
    detector, rng = ColorShapeDetector(), np.random.default_rng(0)
    seen = set()
    for seed in range(12):
        world.reset(seed=seed)
        objects = [
            (COLOR_INDEX[e.color], Z_UP[:3, :3] @ middle(e))
            for e in world.entities if e is not world.agent
        ]
        for _ in range(25):
            room = world.rooms[rng.integers(len(world.rooms))]
            spot = rng.uniform(room.low + 0.4, room.high - 0.4)
            for found in detector(look_from(world, spot, spot + rng.normal(size=3))):
                # A clipped door is centered on the part in view.
                near = [c for c, p in objects if math.dist(p, found.position) < 1.3]
                assert found.color in near
                seen.add(found.color)
    assert len(seen) == 8


def test_clipped_key_is_remembered_but_not_identified(world):
    world.reset(seed=0)
    key = world.keys[0]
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
    panel = world.doors[0]
    key = next(k for k in world.keys if k.color == panel.color)
    door = middle(panel)
    away = world._middle_of(panel.doorway.face[0]) - door
    away /= np.linalg.norm(away)
    key.pos = key.pos + door + 1.1 * away - middle(key)
    world.entities = [key, panel]
    detections = ColorShapeDetector()(look_from(world, door + 2.2 * away, door))
    (found,) = [d for d in detections if d.entity_type == EntityType.KEY]
    assert found.complete and math.dist(found.position, Z_UP[:3, :3] @ middle(key)) < 0.25
    # The key hides the middle of the door, so what shows are parts of the panel.
    parts = [Z_UP[:3, :3].T @ d.position - door for d in detections if d is not found]
    assert parts and all(np.abs(p).max() < 0.65 for p in parts)
    assert all(abs(p[panel.doorway.axis]) < 0.1 for p in parts)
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


# Eight cells. First the wrong key is in the way of the right one; then the locked
# door is in a floor or ceiling.
@pytest.mark.parametrize("seed, decoys", [(5, 1), (9, 0)])
def test_key_door_goal_with_ground_truth_pose_and_depth(seed, decoys):
    config = small_config(decoys)
    warm_up()
    loop = make_miniworld_loop(config)
    result = EpisodeRunner(loop, CommittedExplorer(**config["policy"])).run(seed, config["max_steps"])
    assert result.success and result.collisions == 0
    kinds = [k for k in result.decisions if k not in ("FRONTIER", "NONE")]
    assert kinds.index("KEY_PICKUP") < kinds.index("DOOR_OPEN_ACTION") < kinds.index("GOAL")
    assert ("DROP_KEY" in kinds) == bool(decoys)
    # What was used must have been carved out of the map, and nothing else.
    used = COLOR_INDEX[loop.adapter.env.locked[0].color]
    remaining = {(e.entity_type, e.color) for e in loop.state.iter_entities()}
    assert not remaining & {(EntityType.KEY, used), (EntityType.DOOR, used)}
    if not decoys:
        assert not remaining - {(EntityType.GOAL, GREEN)}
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
