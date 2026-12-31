"""Phase 4 gate: a phantom obstacle in a doorway must not stall the agent."""

import numpy as np
import pytest

pytest.importorskip("miniworld")
pytest.importorskip(
    "cube_room_agent.adapters._slam_bridge", reason="C++ bridge not built", exc_type=ImportError
)

from cube_room_agent.envs.cube_world import middle  # noqa: E402
from cube_room_agent.nav.config import load_yaml  # noqa: E402
from cube_room_agent.policy.committed_explorer import CommittedExplorer  # noqa: E402
from cube_room_agent.runner import (  # noqa: E402
    CONFIG_DIR,
    EpisodeRunner,
    make_miniworld_loop,
    warm_up,
)


def panel_depth(panel, pose: np.ndarray, k: np.ndarray, shape) -> np.ndarray:
    """z-depth of an axis-aligned door panel along each pixel's ray."""
    rows, cols = np.mgrid[: shape[0], : shape[1]]
    rays = np.stack([(cols - k[0, 2]) / k[0, 0], (rows - k[1, 2]) / k[1, 1], np.ones(shape)], -1)
    rays = rays @ pose[:3, :3].T
    low = middle(panel) - panel.size / 2 - pose[:3, 3]
    high = middle(panel) + panel.size / 2 - pose[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        near, far = np.sort([low / rays, high / rays], axis=0)
    enter, leave = near.max(axis=-1), far.min(axis=-1)
    return np.where((enter < leave) & (enter > 0), enter, np.inf)


# A door in a wall and one in the floor or ceiling, of a cube with eight cells.
@pytest.mark.parametrize("seed, vertical", [(2, False), (9, True)])
def test_transient_phantom_door_triggers_recovery(seed, vertical):
    config = load_yaml(CONFIG_DIR / "miniworld_slam.yaml")
    config["env"] = {
        "cells_per_side": 2, "merged_rooms": 1,
        "locked_doors": 1, "decoy_doors": 0, "decoy_keys": 0,
    }
    warm_up()
    loop = make_miniworld_loop(config)
    env = loop.adapter.env
    render = env.render_camera
    phantom_frames = []

    def corrupted(pose, with_depth=False):
        image, depth = render(pose, with_depth)
        door = env.doors[0]
        # Once opened, the door keeps haunting the depth image for 15 s.
        if with_depth and door not in env.entities and len(phantom_frames) < 75:
            phantom_frames.append(loop.state.step_count)
            depth = np.minimum(depth, panel_depth(door, pose, env.rig.intrinsics, depth.shape))
        return image, depth.astype(np.float32) if with_depth else None

    env.render_camera = corrupted
    policy = CommittedExplorer(**config["policy"])
    result = EpisodeRunner(loop, policy).run(seed, config["max_steps"])
    assert (env.locked[0].axis == 1) == vertical
    assert len(phantom_frames) == 75, "the artifact was never exercised"
    assert result.success and result.collisions == 0
    assert result.steps > phantom_frames[-1], "success must come after the artifact clears"
