"""Phase 4 gate: a phantom obstacle in a doorway must not stall the agent."""

import numpy as np
import pytest

pytest.importorskip("miniworld")
pytest.importorskip(
    "mental_map_agent.adapters._slam_bridge", reason="C++ bridge not built", exc_type=ImportError
)

from mental_map_agent.envs.keydoor_world import LockedDoor  # noqa: E402
from mental_map_agent.nav.config import load_yaml  # noqa: E402
from mental_map_agent.policy.heuristic_policy import HeuristicPolicy  # noqa: E402
from mental_map_agent.runner import (  # noqa: E402
    CONFIG_DIR,
    EpisodeRunner,
    make_miniworld_loop,
    warm_up,
)


def panel_depth(panel: LockedDoor, pose: np.ndarray, k: np.ndarray, shape) -> np.ndarray:
    """z-depth of an axis-aligned doorway panel along each pixel's ray."""
    rows, cols = np.mgrid[: shape[0], : shape[1]]
    rays = np.stack([(cols - k[0, 2]) / k[0, 0], (rows - k[1, 2]) / k[1, 1], np.ones(shape)], -1)
    rays = rays @ pose[:3, :3].T
    thin, wide = (0, 2) if panel.size[0] < panel.size[2] else (2, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (panel.pos[thin] - pose[thin, 3]) / rays[..., thin]
        hit = pose[:3, 3] + rays * z[..., None]
        inside = (np.abs(hit[..., wide] - panel.pos[wide]) < panel.size[wide] / 2) & (
            (hit[..., 1] > 0) & (hit[..., 1] < panel.size[1])
        )
    return np.where(inside & (z > 0), z, np.inf)


def test_transient_phantom_door_triggers_recovery():
    config = load_yaml(CONFIG_DIR / "miniworld_slam.yaml")
    warm_up()
    loop = make_miniworld_loop(config)
    env = loop.adapter.env
    render = env.render_camera
    phantom_frames = []

    def corrupted(pose, with_depth=False):
        image, depth = render(pose, with_depth)
        # Once opened, the door keeps haunting the depth image for 15 s.
        if with_depth and env.door not in env.entities and len(phantom_frames) < 75:
            phantom_frames.append(loop.state.step_count)
            depth = np.minimum(depth, panel_depth(env.door, pose, env.rig.intrinsics, depth.shape))
        return image, depth.astype(np.float32) if with_depth else None

    env.render_camera = corrupted
    policy = HeuristicPolicy(**config["policy"])
    result = EpisodeRunner(loop, policy).run(3, config["max_steps"])
    assert len(phantom_frames) == 75, "the artifact was never exercised"
    assert result.success and result.collisions == 0
    assert result.steps > phantom_frames[-1], "success must come after the artifact clears"
