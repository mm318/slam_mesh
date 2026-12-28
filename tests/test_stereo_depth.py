"""Depth from reduced images must stay metric and aligned with the full image."""

import numpy as np
import pytest

from mental_map_agent.adapters.stereo_depth import ReducedStereo

FOCAL_TIMES_BASELINE = 40.0  # Pixels times meters.


def stereo_pair(depth, contrast):
    """A left image and the right one that shows the same surfaces."""
    rng = np.random.default_rng(0)
    height, width = depth.shape
    right = np.uint8(128 + contrast * rng.uniform(-1, 1, (height, width + 100)))
    shift = np.round(FOCAL_TIMES_BASELINE / depth).astype(int)
    rows, cols = np.mgrid[:height, :width]
    left = right[rows, cols - shift + 100]
    return tuple(np.repeat(image[..., None], 3, axis=2) for image in (left, right[:, 100:]))


def test_images_keep_their_proportions_and_fill_the_model():
    reduced = ReducedStereo((640, 480), (320, 256), FOCAL_TIMES_BASELINE)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[100:200, 200:400] = 255
    small = reduced.reduce(image)
    assert small.shape == (256, 320, 3)
    rows, cols = np.nonzero(small[..., 0])
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (58, 107, 100, 199)


def test_depth_returns_to_the_pixels_it_was_seen_at():
    reduced = ReducedStereo((640, 480), (320, 256), FOCAL_TIMES_BASELINE)
    truth = np.full((480, 640), 4.0, dtype=np.float32)
    truth[100:200, 200:400] = 1.5
    seen = []

    def estimator(left, right):
        seen.append((left.shape, right.shape))
        depth = np.where(left[..., 0] > 0, 1.5, 4.0).astype(np.float32)
        depth[:8], depth[-8:] = 99.0, 99.0  # Padding; must not reach the map.
        return depth

    left = np.zeros((480, 640, 3), dtype=np.uint8)
    left[100:200, 200:400] = 255
    depth = reduced.restore(estimator(reduced.reduce(left), reduced.reduce(left)))
    assert seen == [((256, 320, 3), (256, 320, 3))]
    assert np.array_equal(depth, truth)  # Also: no values between 1.5 and 4 m.


def test_full_size_model_sees_the_images_unchanged():
    reduced = ReducedStereo((640, 480), (640, 480), FOCAL_TIMES_BASELINE)
    image = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    assert reduced.scale == 1 and np.array_equal(reduced.reduce(image), image)


@pytest.mark.parametrize("size", [(320, 224), (320, 288), (448, 320), (1280, 960)])
def test_uneven_or_larger_sizes_are_rejected(size):
    with pytest.raises(ValueError, match="evenly"):
        ReducedStereo((640, 480), size, FOCAL_TIMES_BASELINE)


@pytest.mark.parametrize("contrast, noticed", [(60, True), (0, False)])
def test_invented_surface_is_dropped_where_the_images_can_tell(contrast, noticed):
    truth = np.full((480, 640), 2.0, dtype=np.float32)
    hatch = (slice(200, 280), slice(250, 400))
    truth[hatch] = 5.0
    left, right = stereo_pair(truth, contrast)
    reduced = ReducedStereo((640, 480), (640, 480), FOCAL_TIMES_BASELINE)
    correct = reduced.estimate(lambda *_: truth, left, right)
    invented = reduced.estimate(lambda *_: np.full_like(truth, 2.0), left, right)

    # Leave out borders, where a patch covers both surfaces.
    inside = (slice(206, 274), slice(256, 394))
    around = (slice(10, 190), slice(110, 630))
    assert np.array_equal(correct[inside], truth[inside])
    assert np.array_equal(correct[around], truth[around])
    assert np.array_equal(invented[around], truth[around])
    assert (invented[inside] == 0).mean() == pytest.approx(float(noticed), abs=0.02)
