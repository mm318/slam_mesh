"""Stereo depth from images smaller than the cameras deliver.

Inference time grows with the number of pixels, and mapping needs far fewer than
tracking does. Basalt therefore keeps the full images, and only the depth
network gets reduced ones.

A network that cannot make out a surface invents a plausible one: seen at a
shallow angle, a hatch becomes more floor. The full images show which depths are
wrong, so those are discarded. They are never replaced by another estimate.
"""

from __future__ import annotations

from typing import Callable, Tuple

import cv2
import numpy as np

Size = Tuple[int, int]  # Width, height.


def images_agree(
    left: np.ndarray,
    right: np.ndarray,
    disparity: np.ndarray,
    window: int = 7,
    min_correlation: float = 0.8,
    min_contrast: float = 2.0,
) -> np.ndarray:
    """Pixels whose surroundings look alike in both images at this disparity.

    Compares grayscale patches by normalized cross-correlation. Where the left
    patch has less contrast than `min_contrast` gray levels, there is nothing to
    compare, and the disparity stands.
    """
    height, width = disparity.shape
    cols, rows = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    left, right = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) for image in (left, right)
    )
    shifted = cv2.remap(
        right, cols - disparity.astype(np.float32), rows, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    def mean(values: np.ndarray) -> np.ndarray:
        return cv2.blur(values, (window, window))

    left_mean, right_mean = mean(left), mean(shifted)
    left_variance = mean(left * left) - left_mean**2
    right_variance = mean(shifted * shifted) - right_mean**2
    covariance = mean(left * shifted) - left_mean * right_mean
    scale = np.sqrt(np.maximum(left_variance * right_variance, 1e-3))
    return (left_variance < min_contrast**2) | (covariance >= min_correlation * scale)


class ReducedStereo:
    """Adapts a depth estimator with a small, fixed input size to full images.

    The images are scaled evenly to the model's width. The network needs sizes
    divisible by 32, so rows missing from its height are filled by repeating the
    border, half above and half below, and dropped from the result.
    """

    def __init__(self, image_size: Size, model_size: Size, focal_times_baseline: float):
        (width, height), (model_width, model_height) = image_size, model_size
        self.image_size = image_size
        self.focal_times_baseline = focal_times_baseline  # At full size.
        self.scale = model_width / width
        self.rows, rest = divmod(height * model_width, width)
        if self.scale > 1 or rest or not self.rows <= model_height < self.rows + 32:
            raise ValueError(f"Cannot scale {image_size} images evenly to a {model_size} model")
        self.width = model_width
        self.above = (model_height - self.rows) // 2
        self.below = model_height - self.rows - self.above

    def reduce(self, image: np.ndarray) -> np.ndarray:
        if self.scale < 1:
            image = cv2.resize(image, (self.width, self.rows), interpolation=cv2.INTER_AREA)
        if self.above or self.below:
            image = cv2.copyMakeBorder(image, self.above, self.below, 0, 0, cv2.BORDER_REPLICATE)
        return np.ascontiguousarray(image)

    def restore(self, depth: np.ndarray) -> np.ndarray:
        """Full-size metric depth. Never blends the two sides of an edge."""
        depth = depth[self.above : self.above + self.rows]
        return cv2.resize(depth, self.image_size, interpolation=cv2.INTER_NEAREST)

    def estimate(
        self,
        estimator: Callable[[np.ndarray, np.ndarray], np.ndarray],
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
    ) -> np.ndarray:
        """Metric depth for every pixel of the left image; 0 where unknown."""
        depth = self.restore(estimator(self.reduce(left_bgr), self.reduce(right_bgr)))
        known = depth > 0
        disparity = self.focal_times_baseline / np.where(known, depth, np.inf)
        known &= images_agree(left_bgr, right_bgr, disparity)
        return np.where(known, depth, 0).astype(np.float32)
