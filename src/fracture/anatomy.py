"""The brain surface that the 3D view draws around a prediction."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

#: Value of the 8-bit volumes below at the surface itself.
SURFACE = 128


def cortex(t1: np.ndarray, brain: np.ndarray, voxel: float = 1.0) -> np.ndarray:
    """The boundary between gray matter and fluid in a skull-stripped T1 scan, as an 8-bit field.

    The coils see the brain unevenly, so every value is taken relative to its surroundings. The
    interior is filled: only the folds are wanted, and a flat inside packs well.
    """
    inside = brain.astype(np.float32)
    capped = np.minimum(t1, np.percentile(t1[brain], 98)) * inside
    around = 14 / voxel
    local = ndimage.gaussian_filter(capped, around) / np.maximum(
        ndimage.gaussian_filter(inside, around), 1e-3
    )
    even = np.clip(t1 / np.maximum(local, 1e-3), 0, 1.6) * inside
    even = ndimage.gaussian_filter(even, 0.7)
    level = 0.765 * np.percentile(even[brain], 55)
    core = ndimage.binary_erosion(brain, iterations=max(1, round(9 / voxel)))
    filled = 2 * ndimage.gaussian_filter(core.astype(np.float32), 1.5)
    field = np.maximum(even / level, filled) * SURFACE
    return np.clip(field, 0.45 * SURFACE, 1.45 * SURFACE).astype(np.uint8)


def outline(brain: np.ndarray) -> np.ndarray:
    """A smooth hull, for images without a T1 scan to take the folds from."""
    smooth = ndimage.gaussian_filter(brain.astype(np.float32), 1.2)
    return np.clip(smooth * 2 * SURFACE, 0, 255).astype(np.uint8)
