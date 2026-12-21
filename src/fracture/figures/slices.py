"""Turning volumes into pictures."""

from __future__ import annotations

import cv2
import numpy as np

from ..types import Sample
from .style import ERROR_COLORS, FILM, TISSUE, rgb


def display_channel(sample: Sample, params: dict | None = None) -> int:
    """The sequence to show: the one that was damaged, else FLAIR, where tumors stand out."""
    if params and "channel" in params:
        return int(params["channel"])
    for index, name in enumerate(sample.channels):
        if "flair" in name.lower():
            return index
    return 0


def window(image: np.ndarray) -> tuple[float, float]:
    values = image[image != 0]
    if not values.size:
        return 0.0, 1.0
    low, high = np.percentile(values, [1, 99.6])
    return (0.0 if image.min() >= 0 and (image == 0).mean() > 0.2 else float(low)), float(high)


def plane(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    """A slice in viewing orientation: patient's left on the left, anterior or superior up."""
    return np.flipud(np.take(volume, index, axis=axis).T)


def busiest_slice(mask: np.ndarray, axis: int = 2) -> int:
    counts = mask.sum(axis=tuple(a for a in range(3) if a != axis))
    return int(counts.argmax()) if counts.any() else mask.shape[axis] // 2


def crop_box(mask: np.ndarray, margin: int = 3) -> tuple[slice, slice]:
    """Square window around the content of a 2D mask."""
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not rows.size:
        return slice(None), slice(None)
    center = ((rows[0] + rows[-1]) / 2, (cols[0] + cols[-1]) / 2)
    half = max(rows[-1] - rows[0], cols[-1] - cols[0]) / 2 + margin
    out = []
    for c, size in zip(center, mask.shape, strict=True):
        low = int(np.clip(round(c - half), 0, max(size - round(2 * half), 0)))
        out.append(slice(low, min(size, low + round(2 * half))))
    return out[0], out[1]


def enlarge(picture: np.ndarray, size: int) -> np.ndarray:
    scale = size / max(picture.shape[:2])
    shape = (max(1, round(picture.shape[1] * scale)), max(1, round(picture.shape[0] * scale)))
    return np.clip(cv2.resize(picture.astype(np.float32), shape, interpolation=cv2.INTER_CUBIC), 0, None)  # fmt: skip


def gray(picture: np.ndarray, limits: tuple[float, float], size: int) -> np.ndarray:
    """Grayscale anatomy as RGB, with air in the color of the panel."""
    low, high = limits
    value = np.clip((enlarge(picture - low, size)) / max(high - low, 1e-8), 0, 1)[..., None]
    return rgb(FILM) * (1 - value) + rgb(TISSUE) * value


def smooth_mask(mask: np.ndarray, size: int) -> np.ndarray:
    scale = size / max(mask.shape)
    big = enlarge(mask.astype(np.float32), size)
    return cv2.GaussianBlur(big, (0, 0), max(scale * 0.35, 0.1))


def outline(picture: np.ndarray, mask: np.ndarray, color: str, width: int = 2) -> np.ndarray:
    size = max(picture.shape[:2])
    shape = (smooth_mask(mask, size) > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(shape, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    # A dark casing keeps the line readable where the tissue under it is bright or noisy.
    for paint, thickness, strength in ((FILM, width + 3, 0.6), (color, width, 1.0)):
        layer = np.zeros((*picture.shape[:2], 1), np.float32)
        cv2.drawContours(layer, contours, -1, 1.0, thickness, cv2.LINE_AA)
        picture = picture * (1 - layer * strength) + rgb(paint) * layer * strength
    return picture


def paint_errors(picture: np.ndarray, codes: np.ndarray, strength: float = 0.82) -> np.ndarray:
    size = max(picture.shape[:2])
    out = picture
    for code, color in ERROR_COLORS.items():
        if (codes == code).any():
            alpha = np.clip((smooth_mask(codes == code, size) - 0.35) / 0.3, 0, 1)[..., None]
            weight = strength * (0.34 if code == 1 else 1.0)
            out = out * (1 - alpha * weight) + rgb(color) * alpha * weight
    return out
