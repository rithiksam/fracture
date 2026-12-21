"""Perturbations for ordinary 2D images."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from .base import Perturbation, signal_scale


def _scale(image: np.ndarray) -> float:
    """White level: 255 for byte images, 1 for unit images, else the bright signal."""
    peak = float(image.max())
    if peak > 1.5:
        return 255.0 if peak <= 255 else float(signal_scale(image).max())
    return 1.0


def _hwc(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.moveaxis(image, 0, -1))


def _chw(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = image[..., None]
    return np.moveaxis(image, -1, 0).astype(np.float32)


class GaussianBlur(Perturbation):
    name, title = "blur", "Blur"
    quantity, unit = "blur radius", "% of width"
    maximum = 4.0

    def draw(self, sample, rng):
        return {}

    def at(self, severity, drawn, sample):
        return {"sigma_px": round(self.physical(severity) / 100 * max(sample.shape), 6)}

    def apply(self, sample, params):
        sigma = (0, *[params["sigma_px"]] * 2)
        return ndimage.gaussian_filter(sample.image, sigma).astype(np.float32)


class DefocusMotion(Perturbation):
    name, title = "motion_blur", "Motion blur"
    quantity, unit = "camera travel", "% of width"
    maximum = 15.0

    def draw(self, sample, rng):
        return {"angle_deg": round(float(rng.uniform(0, 180)), 4)}

    def at(self, severity, drawn, sample):
        return {**drawn, "length_px": round(self.physical(severity) / 100 * max(sample.shape), 4)}

    def apply(self, sample, params):
        length = params["length_px"]
        size = int(np.ceil(length)) | 1
        if size < 3:
            return sample.image
        kernel = np.zeros((size, size), np.float32)
        angle = np.radians(params["angle_deg"])
        center = (size - 1) / 2
        for t in np.linspace(-length / 2, length / 2, 4 * size):
            kernel[
                int(round(center + t * np.sin(angle))), int(round(center + t * np.cos(angle)))
            ] += 1
        return _chw(cv2.filter2D(_hwc(sample.image), -1, kernel / kernel.sum()))


class GaussianNoise(Perturbation):
    name, title = "noise", "Noise"
    quantity, unit = "noise level", "%"
    maximum = 60.0

    def draw(self, sample, rng):
        return {"noise_seed": int(rng.integers(0, 2**31))}

    def at(self, severity, drawn, sample):
        return {**drawn, "sigma": round(self.physical(severity) / 100, 6)}

    def apply(self, sample, params):
        rng = np.random.default_rng(params["noise_seed"])
        white = _scale(sample.image)
        noisy = sample.image + rng.normal(size=sample.image.shape) * params["sigma"] * white
        return np.clip(noisy, 0, white).astype(np.float32)


class ContrastLoss(Perturbation):
    name, title = "contrast", "Contrast loss"
    quantity, unit = "contrast removed", "%"
    maximum = 98.0

    def draw(self, sample, rng):
        return {}

    def at(self, severity, drawn, sample):
        return {"keep": round(1 - self.physical(severity) / 100, 6)}

    def apply(self, sample, params):
        mean = sample.image.mean()
        return ((sample.image - mean) * params["keep"] + mean).astype(np.float32)


class Rotation2D(Perturbation):
    name, title = "rotation", "Rotation"
    quantity, unit = "rotation", "°"
    spatial = True
    maximum = 180.0

    def draw(self, sample, rng):
        return {"sign": int(rng.choice([-1, 1]))}

    def at(self, severity, drawn, sample):
        return {"angle_deg": round(drawn["sign"] * self.physical(severity), 6)}

    @staticmethod
    def _rotate(array: np.ndarray, angle: float, flags: int, border: int) -> np.ndarray:
        height, width = array.shape[1:]
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1.0)
        return _chw(
            cv2.warpAffine(_hwc(array), matrix, (width, height), flags=flags, borderMode=border)
        )

    def apply(self, sample, params):
        return self._rotate(
            sample.image, params["angle_deg"], cv2.INTER_LINEAR, cv2.BORDER_REFLECT_101
        )

    def warp(self, masks, params, sample):
        moved = self._rotate(
            masks.astype(np.float32), params["angle_deg"], cv2.INTER_LINEAR, cv2.BORDER_REFLECT_101
        )
        return moved >= 0.5


class JpegCompression(Perturbation):
    name, title = "compression", "JPEG compression"
    quantity, unit = "JPEG quality", ""
    maximum = 1.0

    def draw(self, sample, rng):
        return {}

    def at(self, severity, drawn, sample):
        return {"quality": int(round(100 * (1 - self.physical(severity)) ** 2)) or 1}

    def apply(self, sample, params):
        white = _scale(sample.image)
        pixels = np.clip(_hwc(sample.image) * (255 / white), 0, 255).astype(np.uint8)
        if pixels.shape[-1] not in (1, 3):
            raise ValueError("JPEG compression needs a 1- or 3-channel image")
        _, code = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, params["quality"]])
        return _chw(cv2.imdecode(code, cv2.IMREAD_UNCHANGED)) * (white / 255)

    def describe(self, severity):
        return f"quality {self.at(severity, {}, None)['quality']}"


class Occlusion(Perturbation):
    name, title = "occlusion", "Occlusion"
    quantity, unit = "area covered", "%"
    maximum = 80.0

    def draw(self, sample, rng):
        return {"center": [round(float(c), 4) for c in rng.uniform(0.25, 0.75, 2)]}

    def at(self, severity, drawn, sample):
        return {**drawn, "area": round(self.physical(severity) / 100, 6)}

    def apply(self, sample, params):
        shape = np.asarray(sample.shape)
        size = np.sqrt(params["area"]) * shape
        start = np.clip(np.asarray(params["center"]) * shape - size / 2, 0, shape - size)
        lo, hi = np.round(start).astype(int), np.round(start + size).astype(int)
        out = np.array(sample.image)
        out[:, lo[0] : hi[0], lo[1] : hi[1]] = sample.image.mean(axis=(1, 2), keepdims=True)
        return out


class ResolutionLoss2D(Perturbation):
    name, title = "resolution", "Resolution loss"
    quantity, unit = "pixels kept per side", "%"
    maximum = 97.0

    def draw(self, sample, rng):
        return {}

    def at(self, severity, drawn, sample):
        return {"keep": round(1 - self.physical(severity) / 100, 6)}

    def apply(self, sample, params):
        height, width = sample.shape
        small = (max(2, round(width * params["keep"])), max(2, round(height * params["keep"])))
        reduced = cv2.resize(_hwc(sample.image), small, interpolation=cv2.INTER_AREA)
        return _chw(cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR))

    def describe(self, severity):
        return f"{100 - self.physical(severity):.0f}%"
