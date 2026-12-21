"""The perturbation contract.

A perturbation is split into two halves so that failures are exactly reproducible and a
severity sweep is a continuous path:

``draw``   picks the nuisance parameters once (which way the head moved, where the spike
           landed). It sees a random generator.
``at``     scales those parameters to a severity in ``[0, 1]`` and returns plain numbers.
           No randomness.
``apply``  turns numbers into pixels. Pure: the same sample and parameters always give the
           same output, so the saved parameters *are* the failure.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from ..types import Sample, stable_seed

Params = dict[str, Any]


class Perturbation(ABC):
    name: ClassVar[str]
    title: ClassVar[str]
    #: What the physical scale measures, e.g. "head movement".
    quantity: ClassVar[str]
    unit: ClassVar[str] = ""
    #: True when anatomy moves, so references must be warped to match.
    spatial: ClassVar[bool] = False
    #: Physical value at severity 1.
    maximum: float = 1.0
    #: Minimum number of channels the artifact makes sense for.
    min_channels: ClassVar[int] = 1

    def __init__(self, maximum: float | None = None):
        if maximum is not None:
            if maximum <= 0:
                raise ValueError(f"{self.name}: maximum must be positive, got {maximum}")
            self.maximum = float(maximum)

    # -- the three halves of the contract ------------------------------------------------
    @abstractmethod
    def draw(self, sample: Sample, rng: np.random.Generator) -> Params: ...

    @abstractmethod
    def at(self, severity: float, drawn: Params, sample: Sample) -> Params: ...

    @abstractmethod
    def apply(self, sample: Sample, params: Params) -> np.ndarray: ...

    def warp(self, masks: np.ndarray, params: Params, sample: Sample) -> np.ndarray:
        """Carry ``(R, *spatial)`` masks into the perturbed space."""
        return masks

    # -- conveniences --------------------------------------------------------------------
    def supports(self, sample: Sample) -> bool:
        return sample.image.shape[0] >= self.min_channels

    def params(self, sample: Sample, severity: float, seed: int, repeat: int = 0) -> Params:
        rng = np.random.default_rng(stable_seed(seed, sample.id, self.name, repeat))
        return self.at(float(severity), self.draw(sample, rng), sample)

    def __call__(
        self, sample: Sample, severity: float, seed: int = 0, repeat: int = 0
    ) -> tuple[Sample, Params]:
        params = self.params(sample, severity, seed, repeat)
        if severity <= 0:
            return sample, params
        return sample.with_image(self.apply(sample, params)), params

    def physical(self, severity: float) -> float:
        return float(severity) * self.maximum

    def describe(self, severity: float) -> str:
        return f"{self.physical(severity):.3g}{self.unit}"

    def label(self, severity: float, params: Params) -> str:
        """Like ``describe``, for one applied perturbation whose random draw is known."""
        return self.describe(severity)

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "quantity": self.quantity,
            "unit": self.unit.strip(),
            "maximum": self.maximum,
            "spatial": self.spatial,
        }


def foreground(image: np.ndarray) -> np.ndarray | None:
    """Mask of real signal when an image is skull-stripped or zero-padded, else ``None``."""
    mask = np.any(image != 0, axis=0)
    return mask if mask.mean() < 0.8 else None


def signal_scale(image: np.ndarray) -> np.ndarray:
    """Per-channel 99th percentile of the signal; the unit artifacts are scaled in."""
    flat = image.reshape(image.shape[0], -1)
    scales = []
    for channel in flat:
        values = channel[channel != 0]
        scales.append(np.percentile(np.abs(values), 99) if values.size else 1.0)
    return np.maximum(np.asarray(scales, dtype=np.float64), 1e-8)
