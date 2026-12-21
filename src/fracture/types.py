"""The data that flows through an experiment."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Boxes:
    """Detections or box annotations in pixel ``(x0, y0, x1, y1)`` order."""

    xyxy: np.ndarray
    labels: np.ndarray
    scores: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.xyxy)


@dataclass(frozen=True)
class Sample:
    """One image or volume, channel first, in its original intensity units.

    Perturbations act on these raw intensities. Normalization belongs to the model
    adapter, because in deployment it happens after the scanner has done its damage.
    """

    id: str
    image: np.ndarray
    target: Any = None
    affine: np.ndarray | None = None
    channels: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.image.ndim not in (3, 4):
            raise ValueError(
                f"Sample {self.id!r}: expected a channel-first image (C,H,W) or volume "
                f"(C,X,Y,Z), got shape {self.image.shape}"
            )
        if self.channels and len(self.channels) != self.image.shape[0]:
            raise ValueError(
                f"Sample {self.id!r}: {len(self.channels)} channel names for "
                f"{self.image.shape[0]} channels"
            )

    @property
    def is_volume(self) -> bool:
        return self.image.ndim == 4

    @property
    def shape(self) -> tuple[int, ...]:
        return self.image.shape[1:]

    @property
    def spacing(self) -> tuple[float, ...]:
        """Voxel size in mm (1.0 per axis when there is no affine)."""
        if self.affine is None:
            return (1.0,) * (self.image.ndim - 1)
        sizes = np.sqrt((np.asarray(self.affine)[:3, :3] ** 2).sum(axis=0))
        return tuple(float(s) for s in sizes[: self.image.ndim - 1])

    def channel_name(self, index: int) -> str:
        return self.channels[index] if self.channels else f"channel {index}"

    def with_image(self, image: np.ndarray, target: Any = None) -> Sample:
        return replace(
            self,
            image=image.astype(np.float32, copy=False),
            target=self.target if target is None else target,
        )

    def content_hash(self) -> str:
        return array_hash(self.image)


def array_hash(array: np.ndarray) -> str:
    """Stable digest of an array's shape, dtype and bytes."""
    digest = hashlib.blake2b(digest_size=12)
    digest.update(repr((array.shape, array.dtype.str)).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def stable_seed(*parts: object) -> np.random.SeedSequence:
    """A seed that depends only on the values given, never on process or hash order."""
    digest = hashlib.blake2b(repr(parts).encode(), digest_size=16).digest()
    return np.random.SeedSequence(int.from_bytes(digest, "little"))
