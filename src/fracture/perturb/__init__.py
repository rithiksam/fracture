"""Perturbations and the registry that names them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from . import image, mri
from .base import Params, Perturbation

IMAGE: dict[str, type[Perturbation]] = {
    cls.name: cls
    for cls in (
        image.GaussianBlur,
        image.DefocusMotion,
        image.GaussianNoise,
        image.ContrastLoss,
        image.Rotation2D,
        image.JpegCompression,
        image.Occlusion,
        image.ResolutionLoss2D,
    )
}

MRI: dict[str, type[Perturbation]] = {
    cls.name: cls
    for cls in (
        mri.MotionArtifact,
        mri.GhostingArtifact,
        mri.SpikeArtifact,
        mri.BiasFieldArtifact,
        mri.ResolutionLoss,
        mri.RicianNoise,
        mri.MissingModality,
        mri.Misregistration,
        mri.Rotation3D,
        mri.ContrastShift,
    )
}

_REGISTRIES = {"image": IMAGE, "mri": MRI}


def register(cls: type[Perturbation], modality: str) -> type[Perturbation]:
    """Add a custom perturbation so configs and the CLI can refer to it by name."""
    _REGISTRIES[modality][cls.name] = cls
    return cls


def build(
    modality: str,
    artifacts: Iterable[str | Perturbation] | Mapping[str, Any] | None = None,
) -> dict[str, Perturbation]:
    """Resolve names, instances or ``{name: options}`` into perturbation objects."""
    registry = _REGISTRIES[modality]
    if artifacts is None:
        return {name: cls() for name, cls in registry.items()}
    if isinstance(artifacts, Mapping):
        items = [(name, options) for name, options in artifacts.items()]
    else:
        items = [(a, None) for a in artifacts]
    built: dict[str, Perturbation] = {}
    for item, options in items:
        if isinstance(item, Perturbation):
            built[item.name] = item
            continue
        if item not in registry:
            raise KeyError(
                f"Unknown {modality} artifact {item!r}. Available: {', '.join(sorted(registry))}"
            )
        if isinstance(options, (int, float)):
            options = {"maximum": options}
        built[item] = registry[item](**(options or {}))
    return built


__all__ = ["IMAGE", "MRI", "Params", "Perturbation", "build", "register"]
