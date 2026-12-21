"""A profile bundles the artifacts and defaults that suit one kind of image."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .perturb import Perturbation, build


@dataclass
class Profile:
    modality: str
    artifacts: Any = None
    #: Normalization given to bare ``nn.Module`` models that do not bring their own.
    preprocess: str = "none"
    perturbations: dict[str, Perturbation] = field(init=False)

    def __post_init__(self) -> None:
        self.perturbations = build(self.modality, self.artifacts)

    def select(self, names) -> Profile:
        return Profile(self.modality, names, self.preprocess) if names is not None else self


class MRIProfile(Profile):
    def __init__(self, artifacts: Any = None, preprocess: str = "zscore_nonzero"):
        super().__init__("mri", artifacts, preprocess)


class ImageProfile(Profile):
    def __init__(self, artifacts: Any = None, preprocess: str = "imagenet"):
        super().__init__("image", artifacts, preprocess)


def build_profile(spec: Any, artifacts: Any = None) -> Profile:
    if isinstance(spec, Profile):
        return spec.select(artifacts)
    kinds = {"mri": MRIProfile, "image": ImageProfile}
    if spec not in kinds:
        raise ValueError(f"Unknown profile {spec!r}. Choose from {', '.join(kinds)}")
    return kinds[spec](artifacts)
