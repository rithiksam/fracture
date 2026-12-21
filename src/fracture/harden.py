"""Turn the failures a scan found into a training augmentation.

The recipe spends augmentation where the model is weak: an artifact's probability is
proportional to how much tolerance the model lacks, and its severities run from nothing to
somewhat past the typical breaking point. Going far beyond it would mostly teach the model
about images no one could segment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from .perturb import Perturbation, build
from .types import Sample

if TYPE_CHECKING:  # pragma: no cover
    from .results import Results


@dataclass
class Recipe:
    modality: str
    #: artifact -> relative probability, summing to 1
    weights: dict[str, float]
    #: artifact -> highest severity to sample
    ceilings: dict[str, float]
    maxima: dict[str, float]
    probability: float = 0.5
    source: str = ""

    def __post_init__(self) -> None:
        self._perturbations: dict[str, Perturbation] = build(
            self.modality, {n: {"maximum": self.maxima[n]} for n in self.weights}
        )

    @classmethod
    def from_results(
        cls, results: Results, model: str, probability: float = 0.5, reach: float = 1.5,
        minimum_weight: float = 0.02,
    ) -> Recipe:  # fmt: skip
        summary = results.summary()
        summary = summary[summary["model"] == model].set_index("artifact")
        if summary.empty:
            raise KeyError(f"No results for model {model!r}")
        lacking = (1 - summary["tolerance"]).where(lambda x: x >= minimum_weight).dropna()
        if lacking.empty:
            raise ValueError(f"{model} tolerated every artifact; there is nothing to harden")
        total = float(lacking.sum())
        # Where half the cases never broke there is no median; use the whole range.
        median = summary["median_breaking_point"].astype(float).fillna(1.0)
        return cls(
            modality=results.meta["modality"],
            weights={a: round(float(w) / total, 4) for a, w in lacking.items()},
            ceilings={a: round(min(1.0, reach * float(median[a])), 4) for a in lacking.index},
            maxima={a: results.artifact(a)["maximum"] for a in lacking.index},
            probability=probability,
            source=f"{results.meta['name']} / {model}",
        )

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        """Perturb a training sample, warping its labels when anatomy moves."""
        if rng.random() >= self.probability:
            return sample
        names = list(self.weights)
        p = np.array([self.weights[n] for n in names])
        perturbation = self._perturbations[names[rng.choice(len(names), p=p / p.sum())]]
        if not perturbation.supports(sample):
            return sample
        severity = float(rng.uniform(0, self.ceilings[perturbation.name]))
        params = perturbation.at(severity, perturbation.draw(sample, rng), sample)
        target = sample.target
        if perturbation.spatial and isinstance(target, np.ndarray):
            target = _warp_labels(target, perturbation, params, sample)
        return sample.with_image(perturbation.apply(sample, params), target)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(yaml.safe_dump(asdict(self), sort_keys=False))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Recipe:
        return cls(**yaml.safe_load(Path(path).read_text()))


def _warp_labels(target, perturbation, params, sample) -> np.ndarray:
    if target.ndim == sample.image.ndim:
        return perturbation.warp(target.astype(bool), params, sample)
    out = np.zeros_like(target)
    for value in np.unique(target):
        if value:
            out[perturbation.warp((target == value)[None], params, sample)[0]] = value
    return out
