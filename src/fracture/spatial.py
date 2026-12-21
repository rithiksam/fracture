"""Where a prediction went wrong, and what kind of wrong it is."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage

#: Codes used in error maps, figures and the viewer. Order is part of the file format.
ERROR_CODES = {
    0: "background",
    1: "still correct",
    2: "lost",
    3: "invented",
    4: "missed even when clean",
    5: "invented even when clean",
}


def error_map(baseline: np.ndarray, perturbed: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Code each voxel by how the perturbation changed it, for one region.

    Nothing is lost in the coding: the reference is codes 1, 2 and 4, and the perturbed
    prediction is codes 1, 3 and 5.
    """
    out = np.zeros(reference.shape, dtype=np.uint8)
    out[perturbed & reference] = 1
    out[reference & ~perturbed] = 2
    out[perturbed & ~reference] = 3
    out[reference & ~perturbed & ~baseline] = 4
    out[perturbed & ~reference & baseline] = 5
    return out


@dataclass(frozen=True)
class RegionDiagnosis:
    region: str
    mode: str
    lost_ml: float
    invented_ml: float
    missing_structures: int
    false_structures: int
    fragments_gained: int
    boundary_shift_mm: float
    where: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _components(mask: np.ndarray, min_voxels: int) -> tuple[np.ndarray, list[int]]:
    labels, count = ndimage.label(mask)
    if not count:
        return labels, []
    sizes = np.bincount(labels.ravel())
    return labels, [i for i in range(1, count + 1) if sizes[i] >= min_voxels]


def _unmatched(a: np.ndarray, b: np.ndarray, min_voxels: int) -> int:
    """Components of ``a`` that ``b`` does not touch."""
    labels, ids = _components(a, min_voxels)
    touched = set(np.unique(labels[b & a]))
    return sum(i not in touched for i in ids)


def describe_location(mask: np.ndarray, anatomy: np.ndarray, affine: np.ndarray | None) -> str:
    """Plain-language position of a region inside the head, e.g. "left anterior superior"."""
    if mask.ndim != 3 or affine is None or not mask.any():
        return ""
    center = np.array(ndimage.center_of_mass(anatomy if anatomy.any() else np.ones_like(mask)))
    offset = np.asarray(affine)[:3, :3] @ (np.array(ndimage.center_of_mass(mask)) - center)
    names = (("left", "right"), ("posterior", "anterior"), ("inferior", "superior"))
    words = [pair[int(d > 0)] for pair, d in zip(names, offset, strict=True) if abs(d) > 8.0]
    return " ".join(words) or "central"


def diagnose(
    region: str,
    baseline: np.ndarray,
    perturbed: np.ndarray,
    reference: np.ndarray,
    spacing: tuple[float, ...],
    anatomy: np.ndarray,
    affine: np.ndarray | None = None,
    min_voxels: int = 8,
) -> RegionDiagnosis:
    """Name the way a region failed, relative to the model's own baseline."""
    voxel_ml = float(np.prod(spacing)) / 1000
    lost = reference & baseline & ~perturbed
    invented = perturbed & ~reference & ~baseline
    before, after = int(baseline.sum()), int(perturbed.sum())
    missing = _unmatched(reference & baseline, perturbed, min_voxels)
    false = _unmatched(perturbed, reference | baseline, min_voxels)
    gained = len(_components(perturbed, min_voxels)[1]) - len(_components(baseline, min_voxels)[1])

    shift = 0.0
    if before and after:
        # Signed distance to the baseline surface, positive outside. The surface lies half a
        # voxel beyond the last voxel center, on both sides.
        half = 0.5 * float(np.mean(spacing))
        outside = ndimage.distance_transform_edt(~baseline, sampling=spacing)
        inside = ndimage.distance_transform_edt(baseline, sampling=spacing)
        signed = np.where(baseline, half - inside, outside - half)
        edge = lambda m: m & ~ndimage.binary_erosion(m)  # noqa: E731
        shift = float(signed[edge(perturbed)].mean() - signed[edge(baseline)].mean())

    ratio = after / before if before else float("inf")
    if before and ratio < 0.1:
        mode = "vanished"
    elif false and invented.sum() > max(lost.sum(), min_voxels):
        mode = "hallucinated"
    elif gained >= 2 and ratio < 1.3:
        mode = "fragmented"
    elif ratio < 0.8:
        mode = "shrunk"
    elif ratio > 1.25:
        mode = "overgrown"
    else:
        mode = "displaced"
    affected = lost if lost.sum() >= invented.sum() else invented
    return RegionDiagnosis(
        region=region,
        mode=mode,
        lost_ml=round(float(lost.sum()) * voxel_ml, 3),
        invented_ml=round(float(invented.sum()) * voxel_ml, 3),
        missing_structures=missing,
        false_structures=false,
        fragments_gained=gained,
        boundary_shift_mm=round(shift, 3),
        where=describe_location(affected, anatomy, affine),
    )


def worst_region(scores: dict[str, float], base: dict[str, float], regions) -> str:
    """The region that lost the most Dice."""
    drops = {r: base.get(f"dice:{r}", np.nan) - scores.get(f"dice:{r}", np.nan) for r in regions}
    finite = {r: d for r, d in drops.items() if np.isfinite(d)}
    return max(finite, key=finite.get) if finite else next(iter(regions))
