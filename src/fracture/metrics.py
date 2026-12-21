"""Metrics for segmentation, classification and detection.

Conventions worth knowing before comparing numbers with another tool:

* A region that is absent from the reference has no Dice. It is ``nan`` and left out of
  averages; predicting it anyway shows up in ``volume_error`` and the component counts.
* HD95 is ``inf`` when a region exists in the reference and the prediction is empty.
* Distances are in mm, using the voxel spacing of the sample.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .types import Boxes


def _bounding_slices(mask: np.ndarray, margin: int = 1) -> tuple[slice, ...] | None:
    slices = []
    for axis in range(mask.ndim):
        line = np.flatnonzero(mask.any(axis=tuple(a for a in range(mask.ndim) if a != axis)))
        if not line.size:
            return None
        slices.append(slice(max(line[0] - margin, 0), min(line[-1] + 1 + margin, mask.shape[axis])))
    return tuple(slices)


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    total = int(pred.sum()) + int(ref.sum())
    if not ref.any():
        return float("nan")
    return 2.0 * int((pred & ref).sum()) / total


def iou(pred: np.ndarray, ref: np.ndarray) -> float:
    if not ref.any():
        return float("nan")
    return int((pred & ref).sum()) / int((pred | ref).sum())


def surface_distances(
    pred: np.ndarray, ref: np.ndarray, spacing: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Distances in mm from each surface to the other, ``(pred→ref, ref→pred)``."""
    box = _bounding_slices(pred | ref)
    if box is None:
        return np.empty(0), np.empty(0)
    # Pad so that structures touching the edge of the volume still have a surface there.
    pred, ref = np.pad(pred[box], 1), np.pad(ref[box], 1)
    pred_edge = pred & ~ndimage.binary_erosion(pred)
    ref_edge = ref & ~ndimage.binary_erosion(ref)
    if not pred_edge.any() or not ref_edge.any():
        inf = np.full(1, np.inf)
        return (inf if pred_edge.any() else np.empty(0)), (inf if ref_edge.any() else np.empty(0))
    to_ref = ndimage.distance_transform_edt(~ref_edge, sampling=spacing)
    to_pred = ndimage.distance_transform_edt(~pred_edge, sampling=spacing)
    return to_ref[pred_edge], to_pred[ref_edge]


def hausdorff95(forward: np.ndarray, backward: np.ndarray) -> float:
    if not forward.size and not backward.size:
        return float("nan")
    if not forward.size or not backward.size:
        return float("inf")
    if np.isinf(forward).any() or np.isinf(backward).any():
        return float("inf")
    return float(max(np.percentile(forward, 95), np.percentile(backward, 95)))


def surface_dice(forward: np.ndarray, backward: np.ndarray, tolerance_mm: float) -> float:
    total = forward.size + backward.size
    if not total:
        return float("nan")
    return float(((forward <= tolerance_mm).sum() + (backward <= tolerance_mm).sum()) / total)


def component_count(mask: np.ndarray, min_voxels: int = 8) -> int:
    box = _bounding_slices(mask)
    if box is None:
        return 0
    labels, count = ndimage.label(mask[box])
    if not count:
        return 0
    return int((np.bincount(labels.ravel())[1:] >= min_voxels).sum())


def region_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    spacing: tuple[float, ...],
    surface_tolerance_mm: float = 2.0,
) -> dict[str, float]:
    """Every supported segmentation metric for one region."""
    voxel = float(np.prod(spacing))
    pred_volume, ref_volume = int(pred.sum()) * voxel, int(ref.sum()) * voxel
    forward, backward = surface_distances(pred, ref, spacing)
    has_ref = ref_volume > 0
    return {
        "dice": dice(pred, ref),
        "iou": iou(pred, ref),
        "hd95_mm": hausdorff95(forward, backward) if has_ref else float("nan"),
        "surface_dice": surface_dice(forward, backward, surface_tolerance_mm)
        if has_ref
        else float("nan"),
        "volume_ml": pred_volume / 1000,
        "volume_error": (pred_volume - ref_volume) / ref_volume if has_ref else float("nan"),
        "components": float(component_count(pred)),
    }


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None).prod(-1)
    area = lambda x: np.clip(x[:, 2:] - x[:, :2], 0, None).prod(-1)  # noqa: E731
    return overlap / np.maximum(area(a)[:, None] + area(b)[None] - overlap, 1e-9)


def detection_f1(pred: Boxes, ref: Boxes, threshold: float = 0.5) -> dict[str, float]:
    """Greedy one-to-one matching by score, same class only."""
    if not len(ref):
        return {"f1": float("nan"), "precision": float("nan"), "recall": float("nan")}
    overlap = box_iou(pred.xyxy, ref.xyxy)
    overlap = np.where(pred.labels[:, None] == ref.labels[None], overlap, 0.0)
    order = np.argsort(-pred.scores) if pred.scores is not None else np.arange(len(pred))
    taken = np.zeros(len(ref), dtype=bool)
    for i in order:
        candidates = np.where(taken, 0.0, overlap[i])
        best = int(candidates.argmax())
        if candidates[best] >= threshold:
            taken[best] = True
    hits = int(taken.sum())
    precision = hits / len(pred) if len(pred) else 0.0
    recall = hits / len(ref)
    return {"f1": 2 * hits / (len(pred) + len(ref)), "precision": precision, "recall": recall}
