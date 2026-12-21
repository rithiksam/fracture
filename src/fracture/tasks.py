"""What a model is asked to do, and how to tell that it has stopped doing it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import metrics
from .perturb.base import Params, Perturbation
from .types import Boxes, Sample


@dataclass(frozen=True)
class Prediction:
    """A decoded model output.

    ``value`` is region masks ``(R, *spatial)``, a class index, or :class:`Boxes`.
    ``certainty`` is per-voxel ``max(p, 1 - p)`` for segmentation and one number otherwise.
    """

    value: Any
    certainty: Any = None


@dataclass(frozen=True)
class FailureCriterion:
    """A failure is ``damage > threshold``, where damage is 0 for an unchanged prediction."""

    metric: str
    threshold: float
    title: str
    against: str  # "ground truth" or "baseline prediction"


class Task(ABC):
    name: str
    default_metric: str
    #: metric name -> (score it is computed from, plain-language title)
    damage_metrics: Mapping[str, tuple[str, str]]

    @abstractmethod
    def decode(self, raw: Any) -> Prediction: ...

    @abstractmethod
    def reference(self, sample: Sample) -> Any | None:
        """Ground truth in the same form as ``Prediction.value``, or None if unlabeled."""

    @abstractmethod
    def score(self, pred: Prediction, reference: Any, sample: Sample) -> dict[str, float]: ...

    @abstractmethod
    def confidence(self, pred: Prediction, baseline: Prediction) -> float: ...

    def warp_reference(
        self, reference: Any, perturbation: Perturbation, params: Params, sample: Sample
    ) -> Any:
        return reference

    def criterion(self, metric: str | None, threshold: float, labeled: bool) -> FailureCriterion:
        """Resolve the failure rule, refusing to call disagreement an accuracy loss."""
        metric = metric or (self.default_metric if labeled else "disagreement")
        if metric != "disagreement" and self._score_of(metric) is None:
            options = ", ".join([*self.damage_metrics, "disagreement"])
            raise ValueError(
                f"Unknown {self.name} failure metric {metric!r}. Choose from {options}"
            )
        if not labeled:
            metric = "disagreement"
        if metric == "disagreement":
            return FailureCriterion(
                metric, threshold, "Change from baseline", "baseline prediction"
            )
        title = self.damage_metrics[metric.partition(":")[0]][1]
        if ":" in metric:
            title += f" on {metric.partition(':')[2].lower()}"
        return FailureCriterion(metric, threshold, title, "ground truth")

    def _score_of(self, metric: str) -> str | None:
        """Name of the score a damage metric is computed from, or None if there is no such one."""
        return self.damage_metrics[metric][0] if metric in self.damage_metrics else None

    def baseline_score(self, metric: str, scores: Mapping[str, float]) -> float:
        """How good a clean prediction is, for leaving out cases that start out broken.

        Always the task's main score, on the one region the metric is about if it names one.
        """
        main = self.damage_metrics[self.default_metric][0]
        region = metric.partition(":")[2]
        return float(scores.get(f"{main}:{region}" if region else main, 1.0))

    def damage(self, metric: str, scores: Mapping[str, float], base: Mapping[str, float]) -> float:
        key = self._score_of(metric)
        return float(base[key] - scores[key])

    @abstractmethod
    def disagreement(self, pred: Prediction, baseline: Any, sample: Sample) -> float: ...


class SegmentationTask(Task):
    """Semantic segmentation in 2D or 3D, with optionally overlapping regions.

    ``regions`` maps a name to the label values it is made of, so BraTS's nested tumor
    regions are ``{"Whole tumor": (1, 2, 3), "Tumor core": (1, 3), ...}``.

    ``output="labels"`` means the model emits one channel per label (softmax).
    ``output="regions"`` means one channel per region (sigmoid).
    """

    name = "segmentation"
    default_metric = "dice_drop"
    damage_metrics = {
        "dice_drop": ("dice", "Dice lost"),
        "iou_drop": ("iou", "IoU lost"),
        "surface_dice_drop": ("surface_dice", "Surface Dice lost"),
        "volume_change": ("volume_error", "Volume error gained"),
        "hd95_rise": ("hd95_mm", "HD95 gained (mm)"),
    }

    def __init__(
        self,
        regions: Mapping[str, int | Sequence[int]],
        output: str = "labels",
        surface_tolerance_mm: float = 2.0,
    ):
        if output not in ("labels", "regions"):
            raise ValueError("output must be 'labels' or 'regions'")
        self.regions = {
            name: (labels,) if isinstance(labels, int) else tuple(labels)
            for name, labels in regions.items()
        }
        self.output = output
        self.surface_tolerance_mm = surface_tolerance_mm

    def decode(self, raw):
        raw = np.asarray(raw, dtype=np.float32)
        if self.output == "regions":
            if raw.shape[0] != len(self.regions):
                raise ValueError(
                    f"Model returned {raw.shape[0]} channels for {len(self.regions)} regions"
                )
            return Prediction(raw > 0.5, np.maximum(raw, 1 - raw).min(axis=0))
        labels = raw.argmax(axis=0)
        return Prediction(self._to_regions(labels), raw.max(axis=0))

    def _to_regions(self, labels: np.ndarray) -> np.ndarray:
        return np.stack([np.isin(labels, values) for values in self.regions.values()])

    def reference(self, sample):
        if sample.target is None:
            return None
        target = np.asarray(sample.target)
        if target.ndim == sample.image.ndim:
            return target.astype(bool)
        return self._to_regions(target)

    def warp_reference(self, reference, perturbation, params, sample):
        return perturbation.warp(reference, params, sample) if perturbation.spatial else reference

    def score(self, pred, reference, sample):
        out: dict[str, float] = {}
        per_region = []
        for index, name in enumerate(self.regions):
            values = metrics.region_metrics(
                pred.value[index], reference[index], sample.spacing, self.surface_tolerance_mm
            )
            per_region.append(values)
            out.update({f"{key}:{name}": value for key, value in values.items()})
        for key in ("dice", "iou", "surface_dice", "hd95_mm"):
            values = np.array([r[key] for r in per_region])
            out[key] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
        errors = np.abs([r["volume_error"] for r in per_region])
        out["volume_error"] = float(np.nanmean(errors)) if np.isfinite(errors).any() else np.nan
        out["components"] = float(sum(r["components"] for r in per_region))
        return out

    def _score_of(self, metric):
        kind, _, region = metric.partition(":")
        if kind not in self.damage_metrics or (region and region not in self.regions):
            return None
        score = self.damage_metrics[kind][0]
        return f"{score}:{region}" if region else score

    def damage(self, metric, scores, base):
        key = self._score_of(metric)
        if metric.startswith("volume_change"):  # signed per region, so compare sizes of error
            return float(abs(scores[key]) - abs(base[key]))
        if metric.startswith("hd95_rise"):
            return float(scores[key] - base[key])
        return float(base[key] - scores[key])

    def disagreement(self, pred, baseline, sample):
        values = [metrics.dice(p, b) for p, b in zip(pred.value, baseline, strict=True)]
        finite = [v for v in values if np.isfinite(v)]
        if not finite:
            return float(pred.value.any())
        return 1.0 - float(np.mean(finite))

    def confidence(self, pred, baseline):
        """Mean certainty over every voxel that is, or was, called foreground.

        Including the baseline foreground matters: a model that silently loses a tumor is
        certain about the *background* it now sees there, and that certainty is the danger.
        """
        region = pred.value.any(axis=0)
        if baseline.value.shape == pred.value.shape:
            region = region | baseline.value.any(axis=0)
        return float(pred.certainty[region].mean()) if region.any() else float("nan")


class ClassificationTask(Task):
    """Single-label image classification. Damage is the confidence lost on the true class."""

    name = "classification"
    default_metric = "label_flip"
    damage_metrics = {
        "label_flip": ("correct", "Wrong label"),
        "confidence_drop": ("true_confidence", "Confidence lost on the true class"),
    }

    def __init__(self, classes: Sequence[str] | None = None):
        self.classes = list(classes) if classes else None

    def decode(self, raw):
        raw = np.asarray(raw, dtype=np.float32).ravel()
        return Prediction(int(raw.argmax()), raw)

    def reference(self, sample):
        return None if sample.target is None else int(sample.target)

    def score(self, pred, reference, sample):
        return {
            "correct": float(pred.value == reference),
            "true_confidence": float(pred.certainty[reference]),
            "predicted": float(pred.value),
        }

    def disagreement(self, pred, baseline, sample):
        return float(pred.value != baseline)

    def confidence(self, pred, baseline):
        return float(pred.certainty.max())


class DetectionTask(Task):
    """Object detection, scored by F1 after one-to-one box matching."""

    name = "detection"
    default_metric = "f1_drop"
    damage_metrics = {
        "f1_drop": ("f1", "F1 lost"),
        "recall_drop": ("recall", "Recall lost"),
    }

    def __init__(
        self,
        classes: Sequence[str] | None = None,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.5,
    ):
        self.classes = list(classes) if classes else None
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold

    def decode(self, raw):
        boxes = raw if isinstance(raw, Boxes) else Boxes(**raw)
        keep = (
            boxes.scores >= self.score_threshold
            if boxes.scores is not None
            else np.ones(len(boxes), dtype=bool)
        )
        scores = None if boxes.scores is None else boxes.scores[keep]
        kept = Boxes(boxes.xyxy[keep], boxes.labels[keep], scores)
        return Prediction(kept, scores)

    def reference(self, sample):
        return sample.target

    def warp_reference(self, reference, perturbation, params, sample):
        if not perturbation.spatial:
            return reference
        boxes, keep = [], []
        for index, (x0, y0, x1, y1) in enumerate(np.round(reference.xyxy).astype(int)):
            mask = np.zeros((1, *sample.shape), dtype=bool)
            mask[0, max(y0, 0) : y1, max(x0, 0) : x1] = True
            rows, cols = np.nonzero(perturbation.warp(mask, params, sample)[0])
            if rows.size:
                boxes.append([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
                keep.append(index)
        xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        return Boxes(xyxy, np.asarray(reference.labels)[keep])

    def score(self, pred, reference, sample):
        out = metrics.detection_f1(pred.value, reference, self.iou_threshold)
        return {**out, "detections": float(len(pred.value))}

    def disagreement(self, pred, baseline, sample):
        value = metrics.detection_f1(pred.value, baseline, self.iou_threshold)["f1"]
        return 1.0 - value if np.isfinite(value) else float(len(pred.value) > 0)

    def confidence(self, pred, baseline):
        scores = pred.certainty
        return float(np.mean(scores)) if scores is not None and len(scores) else float("nan")


def build_task(task: str | Task | Mapping[str, Any]) -> Task:
    """Accept a task object, its name, or ``{"type": name, **options}``."""
    if isinstance(task, Task):
        return task
    options = {"type": task} if isinstance(task, str) else dict(task)
    kind = options.pop("type")
    kinds = {
        "segmentation": SegmentationTask,
        "classification": ClassificationTask,
        "detection": DetectionTask,
    }
    if kind not in kinds:
        raise ValueError(f"Unknown task {kind!r}. Choose from {', '.join(kinds)}")
    if kind == "segmentation" and "regions" not in options:
        raise ValueError(
            "Segmentation needs to know its regions, for example "
            'SegmentationTask(regions={"Tumor": 1}) or {"type": "segmentation", "regions": {...}}'
        )
    return kinds[kind](**options)
