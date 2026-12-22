"""What the web interface reads. Used both by the live server and the static export, so the
two can never drift apart."""

from __future__ import annotations

import gzip
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any

import numpy as np

from .. import anatomy, stats
from ..figures import showcase, slices, style
from ..findings import breaking_rule, findings, noun, reach
from ..replay import find_sample
from ..results import Results, finite
from ..spatial import error_map, worst_region
from ..tasks import SegmentationTask
from ..types import Sample

#: Severity steps on the viewer's slider.
STEPS = np.round(np.linspace(0, 1, 21), 4)


def ladder_steps(onset: float | None) -> np.ndarray:
    """The slider's severities, with the nearest one moved onto the exact breaking point."""
    steps = STEPS.copy()
    if onset:
        steps[max(1, int(np.abs(steps - onset).argmin()))] = onset
    return steps


def viewable(meta: dict[str, Any]) -> bool:
    """Whether the volume viewer has something to show."""
    volumes = all(len(s["shape"]) == 3 for s in meta["samples"].values())
    return meta["task"] == "segmentation" and volumes


def hero_specimen(results: Results) -> str | None:
    """The case the overview opens with: confirmed, vivid, and not a rotation."""
    if not viewable(results.meta):
        return None
    case_id = results.meta.get("hero") or showcase(results)
    if case_id is None:
        return None
    case = results.case(case_id)
    return f"{case['model']}~{case['sample']}~{case['artifact']}"


def run_payload(results: Results) -> dict[str, Any]:
    """Everything the overview page shows."""
    meta = results.meta
    frame = results.breakpoints
    curves = []
    for (model, artifact), part in frame.groupby(["model", "artifact"], sort=False):
        curve = stats.fragility(part["breaking_point"], np.round(np.linspace(0, 1, 41), 4))
        curves.append(
            {"model": model, "artifact": artifact, "cases": len(part),
             **{k: np.round(curve[k], 4).tolist() for k in ("severity", "intact", "low", "high")}}
        )  # fmt: skip
    comparison = results.comparison()
    baseline = results.baselines
    score = next((c for c in ("dice", "correct", "f1") if c in baseline), None)
    models = []
    for model in meta["models"]:
        mine = baseline[baseline["model"] == model["id"]]
        models.append(
            {**model, "clean_score": float(mine[score].mean()) if score else None,
             "usable": int(mine["usable"].sum()), "tested": len(mine)}
        )  # fmt: skip
    return finite(
        {
            "name": meta["name"],
            "credit": (meta.get("config") or {}).get("credit"),
            "created": meta["created"],
            "seconds": meta["seconds"],
            "task": meta["task"],
            "regions": meta["regions"],
            "labeled": meta["labeled"],
            "criterion": meta["criterion"] | {"rule": breaking_rule(meta["criterion"])},
            "min_baseline": meta["min_baseline"],
            "search": meta["search"],
            "seed": meta["seed"],
            "modality": meta["modality"],
            "noun": noun(meta),
            "viewable": viewable(meta),
            "artifacts": [a | {"reach": reach(a)} for a in meta["artifacts"]],
            "models": models,
            "samples": len(meta["samples"]),
            "inferences": len(results.evaluations),
            "searches": len(frame),
            "failures": len(results.failures),
            "curves": curves,
            "summary": results.summary().to_dict("records"),
            "comparison": comparison.to_dict("records") if len(comparison) else [],
            "silent": results.silent().to_dict("records"),
            "findings": findings(results),
            "environment": meta["environment"],
            "hero": hero_specimen(results),
        }
    )


def atlas_payload(results: Results) -> list[dict[str, Any]]:
    """One entry per search, broken or not, with just enough to draw and filter."""
    cases = {(c["model"], c["sample"], c["artifact"]): c for c in results.failures}
    floor = results.baselines[results.baselines["usable"]].groupby("model")["confidence"].quantile(0.05)  # fmt: skip
    out = []
    for record in results.records:
        key = (record["model"], record["sample"], record["artifact"])
        case, outcome = cases.get(key), record["outcome"]
        entry = {
            "model": key[0],
            "sample": key[1],
            "artifact": key[2],
            "curve": [[round(s, 4), round(d, 4)] for s, d in outcome["curve"]],
            "breaking_point": outcome["breaking_point"],
            "strongest": outcome["strongest"],
            "recoveries": outcome["recoveries"],
            "evaluations": outcome["evaluations"],
        }
        if case:
            confidence = case["metrics"].get("confidence")
            entry |= {
                "id": case["id"],
                "physical": case["physical"],
                "damage": case["damage"],
                "persistence": outcome["persistence"],
                "diagnosis": case["diagnosis"],
                "parameters": case["parameters"],
                "confidence": confidence,
                "silent": bool(confidence is not None and confidence >= floor.get(key[0], np.inf)),
            }
        out.append(entry)
    return finite(out)


def _nifti(data: np.ndarray, affine: np.ndarray) -> bytes:
    import nibabel as nib

    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm", "sec")
    return gzip.compress(image.to_bytes(), compresslevel=5)


class Specimens:
    """Severity ladders for any (model, sample, artifact), computed on demand and cached."""

    def __init__(self, results: Results, keep: int = 12):
        self.results = results
        self.lab, self.dataset = results.lab()
        self.cache: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()
        self.keep = keep
        self.lock = Lock()
        meta = results.meta["criterion"]
        self.onset = {(r["model"], r["sample"], r["artifact"]): r["outcome"]["breaking_point"] for r in results.records}  # fmt: skip
        #: The region the headline names: the one diagnosed at the breaking point.
        self.named = {
            (r["model"], r["sample"], r["artifact"]): found["region"]
            for r in results.records
            if (found := r["diagnoses"].get(str(r["outcome"]["breaking_point"])))
            and "region" in found
        }
        self.criterion = self.lab.task.criterion(meta["metric"], meta["threshold"], results.meta["labeled"])  # fmt: skip
        self.viewable = isinstance(self.lab.task, SegmentationTask) and self.dataset[0].is_volume

    def get(self, model: str, sample: str, artifact: str) -> dict[str, Any]:
        key = (model, sample, artifact)
        with self.lock:  # one GPU, one job at a time
            if key not in self.cache:
                self.cache[key] = self._ladder(*key)
                while len(self.cache) > self.keep:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            return self.cache[key]

    def _ladder(self, model_id: str, sample_id: str, artifact: str) -> dict[str, Any]:
        lab = self.lab
        model = next(m for m in lab.models if m.id == model_id)
        perturbation = lab.profile.perturbations[artifact]
        sample = find_sample(self.dataset, sample_id)
        seed = self.results.meta["seed"]
        baseline = lab.baseline(model, sample)
        levels = ladder_steps(self.onset.get((model_id, sample_id, artifact)))
        every = [perturbation.params(sample, s, seed) for s in levels]
        with ThreadPoolExecutor(lab.workers) as pool:
            images = list(pool.map(lambda sp: sample.image if sp[0] == 0 else perturbation.apply(sample, sp[1]), zip(levels, every, strict=True)))  # fmt: skip
            predictions = lab.infer(model, images, sample.affine)
            judged = list(pool.map(lambda pq: lab.judge(pq[0], baseline, sample, perturbation, pq[1], self.criterion), zip(predictions, every, strict=True)))  # fmt: skip

        worst = max(judged, key=lambda v: v["damage"])
        region = self.named.get((model_id, sample_id, artifact))
        if region not in lab.task.regions:
            region = worst_region(worst, baseline.scores, lab.task.regions)
        index = list(lab.task.regions).index(region)
        channel = slices.display_channel(sample, every[-1])
        low, high = slices.window(sample.image[channel])
        shown = lambda v: np.clip((v - low) / (high - low) * 254 + 1, 0, 255) * (v != 0)  # noqa: E731
        clean = sample.image[channel]
        frames, codes = [], []
        for params, image, prediction in zip(every, images, predictions, strict=True):
            masks = np.stack([baseline.prediction.value[index], baseline.reference[index]])
            if perturbation.spatial:
                masks = perturbation.warp(masks, params, sample)
            damaged = image[channel]
            frames.append(dim_lost(shown(damaged), damaged, clean, lambda v: 0.3 * shown(v)))
            codes.append(error_map(masks[0], prediction.value[index], masks[1]))
        affine = sample.affine if sample.affine is not None else np.eye(4)
        steps = [
            {
                "severity": float(s),
                "label": perturbation.label(s, params),
                "damage": values["damage"],
                "failed": values["damage"] > self.criterion.threshold,
                "confidence": values["confidence"],
                "regions": {r: values.get(f"dice:{r}") for r in lab.task.regions},
                "hd95_mm": values.get(f"hd95_mm:{region}"),
                "volume_ml": values.get(f"volume_ml:{region}"),
            }
            for s, params, values in zip(levels, every, judged, strict=True)
        ]
        middle = codes[0] if codes[0].any() else np.any(codes, axis=0)
        return {
            "ladder": finite(
                {
                    "model": model_id, "sample": sample_id, "artifact": artifact,
                    "region": region, "channel": sample.channel_name(channel),
                    "steps": steps, "shape": list(sample.shape),
                    "spacing": list(sample.spacing),
                    # A crop has no air around it, so in 3D it would hide what is inside.
                    "solid": solid(sample),
                    "focus": [float(x) for x in _centroid(middle, affine)],
                }
            ),
            "image": _nifti(np.stack(frames, -1).astype(np.uint8), affine),
            "codes": _nifti(np.stack(codes, -1).astype(np.uint8), affine),
            "surface": b"" if solid(sample) else _nifti(*surface(sample)),
        }  # fmt: skip


def solid(sample: Sample) -> bool:
    """Whether the image is a crop from inside the body, with no air around it."""
    return bool(np.any(sample.image != 0, axis=0).mean() > 0.8)


def surface(sample: Sample) -> tuple[np.ndarray, np.ndarray]:
    """The brain surface for the 3D view, from the sharpest source the dataset offers.

    A dataset may put ``(volume, affine)``, or a function that returns it, in ``meta["surface"]``.
    """
    given = sample.meta.get("surface")
    if given is not None:
        return given() if callable(given) else given
    affine = sample.affine if sample.affine is not None else np.eye(4)
    brain = np.any(sample.image != 0, axis=0)
    for index, name in enumerate(sample.channels):
        if name.lower() in ("t1", "t1w"):
            voxel = float(np.mean(sample.spacing))
            return anatomy.cortex(sample.image[index], brain, voxel), affine
    return anatomy.outline(brain), affine


def dim_lost(shown: np.ndarray, damaged: np.ndarray, clean: np.ndarray, dim: Any) -> np.ndarray:
    """Where the clean scan had data and the damaged one has none, show the clean data dimmed.

    A missing sequence would otherwise be a black frame, with nothing to say what was lost.
    """
    lost = (damaged == 0) & (clean != 0)
    return np.where(lost, dim(clean), shown) if lost.any() else shown


def _centroid(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    where = np.argwhere(mask > 0)
    voxel = where.mean(0) if len(where) else (np.array(mask.shape) - 1) / 2
    return (affine @ [*voxel, 1.0])[:3]


def film(results: Results, case: dict[str, Any], size: int = 320) -> bytes:
    """Thumbnail of one failure at its breaking point: anatomy, annotation and prediction."""
    import cv2

    replayed = results.replay(case["id"])
    sample, perturbation = replayed["sample"], replayed["perturbation"]
    image = replayed["image"]
    if replayed["baseline"].prediction.value is None or not isinstance(results.lab()[0].task, SegmentationTask):  # fmt: skip
        shown = np.clip(np.moveaxis(image, 0, -1), 0, 255)
        picture = cv2.resize(shown, (size, size)) / (255 if image.max() > 1.5 else 1)
    else:
        picture = draw_film(results, case, sample, perturbation, image, replayed, size)
    if picture.shape[-1] == 1:
        picture = np.repeat(picture, 3, -1)
    ok, data = cv2.imencode(".webp", (np.clip(picture, 0, 1)[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 78])  # fmt: skip
    assert ok
    return data.tobytes()


def draw_film(results, case, sample, perturbation, image, replayed, size) -> np.ndarray:
    regions = results.lab()[0].task.regions
    region = worst_region(replayed["values"], replayed["baseline"].scores, regions)
    index = list(regions).index(region)
    reference = replayed["baseline"].reference[index]
    if perturbation.spatial:
        reference = perturbation.warp(reference[None], case["parameters"], sample)[0]
    after = replayed["prediction"].value[index]
    channel = slices.display_channel(sample, case["parameters"])
    if sample.is_volume:
        where = slices.busiest_slice(reference ^ after)
        cut = lambda v: slices.plane(v, 2, where)  # noqa: E731
    else:
        cut = lambda v: v  # noqa: E731
    flat, truth, guess = cut(image[channel]), cut(reference), cut(after)
    low = slices.window(sample.image[channel])[0]
    flat = dim_lost(flat, flat, cut(sample.image[channel]), lambda v: low + 0.3 * (v - low))
    side = max(flat.shape)
    pad = [((side - s) // 2, side - s - (side - s) // 2) for s in flat.shape]
    flat, truth, guess = np.pad(flat, pad), np.pad(truth, pad), np.pad(guess, pad)
    picture = slices.gray(flat, slices.window(sample.image[channel]), size)
    picture = slices.outline(picture, truth, style.TRUTH, 2)
    return slices.outline(picture, guess, style.BREAK, 2)
