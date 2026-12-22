"""The experiment runner.

Every (model, sample, artifact) triple owns a search generator. The engine keeps a window of
samples in flight, collects the severities their searches ask for, applies each perturbation
once however many models need it, and runs inference in batches:

    searches ──probes──▶ perturb (threads) ──▶ infer (batched, GPU) ──▶ score (threads)
        ▲                                                                    │
        └──────────────────────────── damages ───────────────────────────────┘
"""

from __future__ import annotations

import itertools
import json
import os
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import spatial
from .datasets import as_dataset
from .models import ModelAdapter, as_adapter
from .perturb import Params, Perturbation
from .profiles import Profile, build_profile
from .results import Results, environment
from .search import Outcome, Probe, SearchGenerator, build_search
from .tasks import FailureCriterion, Prediction, SegmentationTask, Task, build_task
from .types import Sample


@dataclass
class Baseline:
    """A model's clean prediction on a sample, and what later predictions are judged by."""

    prediction: Prediction
    reference: Any
    scores: dict[str, float]
    confidence: float


@dataclass
class _Job:
    model: ModelAdapter
    sample: Sample
    perturbation: Perturbation
    baseline: Baseline
    generator: SearchGenerator
    probes: list[Probe]
    rows: list[dict[str, Any]] = field(default_factory=list)
    diagnoses: dict[float, dict[str, Any]] = field(default_factory=dict)
    outcome: Outcome | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return self.model.id, self.sample.id, self.perturbation.name


class Fracture:
    """Find where a model breaks.

    >>> lab = Fracture(model, task=SegmentationTask({"Tumor": 1}), profile=MRIProfile())
    >>> results = lab.scan(dataset, failure_threshold=0.2)
    >>> results.export("./results")
    """

    def __init__(
        self,
        model: Any,
        task: str | Task | dict[str, Any],
        profile: str | Profile = "image",
        batch_size: int = 4,
        workers: int | None = None,
        measures: dict[str, Callable[[np.ndarray], float]] | None = None,
    ):
        """``measures`` are functions of an image, such as an image quality index. Each is
        recorded for the clean image of every sample and for every damaged image, as
        ``measure:<name>``. They never change what the search does."""
        self.task = build_task(task)
        self.profile = build_profile(profile)
        models = list(model) if isinstance(model, (list, tuple)) else [model]
        self.models = [as_adapter(m, preprocess=self.profile.preprocess) for m in models]
        ids = [m.id for m in self.models]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Model ids must be unique, got {ids}")
        self.batch_size = batch_size
        self.workers = workers or min(10, os.cpu_count() or 4)
        self.measures = dict(measures or {})

    # -- single steps, shared by scan, replay, the live server and the counterfactuals -----
    def infer(
        self,
        model: ModelAdapter,
        images: Sequence[np.ndarray],
        affine: np.ndarray | Sequence[np.ndarray | None] | None = None,
    ) -> list[Prediction]:
        """Normalize, batch and decode raw-intensity images. Shapes may differ between images.

        ``affine`` is the voxel-to-world matrix of every image, or a list with one per image.
        Only a model that reads geometry (``uses_affine``) needs it.
        """
        affines = list(affine) if isinstance(affine, (list, tuple)) else [affine] * len(images)
        out: list[Any] = [None] * len(images)
        by_shape: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for index, image in enumerate(images):
            by_shape[image.shape].append(index)
        for indices in by_shape.values():
            for chunk in _chunks(indices, self.batch_size):
                batch = np.stack([model.preprocess(images[i]) for i in chunk])
                raws = model.predict(batch, [affines[i] for i in chunk])
                for index, raw in zip(chunk, raws, strict=True):
                    out[index] = self.task.decode(raw)
        return out

    def baseline(
        self, model: ModelAdapter, sample: Sample, prediction: Prediction | None = None
    ) -> Baseline:
        prediction = prediction or self.infer(model, [sample.image], sample.affine)[0]
        truth = self.task.reference(sample)
        reference = prediction.value if truth is None else truth
        return Baseline(
            prediction,
            reference,
            self.task.score(prediction, reference, sample),
            self.task.confidence(prediction, prediction),
        )

    def judge(
        self,
        prediction: Prediction,
        baseline: Baseline,
        sample: Sample,
        perturbation: Perturbation,
        params: Params,
        criterion: FailureCriterion,
    ) -> dict[str, float]:
        """Score a perturbed prediction. Always includes ``damage`` and ``disagreement``."""
        reference, before = baseline.reference, baseline.prediction
        if perturbation.spatial:
            reference = self.task.warp_reference(reference, perturbation, params, sample)
            moved = self.task.warp_reference(before.value, perturbation, params, sample)
            before = Prediction(moved, before.certainty)
        scores = self.task.score(prediction, reference, sample)
        disagreement = self.task.disagreement(prediction, before.value, sample)
        damage = (
            disagreement
            if criterion.metric == "disagreement"
            else self.task.damage(criterion.metric, scores, baseline.scores)
        )
        if np.isnan(damage):
            damage = 0.0
        return {
            "damage": float(damage),
            "disagreement": disagreement,
            "confidence": self.task.confidence(prediction, before),
            **scores,
        }

    def _diagnose(self, job: _Job, prediction: Prediction, params: Params, scores) -> dict | None:
        if not isinstance(self.task, SegmentationTask):
            return None
        region = spatial.worst_region(scores, job.baseline.scores, self.task.regions)
        index = list(self.task.regions).index(region)
        masks = np.stack([job.baseline.prediction.value[index], job.baseline.reference[index]])
        if job.perturbation.spatial:
            masks = job.perturbation.warp(masks, params, job.sample)
        return spatial.diagnose(
            region,
            masks[0],
            prediction.value[index],
            masks[1],
            job.sample.spacing,
            np.any(job.sample.image != 0, axis=0),
            job.sample.affine,
        ).to_dict()

    # -- the experiment --------------------------------------------------------------------
    def scan(
        self,
        dataset: Any,
        failure_threshold: float = 0.2,
        metric: str | None = None,
        seed: int = 42,
        artifacts: Any = None,
        search: Any = "adaptive",
        min_baseline: float = 0.5,
        journal: str | Path | None = None,
        window: int = 4,
        progress: bool | Callable[[int, int, str], None] = True,
        name: str = "experiment",
        config: dict[str, Any] | None = None,
    ) -> Results:
        """Search for the breaking point of every model, sample and artifact.

        ``min_baseline`` leaves out samples the model already gets wrong when clean: there is
        no meaningful breaking point for a prediction that starts out broken. They are counted
        in the results, not hidden.

        ``journal`` is a file that finished searches are appended to. Pass the same path again
        to resume an interrupted scan.
        """
        dataset = as_dataset(dataset)
        strategy = build_search(search)
        perturbations = self.profile.select(artifacts).perturbations
        labeled = self.task.reference(dataset[0]) is not None
        criterion = self.task.criterion(metric, failure_threshold, labeled)
        started = time.time()

        fingerprint = {
            "models": {m.id: m.fingerprint() for m in self.models},
            "seed": seed,
            "criterion": [criterion.metric, criterion.threshold],
            "search": repr(strategy),
            "artifacts": {p.name: p.maximum for p in perturbations.values()},
        }
        if self.measures:
            fingerprint["measures"] = sorted(self.measures)
        log = _Journal(journal, fingerprint)
        report = _progress(progress, len(dataset) * len(self.models) * len(perturbations))
        samples_meta: dict[str, dict[str, Any]] = {}
        baselines: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []

        with ThreadPoolExecutor(self.workers) as pool:
            for start in range(0, len(dataset), window):
                block = list(pool.map(dataset.__getitem__, range(start, min(start + window, len(dataset)))))  # fmt: skip
                jobs: list[_Job] = []
                for model in self.models:
                    clean = self.infer(model, [s.image for s in block], [s.affine for s in block])
                    bases = pool.map(lambda s, p, m=model: self.baseline(m, s, p), block, clean)
                    for sample, base in zip(block, bases, strict=True):
                        if sample.id not in samples_meta:
                            samples_meta[sample.id] = _sample_meta(sample, base) | self._measure(
                                sample.image
                            )
                        score = self.task.baseline_score(criterion.metric, base.scores)
                        usable = not labeled or (np.isfinite(score) and score >= min_baseline)
                        baselines.append(
                            {
                                "model": model.id,
                                "sample": sample.id,
                                "usable": bool(usable),
                                "confidence": base.confidence,
                                **base.scores,
                            }
                        )
                        leaked = {sample.id, samples_meta[sample.id]["hash"]} & model.trained_on
                        for perturbation in perturbations.values():
                            key = (model.id, sample.id, perturbation.name)
                            reason = (
                                "seen in training" if leaked
                                else "baseline below minimum" if not usable
                                else "needs more channels" if not perturbation.supports(sample)
                                else None
                            )  # fmt: skip
                            if reason:
                                skipped.append(dict(zip(("model", "sample", "artifact"), key, strict=True), reason=reason))  # fmt: skip
                                report(1, reason)
                            elif log.has(key):
                                report(1, "resumed")
                            else:
                                generator = strategy.run(criterion.threshold)
                                jobs.append(_Job(model, sample, perturbation, base, generator, next(generator)))  # fmt: skip
                self._drive(jobs, seed, criterion, pool, log, report)
        report(0, "done")

        return Results.build(
            records=log.records,
            baselines=baselines,
            skipped=skipped,
            meta={
                "name": name,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "seconds": round(time.time() - started, 1),
                "seed": seed,
                "task": self.task.name,
                "regions": list(getattr(self.task, "regions", {})),
                "classes": getattr(self.task, "classes", None),
                "labeled": labeled,
                "criterion": {
                    "metric": criterion.metric,
                    "threshold": criterion.threshold,
                    "title": criterion.title,
                    "against": criterion.against,
                },
                "min_baseline": min_baseline,
                "search": {"strategy": type(strategy).__name__, **vars(strategy)},
                "modality": self.profile.modality,
                "artifacts": [
                    p.spec() | {"ticks": [p.describe(t) for t in np.linspace(0, 1, 11)]}
                    for p in perturbations.values()
                ],  # fmt: skip
                "models": [m.describe() for m in self.models],
                "samples": samples_meta,
                "environment": environment(),
                "config": config,
            },
        ).attach(self, dataset)

    def _drive(self, jobs, seed, criterion, pool, log, report) -> None:
        """Advance all searches together until each has its answer."""
        active = jobs
        while active:
            shared: dict[tuple, list[tuple[_Job, Probe]]] = defaultdict(list)
            for job in active:
                for probe in job.probes:
                    shared[(job.sample.id, job.perturbation.name, probe)].append((job, probe))

            def perturb(requests):
                job, (severity, repeat) = requests[0]
                params = job.perturbation.params(job.sample, severity, seed, repeat)
                image = job.perturbation.apply(job.sample, params)
                return requests, params, self._measure(image), image

            damages: dict[int, dict[Probe, float]] = defaultdict(dict)
            scoring = []
            # Bound the number of perturbed volumes alive at once.
            groups = list(shared.values())
            for chunk in _chunks(groups, 8 * self.batch_size):
                ready = pool.map(perturb, chunk)
                queues: dict[str, list] = defaultdict(list)
                for requests, params, measured, image in ready:
                    for job, probe in requests:
                        queue = queues[job.model.id]
                        queue.append((job, probe, params, measured, image))
                        if len(queue) == self.batch_size:
                            scoring.append(self._flush(queue, criterion, pool))
                            queues[job.model.id] = []
                for queue in queues.values():
                    if queue:
                        scoring.append(self._flush(queue, criterion, pool))
            for job, probe, damage in itertools.chain.from_iterable(scoring):
                damages[id(job)][probe] = damage

            waiting = []
            for job in active:
                try:
                    job.probes = job.generator.send(damages[id(job)])
                    waiting.append(job)
                except StopIteration as stop:
                    job.outcome = stop.value
                    log.add(job)
                    report(1, job.model.id)
            active = waiting

    def _measure(self, image: np.ndarray) -> dict[str, float]:
        return {f"measure:{name}": float(measure(image)) for name, measure in self.measures.items()}

    def _flush(self, queue, criterion, pool):
        """One GPU batch; scoring is handed to the pool and returned as a lazy iterator."""
        model = queue[0][0].model
        predictions = self.infer(
            model, [image for *_, image in queue], [job.sample.affine for job, *_ in queue]
        )

        def score(item, prediction):
            job, (severity, repeat), params, measured, _ = item
            values = self.judge(
                prediction, job.baseline, job.sample, job.perturbation, params, criterion
            )
            failed = values["damage"] > criterion.threshold
            if failed and repeat == 0:
                found = self._diagnose(job, prediction, params, values)
                if found:
                    job.diagnoses[severity] = found
            job.rows.append(
                {
                    "severity": severity,
                    "repeat": repeat,
                    "physical": job.perturbation.physical(severity),
                    "label": job.perturbation.label(severity, params),
                    "failed": bool(failed),
                    **values,
                    **measured,
                    "params": params,
                }
            )
            return job, (severity, repeat), values["damage"]

        return pool.map(score, queue, predictions)


def _chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _sample_meta(sample: Sample, base: Baseline) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "hash": sample.content_hash(),
        "shape": list(sample.shape),
        "spacing": [round(s, 4) for s in sample.spacing],
        "channels": list(sample.channels),
    }
    if isinstance(base.reference, np.ndarray) and base.reference.dtype == bool:
        voxel = float(np.prod(sample.spacing)) / 1000
        meta["region_ml"] = [round(float(r.sum()) * voxel, 3) for r in base.reference]
    return meta


def _clean(value: Any) -> Any:
    """JSON has no NaN or infinity, and numpy scalars are not numbers to it."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if np.isnan(value):
            return None
        if np.isinf(value):
            return 1e9 if value > 0 else -1e9
        return round(value, 6)
    return value


class _Journal:
    """Finished searches, in memory and optionally appended to disk for resuming."""

    def __init__(self, path: str | Path | None, fingerprint: dict[str, Any]):
        self.path = Path(path) if path else None
        self.records: list[dict[str, Any]] = []
        header = json.loads(json.dumps(fingerprint))
        if self.path and self.path.exists():
            lines = self.path.read_text().splitlines()
            if lines and json.loads(lines[0]) != header:
                raise ValueError(
                    f"{self.path} belongs to a different experiment. Delete it or use another path."
                )
            for line in lines[1:]:
                try:
                    self.records.append(json.loads(line))
                except json.JSONDecodeError:
                    break  # the last line of an interrupted run
        elif self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(header) + "\n")
        self._done = {(r["model"], r["sample"], r["artifact"]) for r in self.records}

    def has(self, key: tuple[str, str, str]) -> bool:
        return key in self._done

    def add(self, job: _Job) -> None:
        model, sample, artifact = job.key
        outcome = job.outcome.to_dict()
        record = _clean(
            {
                "model": model,
                "sample": sample,
                "artifact": artifact,
                "outcome": outcome,
                "diagnoses": {str(k): v for k, v in job.diagnoses.items()},
                "rows": sorted(job.rows, key=lambda r: (r["repeat"], r["severity"])),
            }
        )
        self.records.append(record)
        self._done.add(job.key)
        if self.path:
            with self.path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")


def _progress(setting, total: int) -> Callable[[int, str], None]:
    if not setting:
        return lambda step, note: None
    if callable(setting):
        done = itertools.count()
        state = {"n": 0}

        def forward(step: int, note: str) -> None:
            next(done)
            state["n"] += step
            setting(state["n"], total, note)

        return forward
    from rich.progress import (  # fmt: skip
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TextColumn,
        TimeRemainingColumn,
    )

    bar = Progress(
        TextColumn("[bold]Searching"),
        BarColumn(complete_style="#F66832", finished_style="#1EDFDB"),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
    )
    bar.start()
    handle = bar.add_task("scan", total=total)

    def update(step: int, note: str) -> None:
        if note == "done":
            bar.stop()
        else:
            bar.update(handle, advance=step)

    return update
