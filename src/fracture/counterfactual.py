"""Counterfactual questions about a failure.

``localize``  Which part of the image has to be damaged for the model to fail, and which part
              would have to be repaired for it to recover? Answered by delta debugging over
              blocks of the image: the result is *minimal*, so leaving out any one block
              changes the verdict.

``compound``  Which artifacts are harmless alone and break the model together?
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import ndimage

from .perturb import Params, Perturbation
from .types import Sample

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Baseline, Fracture
    from .results import Results
    from .tasks import FailureCriterion

Blocks = frozenset[int]


# -- the search ----------------------------------------------------------------------------
def minimal_set(
    items: Sequence[int], evaluate: Callable[[list[Blocks]], list[float]], threshold: float
) -> tuple[Blocks | None, dict[int, float], int]:
    """Smallest-first search for a set whose value exceeds ``threshold``.

    ``evaluate`` scores many sets at once. Three stages: *rank* items by how much the full set
    loses without them and how much they achieve alone, *grow* the ranking's shortest
    sufficient prefix, then *prune* until no single item can be removed.

    Returns the set (None if even the full set is not enough), the ranking and the number of
    sets evaluated. The result is 1-minimal, as in delta debugging; a smaller set that shares
    no structure with it may exist.
    """
    everything = frozenset(items)
    alone = [frozenset([i]) for i in items]
    without = [everything - {i} for i in items]
    values = evaluate([everything, *alone, *without])
    used = len(values)
    full = values[0]
    effect = {
        item: (values[1 + k] + (full - values[1 + len(items) + k])) / 2
        for k, item in enumerate(items)
    }
    if full <= threshold:
        return None, effect, used

    ranked = sorted(items, key=lambda i: -effect[i])
    low, high = 0, len(ranked)  # prefix of length `high` is known to be sufficient
    while high - low > 1:
        sizes = sorted({low + max(1, (high - low) * k // 5) for k in range(1, 5)} - {high})
        scores = evaluate([frozenset(ranked[:n]) for n in sizes])
        used += len(sizes)
        enough = [n for n, v in zip(sizes, scores, strict=True) if v > threshold]
        if enough:
            high = enough[0]
        low = max([low, *[n for n in sizes if n < high]])
    current = list(ranked[:high])

    while len(current) > 1:
        scores = evaluate([frozenset(current) - {i} for i in current])
        used += len(current)
        removable = [(v, i) for v, i in zip(scores, current, strict=True) if v > threshold]
        if not removable:
            break
        # Drop the weakest half of the removable blocks if that still works, else just one.
        removable.sort(reverse=True)
        bulk = [i for _, i in removable[: max(1, len(removable) // 2)]]
        if len(bulk) > 1:
            used += 1
            if evaluate([frozenset(current) - set(bulk)])[0] <= threshold:
                bulk = bulk[:1]
        current = [i for i in current if i not in bulk]
    return frozenset(current), effect, used


# -- localization --------------------------------------------------------------------------
@dataclass
class Localization:
    #: Smallest damaged region that is enough to cause the failure, as a soft mask.
    cause: np.ndarray | None
    #: Smallest repaired region that is enough to undo it.
    cure: np.ndarray | None
    #: How much each block contributes to the damage, painted back onto the image grid.
    influence: np.ndarray
    cause_share: float | None
    cure_share: float | None
    #: Distance from the cause to the nearest reference voxel (0 when they overlap).
    cause_distance_mm: float | None
    damage_full: float
    damage_cause: float | None
    damage_cure: float | None
    evaluations: int
    blocks: int

    def to_dict(self) -> dict[str, Any]:
        arrays = {"cause", "cure", "influence"}
        return {k: v for k, v in self.__dict__.items() if k not in arrays}


def _block_labels(image: np.ndarray, grid: int) -> tuple[np.ndarray, list[int]]:
    """Cut the signal's bounding box into roughly cubic blocks, ignoring empty ones."""
    signal = np.any(image != 0, axis=0)
    bounds = []
    for axis in range(signal.ndim):
        line = np.flatnonzero(signal.any(axis=tuple(a for a in range(signal.ndim) if a != axis)))
        bounds.append((line[0], line[-1] + 1))
    edge = max(hi - lo for lo, hi in bounds) / grid
    labels = np.zeros(signal.shape, dtype=np.int32)
    stride = 1
    for axis, (lo, hi) in enumerate(bounds):
        count = max(1, round((hi - lo) / edge))
        index = np.clip((np.arange(signal.shape[axis]) - lo) * count // (hi - lo), 0, count - 1)
        shape = [1] * signal.ndim
        shape[axis] = -1
        labels += (index * stride).reshape(shape)
        stride *= count
    sizes = np.bincount(labels[signal], minlength=stride)
    keep = np.flatnonzero(sizes > 0.05 * sizes.max())
    return np.where(signal, labels, -1), keep.tolist()


def localize(
    lab: Fracture,
    model: Any,
    sample: Sample,
    perturbation: Perturbation,
    params: Params,
    criterion: FailureCriterion,
    baseline: Baseline | None = None,
    grid: int = 6,
    softness: float = 1.0,
) -> Localization:
    """Find the smallest region that causes a failure and the smallest that cures it."""
    if perturbation.spatial:
        raise ValueError(
            f"{perturbation.title} moves the anatomy, so a damaged and a clean copy cannot be "
            "blended region by region"
        )
    baseline = baseline or lab.baseline(model, sample)
    damaged = perturbation.apply(sample, params)
    labels, items = _block_labels(sample.image, grid)

    def mask(blocks: Blocks) -> np.ndarray:
        chosen = np.isin(labels, list(blocks)).astype(np.float32)
        # A soft edge, so that a seam between clean and damaged tissue is not itself the cause.
        return ndimage.gaussian_filter(chosen, softness) if len(blocks) < len(items) else chosen

    cache: dict[Blocks, float] = {}

    def damage(sets: list[Blocks]) -> list[float]:
        todo = [s for s in dict.fromkeys(sets) if s not in cache]
        for start in range(0, len(todo), 2 * lab.batch_size):
            part = todo[start : start + 2 * lab.batch_size]
            images = [
                sample.image + mask(s)[None] * (damaged - sample.image)
                if len(s) < len(items)
                else damaged
                for s in part
            ]
            for s, prediction in zip(part, lab.infer(model, images, sample.affine), strict=True):
                cache[s] = lab.judge(prediction, baseline, sample, perturbation, params, criterion)[
                    "damage"
                ]
        return [cache[s] for s in sets]

    everything = frozenset(items)
    full = damage([everything])[0]
    cause, effect, _ = minimal_set(items, damage, criterion.threshold)
    cure = None
    if full > criterion.threshold:
        # Repairing a set S means damaging everything else; "enough" is damage back under.
        cure, _, _ = minimal_set(
            items, lambda sets: [-v for v in damage([everything - s for s in sets])],
            -criterion.threshold - 1e-9,
        )  # fmt: skip

    influence = np.zeros(labels.shape, dtype=np.float32)
    for block, value in effect.items():
        influence[labels == block] = value
    signal = labels >= 0
    share = lambda s: None if s is None else float(np.isin(labels, list(s)).sum() / signal.sum())  # noqa: E731
    distance = None
    if cause is not None and isinstance(baseline.reference, np.ndarray) and baseline.reference.any():  # fmt: skip
        away = ndimage.distance_transform_edt(~baseline.reference.any(0), sampling=sample.spacing)
        distance = float(away[np.isin(labels, list(cause))].min())
    return Localization(
        cause=None if cause is None else mask(cause),
        cure=None if cure is None else mask(cure),
        influence=influence,
        cause_share=share(cause),
        cure_share=share(cure),
        cause_distance_mm=distance,
        damage_full=full,
        damage_cause=None if cause is None else cache[cause],
        damage_cure=None if cure is None else cache[everything - cure],
        evaluations=len(cache),
        blocks=len(items),
    )


def localize_case(results: Results, case_id: str, **options: Any) -> Localization:
    """:func:`localize` for a saved failure."""
    from .replay import find_sample

    case = results.case(case_id)
    lab, dataset = results.lab()
    model = next(m for m in lab.models if m.id == case["model"])
    criterion = lab.task.criterion(
        case["criterion"]["metric"], case["criterion"]["threshold"], results.meta["labeled"]
    )
    return localize(
        lab, model, find_sample(dataset, case["sample"]),
        lab.profile.perturbations[case["artifact"]], case["parameters"], criterion, **options,
    )  # fmt: skip


# -- combinations --------------------------------------------------------------------------
@dataclass
class CompoundResult:
    #: One row per model, sample and artifact pair.
    table: pd.DataFrame
    fraction: float
    meta: dict[str, Any] = field(default_factory=dict)

    def matrix(self, model: str, value: str = "failed") -> pd.DataFrame:
        part = self.table[self.table["model"] == model]
        names = list(dict.fromkeys([*part["first"], *part["second"]]))
        grid = part.groupby(["first", "second"])[value].mean()
        out = pd.DataFrame(np.nan, index=names, columns=names)
        for (a, b), v in grid.items():
            out.loc[a, b] = out.loc[b, a] = v
        return out

    def summary(self) -> pd.DataFrame:
        grouped = self.table.groupby(["model", "first", "second"], sort=False)
        out = grouped.agg(
            cases=("failed", "size"), failed_share=("failed", "mean"),
            damage=("damage", "mean"), expected=("expected", "mean"),
        ).reset_index()  # fmt: skip
        out["synergy"] = out["damage"] - out["expected"]
        return out.sort_values("failed_share", ascending=False, ignore_index=True)


def compound(
    results: Results,
    fraction: float = 0.8,
    samples: Sequence[str] | None = None,
    artifacts: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> CompoundResult:
    """Test every pair of artifacts at severities the model tolerates one at a time.

    Each artifact is set to ``fraction`` of the severity it was last seen to survive for that
    model and sample, with the same random draw. Both are re-tested alone, and a pair only
    counts when neither fails by itself, so a failure is caused by the combination.

    ``expected`` is the sum of the two separate damages: damage above it is synergy.
    """
    from concurrent.futures import ThreadPoolExecutor

    from .replay import find_sample

    lab, dataset = results.lab()
    criterion = lab.task.criterion(
        results.meta["criterion"]["metric"], results.meta["criterion"]["threshold"],
        results.meta["labeled"],
    )  # fmt: skip
    seed = results.meta["seed"]
    points = results.breakpoints.set_index(["model", "sample", "artifact"])["intact_until"]
    names = artifacts or [a["name"] for a in results.meta["artifacts"]]
    wanted = samples or list(dict.fromkeys(results.breakpoints["sample"]))
    chosen = [m for m in lab.models if models is None or m.id in models]
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(lab.workers) as pool:
        for done, sample_id in enumerate(wanted):
            sample = find_sample(dataset, sample_id)
            for model in chosen:
                usable = [n for n in names if (model.id, sample_id, n) in points.index]
                if len(usable) < 2:
                    continue
                baseline = lab.baseline(model, sample)
                kinds = [lab.profile.perturbations[n] for n in usable]
                params = {
                    p.name: p.params(sample, fraction * points[(model.id, sample_id, p.name)], seed)
                    for p in kinds
                }
                pairs = list(itertools.combinations(kinds, 2))
                single = list(pool.map(lambda p, s=sample, q=params: p.apply(s, q[p.name]), kinds))
                alone_image = dict(zip([p.name for p in kinds], single, strict=True))

                def both(pair, s=sample, q=params, first=alone_image):
                    a, b = pair
                    return b.apply(s.with_image(first[a.name]), q[b.name])

                alone = {}
                for p, prediction in zip(
                    kinds, lab.infer(model, single, sample.affine), strict=True
                ):
                    alone[p.name] = lab.judge(prediction, baseline, sample, p, params[p.name], criterion)["damage"]  # fmt: skip
                images = list(pool.map(both, pairs))
                for (a, b), prediction in zip(
                    pairs, lab.infer(model, images, sample.affine), strict=True
                ):
                    if max(alone[a.name], alone[b.name]) > criterion.threshold:
                        continue
                    warped = a if a.spatial else b
                    damage = lab.judge(prediction, baseline, sample, warped, params[warped.name], criterion)["damage"]  # fmt: skip
                    rows.append(
                        {
                            "model": model.id,
                            "sample": sample_id,
                            "first": a.name,
                            "second": b.name,
                            "damage_first": alone[a.name],
                            "damage_second": alone[b.name],
                            "expected": max(alone[a.name], 0) + max(alone[b.name], 0),
                            "damage": damage,
                            "failed": damage > criterion.threshold,
                        }
                    )
            if progress:
                progress(done + 1, len(wanted))
    return CompoundResult(pd.DataFrame(rows), fraction, {"threshold": criterion.threshold})
