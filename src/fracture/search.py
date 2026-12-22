"""Finding the breaking point.

The question is *what is the lowest severity at which this model fails on this sample?* A
damage curve is expensive to sample (one inference per point) and is not guaranteed to be
monotonic: models break, recover and break again. Plain bisection silently returns the wrong
answer on such curves.

``AdaptiveSearch`` works in three stages.

1. **Coarse sweep.** Evenly spaced levels, all in one batch.
2. **Refinement.** Two kinds of interval are split at their midpoint until none is left:

   * the *bracket* between the lowest failing level and the level tested below it, while it
     is wider than ``resolution``;
   * *suspects*: intervals below the breaking point whose ends both pass, but where a curve
     no steeper than ``L`` could still cross the threshold in between. For end damages ``a``
     and ``b`` over a width ``w`` the highest such a curve can reach is
     ``(a + b + L * w) / 2`` (the Piyavskii–Shubert bound). ``L`` is estimated from the
     slopes seen so far on the same curve.

   So the budget goes to the threshold and to the places a hidden failure could still be.
3. **Verification.** The failing severity is re-run with fresh random draws. If most of them
   pass, the search moves up to the next failing level and tries again.

Searches are generators: they yield the severities they want and receive damages back. They
never touch a model, which lets the engine run hundreds of them in shared GPU batches.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

#: One point on a damage curve: (severity, repeat). Repeat 0 is the curve being searched.
Probe = tuple[float, int]
SearchGenerator = Generator[list[Probe], dict[Probe, float], "Outcome"]


@dataclass
class Outcome:
    """What a search learned about one model, sample and artifact."""

    status: str  # "broke", "held"
    #: Lowest severity found that fails, and the passing severity tested just below it.
    breaking_point: float | None
    intact_until: float
    #: Share of random draws that fail at ``verified_at``.
    verified_at: float | None
    persistence: float | None
    strongest: tuple[float, float]
    #: Passing severities above the breaking point, as (from, to) intervals.
    recoveries: list[tuple[float, float]] = field(default_factory=list)
    curve: list[tuple[float, float]] = field(default_factory=list)
    evaluations: int = 0
    #: Steepest slope that the "no failure below" statement allows for.
    slope_bound: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _grid(value: float) -> float:
    return round(float(value), 6)


def _summarize(
    curve: Mapping[float, float], threshold: float, evaluations: int, **extra: Any
) -> Outcome:
    points = sorted(curve.items())
    failing = [s for s, d in points if d > threshold]
    onset = failing[0] if failing else None
    intact = max((s for s, d in points if d <= threshold and (onset is None or s < onset)))
    recoveries: list[tuple[float, float]] = []
    if onset is not None:
        start = None
        for s, d in points:
            if s <= onset:
                continue
            if d <= threshold:
                start = s if start is None else start
                end = s
            elif start is not None:
                recoveries.append((start, end))
                start = None
        if start is not None:
            recoveries.append((start, end))
    strongest = max(points, key=lambda p: p[1])
    return Outcome(
        status="held" if onset is None else "broke",
        breaking_point=onset,
        intact_until=intact,
        strongest=(strongest[0], strongest[1]),
        recoveries=recoveries,
        curve=[(s, round(d, 6)) for s, d in points],
        evaluations=evaluations,
        verified_at=extra.get("verified_at"),
        persistence=extra.get("persistence"),
        slope_bound=extra.get("slope_bound"),
    )


def _verify(
    curve: dict[float, float], threshold: float, repeats: int, attempts: int = 3
) -> Generator[list[Probe], dict[Probe, float], tuple[float | None, float | None, int]]:
    """Find the lowest tested severity where most random draws fail."""
    used = 0
    persistence = None
    for severity in [s for s, d in sorted(curve.items()) if d > threshold][:attempts]:
        probes = [(severity, r) for r in range(1, repeats + 1)]
        damages = yield probes
        used += len(probes)
        failures = 1 + sum(damages[p] > threshold for p in probes)
        persistence = failures / (repeats + 1)
        if persistence > 0.5:
            return severity, persistence, used
    return None, persistence, used


@dataclass(frozen=True)
class AdaptiveSearch:
    coarse: int = 5
    resolution: float = 0.025
    verify: int = 2
    budget: int = 24
    #: Multiplier on the steepest slope seen. Higher looks harder for hidden failures.
    caution: float = 1.0

    def __post_init__(self) -> None:
        if self.coarse < 2:
            raise ValueError("coarse needs at least 2 levels")
        if not 0 < self.resolution < 1:
            raise ValueError("resolution must be between 0 and 1")

    def run(self, threshold: float) -> SearchGenerator:
        curve: dict[float, float] = {0.0: 0.0}
        used = 0
        levels = [_grid((i + 1) / self.coarse) for i in range(self.coarse)]
        damages = yield [(s, 0) for s in levels]
        curve.update({s: damages[(s, 0)] for s in levels})
        used += len(levels)

        slope = 0.0
        while used < self.budget:
            points = sorted(curve.items())
            onset = next((s for s, d in points if d > threshold), None)
            slope = self.caution * max(
                abs(d1 - d0) / (s1 - s0)
                for (s0, d0), (s1, d1) in zip(points, points[1:], strict=False)
            )
            targets: list[tuple[float, float]] = []
            for (s0, d0), (s1, d1) in zip(points, points[1:], strict=False):
                width = s1 - s0
                if onset is not None and s0 >= onset:
                    break
                if width <= self.resolution + 1e-9:
                    continue
                if s1 == onset:
                    targets.append((float("inf"), _grid((s0 + s1) / 2)))
                else:
                    peak = (d0 + d1 + slope * width) / 2
                    if peak > threshold:
                        targets.append((peak, _grid((s0 + s1) / 2)))
            if not targets:
                break
            targets.sort(reverse=True)
            chosen = [s for _, s in targets[: self.budget - used]]
            damages = yield [(s, 0) for s in chosen]
            curve.update({s: damages[(s, 0)] for s in chosen})
            used += len(chosen)

        verified, persistence = None, None
        if self.verify and any(d > threshold for d in curve.values()):
            verified, persistence, extra = yield from _verify(curve, threshold, self.verify)
            used += extra
        return _summarize(
            curve,
            threshold,
            used,
            verified_at=verified,
            persistence=persistence,
            slope_bound=round(slope, 4),
        )


@dataclass(frozen=True)
class ExhaustiveSearch:
    """Every level of a fixed grid: the conventional benchmark design.

    ``levels`` is a count of evenly spaced severities, or the severities themselves.
    """

    levels: int | tuple[float, ...] = 10
    verify: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.levels, int):
            if self.levels < 1:
                raise ValueError("levels must be at least 1")
        else:
            chosen = tuple(sorted(float(v) for v in self.levels))
            if not chosen or chosen[0] <= 0 or chosen[-1] > 1:
                raise ValueError("severity levels must lie in (0, 1]")
            object.__setattr__(self, "levels", chosen)  # frozen: set once, while building

    def run(self, threshold: float) -> SearchGenerator:
        if isinstance(self.levels, int):
            levels = [_grid((i + 1) / self.levels) for i in range(self.levels)]
        else:
            levels = [_grid(v) for v in self.levels]
        damages = yield [(s, 0) for s in levels]
        curve = {0.0: 0.0, **{s: damages[(s, 0)] for s in levels}}
        used = len(levels)
        verified, persistence = None, None
        if self.verify and any(d > threshold for d in curve.values()):
            verified, persistence, extra = yield from _verify(curve, threshold, self.verify)
            used += extra
        return _summarize(curve, threshold, used, verified_at=verified, persistence=persistence)


def build_search(spec: Any) -> AdaptiveSearch | ExhaustiveSearch:
    if hasattr(spec, "run"):
        return spec
    options = {"strategy": spec} if isinstance(spec, str) else dict(spec or {})
    strategy = options.pop("strategy", "adaptive")
    kinds = {"adaptive": AdaptiveSearch, "exhaustive": ExhaustiveSearch}
    if strategy not in kinds:
        raise ValueError(f"Unknown search strategy {strategy!r}. Choose from {', '.join(kinds)}")
    return kinds[strategy](**options)


def solve(search: Any, function, threshold: float) -> Outcome:
    """Drive a search against a plain function ``severity -> damage``. Handy for testing."""
    generator = search.run(threshold)
    probes = next(generator)
    while True:
        try:
            probes = generator.send({p: float(function(p[0])) for p in probes})
        except StopIteration as stop:
            return stop.value


def interval_width(outcome: Outcome) -> float:
    """Width of the bracket around the breaking point; 0 when the model held."""
    if outcome.breaking_point is None:
        return 0.0
    return float(np.round(outcome.breaking_point - outcome.intact_until, 6))
