"""Statistics for breaking points.

Breaking points are censored: a model that survives the whole severity range has one, but all
we know is that it is above 1. Averaging only the failures would flatter bad models, so
everything here is built on the *fragility curve*, the share of cases still intact at each
severity, which handles survivors correctly.

``tolerance`` is the area under that curve. With every search running to severity 1 it equals
the mean severity a case survives, with survivors counted as 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd

from .types import stable_seed

GRID = np.round(np.linspace(0, 1, 101), 4)


def survived(breaking_points: pd.Series) -> np.ndarray:
    """Severity each case survives, with cases that never broke counted as 1."""
    return breaking_points.astype(float).fillna(1.0).to_numpy()


def fragility(breaking_points: pd.Series, grid: np.ndarray = GRID) -> dict[str, np.ndarray]:
    """Share of cases intact at each severity, with a 95% Wilson interval."""
    broke = breaking_points.astype(float).fillna(np.inf).to_numpy()
    n = len(broke)
    share = np.array([(broke > s).mean() for s in grid]) if n else np.full(len(grid), np.nan)
    z = 1.96
    center = (share + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2))
    return {"severity": grid, "intact": share, "low": center - half, "high": center + half}


def _bootstrap(values: np.ndarray, statistic, draws: int = 4000) -> tuple[float, float]:
    rng = np.random.default_rng(stable_seed("bootstrap", len(values)))
    picks = rng.integers(0, len(values), (draws, len(values)))
    estimates = statistic(values[picks], axis=1)
    return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


def summarize(breakpoints: pd.DataFrame, by: Sequence[str] = ("model", "artifact")) -> pd.DataFrame:
    """Tolerance and median breaking point per group, with bootstrap intervals over cases."""
    rows = []
    for key, group in breakpoints.groupby(list(by), sort=False):
        values = survived(group["breaking_point"])
        low, high = _bootstrap(values, np.mean)
        broke = group["breaking_point"].notna()
        median = float(np.median(np.where(broke, group["breaking_point"], np.inf)))
        rows.append(
            {
                **dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True)),
                "cases": len(group),
                "broke": int(broke.sum()),
                "broke_share": float(broke.mean()),
                "median_breaking_point": median if np.isfinite(median) else None,
                "tolerance": float(values.mean()),
                "tolerance_low": low,
                "tolerance_high": high,
                "recovered_share": float(group["recovered"].mean()),
                "evaluations": int(group["evaluations"].sum()),
            }
        )
    return pd.DataFrame(rows)


def paired_test(a: np.ndarray, b: np.ndarray, draws: int = 20000) -> tuple[float, float, float, float]:  # fmt: skip
    """Mean paired difference, its bootstrap interval and a sign-flip permutation p-value."""
    difference = np.asarray(a) - np.asarray(b)
    low, high = _bootstrap(difference, np.mean)
    rng = np.random.default_rng(stable_seed("permutation", len(difference)))
    signs = rng.choice([-1.0, 1.0], (draws, len(difference)))
    null = np.abs((signs * difference).mean(axis=1))
    p = (1 + (null >= abs(difference.mean()) - 1e-12).sum()) / (draws + 1)
    return float(difference.mean()), low, high, float(p)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjustment."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out.tolist()


#: With fewer paired cases, no sign-flip test can reach p < 0.05.
MIN_PAIRS = 6


def compare(breakpoints: pd.DataFrame) -> pd.DataFrame:
    """Every pair of models on the cases both could be tested on, per artifact."""
    rows = []
    models = list(dict.fromkeys(breakpoints["model"]))
    for artifact, group in breakpoints.groupby("artifact", sort=False):
        table = group.assign(value=survived(group["breaking_point"])).pivot(
            index="sample", columns="model", values="value"
        )
        for a, b in combinations([m for m in models if m in table], 2):
            both = table[[a, b]].dropna()
            if len(both) < MIN_PAIRS:
                continue
            mean, low, high, p = paired_test(both[a].to_numpy(), both[b].to_numpy())
            rows.append(
                {"artifact": artifact, "a": a, "b": b, "cases": len(both),
                 "difference": mean, "low": low, "high": high, "p": p}
            )  # fmt: skip
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["p_adjusted"] = holm(frame["p"])
    return frame


def silent_failures(evaluations: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    """Failures the model gives no sign of.

    A failure is silent when the model's confidence is still inside the normal range for clean
    inputs: at or above the 5th percentile of its own baseline confidence.
    """
    floor = baselines[baselines["usable"]].groupby("model")["confidence"].quantile(0.05)
    failed = evaluations[evaluations["failed"]].copy()
    if failed.empty:
        return pd.DataFrame(columns=["model", "artifact", "failures", "silent", "silent_share"])
    failed["silent"] = failed["confidence"] >= failed["model"].map(floor)
    grouped = failed.groupby(["model", "artifact"], sort=False)["silent"]
    out = grouped.agg(failures="size", silent="sum").reset_index()
    out["silent_share"] = out["silent"] / out["failures"]
    return out
