"""Answer the questions the experiment was built for, from the saved tables only.

python analysis.py        # writes answers.json and prints it
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from fracture import Results

HERE = Path(__file__).parent
MIN_CLEAN = 0.5  # the same limit as min_baseline in the configs, applied to each region
LIMIT = 0.2


def interval(per_sample: pd.DataFrame, statistic, draws: int = 1000) -> list[float]:
    """Bootstrap over scans, which are the independent unit, and not over inferences."""
    rng = np.random.default_rng(0)
    groups = [g for _, g in per_sample.groupby("sample", sort=True)]
    values = []
    for _ in range(draws):
        picked = pd.concat([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        values.append(statistic(picked))
    return [round(float(v), 3) for v in np.nanpercentile(values, [2.5, 97.5])]


def architecture_sensitivity(heldout: Results) -> dict:
    """Which architecture is the most sensitive to motion, and to everything else?"""
    table = heldout.summary()
    survived = table.pivot(index="artifact", columns="model", values="tolerance").round(3)
    compared = heldout.comparison()
    motion = compared[compared["artifact"] == "motion"]
    return {
        "severity_survived": survived.to_dict("index"),
        "broke_share": table.pivot(index="artifact", columns="model", values="broke_share").round(3).to_dict("index"),
        "motion_comparisons": motion.round(4).to_dict("records"),
        "significant_comparisons": int((compared["p_adjusted"] < 0.05).sum()),
        "comparisons": len(compared),
    }  # fmt: skip


def region_survival(grid: Results, region: str, score: str) -> pd.DataFrame:
    """Severity each region survives by itself, from the shared grid of severities."""
    key = f"{score}:{region}"
    clean = grid.baselines.set_index(["model", "sample"])
    rows = []
    for (model, sample, artifact), group in grid.evaluations.groupby(
        ["model", "sample", "artifact"]
    ):
        base = clean.loc[(model, sample)]
        if not base[f"dice:{region}"] >= MIN_CLEAN:
            continue
        group = group[group["repeat"] == 0].sort_values("severity")
        broken = group.loc[base[key] - group[key] > LIMIT, "severity"]
        rows.append((model, sample, artifact, broken.iloc[0] if len(broken) else 1.0))
    return pd.DataFrame(rows, columns=["model", "sample", "artifact", "survived"])


def structure_size(grid: Results) -> dict:
    """Are small structures more fragile?

    The same shift of an edge costs a small structure more Dice than a large one, so part of
    any Dice effect is arithmetic. Surface Dice has no such bias, so both are reported.
    """
    regions = grid.meta["regions"]
    out: dict = {}
    for score in ("dice", "surface_dice"):
        for index, region in enumerate(regions):
            volume = {s: m["region_ml"][index] for s, m in grid.meta["samples"].items()}
            per_case = region_survival(grid, region, score)
            mean = per_case.groupby("sample")["survived"].mean().reset_index()
            mean["volume"] = mean["sample"].map(volume)
            third = pd.qcut(mean["volume"], 3, labels=["smallest", "middle", "largest"])
            correlation = lambda t: spearmanr(t["volume"], t["survived"]).statistic  # noqa: E731
            out.setdefault(score, {})[region] = {
                "scans": len(mean),
                "median_ml": round(float(mean["volume"].median()), 1),
                "survived_by_size": mean.groupby(third, observed=True)["survived"].mean().round(3).to_dict(),
                "spearman": round(float(correlation(mean)), 3),
                "spearman_95": interval(mean, correlation),
                "spearman_p": float(f"{spearmanr(mean['volume'], mean['survived']).pvalue:.2g}"),
            }  # fmt: skip
    return out


def auroc(failed: np.ndarray, doubt: np.ndarray) -> float:
    """Chance that a failed prediction shows more doubt than one that did not fail."""
    n = int(failed.sum())
    if n == 0 or n == len(failed):
        return float("nan")
    ranks = rankdata(doubt)
    return float((ranks[failed].sum() - n * (n + 1) / 2) / (n * (len(failed) - n)))


def confidence(grid: Results) -> dict:
    """Does confidence stay high when the prediction has failed?"""
    table = grid.evaluations[["model", "sample", "artifact", "failed", "confidence"]].copy()
    table["failed"] = table["failed"].astype(bool)
    clean = grid.baselines[grid.baselines["usable"]]
    measure = lambda t: auroc(t["failed"].to_numpy(), -t["confidence"].to_numpy())  # noqa: E731
    out = {}
    for model, group in table.groupby("model", sort=False):
        normal = clean.loc[clean["model"] == model, "confidence"]
        broken = group[group["failed"]]
        silent = broken["confidence"] >= normal.quantile(0.05)
        out[model] = {
            "failures": len(broken),
            "silent_share": round(float(silent.mean()), 3),
            "silent_by_artifact": silent.groupby(broken["artifact"]).mean().round(3).to_dict(),
            "median_confidence_clean": round(float(normal.median()), 3),
            "median_confidence_failed": round(float(broken["confidence"].median()), 3),
            "detects_failures_auroc": round(measure(group), 3),
            "auroc_95": interval(group, measure, 300),
            "auroc_by_artifact": {a: round(measure(g), 3) for a, g in group.groupby("artifact")},
        }
    return out


def missing_sequences(grid: Results) -> dict:
    """Severity survived when one particular sequence is missing."""
    onset = grid.breakpoints[grid.breakpoints["artifact"] == "missing_modality"]
    channel = {
        (r["model"], r["sample"]): r["rows"][0]["params"]["channel_name"]
        for r in grid.records
        if r["artifact"] == "missing_modality"
    }
    table = onset.assign(
        sequence=[channel[key] for key in zip(onset["model"], onset["sample"], strict=True)],
        survived=onset["breaking_point"].fillna(1.0),
        broke=onset["breaking_point"].notna(),
    )
    grouped = table.groupby(["sequence", "model"])
    return {
        "cases": table.groupby("sequence")["sample"].nunique().to_dict(),
        "broke_share": grouped["broke"].mean().unstack().round(3).to_dict("index"),
        "severity_survived": grouped["survived"].mean().unstack().round(3).to_dict("index"),
    }


def hardening(confirm: Results) -> dict:
    """Did training on the recipe help on scans nothing else has touched?"""
    clean = confirm.baselines.groupby("model")[
        ["dice", *[f"dice:{r}" for r in confirm.meta["regions"]]]
    ]
    broke = confirm.breakpoints.groupby("model")["breaking_point"].agg(lambda s: s.notna().sum())
    paired = confirm.baselines.pivot(index="sample", columns="model", values="dice").dropna()
    cost = (paired["Hardened U-Net"] - paired["U-Net"]).rename("cost").reset_index()
    return {
        "clean_dice": clean.mean().round(3).to_dict("index"),
        "clean_dice_change": {
            "scans": len(cost),
            "mean": round(float(cost["cost"].mean()), 4),
            "mean_95": interval(cost, lambda t: t["cost"].mean()),
            "scans_worse": int((cost["cost"] < 0).sum()),
        },
        "failures": broke.to_dict(),
        "searches": confirm.breakpoints.groupby("model").size().to_dict(),
        "severity_survived": confirm.summary().pivot(index="artifact", columns="model", values="tolerance").round(3).to_dict("index"),
        "comparison": confirm.comparison().round(4).to_dict("records"),
    }  # fmt: skip


def motion_damage(grid: Results) -> dict:
    """How much Dice motion costs at each grid severity, since it never crosses the limit."""
    motion = grid.evaluations[(grid.evaluations["artifact"] == "motion") & (grid.evaluations["repeat"] == 0)]  # fmt: skip
    by = motion.groupby("severity")["damage"]
    table = pd.DataFrame({"median": by.median(), "p90": by.quantile(0.9), "max": by.max()})
    return {f"{s:.1f}": row.round(3).to_dict() for s, row in table.iterrows()}


def agreement(heldout: Results, grid: Results) -> dict:
    """The adaptive search shares its first five severities and random draws with the grid, so
    it should never report a later breaking point than the grid does."""
    key = ["model", "sample", "artifact"]
    both = heldout.breakpoints.merge(grid.breakpoints, on=key, suffixes=("_adaptive", "_grid"))
    a = both["breaking_point_adaptive"].fillna(2.0)
    g = both["breaking_point_grid"].fillna(2.0)
    return {
        "searches": len(both),
        "adaptive_later_than_grid": int((a > g + 1e-9).sum()),
        "grid_missed_a_failure": int(((g == 2.0) & (a < 2.0)).sum()),
        "adaptive_missed_a_failure": int(((a == 2.0) & (g < 2.0)).sum()),
        "adaptive_inferences": int(heldout.breakpoints["evaluations"].sum()),
        "grid_inferences": int(grid.breakpoints["evaluations"].sum()),
    }


def main() -> None:
    runs = {n: Results.load(HERE / n) for n in ("heldout", "grid", "confirm") if (HERE / n / "run.json").exists()}  # fmt: skip
    answers: dict = {}
    if "heldout" in runs:
        answers["architectures"] = architecture_sensitivity(runs["heldout"])
        answers["clean_dice"] = runs["heldout"].baselines.groupby("model")[["dice", *[f"dice:{r}" for r in runs["heldout"].meta["regions"]]]].mean().round(3).to_dict("index")  # fmt: skip
        answers["usable_scans"] = runs["heldout"].baselines.groupby("model")["usable"].sum().astype(int).to_dict()  # fmt: skip
    if "grid" in runs:
        answers["structure_size"] = structure_size(runs["grid"])
        answers["confidence"] = confidence(runs["grid"])
        answers["missing_sequences"] = missing_sequences(runs["grid"])
        answers["motion_damage"] = motion_damage(runs["grid"])
    if {"heldout", "grid"} <= set(runs):
        answers["adaptive_against_grid"] = agreement(runs["heldout"], runs["grid"])
    study = HERE / "dense" / "search_study.json"
    if study.exists():
        answers["search_study"] = json.loads(study.read_text())
    if "confirm" in runs:
        answers["hardening"] = hardening(runs["confirm"])
    text = json.dumps(answers, indent=1, default=float)
    (HERE / "answers.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
