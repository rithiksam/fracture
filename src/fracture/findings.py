"""Plain-language findings, each computed from the results and carrying its evidence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import stats

if TYPE_CHECKING:  # pragma: no cover
    from .results import Results


def breaking_rule(criterion: dict) -> str:
    """What counts as a failure, as a sentence. ``criterion`` is the one saved in ``run.json``."""
    if criterion["metric"] == "label_flip":
        return "A case breaks when the predicted label changes."
    return f"A case breaks when {criterion['title']} exceeds {criterion['threshold']:g}."


def reach(artifact: dict) -> str:
    """What an artifact does at full severity: "blur radius, up to 4% of width"."""
    falls = artifact["quantity"] in ("JPEG quality", "pixels kept per side")
    return f"{artifact['quantity']}, {'down' if falls else 'up'} to {artifact['ticks'][-1]}"


def noun(meta: dict) -> str:
    """What to call one sample."""
    return "scan" if meta["modality"] == "mri" else "image"


def _severity(results: Results, artifact: str, severity: float) -> str:
    """Nearest physical description recorded for a severity."""
    ticks = results.artifact(artifact)["ticks"]
    rows = results.evaluations.query("artifact == @artifact")
    if len(rows):
        nearest = rows.iloc[(rows["severity"] - severity).abs().argmin()]
        if abs(nearest["severity"] - severity) < 0.03:
            return str(nearest["label"])
    return ticks[int(round(severity * 10))]


def findings(results: Results) -> list[dict[str, Any]]:
    """Most useful first. Every entry has a one-line claim and a sentence of evidence."""
    out: list[dict[str, Any]] = []
    frame = results.breakpoints
    if frame.empty:
        return out
    summary = results.summary()
    title = {a["name"]: a["title"] for a in results.meta["artifacts"]}
    models = list(dict.fromkeys(frame["model"]))

    weakest = summary.sort_values("tolerance").iloc[0]
    artifact = title[weakest["artifact"]].lower()
    median = weakest["median_breaking_point"]
    if median is not None and np.isfinite(median):
        where = _severity(results, weakest["artifact"], median)
        out.append(
            {"kind": "weakest", "model": weakest["model"], "artifact": weakest["artifact"],
             "claim": f"{weakest['model']} is most fragile to {artifact}",
             "evidence": f"Half of {weakest['cases']} cases have broken by {where} "
                         f"({median:.0%} of the tested range)."}
        )  # fmt: skip

    if len(models) > 1:
        table = frame.assign(value=stats.survived(frame["breaking_point"]))
        per_case = table.pivot_table(
            index="sample", columns="model", values="value", aggfunc="mean"
        )
        per_case = per_case.dropna()
        if len(per_case) >= stats.MIN_PAIRS:
            out.append(rank_models(per_case))
        pairs = results.comparison()
        if len(pairs):
            clear = pairs[pairs["p_adjusted"] < 0.05]
            if len(clear):
                top = clear.iloc[clear["difference"].abs().argmax()]
                hi, lo = (top["a"], top["b"]) if top["difference"] > 0 else (top["b"], top["a"])
                out.append(
                    {"kind": "difference", "model": hi, "artifact": top["artifact"],
                     "claim": f"The largest gap is on {title[top['artifact']].lower()}: {hi} over {lo}",
                     "evidence": f"{hi} survives {100 * abs(top['difference']):.0f} points more of the severity range on the same cases "
                                 f"(p {_p(top['p_adjusted'])} after correcting for {len(pairs)} comparisons)."}
                )  # fmt: skip

    silent = results.silent()
    if len(silent) and silent["failures"].sum():
        share = silent["silent"].sum() / silent["failures"].sum()
        enough = silent[silent["failures"] >= 20]
        evidence = (
            f"{int(silent['silent'].sum()):,} of {int(silent['failures'].sum()):,} failed predictions "
            f"were made with confidence inside the normal range for clean {noun(results.meta)}s."
        )
        if len(enough):
            top = enough.sort_values("silent_share").iloc[-1]
            evidence += f" The worst case is {top['model']} under {title[top['artifact']].lower()}, at {top['silent_share']:.0%}."  # fmt: skip
        out.append({"kind": "silent", "claim": f"{share:.0%} of failures are silent", "evidence": evidence})  # fmt: skip

    broke = frame[frame["status"] == "broke"]
    if len(broke):
        recovered = int(broke["recovered"].sum())
        if recovered:
            out.append(
                {"kind": "recovery",
                 "claim": f"{recovered / len(broke):.0%} of breaks are followed by a recovery",
                 "evidence": f"In {recovered:,} of the {len(broke):,} cases that broke, the prediction passed again at "
                             "some higher severity. A search that assumes damage only grows could have "
                             "reported the wrong breaking point there."}
            )  # fmt: skip

    volumes = {k: v["region_ml"] for k, v in results.meta["samples"].items() if v.get("region_ml")}
    if volumes and results.meta["labeled"]:
        table = frame.assign(value=stats.survived(frame["breaking_point"]))
        mean = table.groupby("sample")["value"].mean()
        size = np.array([volumes[s][0] for s in mean.index])
        if len(mean) >= 20:
            rho, p = spearmanr(size, mean.to_numpy())
            region = results.meta["regions"][0].lower()
            if p < 0.05:
                kind = "Smaller" if rho > 0 else "Larger"
                out.append(
                    {"kind": "size", "claim": f"{kind} structures break sooner",
                     "evidence": f"{region.capitalize()} volume and mean tolerance correlate across {len(mean)} cases "
                                 f"(Spearman ρ = {rho:.2f}, p {_p(p)})."}
                )  # fmt: skip
            else:
                out.append(
                    {"kind": "size", "claim": "Structure size does not predict fragility",
                     "evidence": f"{region.capitalize()} volume and mean tolerance are not clearly related across "
                                 f"{len(mean)} cases (Spearman ρ = {rho:.2f}, p = {p:.2f})."}
                )  # fmt: skip
    return out


def rank_models(per_case: pd.DataFrame) -> dict[str, Any]:
    """The overall ranking claim, from severity survived per case (rows) and model (columns).

    Every pair is tested and the tests are corrected together. "Most robust" means ahead of each
    other model, and "least robust" behind each other model. Anything less is said as such.
    """
    ranked = per_case.mean().sort_values(ascending=False)
    names = list(ranked.index)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    tests = {
        pair: stats.paired_test(per_case[pair[0]].to_numpy(), per_case[pair[1]].to_numpy())
        for pair in pairs
    }
    adjusted = stats.holm([t[3] for t in tests.values()])
    ahead = {pair for pair, p in zip(tests, adjusted, strict=True) if p < 0.05}
    best, worst = names[0], names[-1]
    if all((best, other) in ahead for other in names[1:]):
        claim, model, shown = f"{best} is the most robust overall", best, (best, names[1])
    elif all((other, worst) in ahead for other in names[:-1]):
        claim, model, shown = f"{worst} is the least robust overall", None, (names[-2], worst)
    elif ahead:
        claim, model, shown = "No single model is the most robust overall", None, (best, names[1])
    else:
        claim, model, shown = "No model is reliably more robust overall", None, (best, worst)
    gap, low, high, _ = tests[shown]
    averages = _join([f"{m} to {v:.0%}" for m, v in ranked.items()])
    return {
        "kind": "ranking", "model": model, "claim": claim,
        "evidence": f"Averaged over artifacts, {averages} of the severity range. {shown[0]} is ahead of {shown[1]} by "
                    f"{100 * gap:.1f} points (95% interval {100 * low:.1f} to {100 * high:.1f}, {len(per_case)} paired cases).",
    }  # fmt: skip


def _join(items: list[str]) -> str:
    """A, B and C."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _p(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"= {value:.3f}"
