"""Turn failures into tests that run whenever a model changes.

A suite holds two kinds of case, both with exact perturbation parameters:

``known``  fails today. The goal is to see it fixed. Still failing is reported, not an error.
``guard``  the same perturbation at the highest severity the model survives today. If a new
           model fails a guard it has become more fragile, and the suite fails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from .replay import find_sample

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Fracture
    from .results import Results

FORMAT = 1


def build_suite(results: Results, per_artifact: int = 4, model: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Pick the weakest failures of each artifact, spread over different samples."""
    model = model or results.meta["models"][0]["id"]
    cases = [c for c in results.failures if c["model"] == model]
    if not cases:
        raise ValueError(f"{model} has no failures to turn into tests")
    lab, dataset = results.lab()
    chosen: list[dict[str, Any]] = []
    for artifact in dict.fromkeys(a["name"] for a in results.meta["artifacts"]):
        pool = [c for c in cases if c["artifact"] == artifact]
        chosen.extend(pool[:per_artifact])
    entries = []
    for case in chosen:
        shared = {
            "sample": case["sample"],
            "sample_hash": case["sample_hash"],
            "artifact": case["artifact"],
        }
        entries.append(
            {"id": case["id"], "kind": "known", **shared, "severity": case["severity"],
             "parameters": case["parameters"], "damage_then": case["damage"]}
        )  # fmt: skip
        intact = case["outcome"]["intact_until"]
        if intact > 0:
            sample = find_sample(dataset, case["sample"])
            perturbation = lab.profile.perturbations[case["artifact"]]
            damage = next(d for s, d in case["curve"] if s == intact)
            entries.append(
                {"id": f"{case['id']}-guard", "kind": "guard", **shared, "severity": intact,
                 "parameters": perturbation.params(sample, intact, case["seed"]),
                 "damage_then": damage}
            )  # fmt: skip
    return {
        "format": FORMAT,
        "name": results.meta["name"],
        "model": model,
        "model_fingerprint": next(
            m["fingerprint"] for m in results.meta["models"] if m["id"] == model
        ),  # fmt: skip
        "criterion": results.meta["criterion"],
        "labeled": results.meta["labeled"],
        "config": results.meta.get("config"),
        "cases": entries,
    }


def save_suite(suite: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(suite, indent=1))
    return path


@dataclass
class SuiteReport:
    table: pd.DataFrame

    @property
    def regressions(self) -> pd.DataFrame:
        return self.table[(self.table["kind"] == "guard") & self.table["fails_now"]]

    @property
    def fixed(self) -> pd.DataFrame:
        return self.table[(self.table["kind"] == "known") & ~self.table["fails_now"]]

    @property
    def ok(self) -> bool:
        return self.regressions.empty


def run_suite(suite: dict[str, Any], lab: Fracture, dataset: Any, model: str | None = None) -> SuiteReport:  # fmt: skip
    """Replay every case against a model, which may differ from the one the suite came from."""
    if suite["format"] != FORMAT:
        raise ValueError(f"Suite format {suite['format']} is not supported by this version")
    adapter = next((m for m in lab.models if m.id == (model or suite["model"])), None)
    if adapter is None:
        raise KeyError(f"No model {model or suite['model']!r}. Available: {', '.join(m.id for m in lab.models)}")  # fmt: skip
    criterion = lab.task.criterion(
        suite["criterion"]["metric"], suite["criterion"]["threshold"], suite["labeled"]
    )
    rows = []
    cases = sorted(suite["cases"], key=lambda c: c["sample"])
    sample = baseline = None
    for case in cases:
        if sample is None or sample.id != case["sample"]:
            sample = find_sample(dataset, case["sample"])
            if sample.content_hash() != case["sample_hash"]:
                raise ValueError(f"{sample.id} is not the image this suite was recorded on")
            baseline = lab.baseline(adapter, sample)
        perturbation = lab.profile.perturbations[case["artifact"]]
        image = perturbation.apply(sample, case["parameters"])
        prediction = lab.infer(adapter, [image], sample.affine)[0]
        values = lab.judge(
            prediction, baseline, sample, perturbation, case["parameters"], criterion
        )
        rows.append(
            {
                "id": case["id"],
                "kind": case["kind"],
                "artifact": case["artifact"],
                "sample": case["sample"],
                "severity": case["severity"],
                "damage_then": case["damage_then"],
                "damage_now": values["damage"],
                "fails_now": bool(values["damage"] > criterion.threshold),
            }
        )
    return SuiteReport(pd.DataFrame(rows))
