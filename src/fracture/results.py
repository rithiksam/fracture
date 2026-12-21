"""Results of an experiment: tables, failure cases, and the folder they are saved in."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from . import stats

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Fracture

_PACKAGES = ("fracture-ai", "numpy", "scipy", "torch", "torchio", "monai", "onnxruntime", "nibabel", "SimpleITK")  # fmt: skip


def environment() -> dict[str, Any]:
    """Versions needed to reproduce a run. Deliberately holds nothing about the user."""
    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    commit = None
    try:
        found = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).parent, check=False,
        )  # fmt: skip
        commit = found.stdout.strip() or None
    except OSError:
        pass
    return {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "packages": versions,
        "commit": commit,
    }


class Results:
    """Everything a scan found.

    ``evaluations``  one row per perturbed inference
    ``breakpoints``  one row per (model, sample, artifact) search
    ``failures``     reproducible cases, weakest perturbation first
    """

    def __init__(
        self,
        meta: dict[str, Any],
        records: list[dict[str, Any]],
        baselines: pd.DataFrame,
        skipped: pd.DataFrame,
    ):
        self.meta = meta
        self.records = records
        self.baselines = baselines
        self.skipped = skipped
        self.evaluations = self._evaluations(records)
        self.breakpoints = self._breakpoints(records)
        self.failures = self._failures()
        self._lab: Fracture | None = None
        self._dataset: Any = None
        self._building = threading.RLock()

    # -- construction ----------------------------------------------------------------------
    @classmethod
    def build(cls, records, baselines, skipped, meta) -> Results:
        order = {m["id"]: i for i, m in enumerate(meta["models"])}
        arts = {a["name"]: i for i, a in enumerate(meta["artifacts"])}
        records = [r for r in records if r["model"] in order and r["artifact"] in arts]
        records.sort(key=lambda r: (order[r["model"]], arts[r["artifact"]], r["sample"]))
        skipped = pd.DataFrame(skipped, columns=["model", "sample", "artifact", "reason"])
        return cls(meta, records, pd.DataFrame(baselines), skipped)

    def attach(self, lab: Fracture, dataset: Any) -> Results:
        """Keep the live models around so failures can be replayed without a config file."""
        self._lab, self._dataset = lab, dataset
        return self

    @staticmethod
    def _evaluations(records) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"model": r["model"], "sample": r["sample"], "artifact": r["artifact"],
                 **{k: v for k, v in row.items() if k != "params"}}
                for r in records
                for row in r["rows"]
            ]
        )  # fmt: skip

    @staticmethod
    def _breakpoints(records) -> pd.DataFrame:
        rows = []
        for r in records:
            o = r["outcome"]
            found = r["diagnoses"].get(str(o["breaking_point"]), {})
            rows.append(
                {
                    "model": r["model"],
                    "sample": r["sample"],
                    "artifact": r["artifact"],
                    "status": o["status"],
                    "breaking_point": o["breaking_point"],
                    "intact_until": o["intact_until"],
                    "verified_at": o["verified_at"],
                    "persistence": o["persistence"],
                    "strongest_severity": o["strongest"][0],
                    "strongest_damage": o["strongest"][1],
                    "recovered": bool(o["recoveries"]),
                    "evaluations": o["evaluations"],
                    "mode": found.get("mode"),
                    "region": found.get("region"),
                    "where": found.get("where"),
                }
            )
        frame = pd.DataFrame(rows)
        if len(frame):
            frame["breaking_point"] = frame["breaking_point"].astype(float)
        return frame

    def _failures(self) -> list[dict[str, Any]]:
        fingerprints = {m["id"]: m["fingerprint"] for m in self.meta["models"]}
        specs = {a["name"]: a for a in self.meta["artifacts"]}
        clean = self.baselines.set_index(["model", "sample"]) if len(self.baselines) else None
        cases = []
        for r in self.records:
            onset = r["outcome"]["breaking_point"]
            if onset is None:
                continue
            row = next(x for x in r["rows"] if x["repeat"] == 0 and x["severity"] == onset)
            base = clean.loc[(r["model"], r["sample"])].dropna().to_dict()
            base.pop("usable", None)
            cases.append(
                {
                    "model": r["model"],
                    "model_fingerprint": fingerprints[r["model"]],
                    "sample": r["sample"],
                    "sample_hash": self.meta["samples"][r["sample"]]["hash"],
                    "artifact": r["artifact"],
                    "artifact_title": specs[r["artifact"]]["title"],
                    "severity": onset,
                    "physical": row["label"],
                    "parameters": row["params"],
                    "seed": self.meta["seed"],
                    "criterion": self.meta["criterion"],
                    "damage": row["damage"],
                    "metrics": {k: v for k, v in row.items() if k not in _ROW_KEYS},
                    "baseline_metrics": {k: float(v) for k, v in base.items()},
                    "diagnosis": r["diagnoses"].get(str(onset)),
                    "outcome": {k: v for k, v in r["outcome"].items() if k != "curve"},
                    "curve": r["outcome"]["curve"],
                }
            )
        cases.sort(key=lambda c: (c["severity"], -c["damage"], c["model"], c["sample"], c["artifact"]))  # fmt: skip
        width = max(4, len(str(len(cases))))
        return [{"id": f"failure_{i:0{width}d}", **c} for i, c in enumerate(cases, 1)]

    # -- reading ---------------------------------------------------------------------------
    def case(self, case_id: str) -> dict[str, Any]:
        for case in self.failures:
            if case["id"] == case_id:
                return case
        raise KeyError(f"No case {case_id!r}; this run has {len(self.failures)} failures")

    def searches(self, model: str, artifact: str) -> pd.DataFrame:
        """Breaking points of one model under one artifact."""
        frame = self.breakpoints
        return frame[(frame["model"] == model) & (frame["artifact"] == artifact)]

    def summary(self) -> pd.DataFrame:
        return stats.summarize(self.breakpoints)

    def comparison(self) -> pd.DataFrame:
        return stats.compare(self.breakpoints)

    def silent(self) -> pd.DataFrame:
        return stats.silent_failures(self.evaluations, self.baselines)

    def artifact(self, name: str) -> dict[str, Any]:
        return next(a for a in self.meta["artifacts"] if a["name"] == name)

    def __repr__(self) -> str:
        return (
            f"<Results {self.meta['name']!r}: {len(self.evaluations):,} inferences, "
            f"{len(self.breakpoints):,} searches, {len(self.failures):,} failures>"
        )

    # -- replay ----------------------------------------------------------------------------
    def lab(self) -> tuple[Fracture, Any]:
        """The models and dataset behind this run, rebuilt from its config if needed."""
        with self._building:
            if self._lab is None:
                if not self.meta.get("config"):
                    raise RuntimeError(
                        "This run was made from Python with in-memory models, so its results "
                        "folder cannot rebuild them. Call results.attach(lab, dataset) first, or "
                        "run the scan from a config file."
                    )
                from .config import build_lab

                self.attach(*build_lab(self.meta["config"], self.meta.get("config_root")))
            return self._lab, self._dataset

    def replay(self, case_id: str) -> dict[str, Any]:
        from .replay import replay

        return replay(self, self.case(case_id))

    # -- saving ----------------------------------------------------------------------------
    def export(self, folder: str | Path, figures: bool = True, report: bool = True) -> Path:
        """Write tables, cases, figures and a report. Safe to call again on the same folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = dict(self.meta)
        if meta.get("config_root"):  # relative, so a shared folder says nothing about this machine
            meta["config_root"] = Path(os.path.relpath(meta["config_root"], folder)).as_posix()
        (folder / "run.json").write_text(json.dumps(meta, indent=1))
        with (folder / "records.jsonl").open("w") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in self.records)
        self.evaluations.to_csv(folder / "evaluations.csv", index=False)
        self.breakpoints.to_csv(folder / "breakpoints.csv", index=False)
        self.baselines.to_csv(folder / "baselines.csv", index=False)
        self.skipped.to_csv(folder / "skipped.csv", index=False)
        (folder / "failures.json").write_text(json.dumps(self.failures, indent=1))
        if figures:
            from .figures import export_figures

            export_figures(self, folder / "figures")
        if report:
            from .report import write_report

            write_report(self, folder)
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> Results:
        folder = Path(folder)
        if not (folder / "run.json").exists():
            raise FileNotFoundError(f"{folder} is not a Fracture results folder (no run.json)")
        records = [json.loads(x) for x in (folder / "records.jsonl").read_text().splitlines()]
        meta = json.loads((folder / "run.json").read_text())
        if meta.get("config_root"):
            meta["config_root"] = str((folder / meta["config_root"]).resolve())
        results = cls(
            meta,
            records,
            pd.read_csv(folder / "baselines.csv"),
            pd.read_csv(folder / "skipped.csv"),
        )
        results.folder = folder
        return results

    def visualize(self, port: int = 8321, open_browser: bool = True) -> None:
        """Open the Failure Atlas in a browser. Blocks until interrupted."""
        from .server import serve

        serve({self.meta["name"]: self}, port=port, open_browser=open_browser)


_ROW_KEYS = {"severity", "repeat", "physical", "label", "failed", "params", "damage"}


def finite(value: Any) -> Any:
    """NaN-free copy of a nested structure, for JSON."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value
