"""How damaged a scan looks, without asking any network.

The measure is MRIQC's entropy focus criterion (EFC; Atkinson et al., IEEE TMI 1997), which
rises as ghosts and blur spread signal through the field of view. It is computed here the
way MRIQC computes it, and MR-ART ships MRIQC's value for every scan, so the two are
compared before anything else uses it.

A scan's damage is its EFC minus the EFC of the same person's still scan.

    python quality.py real        EFC of every study scan                -> results/quality_real.csv
    python quality.py simulated   EFC along two-movement motion          -> results/quality_simulated.csv
    python quality.py movements   EFC with 5 and 10 movements, 6 people  -> results/quality_movements.csv

The sweep itself records the EFC of every scan FastSurfer sees (``measures`` in sim.yaml).
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import data
import numpy as np
import pandas as pd

from fracture.perturb.mri import MotionArtifact
from fracture.types import Sample

#: Fine severity grid for the image measure (fractions of the motion maximum, 12 mm).
FINE = (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5)
SEED = 42
#: Movement counts and amplitudes (mm) tried after two movements fell short.
MOVEMENTS, AMPLITUDES = (5, 10), (1, 2, 4, 8)


def efc(volume: np.ndarray) -> float:
    """MRIQC's EFC (mriqc.qc.anatomical.efc) over the whole field of view."""
    values = np.asarray(volume, dtype=np.float64).ravel()
    count = values.size
    worst = count * (1.0 / np.sqrt(count)) * np.log(1.0 / np.sqrt(count))
    total = np.sqrt((values**2).sum())
    return float((1.0 / worst) * np.sum((values / total) * np.log((values + 1e-16) / total)))


def _real(job):
    subject, acquisition = job
    volume, _ = data.scan(subject, acquisition)
    return {"subject": subject, "acquisition": acquisition, "efc": efc(volume)}


def _still(subject: str) -> Sample:
    volume, affine = data.scan(subject, "standard")
    meta = {"phase_axis": data.phase_axis(subject, "standard")}
    return Sample(subject, volume[None], affine=affine, meta=meta)


def _movements(job):
    subject, movements, mm = job
    sample = _still(subject)
    motion = MotionArtifact(12, movements=movements)
    image = motion.apply(sample, motion.params(sample, mm / 12, SEED))
    return {"subject": subject, "movements": movements, "mm": mm, "efc": efc(image[0])}


def _simulated(subject):
    sample = _still(subject)
    motion = MotionArtifact()
    rows = []
    for severity in FINE:
        params = motion.params(sample, severity, SEED)
        rows.append({"subject": subject, "severity": severity, "physical": motion.physical(severity), "efc": efc(motion.apply(sample, params)[0])})  # fmt: skip
    return rows


def main(part: str, workers: int, limit: int) -> None:
    out = data.HERE / "results"
    out.mkdir(exist_ok=True)
    if part == "real":
        jobs = [(s, a) for s in data.subjects() for a in data.ACQUISITIONS]
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_real, jobs, chunksize=4))
        table = pd.DataFrame(rows)
        mriqc = pd.read_csv(data.ROOT / "derivatives" / "mriqc-0.16.1" / "group_T1w.tsv", sep="\t")
        mriqc["key"] = mriqc["bids_name"].str.replace("_T1w", "")
        table["mriqc_efc"] = (table["subject"] + "_acq-" + table["acquisition"]).map(
            mriqc.set_index("key")["efc"]
        )
        table["score"] = [
            data.scores()[(s, a)] for s, a in zip(table.subject, table.acquisition, strict=True)
        ]
        table.to_csv(out / "quality_real.csv", index=False)
        print(
            table[["efc", "mriqc_efc"]].corr().iloc[0, 1], (table.efc - table.mriqc_efc).abs().max()
        )
    elif part == "movements":
        jobs = [(s, n, mm) for s in data.subjects()[:6] for n in MOVEMENTS for mm in AMPLITUDES]
        with ProcessPoolExecutor(workers) as pool:
            pd.DataFrame(list(pool.map(_movements, jobs))).to_csv(out / "quality_movements.csv", index=False)  # fmt: skip
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = [
                r for part_rows in pool.map(_simulated, data.subjects()[:limit]) for r in part_rows
            ]
        with (out / "quality_simulated.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["real", "simulated", "movements"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    main(args.part, args.workers, args.limit)
