"""Run FastSurfer on every MR-ART scan of the study's people, still and moving.

Writes each segmentation and certainty map to ``$MR_ART_WORK`` and one row per scan to
``results/real.jsonl``. Finished scans are skipped, so it can be stopped and resumed.

    python real.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time

import data
import nibabel as nib
import numpy as np
from fastsurfer import STRUCTURES, FastSurfer


def main(limit: int | None) -> None:
    out = data.WORK / "labels"
    out.mkdir(parents=True, exist_ok=True)
    table = data.HERE / "results" / "real.jsonl"
    table.parent.mkdir(exist_ok=True)
    done = {(r["subject"], r["acquisition"]) for r in map(json.loads, table.open())} if table.exists() else set()  # fmt: skip
    model = None
    people = data.subjects()[:limit]
    for number, subject in enumerate(people, 1):
        for acquisition in data.ACQUISITIONS:
            if (subject, acquisition) in done:
                continue
            model = model or FastSurfer()
            volume, affine = data.scan(subject, acquisition)
            start = time.time()
            labels, certainty = model.segment_scan(volume, affine)
            took = time.time() - start
            nib.save(
                nib.Nifti1Image(labels.astype(np.int16), affine),
                out / f"{subject}_{acquisition}.nii.gz",
            )
            sure = np.rint(np.clip(certainty, 0, 1) * 250).astype(np.uint8)
            nib.save(
                nib.Nifti1Image(sure, affine), out / f"{subject}_{acquisition}_certainty.nii.gz"
            )
            brain = labels > 0
            row = {
                "subject": subject,
                "acquisition": acquisition,
                "score": data.scores()[(subject, acquisition)],
                "volumes_ml": {
                    name: float(np.isin(labels, group).sum()) / 1000
                    for name, group in STRUCTURES.items()
                },
                "certainty": float(certainty[brain].mean()),
                "seconds": round(took, 1),
            }
            with table.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{number}/{len(people)} {subject} {acquisition} {took:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None)
    main(parser.parse_args().limit)
