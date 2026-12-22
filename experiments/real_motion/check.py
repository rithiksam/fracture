"""Check that the adapter gives FastSurfer's own answer.

Runs FastSurfer's command line (``FastSurferCNN/run_prediction.py``) on a still and a moving
scan of the first study subject, then the adapter on the same files, and compares the two
segmentations in FastSurfer's conformed space. Also runs the adapter twice, to see whether
the GPU gives the same answer both times. Writes ``results/check.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import data
import nibabel as nib
import numpy as np
from fastsurfer import CHECKPOINTS, HOME, STRUCTURES, FastSurfer, conformed


def command_line(scan: Path, out: Path, device: str) -> np.ndarray:
    config = HOME / "FastSurferCNN" / "config"
    subprocess.run(
        [
            sys.executable, str(HOME / "FastSurferCNN" / "run_prediction.py"),
            "--t1", str(scan), "--sd", str(out), "--sid", "check",
            "--seg_log", str(out / "log.txt"), "--device", device, "--viewagg_device", device,
            *[a for plane in ("ax", "cor", "sag") for a in (f"--ckpt_{plane}", str(CHECKPOINTS / f"aparc_vinn_{dict(ax='axial', cor='coronal', sag='sagittal')[plane]}_v2.0.0.pkl"))],
            *[a for plane in ("ax", "cor", "sag") for a in (f"--cfg_{plane}", str(config / f"FastSurferVINN_{dict(ax='axial', cor='coronal', sag='sagittal')[plane]}.yaml"))],
        ],
        check=True, capture_output=True, env={**os.environ, "PYTHONPATH": str(HOME)},
    )  # fmt: skip
    return np.asanyarray(nib.load(out / "check" / "mri" / "aparc.DKTatlas+aseg.deep.mgz").dataobj)


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    dice = {}
    for name, group in STRUCTURES.items():
        x, y = np.isin(a, group), np.isin(b, group)
        dice[name] = round(float(2 * (x & y).sum() / (x.sum() + y.sum())), 5)
    brain = (a > 0) | (b > 0)
    return {"same_label": round(float((a == b)[brain].mean()), 5), "dice": dice}


def main() -> None:
    subject = data.subjects()[0]
    model = FastSurfer()
    report = {"subject": subject, "device": model.device}
    for acquisition in ("standard", "headmotion2"):
        file = data.path(subject, acquisition)
        with tempfile.TemporaryDirectory() as folder:
            official = command_line(file, Path(folder), model.device)
        volume, affine = data.scan(subject, acquisition)
        image, _ = conformed(volume, affine)
        mine, _ = model.segment(image)
        again, _ = model.segment(image)
        report[acquisition] = {
            "adapter_vs_command_line": agreement(mine, official),
            "adapter_twice": agreement(mine, again),
        }
        print(acquisition, json.dumps(report[acquisition]["adapter_vs_command_line"]), flush=True)
    (data.HERE / "results").mkdir(exist_ok=True)
    (data.HERE / "results" / "check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
