"""Align each moving scan to the same person's still scan.

People shift between scans, so comparing segmentations needs a rigid alignment first. The
alignment is computed on the images, inside the still scan's brain dilated by 5 mm, with
mutual information, and saved as six numbers per scan in ``results/registration.csv``.

    python register.py
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import data
import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def image(subject: str, acquisition: str) -> sitk.Image:
    return sitk.Cast(sitk.ReadImage(str(data.path(subject, acquisition))), sitk.sitkFloat32)


def align(job: tuple[str, str]) -> dict:
    subject, acquisition = job
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    fixed, moving = image(subject, "standard"), image(subject, acquisition)
    brain = data.labels(subject, "standard") > 0
    brain = ndimage.binary_dilation(brain, iterations=5)
    mask = sitk.GetImageFromArray(
        brain.transpose(2, 1, 0).astype(np.uint8)
    )  # numpy is x,y,z; sitk z,y,x
    mask.CopyInformation(fixed)
    start = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)  # fmt: skip
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(50)
    method.SetMetricFixedMask(mask)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(0.1, seed=7)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 300, relaxationFactor=0.6)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SetInitialTransform(start, inPlace=True)
    method.Execute(fixed, moving)
    found = sitk.Euler3DTransform(start)
    return {
        "subject": subject,
        "acquisition": acquisition,
        **dict(zip(("rx", "ry", "rz", "tx", "ty", "tz"), found.GetParameters(), strict=True)),
        "cx": found.GetCenter()[0], "cy": found.GetCenter()[1], "cz": found.GetCenter()[2],
        "metric": method.GetMetricValue(),
    }  # fmt: skip


def transform(row: dict) -> sitk.Euler3DTransform:
    """The saved alignment: maps points of the still scan into the moving scan."""
    found = sitk.Euler3DTransform()
    found.SetCenter([float(row[k]) for k in ("cx", "cy", "cz")])
    found.SetParameters([float(row[k]) for k in ("rx", "ry", "rz", "tx", "ty", "tz")])
    return found


def main(workers: int) -> None:
    out = data.HERE / "results" / "registration.csv"
    done = set()
    if out.exists():
        done = {(r["subject"], r["acquisition"]) for r in csv.DictReader(out.open())}
    jobs = [
        (s, a) for s in data.subjects() for a in data.ACQUISITIONS[1:]
        if (s, a) not in done and data.labels(s, "standard") is not None
    ]  # fmt: skip
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(align, jobs):
            new = not out.exists()
            with out.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    writer.writeheader()
                writer.writerow(row)
            print(row["subject"], row["acquisition"], round(row["metric"], 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
