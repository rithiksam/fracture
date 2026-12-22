"""MR-ART: 148 adults, each scanned holding still and then twice while moving their head.

Nárai et al., Movement-related artefacts (MR-ART) dataset of matched motion-corrupted and
clean structural MRI brain scans, Scientific Data 9, 630 (2022). OpenNeuro ds004173, CC0.

Every scan is a 1 mm sagittal MPRAGE from one Siemens Prisma. ``fetch.py`` downloads it.
"""

from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

# At the top, not inside Still: a config loads this file with its folder importable only
# while the file itself runs.
from fastsurfer import STRUCTURES

from fracture.types import Sample

ROOT = Path(os.environ.get("MR_ART", "~/.cache/fracture/mr-art")).expanduser()
#: Label maps and other large outputs; tables go in results/ next to this file.
WORK = Path(os.environ.get("MR_ART_WORK", "~/.cache/fracture/mr-art-work")).expanduser()
HERE = Path(__file__).parent

#: Holding still, then moving a little, then a lot (BIDS ``acq-`` labels).
ACQUISITIONS = ("standard", "headmotion1", "headmotion2")
TITLES = {"standard": "Still", "headmotion1": "Some motion", "headmotion2": "More motion"}


def path(subject: str, acquisition: str, suffix: str = ".nii.gz") -> Path:
    return ROOT / subject / "anat" / f"{subject}_acq-{acquisition}_T1w{suffix}"


@cache
def scores() -> dict[tuple[str, str], int]:
    """Neuroradiologists' ratings: 1 clinically good, 2 medium, 3 bad."""
    table = pd.read_csv(ROOT / "derivatives" / "scores.tsv", sep="\t")
    parts = table["bids_name"].str.extract(r"(sub-\d+)_acq-(\w+)_T1w")
    return {(s, a): int(v) for s, a, v in zip(parts[0], parts[1], table["score"], strict=True)}


@cache
def participants() -> pd.DataFrame:
    return pd.read_csv(ROOT / "participants.tsv", sep="\t").set_index("participant_id")


@cache
def subjects() -> list[str]:
    """People with all three scans whose still scan was rated clinically good, in study order.

    The order is a fixed shuffle, so that a run stopped early is still a random sample.
    """
    rated = scores()
    names = sorted({s for s, _ in rated})
    usable = [
        s for s in names
        if all(path(s, a).exists() and (s, a) in rated for a in ACQUISITIONS) and rated[(s, "standard")] == 1
    ]  # fmt: skip
    order = np.random.default_rng(42).permutation(len(usable))
    return [usable[i] for i in order]


def phase_axis(subject: str, acquisition: str) -> int:
    """The voxel axis along which the scanner stepped between shots.

    In a Siemens MPRAGE each shot reads every partition for one in-plane phase-encoding
    step, so movement between shots corrupts blocks along the in-plane phase axis. DICOM
    gives its direction as the row or column of the slice.
    """
    side = json.loads(path(subject, acquisition, ".json").read_text())
    row, column = np.reshape(side["ImageOrientationPatientDICOM"], (2, 3))
    direction = row if side["InPlanePhaseEncodingDirectionDICOM"] == "ROW" else column
    direction = direction * [-1, -1, 1]  # DICOM is LPS, NIfTI is RAS
    axes = nib.load(path(subject, acquisition)).affine[:3, :3]
    return int(np.argmax(np.abs(direction @ (axes / np.linalg.norm(axes, axis=0)))))


def scan(subject: str, acquisition: str) -> tuple[np.ndarray, np.ndarray]:
    image = nib.load(path(subject, acquisition))
    return np.asanyarray(image.dataobj).astype(np.float32), image.affine


def labels(subject: str, acquisition: str) -> np.ndarray | None:
    """FastSurfer's segmentation of a scan, from ``real.py``."""
    file = WORK / "labels" / f"{subject}_{acquisition}.nii.gz"
    return np.asanyarray(nib.load(file).dataobj) if file.exists() else None


class Still:
    """Still scans, each with FastSurfer's own segmentation of it as the reference.

    MR-ART has no manual labels. The question is how far motion moves FastSurfer from
    what it says about the same head held still, so its clean answer is the reference.
    """

    def __init__(self, limit: int | None = None, start: int = 0):
        self.groups = list(STRUCTURES.values())
        names = [s for s in subjects()[start:] if labels(s, "standard") is not None]
        self.names = names[:limit] if limit else names

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> Sample:
        subject = self.names[index]
        volume, affine = scan(subject, "standard")
        found = labels(subject, "standard")
        target = np.stack([np.isin(found, group) for group in self.groups])
        return Sample(
            id=subject,
            image=volume[None],
            target=target,
            affine=affine,
            channels=("T1w",),
            meta={
                "phase_axis": phase_axis(subject, "standard"),
                "age": float(participants().loc[subject, "age"]),
            },
        )
