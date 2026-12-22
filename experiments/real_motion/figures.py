"""The figures in README.md, from the saved results.

    python figures.py            -> figures/*.png, figures/*.svg

Needs ``analysis.py`` to have run, except for the image comparison, which needs only the scans
and ``register.py``.
"""

from __future__ import annotations

import argparse
import json

import data
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from analysis import MARGIN, NAMES, RESULTS, real_table, simulated_table
from quality import efc
from register import transform

from fracture.figures.style import BREAK, FILM, INK, MUTED, RULE, heading, look
from fracture.perturb.mri import MotionArtifact
from fracture.types import Sample

FIGURES = data.HERE / "figures"
#: Real scans are the data; the simulation is what is on trial, so it carries the accent.
REAL, SIMULATED = INK, BREAK


def _aligned(subject: str, acquisition: str) -> np.ndarray:
    """A moving scan resampled onto the person's still scan, as register.py aligned it."""
    rows = pd.read_csv(RESULTS / "registration.csv").set_index(["subject", "acquisition"])
    still = sitk.ReadImage(str(data.path(subject, "standard")), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(data.path(subject, acquisition)), sitk.sitkFloat32)
    found = transform(rows.loc[(subject, acquisition)].to_dict())
    carried = sitk.Resample(moving, still, found, sitk.sitkLinear, 0.0)
    return sitk.GetArrayFromImage(carried).transpose(2, 1, 0)


def typical_case() -> str:
    """The person whose "more motion" scan has the median visible damage of those aligned."""
    quality = pd.read_csv(RESULTS / "quality_real.csv")
    still = quality[quality.acquisition == "standard"].set_index("subject").efc
    more = quality[quality.acquisition == "headmotion2"].copy()
    more["visible"] = more.efc - more.subject.map(still)
    aligned = set(pd.read_csv(RESULTS / "registration.csv").subject)
    more = more[more.subject.isin(aligned)]
    return str(more.iloc[(more.visible - more.visible.median()).abs().argsort().iloc[0]].subject)


def motion_direction(subject: str) -> None:
    """A still scan, the same head nodding, and two simulations of it at equal amplitude."""
    volume, affine = data.scan(subject, "standard")
    sample = Sample(
        subject,
        volume[None],
        affine=affine,
        meta={"phase_axis": data.phase_axis(subject, "standard")},
    )
    plain = Sample(subject, volume[None], affine=affine)
    nodding = MotionArtifact(12, movements=10)
    torchio = MotionArtifact(12)
    mm = 2.0
    panels = [
        ("Holding still", "", volume),
        ("Nodding, as scanned", "", _aligned(subject, "headmotion2")),
        (
            "Fracture, along the phase axis",
            f"ten movements, {mm:g} mm",
            nodding.apply(sample, nodding.params(sample, mm / 12, 42))[0],
        ),
        (
            "Fracture 0.1, along the last axis",
            f"two movements, {mm:g} mm",
            torchio.apply(plain, torchio.params(plain, mm / 12, 42))[0],
        ),
    ]
    base = efc(volume)
    top = float(np.percentile(volume, 99.5))
    middle = volume.shape[0] // 2 + 8
    with look():
        figure, axes = plt.subplots(1, 4, figsize=(13, 4.6))
        figure.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.03, wspace=0.04)
        heading(
            figure,
            "Real head motion smears the image front to back",
            "One sagittal slice of the same person. Visible damage is the rise in entropy focus "
            "criterion over the still scan.",
            x=0.02,
        )
        for axis, (title, detail, image) in zip(axes, panels, strict=True):
            shown = np.rot90(np.clip(np.maximum(image[middle], 0) / top, 0, 1) ** 0.7)
            axis.imshow(shown, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            axis.set_facecolor(FILM)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            rise = efc(np.maximum(image, 0)) - base
            note = f"visible damage {rise:+.3f}" if title != "Holding still" else "reference"
            axis.set_title(title, loc="left", fontsize=10.5, pad=20)
            axis.text(0, 1.035, ", ".join(p for p in (detail, note) if p), transform=axis.transAxes,
                      fontsize=8.5, color=MUTED)  # fmt: skip
        figure.savefig(FIGURES / "motion_direction.png", dpi=150)
        plt.close(figure)


def damage_against_visible(real: pd.DataFrame, simulated: pd.DataFrame, floor: float) -> None:
    """Question 3: at the same visible damage, how far each kind of motion moves FastSurfer."""
    levels = simulated.groupby("physical")
    curve = pd.DataFrame(
        {
            "visible": levels.visible.median(),
            "damage": levels.damage.median(),
            "low": levels.damage.quantile(0.25),
            "high": levels.damage.quantile(0.75),
        }
    )
    with look():
        figure, axis = plt.subplots(figsize=(7.2, 4.8))
        figure.subplots_adjust(left=0.11, right=0.96, top=0.8, bottom=0.12)
        heading(
            figure,
            "Real motion hurts more than it looks",
            f"FastSurfer against its own still-scan segmentation. {len(real)} real scans of "
            f"{real.subject.nunique()} people; simulated motion on {simulated.subject.nunique()}.",
        )
        axis.scatter(real.visible, real.damage, s=14, color=REAL, alpha=0.55, linewidth=0,
                     label="Real scans, one dot each")  # fmt: skip
        axis.fill_between(curve.visible, curve.low, curve.high, color=SIMULATED, alpha=0.18,
                          linewidth=0)  # fmt: skip
        axis.plot(curve.visible, curve.damage, color=SIMULATED, marker="o", markersize=5,
                  label="Simulated, median and middle half")  # fmt: skip
        for mm, row in curve.iterrows():
            axis.annotate(f"{mm:g} mm", (row.visible, row.damage), xytext=(6, -12),
                          textcoords="offset points", fontsize=8, color=MUTED)  # fmt: skip
        axis.axhline(floor, color=RULE, linewidth=1)
        axis.axhline(floor + MARGIN, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        right = axis.get_xlim()[1]
        axis.text(right, floor, "retest floor", ha="right", va="bottom", fontsize=8, color=MUTED)
        axis.text(right, floor + MARGIN, "failure", ha="right", va="bottom", fontsize=8,
                  color=MUTED)  # fmt: skip
        axis.set_xlabel("Visible damage (rise in entropy focus criterion)")
        axis.set_ylabel("Damage (1 minus mean Dice)")
        axis.set_ylim(bottom=0)
        axis.set_xlim(left=min(0, float(real.visible.min())))
        axis.grid(axis="y", color=RULE, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.legend(loc="upper left", fontsize=8.5, labelcolor=INK)
        figure.savefig(FIGURES / "damage_against_visible.svg")
        plt.close(figure)


def structures(answers: dict) -> None:
    """Question 2: damage per structure, real against simulated at the same visible damage."""
    real, simulated = answers["q2"]["real"], answers["q2"]["simulated"]
    order = sorted(NAMES, key=lambda n: real[n])
    y = np.arange(len(order))
    with look():
        figure, axis = plt.subplots(figsize=(7.2, 5.2))
        figure.subplots_adjust(left=0.24, right=0.96, top=0.82, bottom=0.11)
        heading(
            figure,
            "Where the segmentation changes",
            f"Median 1 minus Dice per structure, over {answers['q3']['scans']} real scans and "
            f"simulated scans of the same people that look as damaged. "
            f"Spearman {answers['q2']['spearman']:.2f}.",
        )
        for i, name in enumerate(order):
            axis.plot([real[name], simulated[name]], [i, i], color=RULE, linewidth=2, zorder=1)
        axis.scatter([real[n] for n in order], y, s=46, color=REAL, label="Real", zorder=2,
                     edgecolor=FILM, linewidth=1.5)  # fmt: skip
        axis.scatter([simulated[n] for n in order], y, s=46, color=SIMULATED, zorder=2,
                     label="Simulated", edgecolor=FILM, linewidth=1.5)  # fmt: skip
        axis.set_yticks(y, order, color=INK)
        axis.set_xlabel("1 minus Dice against the still scan")
        axis.set_xlim(left=0)
        axis.grid(axis="x", color=RULE, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.legend(loc="lower right", fontsize=8.5, labelcolor=INK)
        figure.savefig(FIGURES / "structures.svg")
        plt.close(figure)


def main(only: str | None) -> None:
    FIGURES.mkdir(exist_ok=True)
    if only in (None, "images"):
        motion_direction(typical_case())
    if only in (None, "charts"):
        answers = json.loads((RESULTS / "answers.json").read_text())
        damage_against_visible(real_table(), simulated_table(), answers["floor"])
        structures(answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["images", "charts"])
    main(parser.parse_args().only)
