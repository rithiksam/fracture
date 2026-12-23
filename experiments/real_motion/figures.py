"""The figures in README.md, from the saved results.

    python figures.py            -> figures/*.png, figures/*.svg

Needs ``analysis.py`` to have run. The segmentation figure runs FastSurfer once, on one
simulated scan, and keeps its labels in ``$MR_ART_WORK/figures``.
"""

from __future__ import annotations

import argparse
import json
import shutil

import data
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from analysis import MARGIN, NAMES, RESULTS, dice, real_table, simulated_table
from fastsurfer import STRUCTURES
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from quality import efc
from register import transform

from fracture.figures.style import (
    BREAK,
    CORRECT,
    FILM,
    INK,
    INVENTED,
    LOST,
    MUTED,
    RULE,
    heading,
    look,
)
from fracture.perturb.mri import MotionArtifact
from fracture.types import Sample

FIGURES = data.HERE / "figures"
#: The figures README.md shows, copied to docs/figures, which git keeps, under these names.
PUBLISHED = {
    "motion_direction.png": "motion_direction.png",
    "segmentation_change.png": "motion_cortex.png",
    "damage_against_visible.svg": "motion_damage.svg",
    "structures.svg": "motion_structures.svg",
}
#: Written after the results were in, to say what each chart shows.
TITLES = {
    "damage": "Real motion changes FastSurfer less than simulated motion",
    "structures": "Real and simulated motion both change the cortex most",
    "segmentation": "The same visible damage costs FastSurfer more cortex in simulation",
}
#: The sagittal slice of every image figure: this many voxels right of the middle.
SLICE = 8
#: Real scans are the data; the simulation is what is on trial, so it carries the accent.
REAL, SIMULATED = INK, BREAK


def _aligned(subject: str, acquisition: str, labels: bool = False) -> np.ndarray:
    """A moving scan, or FastSurfer's labels of it, carried onto the person's still scan.

    The alignment is register.py's; labels are carried as analysis.py carries them.
    """
    rows = pd.read_csv(RESULTS / "registration.csv").set_index(["subject", "acquisition"])
    found = transform(rows.loc[(subject, acquisition)].to_dict())
    if labels:
        still = sitk.ReadImage(str(data.WORK / "labels" / f"{subject}_standard.nii.gz"))
        moving = sitk.ReadImage(str(data.WORK / "labels" / f"{subject}_{acquisition}.nii.gz"))
        carried = sitk.Resample(
            moving, still, found, sitk.sitkNearestNeighbor, 0, moving.GetPixelID()
        )
    else:
        still = sitk.ReadImage(str(data.path(subject, "standard")), sitk.sitkFloat32)
        moving = sitk.ReadImage(str(data.path(subject, acquisition)), sitk.sitkFloat32)
        carried = sitk.Resample(moving, still, found, sitk.sitkLinear, 0.0)
    return sitk.GetArrayFromImage(carried).transpose(2, 1, 0)


def _visible(subject: str, acquisition: str) -> float:
    quality = pd.read_csv(RESULTS / "quality_real.csv").set_index(["subject", "acquisition"])
    return float(quality.efc[(subject, acquisition)] - quality.efc[(subject, "standard")])


def typical_case() -> str:
    """Of the people matched in question 3, the one whose "more motion" scan has the median
    visible damage."""
    matched = pd.read_csv(RESULTS / "matched.csv")
    people = matched[matched.acquisition == "headmotion2"].subject
    visible = pd.Series({p: _visible(p, "headmotion2") for p in people})
    return str((visible - visible.median()).abs().idxmin())


def _simulated(subject: str, severity: float) -> tuple[np.ndarray, np.ndarray]:
    """The sweep's own draw of motion for a person, at any severity, and FastSurfer's labels."""
    settings = yaml.safe_load((data.HERE / "sim.yaml").read_text())
    motion = MotionArtifact(**settings["artifacts"]["motion"])
    volume, affine = data.scan(subject, "standard")
    sample = Sample(
        subject,
        volume[None],
        affine=affine,
        meta={"phase_axis": data.phase_axis(subject, "standard")},
    )
    image = motion.apply(sample, motion.params(sample, severity, settings["seed"]))[0]
    cache = data.WORK / "figures" / f"{subject}_motion_{severity:.4f}.nii.gz"
    if not cache.exists():
        from fastsurfer import FastSurfer

        labels, _ = FastSurfer().segment_scan(image, affine)
        cache.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(labels.astype(np.int16), affine), cache)
    return image, np.asanyarray(nib.load(cache).dataobj)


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
    middle = volume.shape[0] // 2 + SLICE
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


def segmentation_change(subject: str, answers: dict, title: str) -> None:
    """FastSurfer's cortex on one nodding scan, and under Fracture at the same visible damage.

    Both are scored against FastSurfer's cortex on the still scan, on the still scan's grid.
    """
    matched = pd.read_csv(RESULTS / "matched.csv").set_index(["subject", "acquisition"])
    severity = float(matched.severity[(subject, "headmotion2")])
    maximum = yaml.safe_load((data.HERE / "sim.yaml").read_text())["artifacts"]["motion"]["maximum"]
    volume, _ = data.scan(subject, "standard")
    image, simulated = _simulated(subject, severity)
    cortex = STRUCTURES["Cortex"]
    reference = np.isin(data.labels(subject, "standard"), cortex)
    nodding = np.isin(_aligned(subject, "headmotion2", labels=True), cortex)
    simulated = np.isin(simulated, cortex)
    floor = answers["q1"]["1"]["structures"]["Cortex"]["dice"]["median"]
    base = efc(volume)
    panels = [
        ("Holding still", "FastSurfer's cortex, the reference", volume, None),
        (
            "Nodding, as scanned",
            f"cortex Dice {dice(reference, nodding):.2f}, "
            f"visible damage {_visible(subject, 'headmotion2'):+.3f}",
            _aligned(subject, "headmotion2"),
            nodding,
        ),
        (
            f"Fracture, {severity * maximum:.1f} mm",
            f"cortex Dice {dice(reference, simulated):.2f}, "
            f"visible damage {efc(np.maximum(image, 0)) - base:+.3f}",
            image,
            simulated,
        ),
    ]
    top = float(np.percentile(volume, 99.5))
    middle = volume.shape[0] // 2 + SLICE
    inside = np.argwhere(np.rot90(reference[middle]))
    (r0, c0), (r1, c1) = inside.min(axis=0) - 6, inside.max(axis=0) + 7
    colors = {name: np.array(to_rgb(c)) for name, c in (("kept", CORRECT), ("lost", LOST), ("invented", INVENTED))}  # fmt: skip
    # Sized in inches around the crop, so the panels fill the figure whatever the head's shape.
    side, gap, above, below, width = 0.24, 0.24, 1.42, 0.2, 12.0
    panel = (width - 2 * side - 2 * gap) / 3
    tall = panel * (r1 - r0) / (c1 - c0)
    height = above + tall + below
    with look():
        figure = plt.figure(figsize=(width, height))
        axes = [
            figure.add_axes(
                ((side + i * (panel + gap)) / width, below / height, panel / width, tall / height)
            )
            for i in range(3)
        ]
        heading(
            figure,
            title,
            f"One sagittal slice of the person whose more-motion scan has the median visible "
            f"damage. Two scans of a still head agree to a cortex Dice of {floor:.2f}.",
            x=side / width,
        )
        for axis, (name, detail, scan, found) in zip(axes, panels, strict=True):
            gray = np.rot90(np.clip(np.maximum(scan[middle], 0) / top, 0, 1) ** 0.7)
            shown = np.repeat(0.55 * gray[..., None], 3, axis=-1)
            was = np.rot90(reference[middle])
            now = was if found is None else np.rot90(found[middle])
            for key, where in (("kept", was & now), ("lost", was & ~now), ("invented", ~was & now)):
                shown[where] = colors[key]
            axis.imshow(shown[r0:r1, c0:c1], interpolation="nearest")
            axis.set_facecolor(FILM)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            axis.set_title(name, loc="left", fontsize=10.5, pad=20)
            axis.text(0, 1.035, detail, transform=axis.transAxes, fontsize=8.5, color=MUTED)
        figure.legend(
            handles=[Patch(color=colors[k], label=k.capitalize()) for k in ("kept", "lost", "invented")],
            loc="center right", bbox_to_anchor=(1 - side / width, 1 - 0.36 / height), ncol=3,
            frameon=False, borderaxespad=0,
            fontsize=9, labelcolor=INK, handlelength=1, handleheight=1,
        )  # fmt: skip
        figure.savefig(FIGURES / "segmentation_change.png", dpi=170)
        plt.close(figure)


def damage_against_visible(
    real: pd.DataFrame, simulated: pd.DataFrame, floor: float, title: str
) -> None:
    """Question 3: at the same visible damage, how far each kind of motion moves FastSurfer.

    Real damage is shown above the retest floor, as question 3 compares it. A simulated scan
    is compared with the segmentation of the very scan it was made from, so it has no floor.
    """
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
            title,
            f"FastSurfer on {len(real)} real moving scans of {real.subject.nunique()} people, and "
            f"on simulated motion of {simulated.subject.nunique()} of them.",
        )
        axis.scatter(real.visible, real.damage - floor, s=14, color=REAL, alpha=0.55,
                     linewidth=0, label="Real scans, above the retest floor")  # fmt: skip
        axis.fill_between(curve.visible, curve.low, curve.high, color=SIMULATED, alpha=0.18,
                          linewidth=0)  # fmt: skip
        axis.plot(curve.visible, curve.damage, color=SIMULATED, marker="o", markersize=5,
                  label="Simulated, median and middle half")  # fmt: skip
        for mm, row in curve.iterrows():
            axis.annotate(f"{round(mm, 2):g} mm", (row.visible, row.damage), xytext=(-9, 0),
                          textcoords="offset points", ha="right", va="center", fontsize=8,
                          color=MUTED)  # fmt: skip
        axis.axhline(0, color=RULE, linewidth=1)
        axis.axhline(MARGIN, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        axis.set_xlim(left=min(0, float(real.visible.min())))
        right = axis.get_xlim()[1]
        axis.text(right, MARGIN, "failure", ha="right", va="bottom", fontsize=8, color=MUTED)
        axis.set_xlabel("Visible damage (rise in entropy focus criterion)")
        axis.set_ylabel("Damage beyond a still rescan (1 minus mean Dice)")
        axis.grid(axis="y", color=RULE, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.legend(loc="upper left", fontsize=8.5, labelcolor=INK)
        figure.savefig(FIGURES / "damage_against_visible.svg")
        plt.close(figure)


def structures(answers: dict, floors: dict[str, float], title: str) -> None:
    """Question 2: damage per structure, real against simulated at the same visible damage.

    Real values include each structure's own retest floor, drawn as a tick.
    """
    real, simulated = answers["q2"]["real"], answers["q2"]["simulated"]
    order = sorted(NAMES, key=lambda n: real[n])
    y = np.arange(len(order))
    with look():
        figure, axis = plt.subplots(figsize=(7.2, 5.2))
        figure.subplots_adjust(left=0.24, right=0.96, top=0.82, bottom=0.11)
        heading(
            figure,
            title,
            f"Median per structure over {answers['q3']['scans']} real scans and simulated scans "
            f"that look as damaged. Spearman {answers['q2']['spearman']:.2f}.",
        )
        for i, name in enumerate(order):
            axis.plot([real[name], simulated[name]], [i, i], color=RULE, linewidth=2, zorder=1)
        axis.scatter([real[n] for n in order], y, s=46, color=REAL, label="Real", zorder=2,
                     edgecolor=FILM, linewidth=1.5)  # fmt: skip
        axis.scatter([simulated[n] for n in order], y, s=46, color=SIMULATED, zorder=2,
                     label="Simulated", edgecolor=FILM, linewidth=1.5)  # fmt: skip
        axis.scatter([floors[n] for n in order], y, s=110, marker="|", color=MUTED, zorder=3,
                     linewidth=1.6, label="Retest floor of the structure")  # fmt: skip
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
    answers = json.loads((RESULTS / "answers.json").read_text())
    if only in (None, "images"):
        subject = typical_case()
        motion_direction(subject)
        segmentation_change(subject, answers, TITLES["segmentation"])
    if only in (None, "charts"):
        real = real_table()
        floors = {n: float((1 - real[real.score == 1][f"dice:{n}"]).median()) for n in NAMES}
        damage_against_visible(real, simulated_table(), answers["floor"], TITLES["damage"])
        structures(answers, floors, TITLES["structures"])
    docs = data.HERE.parent.parent / "docs" / "figures"
    for name, published in PUBLISHED.items():
        if (FIGURES / name).exists():
            shutil.copyfile(FIGURES / name, docs / published)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["images", "charts"])
    main(parser.parse_args().only)
