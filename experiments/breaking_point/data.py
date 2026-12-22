"""Prepare the Decathlon brain tumor volumes and split them without leaks.

    python data.py

Writes 2 mm volumes to $FRACTURE_HOME/breaking_point and the split to split.json.

Why 2 mm: it makes three architectures trainable, and 24,000 inferences runnable, on one
laptop. It also means absolute Dice here is not comparable to BraTS leaderboards at 1 mm.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from fracture.datasets.msd import download_msd, home
from fracture.types import Sample

HERE = Path(__file__).parent
CACHE = home() / "breaking_point"
SHAPE = (80, 96, 80)
CHANNELS = ("FLAIR", "T1w", "T1Gd", "T2w")
#: Decathlon labels: 1 edema, 2 non-enhancing tumor, 3 enhancing tumor.
REGIONS = {"Whole tumor": (1, 2, 3), "Tumor core": (2, 3), "Enhancing tumor": (3,)}
#: Evaluation sets, one scan per patient. Everything else trains.
SIZES = {"heldout": 100, "confirm": 44, "search": 24}


def halve(volume: np.ndarray) -> np.ndarray:
    """Average 2x2x2 blocks over the last three axes."""
    x, y, z = (s // 2 for s in volume.shape[-3:])
    blocks = volume[..., : 2 * x, : 2 * y, : 2 * z]
    blocks = blocks.reshape(*volume.shape[:-3], x, 2, y, 2, z, 2)
    return blocks.mean(axis=(-5, -3, -1))


def prepare(job: tuple[Path, Path, Path]) -> tuple[str, float]:
    """Returns the case id and the share of brain lost to cropping (should be zero)."""
    image_path, label_path, out = job
    name = image_path.name.split(".nii")[0]
    image = nib.as_closest_canonical(nib.load(image_path))
    data = np.moveaxis(np.asarray(image.dataobj, np.float32), -1, 0)
    label = np.asarray(nib.as_closest_canonical(nib.load(label_path)).dataobj).astype(np.int16)
    small = halve(data)
    onehot = halve(np.stack([label == v for v in range(4)]).astype(np.float32))
    small_label = onehot.argmax(0).astype(np.uint8)
    brain = halve((data > 0).any(0).astype(np.float32)) > 0.5
    small = np.where(brain, small, 0)

    affine = image.affine @ np.diag([2, 2, 2, 1.0])
    affine[:3, 3] += image.affine[:3, :3] @ np.full(3, 0.5)  # center of each 2x2x2 block
    window, padding = [], []
    for axis, size in enumerate(SHAPE):
        line = np.flatnonzero(brain.any(axis=tuple(a for a in range(3) if a != axis)))
        start = (line[0] + line[-1] + 1) // 2 - size // 2
        stop, extent = start + size, brain.shape[axis]
        window.append(slice(max(start, 0), min(stop, extent)))
        padding.append((max(-start, 0), max(stop - extent, 0)))
        affine[:3, 3] += affine[:3, axis] * start
    cropped = np.pad(small[(slice(None), *window)], [(0, 0), *padding])
    target = np.pad(small_label[tuple(window)], padding)
    np.savez(out / f"{name}.npz", image=cropped.astype(np.float16), target=target, affine=affine)
    return name, 1 - float(brain[tuple(window)].sum() / brain.sum())


def build() -> list[str]:
    folder = download_msd("Task01_BrainTumour")
    CACHE.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in (folder / "imagesTr").glob("*.nii.gz") if p.name[0] != ".")
    jobs = [(p, folder / "labelsTr" / p.name, CACHE) for p in images
            if not (CACHE / p.name.replace(".nii.gz", ".npz")).exists()]  # fmt: skip
    with ProcessPoolExecutor(6) as pool:
        for count, (name, lost) in enumerate(pool.map(prepare, jobs), 1):
            if lost > 0.001:
                print(f"{name}: {lost:.2%} of the brain fell outside the crop")
            if count % 100 == 0:
                print(f"prepared {count}/{len(jobs)}", flush=True)
    return [p.name.split(".nii")[0] for p in images]


def surface(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The cortex at the scanner's 1 mm, for the 3D view. The networks never see it."""
    from fracture.anatomy import cortex

    path = home() / "datasets" / "Task01_BrainTumour" / "imagesTr" / f"{name}.nii.gz"
    image = nib.as_closest_canonical(nib.load(path))
    data = np.asarray(image.dataobj, np.float32)
    brain = (data > 0).any(-1)
    box = tuple(slice(max(w.min() - 4, 0), w.max() + 5) for w in np.nonzero(brain))
    affine = image.affine.copy()
    affine[:3, 3] += affine[:3, :3] @ [side.start for side in box]
    return cortex(data[(*box, 1)], brain[box]), affine


def load(name: str) -> Sample:
    with np.load(CACHE / f"{name}.npz") as data:
        image, target = data["image"].astype(np.float32), data["target"].astype(np.int16)
        meta = {"surface": lambda: surface(name)}
        return Sample(name, image, target, data["affine"], CHANNELS, meta)


def same_patient_groups(names: list[str], threshold: float) -> tuple[list[list[str]], np.ndarray]:
    """Group scans whose brains have nearly the same shape.

    Many volumes are repeat visits of one patient, or the same scan included twice, and the
    Decathlon ids do not say which. Both share one brain mask, so their outlines are identical,
    while two patients never overlap by more than 0.97. duplicates.py has the numbers.
    Putting such pairs on both sides of a split would leak.
    """
    outlines = np.stack([halve((load(n).image > 0).any(0).astype(np.float32)).ravel() > 0.5 for n in names]).astype(np.float32)  # fmt: skip
    size = outlines.sum(1)
    overlap = 2 * (outlines @ outlines.T) / (size[:, None] + size[None])
    np.fill_diagonal(overlap, 0)
    parent = list(range(len(names)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(overlap) > threshold), strict=True):
        parent[root(i)] = root(j)
    groups: dict[int, list[str]] = {}
    for i, name in enumerate(names):
        groups.setdefault(root(i), []).append(name)
    return list(groups.values()), overlap


def split(names: list[str], threshold: float = 0.975, seed: int = 2024) -> dict[str, list[str]]:
    groups, overlap = same_patient_groups(names, threshold)
    best = np.sort(overlap.max(1))
    print("nearest-neighbor outline overlap, percentiles 5/50/95/100:",
          np.percentile(best, [5, 50, 95, 100]).round(4))  # fmt: skip
    print(f"{sum(len(g) > 1 for g in groups)} groups of suspected repeat scans, "
          f"{sum(len(g) for g in groups if len(g) > 1)} volumes")  # fmt: skip
    rng = np.random.default_rng(seed)
    # Suspected repeats all train: evaluation sets then hold one scan per patient.
    singles = [g[0] for g in groups if len(g) == 1]
    repeats = [n for g in groups if len(g) > 1 for n in g]
    order = [singles[i] for i in rng.permutation(len(singles))]
    parts, start = {}, 0
    for part, size in SIZES.items():
        parts[part] = sorted(order[start : start + size])
        start += size
    parts["train"] = sorted(order[start:] + repeats)
    return parts


class Split:
    """Dataset over one part of the split; the form Fracture configs load."""

    def __init__(self, part: str = "heldout", limit: int | None = None):
        self.names = json.loads((HERE / "split.json").read_text())[part][:limit]

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> Sample:
        return load(self.names[index])


if __name__ == "__main__":
    cases = build()
    parts = split(cases)
    (HERE / "split.json").write_text(json.dumps(parts, indent=1))
    print({k: len(v) for k, v in parts.items()})
