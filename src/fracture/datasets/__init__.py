"""Datasets: anything with ``len`` and ``[i]`` that yields :class:`~fracture.types.Sample`."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..types import Sample
from .msd import MSD_TASKS, MSDDataset, demo_dataset, download_msd

__all__ = [
    "MSD_TASKS",
    "ImageFolder",
    "MSDDataset",
    "NiftiDataset",
    "SampleList",
    "as_dataset",
    "demo_dataset",
    "download_msd",
    "phase_axis",
]


class SampleList(Sequence[Sample]):
    def __init__(self, samples: Sequence[Sample]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class NiftiDataset(Sequence[Sample]):
    """A folder of NIfTI images, with labels matched by file name when given.

    A BIDS sidecar next to an image (the same name ending in ``.json``) gives the scan's
    phase-encoding axis, which motion and ghosting then follow.
    """

    def __init__(self, images: str | Path, labels: str | Path | None = None, channels=()):
        self.paths = sorted(p for p in Path(images).glob("*.nii*") if not p.name.startswith("."))
        if not self.paths:
            raise FileNotFoundError(f"No NIfTI files in {images}")
        self.labels = Path(labels) if labels else None
        self.channels = tuple(channels)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Sample:
        path = self.paths[index]
        label = self.labels / path.name if self.labels else None
        return load_nifti(path, label, self.channels)


def load_nifti(path: Path, label: Path | None = None, channels: tuple[str, ...] = ()) -> Sample:
    import json

    import nibabel as nib

    original = nib.load(path)
    image = nib.as_closest_canonical(original)
    data = np.asarray(image.dataobj, dtype=np.float32)
    data = data[None] if data.ndim == 3 else np.moveaxis(data, -1, 0)
    target = None
    if label is not None and label.exists():
        target = np.asarray(nib.as_closest_canonical(nib.load(label)).dataobj).astype(np.int16)
    meta = {}
    sidecar = path.with_name(path.name.split(".nii")[0] + ".json")
    if sidecar.exists():
        axis = phase_axis(json.loads(sidecar.read_text()), image.affine, original.affine)
        if axis is not None:
            meta["phase_axis"] = axis
    return Sample(path.name.split(".nii")[0], data, target, image.affine, channels, meta)


def phase_axis(
    sidecar: dict[str, Any], affine: np.ndarray, original: np.ndarray | None = None
) -> int | None:
    """The array axis along which the scanner stepped between shots, from a BIDS sidecar.

    ``affine`` belongs to the array; ``original`` to the file the sidecar describes, when the
    array was reoriented after loading. BIDS names the axis in ``PhaseEncodingDirection`` (i, j
    or k of the file). Some conversions give only the DICOM fields: the in-plane direction as
    the row or column of a slice, and the slice's orientation. ``None`` when neither is there.
    """
    original = affine if original is None else original
    code = sidecar.get("PhaseEncodingDirection")
    inplane = sidecar.get("InPlanePhaseEncodingDirectionDICOM")
    orientation = sidecar.get("ImageOrientationPatientDICOM")
    if code and code[0] in "ijk":
        direction = np.asarray(original)[:3, "ijk".index(code[0])]
    elif inplane in ("ROW", "COL") and orientation is not None:
        row, column = np.reshape(np.asarray(orientation, dtype=float), (2, 3))
        direction = (row if inplane == "ROW" else column) * [-1, -1, 1]  # DICOM LPS to RAS
    else:
        return None
    axes = np.asarray(affine, dtype=float)[:3, :3]
    axes = axes / np.linalg.norm(axes, axis=0)
    return int(np.argmax(np.abs(direction @ axes)))


class ImageFolder(Sequence[Sample]):
    """``root/<class>/<image>`` folders, resized on the short side and center-cropped.

    ``pattern`` selects files by name and ``limit`` caps the number of images per class.
    """

    def __init__(
        self,
        root: str | Path,
        classes: dict[str, int],
        size: int = 224,
        limit: int | None = None,
        pattern: str = "*",
    ):
        self.items = []
        for folder, target in classes.items():
            found = sorted(
                p for p in (Path(root).expanduser() / folder).glob(pattern)
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )  # fmt: skip
            self.items += [(path, target) for path in found[:limit]]
        if not self.items:
            raise FileNotFoundError(
                f"No images matching {pattern!r} in the class folders of {root}"
            )
        self.names = [path.stem for path, _ in self.items]
        self.size = size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Sample:
        from PIL import Image, ImageOps

        path, target = self.items[index]
        with Image.open(path) as source:
            picture = ImageOps.fit(source.convert("RGB"), (self.size, self.size), Image.BICUBIC)
        return Sample(path.stem, np.moveaxis(np.asarray(picture, np.float32), -1, 0), target)


def _wrap(item: Any, index: int) -> Sample:
    if isinstance(item, Sample):
        return item
    array = lambda x: None if x is None else np.asarray(x)  # noqa: E731
    if isinstance(item, dict):
        image = array(item["image"])
        target = item.get("label", item.get("target"))
        name = str(item.get("id", f"sample_{index:04d}"))
        affine = array(item.get("affine"))
    elif isinstance(item, (tuple, list)):
        image, target, name, affine = array(item[0]), item[1], f"sample_{index:04d}", None
    else:
        image, target, name, affine = array(item), None, f"sample_{index:04d}", None
    if hasattr(target, "ndim"):
        target = np.asarray(target)
        if target.ndim == image.ndim and target.shape[0] == 1:
            target = target[0]
        target = target.item() if target.ndim == 0 else target
    return Sample(name, image.astype(np.float32), target, affine)


class _Wrapped(Sequence[Sample]):
    def __init__(self, source: Any):
        self.source = source
        # Lets replay find one case without loading every volume.
        self.names = getattr(source, "names", None)

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> Sample:
        return _wrap(self.source[index], index)

    def __iter__(self) -> Iterator[Sample]:
        return (self[i] for i in range(len(self)))


def as_dataset(source: Any) -> Sequence[Sample]:
    """Accept Samples, ``(image, target)`` pairs or ``{"image", "label"}`` dicts."""
    if isinstance(source, Sample):
        return SampleList([source])
    if isinstance(source, (SampleList, NiftiDataset, ImageFolder, MSDDataset, _Wrapped)):
        return source
    if hasattr(source, "__getitem__") and hasattr(source, "__len__"):
        return _Wrapped(source)
    return _Wrapped(list(source))
