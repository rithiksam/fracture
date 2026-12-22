"""FastSurfer as a Fracture model.

FastSurfer (Henschel et al., NeuroImage 2020 and 2022; Apache 2.0) segments a T1-weighted
scan into 95 brain structures with three 2.5D networks, one per view, whose outputs are
averaged. Every step here is FastSurfer's own code from release v2.6.1, called in the order
its ``run_prediction.py`` calls it:

1. intensity scaling to 0-255 (``getscale`` and ``scalecrop``, then rounding to integers),
2. the coronal, sagittal and axial networks, added into one score volume,
3. the winning class per voxel, mapped to FreeSurfer labels, cortex split into hemispheres,
4. ``clean_segmentation``, which removes labels outside the brain mask.

Before step 1 FastSurfer reslices the scan to 256^3 voxels of 1 mm in LIA orientation
(``conform``), and it does the same here, so the adapter takes scans as the scanner wrote
them. Artifacts are then simulated on the grid the scanner acquired, where k-space lines
have a physical order. After step 4 the labels are carried back to that grid (nearest
neighbor), so that they can be compared with the scan. ``check.py`` compares the result
with FastSurfer's own command line.

FastSurfer's loader unpickles checkpoints with ``weights_only=False``. This adapter loads the
same files with PyTorch's restricted unpickler, which only rebuilds tensors and plain values.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from fracture.models import ModelAdapter, pick_device

HOME = Path(
    os.environ.get("FASTSURFER_HOME", "~/.cache/fracture/fastsurfer/FastSurfer")
).expanduser()
CHECKPOINTS = Path(os.environ.get("FASTSURFER_CHECKPOINTS", HOME.parent / "checkpoints"))
VERSION = "v2.6.1"

#: FreeSurfer label values of the structures that are scored, left and right together.
#: Cortex is every cortical parcel; FastSurfer writes no plain 3 or 42.
STRUCTURES: dict[str, tuple[int, ...]] = {
    "Cortex": (*range(1000, 1036), *range(2000, 2036), 3, 42),
    "White matter": (2, 41),
    "Hippocampus": (17, 53),
    "Amygdala": (18, 54),
    "Thalamus": (10, 49),
    "Caudate": (11, 50),
    "Putamen": (12, 51),
    "Pallidum": (13, 52),
    "Lateral ventricles": (4, 5, 43, 44),
    "Cerebellum": (7, 8, 46, 47),
    "Brainstem": (16,),
}

#: The task Fracture scores with: structure k is output channel k + 1.
REGIONS = {name: [index + 1] for index, name in enumerate(STRUCTURES)}


@contextlib.contextmanager
def _restricted_loading():
    """Make FastSurfer's ``torch.load`` calls use the restricted unpickler."""
    original = torch.load
    allowed = [np.dtype, (np.core.multiarray.scalar, "numpy.core.multiarray.scalar")]
    allowed += [type(np.dtype(t)) for t in ("float64", "float32", "int64")]

    def load(*args, **kwargs):
        kwargs["weights_only"] = True
        with torch.serialization.safe_globals(allowed):
            return original(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def _import():
    if not (HOME / "FastSurferCNN").is_dir():
        raise FileNotFoundError(
            f"FastSurfer is not at {HOME}. Clone it with\n"
            f"  git clone --depth 1 --branch {VERSION} https://github.com/Deep-MI/FastSurfer.git {HOME}"
        )
    if str(HOME) not in sys.path:
        sys.path.insert(0, str(HOME))
    os.environ.setdefault("TQDM_DISABLE", "1")  # FastSurfer draws a progress bar per view
    from FastSurferCNN.data_loader import conform, data_utils
    from FastSurferCNN.reduce_to_aseg import clean_segmentation
    from FastSurferCNN.run_prediction import RunModelOnData

    for name in ("FastSurferCNN", "fastsurfer"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return conform, data_utils, clean_segmentation, RunModelOnData


def conformed(volume: np.ndarray, affine: np.ndarray):
    """FastSurfer's ``conform`` of a scan: 256^3 voxels of 1 mm, LIA, 0-255."""
    import nibabel as nib

    conform, *_ = _import()
    image = nib.Nifti1Image(
        np.asarray(volume, dtype=np.float32), np.asarray(affine, dtype=np.float64)
    )
    result = conform.conform(image)
    return np.asanyarray(result.dataobj), result.affine


def to_grid(
    values: np.ndarray, source: np.ndarray, target: np.ndarray, shape, order: int
) -> np.ndarray:
    """Resample ``values`` (voxel-to-world ``source``) onto a grid with affine ``target``."""
    step = np.linalg.inv(source) @ target
    return ndimage.affine_transform(values, step[:3, :3], step[:3, 3], output_shape=tuple(shape), order=order, mode="constant", cval=0)  # fmt: skip


class FastSurfer(ModelAdapter):
    """``(B, 1, X, Y, Z)`` T1 scans in, with their affines, and one channel per structure out.

    Channel 0 is everything else. At each voxel only the structure FastSurfer chose is
    nonzero, and it holds the aggregated softmax of the winning class, so Fracture's argmax
    gives FastSurfer's segmentation and its maximum gives FastSurfer's certainty.
    """

    uses_affine = True

    def __init__(self, device: str | None = None, id: str = "FastSurfer", batch: int = 1):
        """``batch`` is slices per network call. On an M3 Pro one at a time was fastest: 16
        took four times as long per slice."""
        super().__init__(id, preprocess="none", activation="none")
        _, self._utils, self._clean, Runner = _import()
        self.device = pick_device(device)
        config = HOME / "FastSurferCNN" / "config"
        names = {plane: CHECKPOINTS / f"aparc_vinn_{plane}_v2.0.0.pkl" for plane in ("axial", "coronal", "sagittal")}  # fmt: skip
        for path in names.values():
            if not path.exists():
                raise FileNotFoundError(f"Missing FastSurfer checkpoint {path}; see README.md")
        with _restricted_loading():
            self.runner = Runner(
                lut=config / "FastSurfer_ColorLUT.tsv",
                ckpt_ax=names["axial"], ckpt_cor=names["coronal"], ckpt_sag=names["sagittal"],
                cfg_ax=config / "FastSurferVINN_axial.yaml",
                cfg_cor=config / "FastSurferVINN_coronal.yaml",
                cfg_sag=config / "FastSurferVINN_sagittal.yaml",
                device=self.device, viewagg_device=self.device, batch_size=batch, async_io=False,
            )  # fmt: skip
        self._files = names
        # FreeSurfer label value -> output channel
        self._lookup = np.zeros(3000, dtype=np.uint8)
        for index, labels in enumerate(STRUCTURES.values()):
            self._lookup[list(labels)] = index + 1

    @torch.no_grad()
    def segment(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """FreeSurfer labels and per-voxel certainty for one conformed 0-255 volume."""
        runner = self.runner
        scores = torch.zeros((*image.shape, runner.get_num_classes()), device=runner.viewagg_device, dtype=torch.float16)  # fmt: skip
        zoom = np.ones(3, dtype=np.float32)  # header zooms are float32; MPS has no float64
        for model in runner.models.values():
            scores = model.run(scores, "fracture", image, zoom, out=scores)
        classes = torch.argmax(scores, 3)
        certainty = torch.empty(image.shape, dtype=torch.float32, device=scores.device)
        for start in range(
            0, image.shape[0], 32
        ):  # in slabs: a float32 softmax of all of it is 5 GB
            part = scores[start : start + 32].float()
            certainty[start : start + 32] = torch.softmax(part, dim=-1).amax(dim=-1)
        del scores
        labels = self._utils.map_label2aparc_aseg(classes, runner.labels)
        labels = self._utils.split_cortex_labels(labels.cpu().numpy())
        labels, _ = self._clean(labels, 1.0)
        certainty = certainty.cpu().numpy()
        if self.device == "mps":  # hand the 3 GB score volume back instead of keeping it cached
            torch.mps.empty_cache()
        return labels, certainty

    def segment_scan(self, volume: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """FreeSurfer labels and certainty for a scan, on the scan's own grid."""
        image, grid = conformed(volume, affine)
        labels, certainty = self.segment(image)
        back = lambda v, order: to_grid(v, grid, affine, volume.shape, order)  # noqa: E731
        return back(labels, 0), back(certainty, 1)

    def forward(self, batch, affines):
        out = []
        for item, affine in zip(batch, affines, strict=True):
            labels, certainty = self.segment_scan(np.asarray(item[0], dtype=np.float32), affine)
            channel = self._lookup[np.clip(labels, 0, 2999)]
            raw = np.zeros((len(STRUCTURES) + 1, *labels.shape), dtype=np.float32)
            np.put_along_axis(raw, channel[None].astype(np.int64), certainty[None], axis=0)
            out.append(raw)
        return np.stack(out)

    def fingerprint(self):
        digest = hashlib.blake2b(digest_size=12)
        for path in self._files.values():
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def describe(self):
        return {
            **super().describe(),
            "architecture": f"FastSurferVINN {VERSION}",
            "device": self.device,
        }


def load(device: str | None = None) -> FastSurfer:
    return FastSurfer(device)
