"""Pack the demo that ships with Fracture: both U-Nets and four patients neither has seen.

    python package_demo.py

The patients were picked for the 3D view: a T1 scan sharp enough to show the folds, a large tumor,
and a U-Net that outlines it well (Dice of at least 0.8) when the scan is clean. Such cases break
later than average, so the demo flatters the networks. The README numbers come from all 100.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from data import load, surface
from models import build

import fracture
from fracture.demo import network
from fracture.models import zscore_nonzero

HERE = Path(__file__).parent
ASSETS = Path(fracture.__file__).parent / "assets"
PATIENTS = ("BRATS_339", "BRATS_354", "BRATS_348", "BRATS_336")


def rename(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """MONAI's parameter names to those of fracture.demo.network."""
    stages = {"input_block": "down.0", "downsamples.0": "down.1", "downsamples.1": "down.2", "bottleneck": "down.3"}  # fmt: skip
    out = {}
    for i in range(3):
        stages[f"upsamples.{i}.conv_block"] = f"up.{i}"
        out[f"grow.{i}.weight"] = state[f"upsamples.{i}.transp_conv.conv.weight"]
    for old, new in stages.items():
        for n in (1, 2):
            at = 3 * (n - 1)
            out[f"{new}.{at}.weight"] = state[f"{old}.conv{n}.conv.weight"]
            for kind in ("weight", "bias"):
                out[f"{new}.{at + 1}.{kind}"] = state[f"{old}.norm{n}.{kind}"]
    for kind in ("weight", "bias"):
        out[f"head.{kind}"] = state[f"output_block.conv.conv.{kind}"]
    return out


def pack_network(name: str, weights: str) -> None:
    state = torch.load(HERE / weights, map_location="cpu", weights_only=True)
    original, copy = build("unet").eval(), network().eval()
    original.load_state_dict(state)
    copy.load_state_dict(rename(state))
    half = {k: v.numpy().astype(np.float16) for k, v in copy.state_dict().items()}
    packed = network().eval()
    packed.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in half.items()})
    flipped = 0
    with torch.no_grad():
        for patient in PATIENTS:
            x = torch.from_numpy(zscore_nonzero(load(patient).image)[None])
            want = original(x)
            torch.testing.assert_close(copy(x), want, rtol=1e-4, atol=1e-4)
            flipped += int(((packed(x) > 0) != (want > 0)).sum())
    print(f"{name}: same output as MONAI; half precision flips {flipped} of {4 * want.numel():,} voxels")  # fmt: skip
    np.savez_compressed(ASSETS / f"demo_{name}.npz", **half)


def main() -> None:
    split = json.loads((HERE / "split.json").read_text())
    unseen = {*split["heldout"], *split["confirm"]}
    assert unseen.issuperset(PATIENTS)
    pack_network("plain", "weights/unet.pt")
    pack_network("hardened", "weights/unet_hardened.pt")
    arrays = {"ids": np.array(PATIENTS)}
    for patient in PATIENTS:
        sample = load(patient)
        arrays[f"{patient}/image"] = np.round(sample.image).astype(np.uint16)
        arrays[f"{patient}/label"] = sample.target.astype(np.uint8)
        arrays[f"{patient}/affine"] = sample.affine
        arrays[f"{patient}/surface"], arrays[f"{patient}/surface_affine"] = surface(patient)
    np.savez_compressed(ASSETS / "demo.npz", **arrays)
    (ASSETS / "README.md").write_text(
        "`demo.npz` holds four patients from Task01 of the Medical Segmentation Decathlon (Antonelli\n"
        "et al., Nature Communications 2022): the four MRI sequences averaged to 2 mm, the labels, and\n"
        "the brain surface taken from the 1 mm T1 scan. They are shared under the same license,\n"
        "CC-BY-SA 4.0. `demo_plain.npz` and `demo_hardened.npz` are the U-Nets of\n"
        "`experiments/breaking_point`, trained on other patients of that task.\n"
        "`package_demo.py` there writes all of these files.\n"
    )
    for file in sorted(ASSETS.glob("*.npz")):
        print(f"{file.name}: {file.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
