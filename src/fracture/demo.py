"""The bundled experiment: two brain tumor networks and four real patients, no download."""

from __future__ import annotations

from importlib import resources
from typing import Any

import numpy as np

from .types import Sample

CHANNELS = ("FLAIR", "T1w", "T1Gd", "T2w")

#: A config like any other, so every command works on the demo's results folder.
DEMO_CONFIG: dict[str, Any] = {
    "name": "Brain tumor demo",
    "task": {
        "type": "segmentation",
        "output": "regions",
        "regions": {"Whole tumor": [1, 2, 3], "Tumor core": [2, 3], "Enhancing tumor": [3]},
    },
    "profile": "mri",
    "models": [
        {"id": "U-Net", "loader": "fracture.demo:load", "args": {"name": "plain"}},
        {"id": "Hardened U-Net", "loader": "fracture.demo:load", "args": {"name": "hardened"}},
    ],
    "dataset": {"loader": "fracture.demo:patients"},
    "failure": {"metric": "dice_drop", "threshold": 0.2},
    "artifacts": ["noise", "missing_modality", "ghosting", "misregistration", "bias_field", "spike"],
    "search": {"strategy": "adaptive"},
    "seed": 42,
    "batch_size": 4,
    "credit": "The patients are from Task01 of the Medical Segmentation Decathlon (Antonelli et al., "
              "Nature Communications 2022), which takes them from BraTS 2016 and 2017. CC-BY-SA 4.0.",
}  # fmt: skip


def network():
    """The U-Net of the brain tumor experiment (MONAI's DynUNet), written out in plain PyTorch."""
    import torch
    from torch import nn

    def block(inside: int, outside: int, stride: int = 1) -> nn.Sequential:
        layers = []
        for i, o, s in ((inside, outside, stride), (outside, outside, 1)):
            layers += [nn.Conv3d(i, o, 3, s, 1, bias=False), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01)]  # fmt: skip
        return nn.Sequential(*layers)

    class UNet(nn.Module):
        def __init__(self, width: tuple[int, ...] = (16, 32, 64, 128)):
            super().__init__()
            pairs = list(zip(width[:-1], width[1:], strict=True))
            self.down = nn.ModuleList([block(4, width[0]), *(block(a, b, 2) for a, b in pairs)])
            self.grow = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, 2, bias=False) for a, b in reversed(pairs))  # fmt: skip
            self.up = nn.ModuleList(block(2 * a, a) for a, _ in reversed(pairs))
            self.head = nn.Conv3d(width[0], 3, 1)

        def forward(self, x):
            kept = []
            for stage in self.down:
                x = stage(x)
                kept.append(x)
            for grow, up, skip in zip(self.grow, self.up, reversed(kept[:-1]), strict=True):
                x = up(torch.cat([grow(x), skip], 1))
            return self.head(x)

    return UNet()


def load(name: str):
    import torch

    from .models import TorchModel

    net = network()
    with resources.files("fracture.assets").joinpath(f"demo_{name}.npz").open("rb") as handle:
        packed = np.load(handle)
        net.load_state_dict({k: torch.from_numpy(packed[k].astype(np.float32)) for k in packed.files})  # fmt: skip
    return TorchModel(net, name, preprocess="zscore_nonzero", activation="sigmoid", divisor=8)


def patients(limit: int | None = None) -> list[Sample]:
    """Four brains that neither network has seen, at the 2 mm the networks work with.

    ``meta["surface"]`` is the cortex from the original 1 mm scan. Only the 3D view uses it.
    """
    with resources.files("fracture.assets").joinpath("demo.npz").open("rb") as handle:
        data = np.load(handle)
        return [
            Sample(
                name,
                data[f"{name}/image"].astype(np.float32),
                data[f"{name}/label"].astype(np.int16),
                data[f"{name}/affine"],
                CHANNELS,
                {"surface": (data[f"{name}/surface"], data[f"{name}/surface_affine"])},
            )
            for name in (str(n) for n in data["ids"][:limit])
        ]
