"""Three architectures with different inductive biases, at comparable size.

* ``unet``       plain convolutional encoder-decoder (MONAI DynUNet), 1.4 M parameters
* ``segresnet``  residual encoder, light decoder (Myronenko, BraTS 2018 winner), 4.7 M
* ``swinunetr``  shifted-window transformer encoder, 3.9 M
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from monai.networks.nets import DynUNet, SegResNet, SwinUNETR

from fracture.models import TorchModel

HERE = Path(__file__).parent


def build(architecture: str) -> torch.nn.Module:
    if architecture == "unet":
        return DynUNet(
            3, 4, 3, kernel_size=[3] * 4, strides=[1, 2, 2, 2], upsample_kernel_size=[2] * 3,
            filters=[16, 32, 64, 128], res_block=False,
        )  # fmt: skip
    if architecture == "segresnet":
        return SegResNet(
            spatial_dims=3, in_channels=4, out_channels=3, init_filters=16,
            blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1),
        )  # fmt: skip
    if architecture == "swinunetr":
        return SwinUNETR(
            in_channels=4, out_channels=3, feature_size=12, spatial_dims=3,
            depths=(2, 2, 2, 2), num_heads=(2, 4, 8, 16), window_size=4,
        )  # fmt: skip
    raise ValueError(f"Unknown architecture {architecture!r}")


def load(architecture: str, weights: str, name: str | None = None) -> TorchModel:
    net = build(architecture)
    net.load_state_dict(torch.load(HERE / weights, map_location="cpu", weights_only=True))
    seen = json.loads((HERE / "split.json").read_text())["train"]
    return TorchModel(
        net, name or architecture, preprocess="zscore_nonzero", activation="sigmoid",
        divisor=32 if architecture == "swinunetr" else 8, trained_on=tuple(seen),
    )  # fmt: skip
