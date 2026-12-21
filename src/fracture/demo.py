"""The bundled experiment: two small networks and six real MRI volumes, no download."""

from __future__ import annotations

from importlib import resources
from typing import Any

#: A config like any other, so every command works on the demo's results folder.
DEMO_CONFIG: dict[str, Any] = {
    "name": "Hippocampus demo",
    "task": {
        "type": "segmentation",
        "regions": {"Anterior hippocampus": 1, "Posterior hippocampus": 2},
        "surface_tolerance_mm": 1.0,
    },
    "profile": "mri",
    "models": [
        {"id": "Plain U-Net", "loader": "fracture.demo:load", "args": {"name": "plain"}},
        {"id": "Hardened U-Net", "loader": "fracture.demo:load", "args": {"name": "hardened"}},
    ],
    "dataset": {"loader": "fracture.datasets:demo_dataset"},
    "failure": {"metric": "dice_drop", "threshold": 0.2},
    "artifacts": ["motion", "ghosting", "spike", "bias_field", "resolution", "noise", "rotation", "contrast"],
    "search": {"strategy": "adaptive"},
    "seed": 42,
    "batch_size": 8,
}  # fmt: skip


def load(name: str):
    from .models import OnnxModel

    with resources.as_file(resources.files("fracture.assets") / f"demo_{name}.onnx") as path:
        return OnnxModel(path, name, preprocess="zscore_nonzero", divisor=4)
