"""One prediction interface over PyTorch modules, ONNX files and plain functions."""

from __future__ import annotations

import hashlib
import importlib
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .types import Boxes

Array = np.ndarray


# -- normalization: part of the model, applied after the perturbation -----------------------
def zscore_nonzero(image: Array) -> Array:
    """Per-channel z-score over non-zero voxels, the BraTS convention."""
    out = np.zeros_like(image, dtype=np.float32)
    for index, channel in enumerate(image):
        mask = channel != 0
        if mask.any():
            values = channel[mask]
            out[index][mask] = (values - values.mean()) / max(float(values.std()), 1e-8)
    return out


def zscore(image: Array) -> Array:
    axes = tuple(range(1, image.ndim))
    mean, std = image.mean(axes, keepdims=True), image.std(axes, keepdims=True)
    return ((image - mean) / np.maximum(std, 1e-8)).astype(np.float32)


def imagenet(image: Array) -> Array:
    scaled = image / 255.0 if image.max() > 1.5 else image
    mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
    return ((scaled - mean) / std).astype(np.float32)


def unit(image: Array) -> Array:
    return (image / 255.0 if image.max() > 1.5 else image).astype(np.float32)


PREPROCESS: dict[str, Callable[[Array], Array]] = {
    "zscore_nonzero": zscore_nonzero,
    "zscore": zscore,
    "imagenet": imagenet,
    "unit": unit,
    "none": lambda image: image.astype(np.float32),
}


def _softmax(x: Array, axis: int = 1) -> Array:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(x: Array) -> Array:
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


_ACTIVATIONS = {"softmax": _softmax, "sigmoid": _sigmoid, "none": lambda x: x}


class ModelAdapter(ABC):
    """Anything that maps a batch of normalized images to probabilities."""

    def __init__(
        self,
        id: str,
        preprocess: str | Callable[[Array], Array] = "none",
        activation: str = "softmax",
        trained_on: tuple[str, ...] | None = None,
        divisor: int = 1,
    ):
        self.id = id
        self.preprocess_name = preprocess if isinstance(preprocess, str) else preprocess.__name__
        self.preprocess = PREPROCESS[preprocess] if isinstance(preprocess, str) else preprocess
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {', '.join(_ACTIVATIONS)}")
        self.activation = activation
        #: Inputs are padded to a multiple of this and the output cropped back.
        self.divisor = divisor
        #: Sample ids or content hashes seen in training; used to refuse leaky evaluations.
        self.trained_on = frozenset(trained_on or ())

    #: True for a model that reads where each voxel is, such as one that reslices its input
    #: as its first step. ``forward`` then also gets one voxel-to-world affine per item.
    uses_affine: bool = False

    @abstractmethod
    def forward(self, batch: Array) -> Any: ...

    def predict(self, batch: Array, affines: Sequence[Array | None] | None = None) -> list[Any]:
        """Run a normalized ``(B, C, ...)`` batch; returns one raw output per item."""
        shape = batch.shape[2:]
        extra = [(-size) % self.divisor for size in shape]
        pads = [(0, 0), (0, 0), *[(e // 2, e - e // 2) for e in extra]]
        if self.uses_affine:
            if any(extra):
                raise ValueError(f"{self.id} reads affines, so it cannot also pad its input")
            if affines is None or len(affines) != len(batch) or any(a is None for a in affines):
                raise ValueError(f"{self.id} needs the affine of every image it is given")
            raw = self.forward(batch, [np.asarray(a, dtype=np.float64) for a in affines])
        else:
            raw = self.forward(np.pad(batch, pads) if any(extra) else batch)
        if isinstance(raw, list):
            return raw
        out = _ACTIVATIONS[self.activation](np.asarray(raw, dtype=np.float32))
        if any(extra) and out.ndim == batch.ndim:
            crop = [slice(lo, lo + size) for (lo, _), size in zip(pads[2:], shape, strict=True)]
            out = out[(slice(None), slice(None), *crop)]
        return list(out)

    def fingerprint(self) -> str:
        """Digest of the weights, so a result can be tied to the exact model."""
        return "unknown"

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": type(self).__name__,
            "fingerprint": self.fingerprint(),
            "preprocess": self.preprocess_name,
            "activation": self.activation,
        }


def pick_device(device: str | None = None) -> str:
    """The device asked for, else ``$FRACTURE_DEVICE``, else the fastest one available."""
    import torch

    if device := device or os.environ.get("FRACTURE_DEVICE"):
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class TorchModel(ModelAdapter):
    def __init__(self, module, id: str = "model", device: str | None = None, **kwargs):
        super().__init__(id, **kwargs)
        self.device = pick_device(device)
        self.module = module.to(self.device).eval()

    def forward(self, batch):
        import torch

        with torch.inference_mode():
            out = self.module(torch.from_numpy(batch).to(self.device))
        if isinstance(out, (list, tuple)) and out and isinstance(out[0], dict):  # detection
            return [
                Boxes(
                    item["boxes"].float().cpu().numpy(),
                    item["labels"].cpu().numpy(),
                    item["scores"].float().cpu().numpy(),
                )
                for item in out
            ]
        if isinstance(out, dict):
            out = out["out"] if "out" in out else next(iter(out.values()))
        elif isinstance(out, (list, tuple)):
            out = out[0]
        return out.float().cpu().numpy()

    def fingerprint(self):
        digest = hashlib.blake2b(digest_size=12)
        for name, tensor in sorted(self.module.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def describe(self):
        count = sum(p.numel() for p in self.module.parameters())
        return {
            **super().describe(),
            "architecture": type(self.module).__name__,
            "parameters": count,
            "device": self.device,
        }


class OnnxModel(ModelAdapter):
    def __init__(self, path: str | Path, id: str | None = None, providers=None, **kwargs):
        import onnxruntime as ort

        self.path = Path(path)
        super().__init__(id or self.path.stem, **kwargs)
        self.session = ort.InferenceSession(
            str(self.path), providers=providers or ["CPUExecutionProvider"]
        )
        first = self.session.get_inputs()[0]
        self.input_name = first.name
        self.fixed_batch = first.shape[0] if isinstance(first.shape[0], int) else None

    def forward(self, batch):
        size = self.fixed_batch or len(batch)
        return np.concatenate(
            [
                self.session.run(None, {self.input_name: batch[i : i + size]})[0]
                for i in range(0, len(batch), size)
            ]
        )

    def fingerprint(self):
        return hashlib.blake2b(self.path.read_bytes(), digest_size=12).hexdigest()


class FunctionModel(ModelAdapter):
    """Wrap ``f(batch) -> probabilities``. Useful for remote models and tests."""

    def __init__(self, function: Callable[[Array], Any], id: str = "function", **kwargs):
        kwargs.setdefault("activation", "none")
        super().__init__(id, **kwargs)
        self.function = function

    def forward(self, batch):
        return self.function(batch)


def as_adapter(model: Any, **defaults: Any) -> ModelAdapter:
    """Wrap whatever the user has. Adapters pass through untouched."""
    if isinstance(model, ModelAdapter):
        return model
    if isinstance(model, (str, Path)):
        path = Path(model)
        if path.suffix == ".onnx":
            return OnnxModel(path, **defaults)
        if path.suffix in (".pt", ".ts", ".pth"):
            import torch

            return TorchModel(
                torch.jit.load(str(path), map_location="cpu"), id=path.stem, **defaults
            )
        raise ValueError(f"Cannot load {path.name}: expected .onnx or a TorchScript .pt/.ts file")
    try:
        import torch

        if isinstance(model, torch.nn.Module):
            return TorchModel(model, id=type(model).__name__.lower(), **defaults)
    except ImportError:  # pragma: no cover
        pass
    if callable(model):
        return FunctionModel(model, **defaults)
    raise TypeError(f"Cannot use {type(model).__name__} as a model")


def import_object(path: str) -> Any:
    """Import ``package.module:attribute``."""
    module, _, attribute = path.partition(":")
    if not attribute:
        raise ValueError(f"{path!r} should look like 'package.module:function'")
    return getattr(importlib.import_module(module), attribute)
