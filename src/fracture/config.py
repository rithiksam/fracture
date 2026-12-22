"""YAML experiment files.

    name: hippocampus
    task: {type: segmentation, regions: {Anterior: 1, Posterior: 2}}
    profile: mri
    models:
      - {id: unet, loader: "models.py:load_unet", args: {weights: unet.pt}}
      - {id: exported, onnx: model.onnx, preprocess: zscore_nonzero}
    dataset: {loader: "fracture.datasets:MSDDataset", args: {task: Task04_Hippocampus, limit: 20}}
    failure: {metric: dice_drop, threshold: 0.2}
    artifacts: [motion, ghosting, noise]        # or {motion: 10} to set the maximum
    search: {strategy: adaptive, resolution: 0.025}
    seed: 42
    workers: 2                                  # threads that damage images; fewer use less memory
    measures: {efc: "quality.py:efc"}           # functions of each damaged image, recorded too
    credit: "Scans from ..., CC-BY 4.0"        # shown under the Failure Atlas

Paths are relative to the file. A loader is ``module:function`` or ``file.py:function``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
from pathlib import Path
from typing import Any

import yaml

from .datasets import as_dataset
from .engine import Fracture
from .models import ModelAdapter, OnnxModel, TorchModel, as_adapter, import_object
from .profiles import build_profile

_KEYS = {"name", "task", "profile", "models", "dataset", "failure", "artifacts", "search", "seed", "batch_size", "workers", "measures", "min_baseline", "credit", "output"}  # fmt: skip


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path.name} is empty or not a mapping")
    if unknown := set(config) - _KEYS:
        raise ValueError(f"{path.name}: unknown setting {sorted(unknown)[0]!r}. Allowed: {', '.join(sorted(_KEYS))}")  # fmt: skip
    if missing := {"task", "models", "dataset"} - set(config):
        raise ValueError(f"{path.name}: missing {', '.join(sorted(missing))}")
    config.setdefault("name", path.stem)
    return config, path.parent.resolve()


#: The server builds labs from several threads, and a half-imported module must not be visible.
_importing = threading.RLock()


def _resolve(spec: str, root: Path) -> Any:
    target, _, attribute = spec.partition(":")
    if not target.endswith(".py"):
        return import_object(spec)
    with _importing:
        return getattr(_load_file(target, root), attribute)


def _load_file(target: str, root: Path) -> Any:
    file = (root / target).resolve()
    name = "fracture_user_" + hashlib.blake2b(str(file).encode(), digest_size=6).hexdigest()
    if name not in sys.modules:
        module_spec = importlib.util.spec_from_file_location(name, file)
        if module_spec is None or not file.exists():
            raise FileNotFoundError(f"Loader file {file} not found")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        sys.path.insert(0, str(file.parent))
        try:
            module_spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
        finally:
            sys.path.remove(str(file.parent))
    return sys.modules[name]


def _arguments(args: dict[str, Any] | None, root: Path) -> dict[str, Any]:
    """Strings that name an existing file next to the config become absolute paths."""
    out = {}
    for key, value in (args or {}).items():
        if isinstance(value, str) and ("/" in value or "." in value) and (root / value).exists():
            value = str((root / value).resolve())
        out[key] = value
    return out


def build_model(spec: dict[str, Any], root: Path, preprocess: str) -> ModelAdapter:
    spec = dict(spec)
    model_id = spec.pop("id", None)
    if "loader" in spec:
        model = _resolve(spec["loader"], root)(**_arguments(spec.get("args"), root))
        adapter = as_adapter(model, preprocess=spec.get("preprocess", preprocess))
        if model_id:
            adapter.id = model_id
        return adapter
    options = {
        "preprocess": spec.get("preprocess", preprocess),
        "activation": spec.get("activation", "softmax"),
        "divisor": spec.get("divisor", 1),
    }
    if "onnx" in spec:
        return OnnxModel(root / spec["onnx"], id=model_id, **options)
    if "torchscript" in spec:
        import torch

        path = root / spec["torchscript"]
        return TorchModel(torch.jit.load(str(path), map_location="cpu"), id=model_id or path.stem, **options)  # fmt: skip
    raise ValueError(f"Model {model_id or '?'} needs one of: loader, onnx, torchscript")


def build_lab(config: dict[str, Any], root: str | Path | None) -> tuple[Fracture, Any]:
    root = Path(root or ".").resolve()
    profile = build_profile(config.get("profile", "image"), config.get("artifacts"))
    models = [build_model(m, root, profile.preprocess) for m in config["models"]]
    spec = config["dataset"]
    if "loader" in spec:
        dataset = _resolve(spec["loader"], root)(**_arguments(spec.get("args"), root))
    elif "images" in spec:
        from .datasets import NiftiDataset

        labels = root / spec["labels"] if spec.get("labels") else None
        dataset = NiftiDataset(root / spec["images"], labels, spec.get("channels", ()))
    else:
        raise ValueError("dataset needs either 'loader' or 'images'")
    lab = Fracture(
        models,
        config["task"],
        profile,
        batch_size=config.get("batch_size", 4),
        workers=config.get("workers"),
        measures={
            name: _resolve(target, root) for name, target in (config.get("measures") or {}).items()
        },  # fmt: skip
    )
    return lab, as_dataset(dataset)


def run_config(path: str | Path, output: str | Path | None = None, **overrides: Any):
    """Run an experiment file and return its results (not yet exported)."""
    config, root = load_config(path)
    lab, dataset = build_lab(config, root)
    failure = config.get("failure") or {}
    results = lab.scan(
        dataset,
        failure_threshold=failure.get("threshold", 0.2),
        metric=failure.get("metric"),
        seed=config.get("seed", 42),
        search=config.get("search", "adaptive"),
        min_baseline=config.get("min_baseline", 0.5),
        name=config["name"],
        config=config,
        journal=Path(output) / "journal.jsonl" if output else None,
        **overrides,
    )
    results.meta["config_root"] = str(root)
    return results
