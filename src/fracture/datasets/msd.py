"""Medical Segmentation Decathlon access (CC-BY-SA 4.0, Antonelli et al. 2022)."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import urllib.request
from collections.abc import Callable, Sequence
from importlib import resources
from pathlib import Path

import numpy as np

from ..types import Sample

_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/{}.tar"

MSD_TASKS = {
    "Task01_BrainTumour": "240a19d752f0d9e9101544901065d872",
    "Task04_Hippocampus": "9d24dba78a72977dbd1d2e110310f31b",
}


def home() -> Path:
    return Path(os.environ.get("FRACTURE_HOME", Path.home() / ".cache" / "fracture"))


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def download_msd(
    task: str, root: Path | None = None, progress: Callable[[int, int], None] | None = None
) -> Path:
    """Download, checksum and unpack one Decathlon task. Returns its folder."""
    if task not in MSD_TASKS:
        raise ValueError(f"Unknown task {task!r}. Available: {', '.join(MSD_TASKS)}")
    root = root or home() / "datasets"
    folder = root / task
    if (folder / "dataset.json").exists():
        return folder
    archive = home() / "downloads" / f"{task}.tar"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists() or _md5(archive) != MSD_TASKS[task]:
        with urllib.request.urlopen(_URL.format(task)) as source, archive.open("wb") as sink:  # noqa: S310
            total, done = int(source.headers.get("Content-Length", 0)), 0
            while chunk := source.read(1 << 20):
                sink.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if _md5(archive) != MSD_TASKS[task]:
            archive.unlink()
            raise OSError(f"{task}: checksum mismatch after download, try again")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if not Path(m.name).name.startswith("._")]
        tar.extractall(root, members=members, filter="data")
    return folder


class MSDDataset(Sequence[Sample]):
    """The labeled cases of one Decathlon task, optionally restricted to given ids."""

    def __init__(
        self,
        task: str,
        ids: Sequence[str] | None = None,
        limit: int | None = None,
        root: str | Path | None = None,
        download: bool = True,
    ):
        folder = Path(root or home() / "datasets") / task
        if not (folder / "dataset.json").exists():
            if not download:
                raise FileNotFoundError(f"{folder} not found")
            folder = download_msd(task)
        info = json.loads((folder / "dataset.json").read_text())
        names = sorted(Path(e["image"]).name for e in info["training"])
        if ids is not None:
            wanted = set(ids)
            names = [n for n in names if n.split(".nii")[0] in wanted]
            if missing := wanted - {n.split(".nii")[0] for n in names}:
                raise KeyError(f"{task} has no case {sorted(missing)[0]!r}")
        self.folder, self.names = folder, names[:limit]
        order = sorted(info["modality"], key=int)
        self.channels = tuple(info["modality"][k] for k in order)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> Sample:
        from . import load_nifti

        name = self.names[index]
        return load_nifti(
            self.folder / "imagesTr" / name, self.folder / "labelsTr" / name, self.channels
        )


def demo_dataset(limit: int | None = None) -> list[Sample]:
    """Real hippocampus MRI crops shipped with the package, none seen by the demo models."""
    with resources.files("fracture.assets").joinpath("demo.npz").open("rb") as handle:
        data = np.load(handle)
        ids = [str(i) for i in data["ids"]][:limit]
        return [
            Sample(
                i,
                data[f"{i}/image"].astype(np.float32)[None],
                data[f"{i}/label"].astype(np.int16),
                data[f"{i}/affine"],
                ("T1w",),
            )
            for i in ids
        ]
