"""Train the two hippocampus models shipped with `fracture demo`, then package them.

    python experiments/hippocampus/build.py

1. Split the 260 labeled hippocampus volumes by patient. Each patient has a left and a right one,
   numbered one after the other (see pairs.py). The 90 patients with both sides labeled train the
   networks (180 volumes). The 80 with one labeled side are split into 30 for the weakness search
   and 50 held out, so every evaluated volume is a different patient that training never saw.
2. Train a plain U-Net.
3. Scan it on the 30 search volumes and turn its failures into an augmentation recipe.
4. Train the same network, same schedule, same initial weights, with that recipe.
5. Export both to ONNX and save six held-out volumes as the demo dataset.

Then measure both on the 50 held-out patients:

    fracture scan -c experiments/hippocampus/heldout.yaml
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from nets import SmallUNet

import fracture
from fracture.datasets import MSDDataset
from fracture.harden import Recipe
from fracture.models import OnnxModel, TorchModel, pick_device, zscore_nonzero
from fracture.profiles import MRIProfile
from fracture.types import Sample

HERE = Path(__file__).parent
#: The networks and volumes this builds. They shipped with `fracture demo` up to version 0.1.
ASSETS = Path(__file__).parent / "assets"
TASK = fracture.SegmentationTask({"Anterior": 1, "Posterior": 2}, surface_tolerance_mm=1.0)
SHAPE = (40, 56, 40)
# Single-sequence scans, so the two multi-sequence artifacts do not apply.
ARTIFACTS = ["motion", "ghosting", "spike", "bias_field", "resolution", "noise", "rotation", "contrast"]  # fmt: skip


def fit(sample: Sample) -> Sample:
    """Center-crop or pad to one shape, keeping the affine in step."""
    image, target, affine = sample.image, sample.target, sample.affine.copy()
    for axis, size in enumerate(SHAPE):
        gap = size - image.shape[axis + 1]
        low = gap // 2
        if gap >= 0:
            pad = [(0, 0)] * 4
            pad[axis + 1] = (low, gap - low)
            image, target = np.pad(image, pad, mode="edge"), np.pad(target, pad[1:])
        else:
            index = [slice(None)] * 4
            index[axis + 1] = slice(-low, -low + size)
            image, target = image[tuple(index)], target[tuple(index[1:])]
        affine[:3, 3] -= affine[:3, axis] * low
    return Sample(sample.id, image, target, affine, ("T1w",))


class HeldOut:
    """One volume from each of 50 patients that nothing else has used. For heldout.yaml."""

    def __init__(self):
        self.names = json.loads((HERE / "split.json").read_text())["heldout"]
        self.source = MSDDataset("Task04_Hippocampus")
        self.index = {name.split(".nii")[0]: i for i, name in enumerate(self.source.names)}

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.source[self.index[self.names[i]]]


def patient(name: str) -> int:
    """hippocampus_001 and _002 are the two sides of one patient, _003 and _004 of the next."""
    return (int(name.split("_")[1].split(".")[0]) + 1) // 2


def split_by_patient(names: list[str]) -> dict[str, list[int]]:
    sides = Counter(patient(n) for n in names)
    both = [i for i, n in enumerate(names) if sides[patient(n)] == 2]
    single = [i for i, n in enumerate(names) if sides[patient(n)] == 1]
    single = np.random.default_rng(2024).permutation(single).tolist()
    return {"train": both, "search": single[:30], "heldout": single[30:]}


def packaged(name):
    """A model that ships with the package, told which volumes it was trained on."""
    seen = json.loads((HERE / "split.json").read_text())["train"]
    return OnnxModel(
        ASSETS / f"demo_{name}.onnx", name, preprocess="zscore_nonzero", divisor=4, trained_on=seen
    )


def loss_fn(logits, target):
    onehot = torch.nn.functional.one_hot(target, 3).movedim(-1, 1).float()
    p = logits.softmax(1)
    axes = (2, 3, 4)
    dice = (2 * (p * onehot).sum(axes) + 1) / (p.sum(axes) + onehot.sum(axes) + 1)
    return torch.nn.functional.cross_entropy(logits, target) + 1 - dice[:, 1:].mean()


def train(samples, steps, recipe=None, seed=0, batch=8):
    torch.manual_seed(seed)
    device = pick_device()
    net = SmallUNet().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=steps)
    rng = np.random.default_rng(seed)

    def load(job):
        index, job_seed = job
        own = np.random.default_rng(job_seed)
        sample = samples[index]
        if recipe:
            sample = recipe(sample, own)
        image, target = zscore_nonzero(sample.image), sample.target
        shift = tuple(own.integers(-3, 4, 3))
        return np.roll(image, shift, (1, 2, 3)), np.roll(target, shift, (0, 1, 2))

    with ThreadPoolExecutor(8) as pool:
        for step in range(steps):
            jobs = [
                (int(rng.integers(len(samples))), int(rng.integers(2**31))) for _ in range(batch)
            ]
            items = list(pool.map(load, jobs))
            x = torch.from_numpy(np.stack([i for i, _ in items])).to(device)
            y = torch.from_numpy(np.stack([t for _, t in items]).astype(np.int64)).to(device)
            optimizer.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            optimizer.step()
            schedule.step()
            if step % 200 == 0 or step == steps - 1:
                print(f"  step {step:5d}  loss {loss.item():.3f}", flush=True)
    return net.cpu().eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()

    data = MSDDataset("Task04_Hippocampus")
    with ThreadPoolExecutor(8) as pool:
        everything = [fit(s) for s in pool.map(data.__getitem__, range(len(data)))]
    split = split_by_patient([s.id for s in everything])
    part = {k: [everything[i] for i in v] for k, v in split.items()}
    ids = {k: sorted(s.id for s in v) for k, v in part.items()}
    (HERE / "split.json").write_text(json.dumps(ids, indent=1))
    seen = tuple(ids["train"])
    profile = MRIProfile(ARTIFACTS)

    print("Training the plain model", flush=True)
    plain = train(part["train"], args.steps)
    lab = fracture.Fracture(TorchModel(plain, "plain", trained_on=seen, preprocess="zscore_nonzero"), TASK, profile, batch_size=16)  # fmt: skip
    found = lab.scan(part["search"], failure_threshold=0.2, name="hippocampus-search")
    print(found.summary().round(3).to_string(), flush=True)
    recipe = Recipe.from_results(found, "plain")
    recipe.save(HERE / "recipe.yaml")

    print("Training the hardened model", flush=True)
    hardened = train(part["train"], args.steps, recipe)

    # Trained on one padded shape, shipped for any: the network is fully convolutional.
    axes = {0: "batch", 2: "x", 3: "y", 4: "z"}
    for name, net in (("plain", plain), ("hardened", hardened)):
        path = ASSETS / f"demo_{name}.onnx"
        torch.onnx.export(
            net.cpu(), (torch.zeros(1, 1, *SHAPE),), str(path), input_names=["image"],
            output_names=["logits"], dynamic_axes={"image": axes, "logits": axes},
            opset_version=17, dynamo=False,
        )  # fmt: skip
        print(path.name, f"{path.stat().st_size / 1e6:.2f} MB")

    wanted = [s.id for s in part["heldout"][:6]]
    chosen = [s for s in data if s.id in wanted]
    arrays = {"ids": np.array([s.id for s in chosen])}
    for s in chosen:
        arrays[f"{s.id}/image"] = s.image[0].astype(np.float32)
        arrays[f"{s.id}/label"] = s.target.astype(np.uint8)
        arrays[f"{s.id}/affine"] = s.affine
    np.savez_compressed(ASSETS / "demo.npz", **arrays)
    (ASSETS / "README.md").write_text(
        "`demo.npz` holds six hippocampus volumes from Task04 of the Medical Segmentation\n"
        "Decathlon (Antonelli et al., Nature Communications 2022), redistributed unchanged under the\n"
        "same license, CC-BY-SA 4.0. The two ONNX models were trained on\n"
        "other patients of that task by `build.py`.\n"
    )


if __name__ == "__main__":
    main()
