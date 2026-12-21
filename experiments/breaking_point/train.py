"""Train one architecture. All three use the same data, order, loss, schedule and crops.

python train.py unet
python train.py unet --recipe recipe.yaml --name unet_hardened
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from data import REGIONS, Split
from models import build

from fracture.harden import Recipe
from fracture.models import pick_device, zscore_nonzero

HERE = Path(__file__).parent
CROP = (64, 96, 64)


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = logits.sigmoid()
    axes = (0, 2, 3, 4)  # batch Dice: stable when a crop has no enhancing tumor
    overlap = (2 * (p * target).sum(axes) + 1) / (p.sum(axes) + target.sum(axes) + 1)
    return 1 - overlap.mean() + torch.nn.functional.binary_cross_entropy_with_logits(logits, target)


def example(dataset: Split, index: int, seed: int, recipe: Recipe | None):
    rng = np.random.default_rng(seed)
    sample = dataset[index]
    if recipe:
        sample = recipe(sample, rng)
    image = zscore_nonzero(sample.image)
    target = np.stack([np.isin(sample.target, v) for v in REGIONS.values()]).astype(np.float32)
    window = [slice(None)]
    for size, crop in zip(sample.shape, CROP, strict=True):
        start = int(rng.integers(0, size - crop + 1))
        window.append(slice(start, start + crop))
    image, target = image[tuple(window)], target[tuple(window)]
    if rng.random() < 0.5:  # left-right mirror: brains are near symmetric
        image, target = image[:, ::-1], target[:, ::-1]
    gain = rng.uniform(0.9, 1.1, (4, 1, 1, 1)).astype(np.float32)
    return image * gain, np.ascontiguousarray(target)


@torch.inference_mode()
def validate(net, dataset, device, divisor) -> list[float]:
    net.eval()
    scores = []
    for index in range(len(dataset)):
        sample = dataset[index]
        x = torch.from_numpy(zscore_nonzero(sample.image))[None].to(device)
        extra = [(-s) % divisor for s in x.shape[2:]]
        x = torch.nn.functional.pad(x, (0, extra[2], 0, extra[1], 0, extra[0]))
        out = net(x)[0, :, : sample.shape[0], : sample.shape[1], : sample.shape[2]] > 0
        out = out.cpu().numpy()
        truth = np.stack([np.isin(sample.target, v) for v in REGIONS.values()])
        both = [(2 * (a & b).sum() / (a.sum() + b.sum())) if b.any() else np.nan for a, b in zip(out, truth, strict=True)]  # fmt: skip
        scores.append(both)
    net.train()
    return np.nanmean(np.array(scores), axis=0).round(4).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("architecture")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--recipe")
    parser.add_argument("--name")
    args = parser.parse_args()
    name = args.name or args.architecture
    recipe = Recipe.load(HERE / args.recipe) if args.recipe else None

    torch.manual_seed(0)
    device = pick_device()
    net = build(args.architecture).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    peak = 8e-4 if args.architecture == "swinunetr" else 2e-3
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, peak, total_steps=args.steps, pct_start=0.1)  # fmt: skip
    train, search = Split("train"), Split("search")

    rng = np.random.default_rng(0)
    order: deque[int] = deque()
    while len(order) < args.steps * args.batch:
        order.extend(rng.permutation(len(train)).tolist())
    seeds = rng.integers(2**31, size=args.steps * args.batch)
    started, losses, history = time.time(), [], []
    with ThreadPoolExecutor(6) as pool:
        ahead: deque = deque()
        cursor = 0
        for step in range(args.steps):
            while len(ahead) < 4 * args.batch and cursor < args.steps * args.batch:
                ahead.append(pool.submit(example, train, order[cursor], int(seeds[cursor]), recipe))
                cursor += 1
            items = [ahead.popleft().result() for _ in range(args.batch)]
            x = torch.from_numpy(np.stack([np.ascontiguousarray(i) for i, _ in items])).to(device)
            y = torch.from_numpy(np.stack([t for _, t in items])).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x.float()), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
            if (step + 1) % 200 == 0:
                mean = torch.stack(losses[-200:]).mean().item()
                print(f"{name} step {step + 1} loss {mean:.3f} {(time.time() - started) / 60:.1f} min", flush=True)  # fmt: skip
                if not np.isfinite(mean):
                    raise SystemExit("Loss is not finite")
            if (step + 1) % 800 == 0 or step + 1 == args.steps:
                divisor = 32 if args.architecture == "swinunetr" else 8
                dice = validate(net, search, device, divisor)
                history.append({"step": step + 1, **dict(zip(REGIONS, dice, strict=True))})
                print(f"{name} step {step + 1} dice on search set {history[-1]}", flush=True)
    weights = HERE / "weights"
    weights.mkdir(exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, weights / f"{name}.pt")
    record = {"architecture": args.architecture, "steps": args.steps, "batch": args.batch,
              "recipe": args.recipe, "minutes": round((time.time() - started) / 60, 1),
              "history": history}  # fmt: skip
    (weights / f"{name}.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
