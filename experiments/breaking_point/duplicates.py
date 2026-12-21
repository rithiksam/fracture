"""How many patients are in the 484 Decathlon brain tumor volumes?

    python duplicates.py      # after data.py; writes duplicates.json

Compares brain outlines between all pairs of volumes, then the images of every matching pair.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from data import CACHE, REGIONS, load, same_patient_groups

HERE = Path(__file__).parent


def compare(a: str, b: str) -> dict:
    first, second = load(a), load(b)
    brain = (first.image > 0).any(0) & (second.image > 0).any(0)
    alike = [float(np.corrcoef(x[brain], y[brain])[0, 1]) for x, y in zip(first.image, second.image, strict=True)]  # fmt: skip
    masks = [(np.isin(first.target, v), np.isin(second.target, v)) for v in REGIONS.values()]
    agree = [2 * (p & q).sum() / max(1, p.sum() + q.sum()) for p, q in masks]
    return {"a": a, "b": b, "lowest_correlation": round(min(alike), 4), "label_dice": round(float(np.mean(agree)), 3)}  # fmt: skip


def main() -> None:
    names = sorted(p.stem for p in CACHE.glob("*.npz"))
    groups, overlap = same_patient_groups(names, 0.975)
    nearest = overlap.max(1)
    pairs = [(names[i], names[j]) for i, j in zip(*np.nonzero(np.triu(overlap) > 0.975), strict=True)]  # fmt: skip
    with ThreadPoolExecutor(8) as pool:
        compared = list(pool.map(lambda p: compare(*p), pairs))
    same_scan = [c for c in compared if c["lowest_correlation"] > 0.99]
    repeated = [g for g in groups if len(g) > 1]
    report = {
        "volumes": len(names),
        "distinct_brains": len(groups),
        "volumes_sharing_a_brain": sum(map(len, repeated)),
        "largest_nearest_overlap_below_cutoff": round(float(nearest[nearest < 0.975].max()), 4),
        "smallest_nearest_overlap_above_cutoff": round(float(nearest[nearest > 0.975].min()), 4),
        "pairs_that_are_the_same_scan": len(same_scan),
        "volumes_in_those_pairs": len({n for c in same_scan for n in (c["a"], c["b"])}),
        "of_those_with_different_labels": sum(c["label_dice"] < 0.999 for c in same_scan),
    }
    print(json.dumps(report, indent=1))
    (HERE / "duplicates.json").write_text(json.dumps({**report, "groups": repeated, "same_scan": same_scan}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
