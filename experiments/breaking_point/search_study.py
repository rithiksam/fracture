"""How much inference does the adaptive search save, and what does it miss?

    python search_study.py            # after: fracture scan -c dense.yaml

``dense.yaml`` tests every severity on a grid of 40 for a subset of scans. That grid is the
ground truth. Every search below is then replayed against the stored damages, so all of them
see exactly the same curves and the comparison costs no further inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fracture import Results
from fracture.search import AdaptiveSearch, solve

HERE = Path(__file__).parent


def bisection(damage, threshold: float, resolution: float) -> tuple[float | None, int]:
    """The textbook method: one check at full severity, then halve the interval."""
    used = 1
    if damage(1.0) <= threshold:
        return None, used
    low, high = 0.0, 1.0
    while high - low > resolution + 1e-9:
        # Stay on the dense grid.
        middle = round(round((low + high) / 2 / resolution) * resolution, 6)
        used += 1
        low, high = (low, middle) if damage(middle) > threshold else (middle, high)
    return high, used


def main() -> None:
    results = Results.load(HERE / "dense")
    threshold = results.meta["criterion"]["threshold"]
    levels = results.meta["search"]["levels"]
    step = 1 / levels
    rows = []
    for record in results.records:
        curve = {round(s, 6): d for s, d in record["outcome"]["curve"]}
        damage = lambda s, c=curve: c[round(round(s * levels) / levels, 6)]  # noqa: E731
        truth = next((s for s, d in sorted(curve.items()) if d > threshold), None)
        found = {f"grid of {levels}": (truth, levels)}
        for n in (5, 10):
            grid = [round((i + 1) / n, 6) for i in range(n)]
            found[f"grid of {n}"] = (next((s for s in grid if damage(s) > threshold), None), n)
        found["bisection"] = bisection(damage, threshold, step)
        for caution in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
            search = AdaptiveSearch(coarse=5, resolution=step, verify=0, caution=caution, budget=40)
            out = solve(search, damage, threshold)
            found[f"adaptive, caution {caution:g}"] = (out.breaking_point, out.evaluations)
        for method, (answer, used) in found.items():
            rows.append(
                {
                    "method": method,
                    "model": record["model"],
                    "artifact": record["artifact"],
                    "sample": record["sample"],
                    "truth": truth,
                    "answer": answer,
                    "used": used,
                    "recovers": bool(record["outcome"]["recoveries"]),
                }
            )
    frame = pd.DataFrame(rows)
    broke = frame["truth"].notna()
    late = frame["answer"].fillna(1 + step) - frame["truth"]
    frame["late"] = late.where(broke)
    frame["exact"] = np.where(broke, frame["late"].abs() < step / 2, frame["answer"].isna())
    frame["missed"] = broke & frame["answer"].isna()
    table = frame.groupby("method", sort=False).agg(
        inferences=("used", "mean"), exact=("exact", "mean"), mean_error=("late", "mean"),
        worst_error=("late", "max"), missed=("missed", "sum"), searches=("used", "size"),
    )  # fmt: skip
    hard = frame[frame["recovers"]].groupby("method", sort=False)["exact"].mean()
    table["exact_when_not_monotonic"] = hard
    table["saving"] = 1 - table["inferences"] / levels
    print(table.round(3).to_string())
    table.round(4).to_csv(HERE / "dense" / "search_study.csv")
    first = frame[frame["method"] == f"grid of {levels}"]
    counts = {
        "levels": levels,
        "searches": len(first),
        "broke": int(first["truth"].notna().sum()),
        "not_monotonic": int(first["recovers"].sum()),
    }
    print(counts)
    (HERE / "dense" / "search_study.json").write_text(
        json.dumps({**counts, "methods": table.round(4).to_dict("index")}, indent=1)
    )


if __name__ == "__main__":
    main()
