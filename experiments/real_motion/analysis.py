"""Answer the five questions in README.md from the saved results.

    python analysis.py            -> results/answers.json, results/real_dice.csv

Needs ``real.py``, ``quality.py real``, ``register.py`` and ``fracture scan sim.yaml`` to
have run.
The Dice of moving scans is computed once and cached in ``results/real_dice.csv``.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import data
import numpy as np
import pandas as pd
import SimpleITK as sitk
from fastsurfer import STRUCTURES
from register import transform
from scipy.stats import binomtest, spearmanr

RESULTS = data.HERE / "results"
NAMES = list(STRUCTURES)
MARGIN = 0.05  # damage above the retest floor that counts as a failure


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else float("nan")


def _moving_dice(row: dict) -> dict:
    """Dice of each structure between a moving scan and the still scan, on the still grid."""
    subject, acquisition = row["subject"], row["acquisition"]
    still = sitk.ReadImage(str(data.WORK / "labels" / f"{subject}_standard.nii.gz"))
    moving = sitk.ReadImage(str(data.WORK / "labels" / f"{subject}_{acquisition}.nii.gz"))
    carried = sitk.Resample(
        moving, still, transform(row), sitk.sitkNearestNeighbor, 0, moving.GetPixelID()
    )
    a, b = sitk.GetArrayFromImage(still), sitk.GetArrayFromImage(carried)
    return {"subject": subject, "acquisition": acquisition, **{n: dice(np.isin(a, g), np.isin(b, g)) for n, g in STRUCTURES.items()}}  # fmt: skip


def real_dice(workers: int = 2) -> pd.DataFrame:
    cache = RESULTS / "real_dice.csv"
    done = (
        pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["subject", "acquisition"])
    )
    have = set(zip(done.subject, done.acquisition, strict=True))
    rows = [
        r for r in pd.read_csv(RESULTS / "registration.csv").to_dict("records")
        if (r["subject"], r["acquisition"]) not in have
        and (data.WORK / "labels" / f"{r['subject']}_{r['acquisition']}.nii.gz").exists()
    ]  # fmt: skip
    if rows:
        with ThreadPoolExecutor(workers) as pool:  # SimpleITK and NumPy release the GIL
            done = pd.concat(
                [done, pd.DataFrame(list(pool.map(_moving_dice, rows)))], ignore_index=True
            )
        done.to_csv(cache, index=False)
    return done


def real_table() -> pd.DataFrame:
    """One row per moving scan: damage, per-structure Dice and volume change, EFC rise, rating."""
    scans = pd.DataFrame([json.loads(line) for line in (RESULTS / "real.jsonl").open()])
    volumes = pd.DataFrame(scans.volumes_ml.tolist()).add_prefix("ml:")
    scans = pd.concat([scans.drop(columns="volumes_ml"), volumes], axis=1)
    still = scans[scans.acquisition == "standard"].set_index("subject")
    moving = scans[scans.acquisition != "standard"].copy()
    for name in NAMES:
        moving[f"volume:{name}"] = 100 * (
            moving[f"ml:{name}"] / moving.subject.map(still[f"ml:{name}"]) - 1
        )
    moving["still_certainty"] = moving.subject.map(still["certainty"])
    quality = pd.read_csv(RESULTS / "quality_real.csv")
    base = quality[quality.acquisition == "standard"].set_index("subject")["efc"]
    quality["visible"] = quality.efc - quality.subject.map(base)
    moving = moving.merge(
        quality[["subject", "acquisition", "visible"]], on=["subject", "acquisition"]
    )
    moving = moving.merge(
        real_dice().rename(columns={n: f"dice:{n}" for n in NAMES}), on=["subject", "acquisition"]
    )
    moving["damage"] = 1 - moving[[f"dice:{n}" for n in NAMES]].mean(axis=1)
    return moving


def simulated_table(path=data.HERE / "simulated" / "records.jsonl") -> pd.DataFrame:
    """One row per simulated scan, from the Fracture run, with its visible damage.

    ``path`` may also be the run's journal, to look at a run that has not finished.
    """
    quality = pd.read_csv(RESULTS / "quality_real.csv")
    still = quality[quality.acquisition == "standard"].set_index("subject")["efc"]
    rows = []
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        if "rows" not in record:
            continue  # the journal's header
        for probe in record["rows"]:
            if probe["repeat"]:
                continue
            row = {
                "subject": record["sample"],
                "severity": probe["severity"],
                "physical": probe["physical"],
            }
            row |= {f"dice:{n}": probe[f"dice:{n}"] for n in NAMES}
            row |= {f"volume:{n}": 100 * probe[f"volume_error:{n}"] for n in NAMES}
            row["certainty"] = probe["confidence"]
            row["visible"] = probe["measure:efc"] - still[record["sample"]]
            rows.append(row)
    table = pd.DataFrame(rows)
    table["damage"] = 1 - table[[f"dice:{n}" for n in NAMES]].mean(axis=1)
    return table


def visible_curve(subject: str, simulated: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Severity and visible damage of the simulated scans of one person, from zero."""
    own = simulated[simulated.subject == subject].sort_values("severity")
    return np.r_[0.0, own.severity.to_numpy()], np.r_[0.0, own.visible.to_numpy()]


def summary(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {"median": round(float(np.median(values)), 4), "q1": round(float(np.percentile(values, 25)), 4), "q3": round(float(np.percentile(values, 75)), 4), "n": int(values.size)}  # fmt: skip


def main() -> None:
    real, simulated = real_table(), simulated_table()
    floor = float(real[real.score == 1].damage.median())
    real["above"] = real.damage - floor
    real["failed"] = real.above > MARGIN
    answers: dict = {
        "people": int(real.subject.nunique()),
        "moving_scans": len(real),
        "floor": round(floor, 4),
    }

    # 1. How much does real motion change FastSurfer, and where?
    answers["q1"] = {
        str(score): {
            "scans": int((real.score == score).sum()),
            "damage": summary(real[real.score == score].damage),
            "failed": round(float(real[real.score == score].failed.mean()), 3),
            "structures": {
                n: {
                    "dice": summary(real[real.score == score][f"dice:{n}"]),
                    "volume_percent": summary(real[real.score == score][f"volume:{n}"]),
                }
                for n in NAMES
            },  # fmt: skip
        }
        for score in (1, 2, 3)
    }

    # 3. Match each real scan of a simulated person to the severity that looks as damaged.
    matched = []
    for row in real[real.subject.isin(simulated.subject.unique())].itertuples():
        levels, visible = visible_curve(row.subject, simulated)
        visible = np.maximum.accumulate(visible)  # invert a rising curve
        if row.visible > visible[-1]:
            continue  # damaged beyond anything simulated
        severity = float(np.interp(row.visible, visible, levels))
        own = simulated[simulated.subject == row.subject].sort_values("severity")
        grid = np.r_[0.0, own.severity.to_numpy()]
        expected = {"damage": float(np.interp(severity, grid, np.r_[0.0, own.damage.to_numpy()]))}
        for n in NAMES:
            expected[n] = float(
                np.interp(severity, grid, np.r_[0.0, 1 - own[f"dice:{n}"].to_numpy()])
            )
        matched.append({"subject": row.subject, "acquisition": row.acquisition, "score": row.score, "severity": severity, "real": row.above, "simulated": expected["damage"], **{f"simulated:{n}": expected[n] for n in NAMES}})  # fmt: skip
    matched = pd.DataFrame(matched).merge(real[["subject", "acquisition", *[f"dice:{n}" for n in NAMES]]], on=["subject", "acquisition"])  # fmt: skip
    matched.to_csv(RESULTS / "matched.csv", index=False)
    ratio = matched.real / matched.simulated.clip(lower=1e-3)
    answers["q3"] = {
        "scans": len(matched),
        "beyond_simulated_range": int(
            real.subject.isin(simulated.subject.unique()).sum() - len(matched)
        ),
        "real_above_floor": summary(matched.real),
        "simulated_at_same_visible_damage": summary(matched.simulated),
        "ratio_real_to_simulated": summary(ratio),
        "spearman": round(float(spearmanr(matched.real, matched.simulated).statistic), 3),
    }

    # 2. Same structures, same order?
    real_rank = {n: float((1 - matched[f"dice:{n}"]).median()) for n in NAMES}
    simulated_rank = {n: float(matched[f"simulated:{n}"].median()) for n in NAMES}
    answers["q2"] = {
        "real": {n: round(v, 4) for n, v in sorted(real_rank.items(), key=lambda kv: -kv[1])},
        "simulated": {
            n: round(v, 4) for n, v in sorted(simulated_rank.items(), key=lambda kv: -kv[1])
        },
        "spearman": round(
            float(spearmanr(list(real_rank.values()), list(simulated_rank.values())).statistic), 3
        ),
    }

    # 4. Does a person's simulated breaking point predict their real damage?
    points = {}
    for subject, own in simulated.groupby("subject"):
        own = own.sort_values("severity")
        grid, damage = np.r_[0.0, own.physical.to_numpy()], np.r_[0.0, own.damage.to_numpy()]
        above = np.flatnonzero(damage > MARGIN)
        points[subject] = float(np.interp(MARGIN, damage[above[0] - 1 : above[0] + 1], grid[above[0] - 1 : above[0] + 1])) if above.size else float("inf")  # fmt: skip
    worst = real[(real.acquisition == "headmotion2") & real.subject.isin(points)].copy()
    worst["breaking_mm"] = worst.subject.map(points)
    # Remove what visible damage explains, then ask what the breaking point adds.
    fit = np.polyfit(worst.visible, worst.above, 1)
    worst["unexplained"] = worst.above - np.polyval(fit, worst.visible)
    answers["q4"] = {
        "people": len(worst),
        "breaking_mm": summary(worst.breaking_mm.replace(np.inf, np.nan)),
        "never_broke": int(np.isinf(worst.breaking_mm).sum()),
        "spearman_breaking_point_vs_real_damage": round(
            float(spearmanr(worst.breaking_mm, worst.above).statistic), 3
        ),
        "spearman_after_visible_damage": round(
            float(spearmanr(worst.breaking_mm, worst.unexplained).statistic), 3
        ),
        "spearman_visible_vs_real_damage": round(
            float(spearmanr(worst.visible, worst.above).statistic), 3
        ),
    }

    # 5. Is FastSurfer less sure when it is wrong?
    drop = real.still_certainty - real.certainty
    answers["q5"] = {
        "certainty_drop_failed": summary(drop[real.failed]),
        "certainty_drop_passed": summary(drop[~real.failed]),
        "auc": round(float(_auc(drop[real.failed], drop[~real.failed])), 3),
    }
    answers["added_after"] = after_results(real, simulated, matched)
    answers["described"] = described(real, simulated)
    (RESULTS / "answers.json").write_text(json.dumps(answers, indent=2) + "\n")
    print(json.dumps(answers, indent=2))


def after_results(real: pd.DataFrame, simulated: pd.DataFrame, matched: pd.DataFrame) -> dict:
    """Two checks added after the answers above were read; README.md says why.

    Within one person, the rise from the "some motion" to the "more motion" scan does not
    depend on the retest floor, if the floor is the same for both scans. And a certainty that
    needs no still scan is the one a user would have, here and under simulated motion.
    """
    pairs = matched.pivot(index="subject", columns="acquisition", values=["real", "simulated"])
    pairs = pairs.dropna()
    rise_real = pairs["real"]["headmotion2"] - pairs["real"]["headmotion1"]
    rise_simulated = pairs["simulated"]["headmotion2"] - pairs["simulated"]["headmotion1"]
    smaller = int((rise_real < rise_simulated).sum())
    broke = simulated.damage > MARGIN
    return {
        "within_person": {
            "people": len(pairs),
            "real_rise": summary(rise_real),
            "simulated_rise": summary(rise_simulated),
            "real_rise_smaller": smaller,
            "sign_test_p": round(float(binomtest(smaller, len(pairs)).pvalue), 4),
        },
        "certainty_alone_auc": round(
            float(_auc(-real.certainty[real.failed], -real.certainty[~real.failed])), 3
        ),
        "simulated_certainty_alone_auc": round(
            float(_auc(-simulated.certainty[broke], -simulated.certainty[~broke])), 3
        ),
        "simulated_failed": f"{int(broke.sum())} of {len(simulated)}",
    }


def described(real: pd.DataFrame, simulated: pd.DataFrame) -> dict:
    """Plain counts that README.md quotes to describe the results, added after them."""
    levels = simulated.groupby("physical")
    one_mm = float(levels.visible.median()[np.isclose(levels.visible.median().index, 1.0)].iloc[0])
    as_visible = real[real.visible >= one_mm]
    return {
        "real_failed_by_rating": {
            str(s): f"{int(real[real.score == s].failed.sum())} of {int((real.score == s).sum())}"
            for s in (1, 2, 3)
        },
        "visible_of_real_failures": summary(real[real.failed].visible),
        "visible_by_acquisition": {a: summary(g.visible) for a, g in real.groupby("acquisition")},
        "simulated_by_mm": {
            f"{mm:.1f}": {
                "visible": round(float(g.visible.median()), 4),
                "failed": f"{int((g.damage > MARGIN).sum())} of {len(g)}",
            }
            for mm, g in levels
        },
        "real_as_visible_as_1_mm": f"{int(as_visible.failed.sum())} of {len(as_visible)} failed",
        "real_less_visible_than_1_mm": (
            f"{int(real[real.visible < one_mm].failed.sum())} of "
            f"{int((real.visible < one_mm).sum())} failed"
        ),
    }


def _auc(positive, negative) -> float:
    positive, negative = np.asarray(positive), np.asarray(negative)
    if not positive.size or not negative.size:
        return float("nan")
    wins = (positive[:, None] > negative[None, :]).mean() + 0.5 * (
        positive[:, None] == negative[None, :]
    ).mean()
    return float(wins)


if __name__ == "__main__":
    main()
