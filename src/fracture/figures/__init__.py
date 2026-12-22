"""Publication figures, drawn only from experiment results and replayed inference."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .. import stats
from ..findings import breaking_rule, noun, reach
from ..spatial import error_map, worst_region
from ..tasks import SegmentationTask
from . import slices, style
from .style import (
    BREAK,
    FRAGILITY,
    HOLDS,
    INK,
    INVENTED,
    LOST,
    MUTED,
    PAPER,
    RULE,
    heading,
    look,
    verdict,
)

if TYPE_CHECKING:  # pragma: no cover
    from ..results import Results

__all__ = [
    "compound_matrix", "counterfactual", "degradation", "export_figures", "failure_anatomy", "fracture_3d", "model_comparison",
    "robustness_fingerprint", "search_trace", "showcase", "silent_failures",
]  # fmt: skip


def _save(figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def fractured_axis(ax, breaking_point: float | None, start: float = 0.0, end: float = 1.0) -> None:
    """Draw the severity axis, snapped and displaced at the breaking point."""
    ax.spines["bottom"].set_visible(False)
    transform = ax.get_xaxis_transform()
    if breaking_point is None:
        ax.plot([start, end], [0, 0], color=HOLDS, lw=1.4, transform=transform, clip_on=False)
        return
    slip, lean = 0.035, 0.008
    b = breaking_point
    ax.plot([start, b - lean], [0, 0], color=HOLDS, lw=1.4, transform=transform, clip_on=False)
    ax.plot([b - lean, b - lean / 4], [0, -slip * 0.8], color=HOLDS, lw=1.4, transform=transform, clip_on=False)  # fmt: skip
    ax.plot([b + lean / 4, b + lean, end], [slip * 0.3, -slip, -slip], color=BREAK, lw=1.4, transform=transform, clip_on=False)  # fmt: skip


def _averaged(results: Results, case: dict[str, Any]) -> str:
    """Says so when the failure metric is a mean over regions and the panels show only one."""
    count = len(results.meta["regions"])
    return f" over {count} regions" if count > 1 and ":" not in case["criterion"]["metric"] else ""


def _outer_ticks(ax) -> None:
    """Keep the first and last x labels inside the panel so that neighbors cannot collide."""
    labels = ax.get_xticklabels()
    if labels:
        labels[0].set_ha("left")
        labels[-1].set_ha("right")


def _titles(results: Results) -> dict[str, str]:
    return {a["name"]: a["title"] for a in results.meta["artifacts"]}


# -- model-level figures -------------------------------------------------------------------
def robustness_fingerprint(results: Results, path: str | Path) -> Path:
    """Share of cases still intact, by artifact and severity, one block per model."""
    models = [m["id"] for m in results.meta["models"]]
    titles = _titles(results)
    edges = np.linspace(0, 1, 21)
    levels = edges[1:]
    summary = results.summary()
    order = (
        summary.groupby("artifact")["tolerance"].mean().sort_values().index.tolist()
    )  # most damaging artifact first
    with look():
        height = 1.55 + 0.3 * len(order)
        figure, axes = plt.subplots(
            1, len(models), figsize=(1.6 + 3.1 * len(models), height), sharey=True, squeeze=False
        )
        figure.subplots_adjust(
            left=1.45 / figure.get_figwidth(), right=0.985, wspace=0.07,
            top=1 - 1.12 / height, bottom=0.42 / height,
        )  # fmt: skip
        for ax, model in zip(axes[0], models, strict=True):
            rows = np.full((len(order), len(levels)), np.nan)
            for i, artifact in enumerate(order):
                part = results.searches(model, artifact)
                if len(part):
                    rows[i] = stats.fragility(part["breaking_point"], levels)["intact"]
                    median = np.median(part["breaking_point"].fillna(np.inf))
                    if np.isfinite(median):
                        ax.plot([median] * 2, [i - 0.5, i + 0.5], color=INK, lw=2, solid_capstyle="butt")  # fmt: skip
            mesh = ax.pcolormesh(edges, np.arange(len(order) + 1) - 0.5, rows, cmap=FRAGILITY, vmin=0, vmax=1, edgecolors=PAPER, linewidth=1.2)  # fmt: skip
            mesh.set_rasterized(False)
            ax.set_title(model, pad=6)
            ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
            ax.set_xlim(0, 1)
            _outer_ticks(ax)
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0][0].set_ylim(len(order) - 0.5, -0.5)
        axes[0][0].set_yticks(range(len(order)), [titles[a] for a in order], color=INK)
        figure.text(1.45 / figure.get_figwidth(), 0.1 / height, "Severity", color=MUTED)
        heading(
            figure, "Robustness fingerprint",
            "Share of cases still intact as severity rises. The white tick is where half have broken.",
            x=0.25 / figure.get_figwidth(),
        )  # fmt: skip
        bar = figure.add_axes([0.985 - 1.5 / figure.get_figwidth(), 1 - 0.42 / height, 1.5 / figure.get_figwidth(), 0.09 / height])  # fmt: skip
        colors = figure.colorbar(mesh, cax=bar, orientation="horizontal", ticks=[0, 1])
        colors.ax.set_xticklabels(["none intact", "all"], fontsize=8)
        colors.outline.set_visible(False)
        return _save(figure, path)


def model_comparison(results: Results, path: str | Path) -> Path:
    """Fragility curves: one small panel per artifact, one line per model."""
    colors = style.model_colors(results)
    titles = _titles(results)
    names = [a["name"] for a in results.meta["artifacts"] if (results.breakpoints["artifact"] == a["name"]).any()]  # fmt: skip
    columns = min(4, len(names))
    rows = int(np.ceil(len(names) / columns))
    with look():
        height = 1.25 + 2.05 * rows
        figure, axes = plt.subplots(rows, columns, figsize=(10.6, height), sharex=True, sharey=True, squeeze=False)  # fmt: skip
        figure.subplots_adjust(left=0.065, right=0.985, top=1 - 1.35 / height, bottom=0.5 / height, hspace=0.42, wspace=0.12)  # fmt: skip
        for ax, artifact in zip(axes.flat, names, strict=False):
            spec = results.artifact(artifact)
            for model, color in colors.items():
                part = results.searches(model, artifact)
                if not len(part):
                    continue
                curve = stats.fragility(part["breaking_point"])
                ax.fill_between(curve["severity"], curve["low"], curve["high"], color=color, alpha=0.2, lw=0, step="post")  # fmt: skip
                ax.plot(curve["severity"], curve["intact"], color=color, drawstyle="steps-post")
            ax.axhline(0.5, color=RULE, lw=0.8, zorder=0)
            ax.set_title(titles[artifact], pad=17)
            ax.text(0, 1.05, reach(spec), transform=ax.transAxes, fontsize=8, color=MUTED)  # fmt: skip
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
            ax.set_yticks([0, 0.5, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        for position, ax in enumerate(axes.flat):
            if position >= len(names):
                ax.set_visible(False)
            elif position + columns >= len(names):
                ax.tick_params(labelbottom=True)
            _outer_ticks(ax)
        figure.text(0.065, 0.12 / height, "Severity", color=MUTED)
        heading(
            figure, "Cases still intact as severity rises",
            f"{breaking_rule(results.meta['criterion'])} Bands are 95% intervals.",
            x=0.02,
        )  # fmt: skip
        handles = [Line2D([], [], color=c, lw=2.4) for c in colors.values()]
        figure.legend(handles, list(colors), loc="upper right", ncol=len(colors), bbox_to_anchor=(0.99, 1 - 0.18 / height), fontsize=10)  # fmt: skip
        return _save(figure, path)


def _scale(results: Results, spec: dict, ticks: list[float] | None = None) -> tuple[list[float], list[str], str]:  # fmt: skip
    """Severity ticks labeled in the artifact's own unit, so "breaks at 24%" reads against them.

    Severity is the physical value over the maximum for every artifact, so when the maximum
    splits into a few round steps (12 mm into steps of 3), the ticks sit on those. Otherwise they
    sit at quarters. Falls back to severity when the artifact is not registered here, or when its
    own labels are too long to sit side by side.
    """
    from ..perturb import build

    maximum = float(spec["maximum"])
    chosen = ticks
    ticks = ticks or [0, 0.25, 0.5, 0.75, 1]
    for parts in () if chosen else (4, 5, 3, 6):
        step = maximum / parts
        if step > 0 and round(step / 10 ** np.floor(np.log10(step)), 6) in {1, 1.5, 2, 2.5, 3, 5}:
            ticks = [i / parts for i in range(parts + 1)]
            break
    try:
        kind = build(results.meta.get("modality") or "image", {spec["name"]: {"maximum": maximum}})[spec["name"]]  # fmt: skip
        labels = [kind.describe(t) for t in ticks]
    except (KeyError, TypeError, ValueError):
        labels = []
    if labels and max(len(label) for label in labels) <= 10:
        quantity = spec["quantity"]
        if quantity[1:2] != "-":  # "k-space" stays lowercase
            quantity = quantity[:1].upper() + quantity[1:]
        return ticks, labels, quantity
    title = spec["title"]
    name = title if title[:2].isupper() else title[:1].lower() + title[1:]  # keep "JPEG"
    return ticks, [f"{t:.0%}" for t in ticks], f"Severity of {name}"


def silent_failures(results: Results, path: str | Path) -> Path:
    """Confidence against damage: failures the model itself gives no sign of."""
    colors = style.model_colors(results)
    frame = results.evaluations.query("repeat == 0").dropna(subset=["confidence"])
    table = results.silent().groupby("model")[["failures", "silent"]].sum()
    threshold = results.meta["criterion"]["threshold"]
    with look():
        figure, axes = plt.subplots(1, len(colors), figsize=(1.0 + 3.2 * len(colors), 4.0), sharex=True, sharey=True, squeeze=False)  # fmt: skip
        figure.subplots_adjust(left=0.75 / figure.get_figwidth(), right=0.985, top=0.71, bottom=0.14, wspace=0.08)  # fmt: skip
        # Every point is shown: a trimmed axis would hide exactly the odd cases worth a look.
        low, high = float(frame["confidence"].min()), float(frame["confidence"].max())
        low -= 0.03 * max(high - low, 1e-3)
        left = min(-0.1, float(frame["damage"].min()) - 0.03)
        right = max(1.0, float(frame["damage"].max()) + 0.03)
        # A yes-or-no damage such as a wrong label: spread each column so its density shows.
        binary = bool(frame["damage"].isin([0.0, 1.0]).all())
        spread = np.random.default_rng(0).uniform(-0.12, 0.12, len(frame)) if binary else 0.0
        frame = frame.assign(x=frame["damage"] + spread)
        if binary:
            left, right = -0.4, 1.4
        for ax, (model, color) in zip(axes[0], colors.items(), strict=True):
            part = frame[frame["model"] == model]
            clean = results.baselines[
                results.baselines["usable"] & (results.baselines["model"] == model)
            ]["confidence"]
            floor = clean.quantile(0.05)
            ax.axhspan(floor, 1.0, xmin=0, color=INK, alpha=0.06, lw=0)
            ax.scatter(part["x"], part["confidence"], s=7, color=color, alpha=0.45, lw=0, rasterized=True)  # fmt: skip
            ax.axvline(threshold, color=MUTED, lw=1.2, ls=(0, (6, 4)))
            ax.axhline(floor, color=MUTED, lw=1.2, ls=(0, (6, 4)))
            if model in table.index:
                share = table.loc[model, "silent"] / max(table.loc[model, "failures"], 1)
                ax.set_title(f"{model}: {share:.0%} of failures are silent", pad=8)
            ax.set_xlim(left, right)
            ax.set_ylim(low, max(1.002, high))
            if binary:
                ax.set_xticks([0, 1], ["No", "Yes"])
        axes[0][0].set_ylabel("Confidence")
        axes[0][0].set_xlabel(results.meta["criterion"]["title"], loc="left")
        heading(
            figure, "Failures the model does not notice",
            "Right of the dashed limit and inside the shaded zone, confidence looks normal and the prediction is wrong.",
            x=0.25 / figure.get_figwidth(),
        )  # fmt: skip
        return _save(figure, path)


def search_trace(results: Results, case_id: str, path: str | Path) -> Path:
    """Where the adaptive search spent its inferences on one case."""
    case = results.case(case_id)
    spec = results.artifact(case["artifact"])
    severities, damages = np.array(case["curve"]).T
    threshold = case["criterion"]["threshold"]
    with look():
        figure, ax = plt.subplots(figsize=(7.2, 3.9))
        figure.subplots_adjust(left=0.09, right=0.97, top=0.75, bottom=0.16)
        ax.plot(severities, damages, color=MUTED, lw=1.6, zorder=2)
        failed = damages > threshold
        ax.scatter(severities[~failed], damages[~failed], s=44, color=HOLDS, edgecolor=PAPER, lw=1.6, zorder=3, clip_on=False)  # fmt: skip
        ax.scatter(severities[failed], damages[failed], s=44, color=BREAK, edgecolor=PAPER, lw=1.6, zorder=3, clip_on=False)  # fmt: skip
        ax.axhline(threshold, color=MUTED, lw=1.3, ls=(0, (6, 4)), zorder=1)
        ax.text(1, threshold, f"failure limit {threshold:g}", ha="right", va="bottom", color=MUTED, fontsize=8.5)  # fmt: skip
        ax.set_xlim(0, 1)
        ax.set_ylim(min(0, damages.min() * 1.1), max(damages.max() * 1.12, threshold * 1.3))
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", color=RULE, lw=0.6)
        ax.set_axisbelow(True)
        ticks, labels, axis_title = _scale(results, spec)
        ax.set_xticks(ticks, labels)
        ax.get_xticklabels()[-1].set_horizontalalignment("right")  # stay inside the figure
        ax.tick_params(axis="x", pad=8)
        fractured_axis(ax, case["severity"])
        ax.annotate(
            f"breaks at {case['physical']}", (case["severity"], case["damage"]),
            xytext=(10, -14), textcoords="offset points", fontweight="bold",
        )  # fmt: skip
        ax.set_xlabel(axis_title, loc="left")
        heading(
            figure, f"{case['model']} on {case['sample']}",
            f"{case['criterion']['title']}. {len(severities) - 1} inferences found the breaking point to within "
            f"{case['severity'] - case['outcome']['intact_until']:.1%} of the range.",
            x=0.035,
        )  # fmt: skip
        return _save(figure, path)


# -- case-level figures --------------------------------------------------------------------
def showcase(results: Results, prefer: str | None = None) -> str | None:
    """A representative case to draw: clean start, clear failure, modest severity, confirmed."""
    best, best_score = None, -np.inf
    for case in results.failures:
        base = case["baseline_metrics"].get("dice", 1.0)
        persistence = case["outcome"]["persistence"] or 0.0
        score = 2 * base + case["damage"] - case["severity"] + persistence
        if case["artifact_title"] in ("Head rotation", "Rotation"):
            score -= 1  # the anatomy moves, which makes before and after hard to compare
        if prefer and case["artifact"] == prefer:
            score += 2
        if score > best_score:
            best, best_score = case["id"], score
    return best


def _segmentation_views(results: Results, replayed: dict[str, Any], params) -> dict[str, Any]:
    lab, _ = results.lab()
    if not isinstance(lab.task, SegmentationTask):
        raise ValueError("This figure needs a segmentation task")
    sample, perturbation = replayed["sample"], replayed["perturbation"]
    region = worst_region(replayed["values"], replayed["baseline"].scores, lab.task.regions)
    index = list(lab.task.regions).index(region)
    before = replayed["baseline"].prediction.value[index]
    reference = replayed["baseline"].reference[index]
    if perturbation.spatial:
        before, reference = perturbation.warp(np.stack([before, reference]), params, sample)
    after = replayed["prediction"].value[index]
    return {
        "region": region,
        "before": before,
        "reference": reference,
        "after": after,
        "codes": error_map(before, after, reference),
    }


def _slices_for(sample, views, image, params):
    """Pick the slice and extract the panels for a volume or an image."""
    channel = slices.display_channel(sample, params)
    clean, broken = sample.image[channel], image[channel]
    if not sample.is_volume:
        return {"clean": clean, "broken": broken, **{k: views[k] for k in ("before", "after", "reference", "codes")}}  # fmt: skip
    changed = np.isin(views["codes"], (2, 3))
    index = slices.busiest_slice(changed if changed.any() else views["reference"])
    cut = lambda v: slices.plane(v, 2, index)  # noqa: E731
    panels = {"clean": cut(clean), "broken": cut(broken)}
    panels |= {k: cut(views[k]) for k in ("before", "after", "reference", "codes")}
    signal = panels["clean"] != 0
    if signal.mean() < 0.8:
        box = slices.crop_box(signal)
        panels = {k: v[box] for k, v in panels.items()}
    return panels


def failure_anatomy(results: Results, case_id: str, path: str | Path) -> Path:
    """Input, perturbed input, both predictions and what changed."""
    case = results.case(case_id)
    replayed = results.replay(case_id)
    views = _segmentation_views(results, replayed, case["parameters"])
    panels = _slices_for(replayed["sample"], views, replayed["image"], case["parameters"])
    size = 560
    limits = slices.window(panels["clean"])
    clean = slices.gray(panels["clean"], limits, size)
    broken = slices.gray(panels["broken"], limits, size)
    truth = lambda p: slices.outline(p, panels["reference"], style.TRUTH, 3)  # noqa: E731
    guess = lambda p, m, broken: slices.outline(p, m, verdict(broken), 3)  # noqa: E731
    pictures = [
        (f"Original {noun(results.meta)}", "", clean),
        (case["artifact_title"], case["physical"], broken),
        ("Prediction before", f"Dice {case['baseline_metrics'].get('dice:' + views['region'], float('nan')):.2f}", guess(truth(clean), panels["before"], False)),
        ("Prediction after", f"Dice {case['metrics'].get('dice:' + views['region'], float('nan')):.2f}", guess(truth(broken), panels["after"], True)),
        ("What changed", (case["diagnosis"] or {}).get("mode", ""), slices.paint_errors(broken * 0.8, panels["codes"])),
    ]  # fmt: skip
    with look():
        ratio = clean.shape[0] / clean.shape[1]
        width = 13.2
        cell = (width - 0.5 - 4 * 0.1) / 5
        height = cell * ratio + 1.72
        figure = plt.figure(figsize=(width, height))
        for i, (title, note, picture) in enumerate(pictures):
            left = (0.25 + i * (cell + 0.1)) / width
            ax = figure.add_axes([left, 0.5 / height, cell / width, cell * ratio / height])
            ax.imshow(np.clip(picture, 0, 1), interpolation="lanczos")
            ax.set_axis_off()
            top = (0.5 + cell * ratio + 0.12) / height
            figure.text(left, top, title, fontweight="bold", fontsize=10.5)
            if note:
                figure.text(left + cell / width, top, note, color=MUTED, ha="right", fontsize=9.5)
        heading(
            figure, f"{case['model']}, broken by {case['artifact_title'].lower()} at {case['physical']}",
            f"{views['region']} on {case['sample']}. {case['criterion']['title']}{_averaged(results, case)}: {case['damage']:.3f}, limit {case['criterion']['threshold']:g}.",
            x=0.25 / width,
        )  # fmt: skip
        handles = [
            *(Line2D([], [], color=c, lw=2.4) for c in (style.TRUTH, HOLDS, BREAK)),
            Patch(color=style.CORRECT), Patch(color=LOST), Patch(color=INVENTED), Patch(color=style.ALWAYS_WRONG),
        ]  # fmt: skip
        against = "Annotation" if results.meta["labeled"] else "Baseline prediction"
        figure.legend(
            handles, [against, "Prediction that holds", "Prediction that breaks", "Still correct", "Lost", "Invented", "Wrong before too"],
            loc="lower left", ncol=7, bbox_to_anchor=(0.2 / width, 0.02 / height), fontsize=9.5, handlelength=1.3, columnspacing=1.8,
        )  # fmt: skip
        return _save(figure, path)


def _glass_head(sample):
    """The outline of the head as a glass surface, or None when the image has no background."""
    from scipy import ndimage

    from .render3d import Surface

    signal = np.any(sample.image != 0, axis=0)
    if signal.mean() >= 0.8:
        return None
    head = ndimage.binary_fill_holes(ndimage.binary_closing(signal, iterations=2))
    return Surface(head, "#B4B7BF", opacity=0.34, smoothing=1.1)


def fracture_3d(results: Results, case_id: str, path: str | Path, strongest: bool = False) -> Path:
    """The structure before and after, inside the head, with lost and invented tissue marked."""
    from .render3d import Surface, render

    case = results.case(case_id)
    replayed = results.replay(case_id)
    views = _segmentation_views(results, replayed, case["parameters"])
    sample = replayed["sample"]
    codes_before = error_map(views["before"], views["before"], views["reference"])
    codes_after = views["codes"]
    right_side = views["reference"].nonzero()[0].mean() > sample.shape[0] / 2
    camera = {"azimuth": 52 if right_side else -52, "elevation": 22, "size": 1000}
    head = _glass_head(sample)
    scenes = []
    for codes in (codes_before, codes_after):
        pieces = ((style.CORRECT, (1,)), (LOST, (2, 4)), (INVENTED, (3, 5)))
        solid = [Surface(np.isin(codes, values), c, smoothing=0.7) for c, values in pieces]
        scenes.append([s for s in (head, *solid) if s is not None and s.mask.any()])
    pictures = render(scenes, sample.spacing, **camera)
    with look():
        figure = plt.figure(figsize=(10.6, 6.36))
        notes = (
            ("Clean scan", case["baseline_metrics"].get(f"dice:{views['region']}", float("nan"))),
            (f"{case['artifact_title']}, {case['physical']}", case["metrics"].get(f"dice:{views['region']}", float("nan"))),
        )  # fmt: skip
        for i, (picture, (title, score)) in enumerate(zip(pictures, notes, strict=True)):
            left = (0.25 + i * 5.1) / 10.6
            ax = figure.add_axes([left, 0.42 / 6.36, 5.0 / 10.6, 5.0 / 6.36])
            ax.imshow(picture)
            ax.set_axis_off()
            ax.text(0.035, 0.955, title, transform=ax.transAxes, color=INK, fontsize=12, fontweight="bold", va="top")  # fmt: skip
            ax.text(0.035, 0.895, f"Dice {score:.2f}", transform=ax.transAxes, color=MUTED, fontsize=10.5, va="top")  # fmt: skip
        heading(figure, f"{views['region']} in {case['sample']}, as {case['model']} sees it", x=0.25 / 10.6, subtitle=f"The same network, the same patient. {case['artifact_title']} is the only difference.")  # fmt: skip
        handles = [Patch(color=c) for c in (style.CORRECT, LOST, INVENTED)]
        figure.legend(handles, ["Correct", "Missed", "Invented"], loc="lower left", ncol=3, bbox_to_anchor=(0.2 / 10.6, 0.0), handlelength=1.3)  # fmt: skip
        return _save(figure, path)


def degradation(results: Results, case_id: str, path: str | Path, frames: int = 28) -> Path:
    """Animated sweep from clean to full severity, with the damage curve drawn alongside."""
    from PIL import Image

    case = results.case(case_id)
    lab, _ = results.lab()
    replayed = results.replay(case_id)
    sample, perturbation = replayed["sample"], replayed["perturbation"]
    model = next(m for m in lab.models if m.id == case["model"])
    criterion = lab.task.criterion(case["criterion"]["metric"], case["criterion"]["threshold"], results.meta["labeled"])  # fmt: skip
    levels = np.round(np.linspace(0, 1, frames), 4)
    views = _segmentation_views(results, replayed, case["parameters"])
    index = list(lab.task.regions).index(views["region"])
    channel = slices.display_channel(sample, case["parameters"])
    where = slices.busiest_slice(views["reference"]) if sample.is_volume else None
    cut = (lambda v: slices.plane(v, 2, where)) if sample.is_volume else (lambda v: v)
    signal = cut(sample.image[channel]) != 0
    box = slices.crop_box(signal) if signal.mean() < 0.8 else (slice(None), slice(None))
    limits = slices.window(cut(sample.image[channel]))

    # Sweep with the same random draw as the case.
    every = [perturbation.params(sample, s, case["seed"]) for s in levels]
    images = [sample.image if s == 0 else perturbation.apply(sample, p) for s, p in zip(levels, every, strict=True)]  # fmt: skip
    predictions = lab.infer(model, images, sample.affine)
    damages, pictures = [], []
    for params, image, prediction in zip(every, images, predictions, strict=True):
        values = lab.judge(
            prediction, replayed["baseline"], sample, perturbation, params, criterion
        )
        damages.append(values["damage"])
        reference = replayed["baseline"].reference
        if perturbation.spatial:
            reference = perturbation.warp(reference, params, sample)
        picture = slices.gray(cut(image[channel])[box], limits, 420)
        picture = slices.outline(picture, cut(reference[index])[box], style.TRUTH, 2)
        state = verdict(values["damage"] > criterion.threshold)
        pictures.append(slices.outline(picture, cut(prediction.value[index])[box], state, 2))

    damages = np.array(damages)
    onset = case["severity"]
    stills = []
    with look():
        for k, level in enumerate(levels):
            figure = plt.figure(figsize=(8.6, 4.5), dpi=100)
            ax = figure.add_axes([0.02, 0.03, 4.5 * 0.94 / 8.6, 0.94])
            ax.imshow(np.clip(pictures[k], 0, 1))
            ax.set_axis_off()
            chart = figure.add_axes([0.585, 0.17, 0.385, 0.47])
            broken = level >= onset
            chart.axhline(criterion.threshold, color=MUTED, lw=1.2, ls=(0, (6, 4)))
            chart.plot(levels[: k + 1], damages[: k + 1], color=MUTED)
            chart.scatter([level], [damages[k]], s=60, color=verdict(broken), edgecolor=PAPER, lw=1.8, zorder=4)  # fmt: skip
            chart.set_xlim(0, 1)
            chart.set_ylim(min(0, damages.min()) - 0.02, max(damages.max() * 1.1, criterion.threshold * 1.4))  # fmt: skip
            chart.set_xticks(*_scale(results, results.artifact(case["artifact"]), [0, 0.5, 1])[:2])
            chart.get_xticklabels()[-1].set_horizontalalignment("right")
            chart.tick_params(axis="x", pad=8)
            fractured_axis(chart, onset if broken else None)
            chart.set_title(criterion.title, fontsize=9.5, fontweight="normal", color=MUTED, pad=8)
            figure.text(0.545, 0.9, case["artifact_title"], fontsize=15, fontweight="bold", va="center")  # fmt: skip
            figure.text(0.545, 0.825, perturbation.label(level, every[k]), fontsize=10.5, color=MUTED, va="center")  # fmt: skip
            failed = damages[k] > criterion.threshold
            figure.text(0.97, 0.9, "broken" if failed else "intact", fontsize=15, fontweight="bold", va="center", ha="right", color=verdict(failed))  # fmt: skip
            figure.canvas.draw()
            stills.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()))
            plt.close(figure)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # One palette for all frames, made from a spread of them plus swatches of the thin colored
    # marks, which a palette fitted to area alone would drop. Dithering would speckle the tissue.
    chosen = [stills[k] for k in np.linspace(0, frames - 1, 5).astype(int)]
    mosaic = Image.new("RGB", (chosen[0].width, chosen[0].height * 5 + 60))
    for k, still in enumerate(chosen):
        mosaic.paste(still, (0, k * still.height))
    for k, color in enumerate((INK, HOLDS, BREAK, MUTED, RULE, PAPER)):
        mosaic.paste(color, (k * 120, mosaic.height - 60, k * 120 + 120, mosaic.height))
    palette = mosaic.quantize(256, dither=Image.Dither.NONE)
    reduced = [s.quantize(palette=palette, dither=Image.Dither.NONE) for s in stills]
    timing = [700, *[110] * (frames - 2), 1400]
    reduced[0].save(path, save_all=True, append_images=reduced[1:], duration=timing, loop=0, optimize=True)  # fmt: skip
    return path


def _damage(value: float, limit: float) -> str:
    """Enough digits to show which side of the limit a value falls on."""
    for digits in (3, 4, 5):
        if round(value, digits) != round(limit, digits):
            break
    return f"damage {value:.{digits}f}"


def counterfactual(results: Results, case_id: str, path: str | Path, found: Any = None) -> Path:
    """The smallest damage that causes a failure and the smallest repair that undoes it."""
    from ..counterfactual import localize_case

    case = results.case(case_id)
    found = found or localize_case(results, case_id)
    if found.cause is None or found.cure is None:
        raise ValueError(f"{case_id} did not reproduce, so it has no counterfactual")
    lab, _ = results.lab()
    model = next(m for m in lab.models if m.id == case["model"])
    replayed = results.replay(case_id)
    sample, damaged = replayed["sample"], replayed["image"]
    views = _segmentation_views(results, replayed, case["parameters"])
    index = list(lab.task.regions).index(views["region"])
    blend = lambda m: sample.image + m[None] * (damaged - sample.image)  # noqa: E731
    only, repaired = blend(found.cause), blend(1 - found.cure)
    after_only, after_repair = (
        p.value[index] for p in lab.infer(model, [only, repaired], sample.affine)
    )
    channel = slices.display_channel(sample, case["parameters"])
    clean = sample.image[channel]
    limit = case["criterion"]["threshold"]
    changed = np.isin(views["codes"], (2, 3))
    weight = (found.cause > 0.5).sum((0, 1)) * (changed.sum((0, 1)) + 1.0) if sample.is_volume else None  # fmt: skip
    cut = (lambda v: slices.plane(v, 2, int(weight.argmax()))) if sample.is_volume else (lambda v: v)  # fmt: skip
    signal = cut(clean) != 0
    box = slices.crop_box(signal) if signal.mean() < 0.8 else (slice(None), slice(None))
    limits, size = slices.window(cut(clean)), 560
    inside = np.any(sample.image != 0, axis=0)

    def panel(image, prediction, damage, region=None):
        picture = slices.gray(cut(image[channel])[box], limits, size)
        if region is not None:
            area = cut((region > 0.5) & inside)[box]
            if area.any():
                picture = slices.outline(picture, area, style.REGION, 4)
        picture = slices.outline(picture, cut(views["reference"])[box], style.TRUTH, 2)
        return slices.outline(picture, cut(prediction)[box], verdict(damage > limit), 3)

    pictures = [
        ("Whole image damaged", _damage(found.damage_full, limit), panel(damaged, views["after"], found.damage_full)),
        (f"Only {found.cause_share:.0%} damaged", _damage(found.damage_cause, limit), panel(only, after_only, found.damage_cause, found.cause)),
        (f"All but {found.cure_share:.0%} damaged", _damage(found.damage_cure, limit), panel(repaired, after_repair, found.damage_cure, found.cure)),
    ]  # fmt: skip
    with look():
        ratio = pictures[0][2].shape[0] / pictures[0][2].shape[1]
        width, cell = 10.6, (10.6 - 0.7) / 3
        height = cell * ratio + 1.72
        figure = plt.figure(figsize=(width, height))
        for i, (title, note, picture) in enumerate(pictures):
            left = (0.25 + i * (cell + 0.1)) / width
            ax = figure.add_axes([left, 0.5 / height, cell / width, cell * ratio / height])
            ax.imshow(np.clip(picture, 0, 1), interpolation="lanczos")
            ax.set_axis_off()
            top = (0.5 + cell * ratio + 0.12) / height
            figure.text(left, top, title, fontweight="bold", fontsize=10.5)
            figure.text(left + cell / width, top, note, color=MUTED, ha="right")
        heading(
            figure, f"What part of the {case['artifact_title'].lower()} broke {case['model']}?",
            f"{case['sample']}, {results.artifact(case['artifact'])['quantity']} {case['physical']}. Found with {found.evaluations} inferences; the failure limit is {case['criterion']['threshold']:g}.",
            x=0.25 / width,
        )  # fmt: skip
        handles = [
            Line2D([], [], color=c, lw=2.4) for c in (style.TRUTH, HOLDS, BREAK, style.REGION)
        ]
        figure.legend(handles, ["Annotation", "Prediction that holds", "Prediction that breaks", "The region that was damaged, or repaired"], loc="lower left", ncol=4, bbox_to_anchor=(0.2 / width, 0.02 / height), handlelength=1.3, columnspacing=1.8)  # fmt: skip
        return _save(figure, path)


def compound_matrix(results: Results, found: Any, path: str | Path) -> Path:
    """How often two artifacts that are harmless alone break the model together."""
    models = list(dict.fromkeys(found.table["model"]))
    titles = _titles(results)
    order = [a["name"] for a in results.meta["artifacts"] if a["name"] in {*found.table["first"], *found.table["second"]}]  # fmt: skip
    n = len(order)
    with look():
        side = 0.36 * n
        width, height = 1.5 + len(models) * (side + 0.25), side + 1.94
        figure = plt.figure(figsize=(max(width, 6.6), height))
        width = figure.get_figwidth()
        for k, model in enumerate(models):
            grid = found.matrix(model).reindex(index=order, columns=order).to_numpy(copy=True)
            grid[np.triu_indices(n, 0)] = np.nan
            left = 1.4 + k * (side + 0.25)
            ax = figure.add_axes(
                [left / width, 1.12 / height, (side - 0.36) / width, (side - 0.36) / height]
            )
            mesh = ax.pcolormesh(np.arange(n + 1) - 0.5, np.arange(n + 1) - 0.5, 1 - grid, cmap=FRAGILITY, vmin=0, vmax=1, edgecolors=PAPER, linewidth=1.4)  # fmt: skip
            worst = np.nanmax(grid) if np.isfinite(grid).any() else 0
            for i in range(n):
                for j in range(i):
                    if np.isfinite(grid[i, j]) and grid[i, j] >= max(0.1, 0.75 * worst):
                        ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center", fontsize=7.5, color=PAPER if grid[i, j] > 0.75 else INK)  # fmt: skip
            # Nothing pairs with itself, so the first row and the last column are always empty.
            ax.set_xlim(-0.5, n - 1.5)
            ax.set_ylim(n - 0.5, 0.5)
            ax.set_title(model, pad=6)
            ax.set_xticks(range(n - 1), [titles[a] for a in order[:-1]], rotation=45, ha="right", rotation_mode="anchor")  # fmt: skip
            ax.set_yticks(
                range(1, n), [titles[a] for a in order[1:]] if k == 0 else [""] * (n - 1), color=INK
            )
            for spine in ax.spines.values():
                spine.set_visible(False)
        assert mesh is not None
        heading(
            figure, "Compound fractures",
            f"Share of cases broken by two artifacts together, each at {found.fraction:.0%} of a severity the model survives alone.",
            x=0.25 / width,
        )  # fmt: skip
        return _save(figure, path)


def export_figures(results: Results, folder: str | Path, case: str | None = None) -> dict[str, Path]:  # fmt: skip
    """Everything this run supports. Case figures need the models, so they may be skipped."""
    folder = Path(folder)
    made = {
        "robustness_fingerprint": robustness_fingerprint(results, folder / "robustness_fingerprint.svg"),
        "model_comparison": model_comparison(results, folder / "model_comparison.svg"),
    }  # fmt: skip
    if results.evaluations["confidence"].notna().any():
        made["silent_failures"] = silent_failures(results, folder / "silent_failures.svg")
    case = case or showcase(results)
    if case is None:
        return made
    made["search_trace"] = search_trace(results, case, folder / "search_trace.svg")
    if results.meta["task"] != "segmentation":
        return made
    try:
        results.lab()
    except RuntimeError:
        return made
    made["failure_anatomy"] = failure_anatomy(results, case, folder / "failure_anatomy.png")
    made["degradation"] = degradation(results, case, folder / "degradation.gif")
    if results.lab()[1][0].is_volume:
        made["fracture_3d"] = fracture_3d(results, case, folder / "fracture_3d.png")
    return made
