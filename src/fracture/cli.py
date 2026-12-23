"""The ``fracture`` command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    no_args_is_help=True, add_completion=False, rich_markup_mode="markdown",
    help="Find exactly where your vision model breaks.",
)  # fmt: skip
console = Console()

ResultsOption = Annotated[Path, typer.Option("--results", "-r", help="Results folder")]


def _fail(message: object) -> None:
    console.print(f"[red]Error:[/red] {message}", highlight=False)
    raise typer.Exit(1)


def _load(folder: Path):
    from .results import Results

    try:
        return Results.load(folder)
    except FileNotFoundError as error:
        _fail(error)


def _print_summary(results) -> None:
    from .findings import findings

    title = {a["name"]: a["title"] for a in results.meta["artifacts"]}
    summary = results.summary()
    models = list(dict.fromkeys(summary["model"]))
    table = Table(title_justify="left", box=None, pad_edge=False, padding=(0, 3, 0, 0))
    table.add_column("Median breaking point", style="dim")
    for model in models:
        table.add_column(model, justify="right")
    for artifact in dict.fromkeys(summary["artifact"]):
        cells = []
        for model in models:
            row = summary[(summary["model"] == model) & (summary["artifact"] == artifact)]
            if row.empty:
                cells.append("–")
                continue
            median = row.iloc[0]["median_breaking_point"]
            broke = row.iloc[0]["broke_share"]
            if median is None or median != median:
                cells.append(f"[dim]{broke:.0%} broke[/dim]")
            else:
                shade = "red" if median < 0.4 else "yellow" if median < 0.75 else "default"
                cells.append(f"[{shade}]{median:.0%}[/{shade}]")
        table.add_row(title[artifact], *cells)
    console.print()
    console.print(table)
    console.print()
    for found in findings(results):
        console.print(f"[bold]{found['claim']}.[/bold] {found['evidence']}", highlight=False)
    if not results.meta["labeled"]:
        console.print(
            "[yellow]No ground truth:[/yellow] these numbers are disagreement with the clean "
            "prediction, not accuracy loss."
        )


@app.command()
def demo(
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("fracture-demo"),
    cases: Annotated[int, typer.Option(help="Patients to test, up to 4")] = 4,
    serve: Annotated[bool, typer.Option(help="Open the Failure Atlas afterwards")] = True,
) -> None:
    """Break two brain tumor networks on real patients' MRI. No download, about a minute with a GPU."""
    from .config import build_lab
    from .demo import DEMO_CONFIG

    config = json.loads(json.dumps(DEMO_CONFIG))
    config["dataset"]["args"] = {"limit": cases}
    console.print("Two 3D U-Nets that outline brain tumors. One was trained plainly, the other on "
                  "augmentation that Fracture derived from the first one's failures.\n")  # fmt: skip
    lab, dataset = build_lab(config, ".")
    results = lab.scan(
        dataset, config["failure"]["threshold"], seed=config["seed"], name=config["name"],
        config=config,
    )  # fmt: skip
    _print_summary(results)
    with console.status("Drawing figures"):
        results.export(output)
    console.print(f"\nSaved to [bold]{output}[/bold]. Open {output / 'report.html'} to read it.")
    if serve:
        results.visualize()


@app.command()
def scan(
    config: Annotated[Path, typer.Option("--config", "-c", help="Experiment YAML")],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    figures: Annotated[bool, typer.Option(help="Draw figures and the report")] = True,
) -> None:
    """Run an experiment file. Interrupted scans resume where they stopped."""
    from .config import load_config, run_config

    try:
        settings, root = load_config(config)
        output = output or root / settings.get("output", "results")
        results = run_config(config, output)
    except (ValueError, FileNotFoundError, KeyError, ImportError) as error:
        _fail(error)
    with console.status("Writing results"):
        results.export(output, figures=figures, report=figures)
    _print_summary(results)
    console.print(f"\nSaved to [bold]{output}[/bold]")


@app.command()
def compare(
    runs: Annotated[list[Path], typer.Argument(help="Results folders, or one folder with several models")],
    _: Annotated[bool, typer.Option("--runs", help="Optional, reads better: --runs a b")] = False,
) -> None:  # fmt: skip
    """Paired comparison of models tested under identical conditions."""
    import pandas as pd

    from . import stats

    loaded = [_load(r) for r in runs]
    reference = loaded[0].meta
    for other in loaded[1:]:
        for key in ("seed", "criterion"):
            if other.meta[key] != reference[key]:
                _fail(f"These runs are not comparable: {key} differs")
        theirs = {a["name"]: a["maximum"] for a in other.meta["artifacts"]}
        for artifact in reference["artifacts"]:
            if theirs.get(artifact["name"], artifact["maximum"]) != artifact["maximum"]:
                _fail(f"These runs are not comparable: {artifact['name']} has another severity range")  # fmt: skip
    frame = pd.concat([r.breakpoints for r in loaded], ignore_index=True)
    frame = frame.drop_duplicates(["model", "sample", "artifact"])
    if frame["model"].nunique() < 2:
        _fail("Comparing needs at least two different model ids")
    table = Table(box=None, pad_edge=False, padding=(0, 3, 0, 0))
    for name in ("Artifact", "Tolerates more", "Than", "By", "95% interval", "p (Holm)", "Cases"):
        table.add_column(name, justify="left" if name in ("Artifact", "Tolerates more", "Than") else "right")  # fmt: skip
    compared = stats.compare(frame)
    if compared.empty:
        _fail(
            f"Comparing needs at least {stats.MIN_PAIRS} samples that both models handle when clean"
        )
    for row in compared.itertuples():
        better, worse = (row.a, row.b) if row.difference >= 0 else (row.b, row.a)
        low, high = sorted((abs(row.low), abs(row.high))) if row.low * row.high > 0 else (min(row.low, -row.high), max(row.high, -row.low))  # fmt: skip
        if row.p_adjusted >= 0.05:
            better, worse = f"[dim]{better}[/dim]", f"[dim]{worse}[/dim]"
        table.add_row(row.artifact, better, worse, f"{abs(row.difference):.1%}", f"{low:.1%} to {high:.1%}", f"{row.p_adjusted:.4f}", str(row.cases))  # fmt: skip
    console.print(table)
    console.print("[dim]Dim rows are not significant at 0.05 after Holm correction.[/dim]")


@app.command()
def replay(
    case: Annotated[str, typer.Option("--case", help="Case id, e.g. failure_0004")],
    results: ResultsOption = Path("results"),
    figure: Annotated[Path | None, typer.Option(help="Save the failure anatomy here")] = None,
) -> None:
    """Re-run one failure from its saved parameters and check that it still happens."""
    run = _load(results)
    try:
        record, again = run.case(case), run.replay(case)
    except (KeyError, RuntimeError) as error:
        _fail(error.args[0])
    console.print(
        f"[bold]{case}[/bold]  {record['model']} on {record['sample']}, "
        f"{record['artifact_title'].lower()} {record['physical']}"
    )
    console.print(f"Recorded damage {record['damage']:.4f}, replayed {again['damage']:.4f}, limit {record['criterion']['threshold']:g}")  # fmt: skip
    for key, good, bad in (
        ("same_input", "Same image", "The image differs from the one recorded"),
        ("same_model", "Same weights", "The weights differ from the ones recorded"),
        ("same_damage", "Same result", "The result differs"),
    ):
        console.print(f"[green]✓[/green] {good}" if again[key] else f"[yellow]![/yellow] {bad}")
    if figure:
        from .figures import failure_anatomy

        console.print(f"Saved {failure_anatomy(run, case, figure)}")
    if not again["still_fails"]:
        console.print("This case no longer fails.")


@app.command()
def localize(
    case: Annotated[str, typer.Option("--case", help="Case id, e.g. failure_0004")],
    results: ResultsOption = Path("results"),
    figure: Annotated[Path | None, typer.Option(help="Save a figure here")] = None,
) -> None:
    """Find the smallest damaged region that causes a failure, and the smallest repair."""
    from .counterfactual import localize_case
    from .figures import counterfactual

    run = _load(results)
    try:
        with console.status("Delta debugging over image blocks"):
            found = localize_case(run, case)
    except (KeyError, RuntimeError, ValueError) as error:
        _fail(error.args[0])
    if found.cause_share is None:
        _fail("The recorded failure did not reproduce, so there is nothing to localize")
    distance = "" if found.cause_distance_mm is None else (
        ", overlapping the structure" if found.cause_distance_mm == 0
        else f", {found.cause_distance_mm:.0f} mm away from the structure"
    )  # fmt: skip
    console.print(f"Damaging [bold]{found.cause_share:.1%}[/bold] of the tissue is enough to cause this failure{distance}.")  # fmt: skip
    console.print(f"Repairing [bold]{found.cure_share:.1%}[/bold] of it is enough to undo it.")
    console.print(f"[dim]{found.evaluations} inferences over {found.blocks} blocks.[/dim]")
    if figure:
        console.print(f"Saved {counterfactual(run, case, figure, found)}")


@app.command()
def compound(
    results: ResultsOption = Path("results"),
    fraction: Annotated[float, typer.Option(help="Share of each tolerated severity to use")] = 0.8,
    samples: Annotated[int | None, typer.Option(help="Limit the number of samples")] = None,
) -> None:
    """Find artifacts that are harmless alone and break the model together."""
    from .counterfactual import compound as run_compound
    from .figures import compound_matrix

    run = _load(results)
    names = list(dict.fromkeys(run.breakpoints["sample"]))[:samples]
    with console.status("Testing pairs") as status:
        found = run_compound(run, fraction, names, progress=lambda i, n: status.update(f"Testing pairs, sample {i} of {n}"))  # fmt: skip
    if found.table.empty:
        _fail("No pair could be tested")
    found.table.to_csv(results / "compound.csv", index=False)
    compound_matrix(run, found, results / "figures" / "compound.svg")
    title = {a["name"]: a["title"] for a in run.meta["artifacts"]}
    for row in found.summary().head(8).itertuples():
        console.print(f"{row.model}: {title[row.first]} + {title[row.second]} breaks [bold]{row.failed_share:.0%}[/bold] of {row.cases} cases that survive each alone")  # fmt: skip
    console.print(f"\nSaved {results / 'compound.csv'} and figures/compound.svg")


@app.command()
def harden(
    model: Annotated[str, typer.Option(help="Model id to harden")],
    results: ResultsOption = Path("results"),
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("recipe.yaml"),
) -> None:
    """Turn a model's failures into a training augmentation recipe."""
    from .harden import Recipe

    try:
        recipe = Recipe.from_results(_load(results), model)
    except (KeyError, ValueError) as error:
        _fail(error.args[0])
    recipe.save(output)
    for name, weight in sorted(recipe.weights.items(), key=lambda x: -x[1]):
        console.print(f"{name:18s} {weight:5.0%}  up to {recipe.ceilings[name]:.0%} severity")
    console.print(f"\nSaved {output}. In training: [bold]Recipe.load('{output}')(sample, rng)[/bold]")  # fmt: skip


@app.command()
def pack(
    results: ResultsOption = Path("results"),
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("tests/robustness.fracture.json"),
    model: Annotated[str | None, typer.Option(help="Model id; the first one by default")] = None,
    per_artifact: Annotated[int, typer.Option(help="Failures to keep per artifact")] = 4,
) -> None:  # fmt: skip
    """Save failures as a regression suite that pytest collects by itself."""
    import os

    from .regression import build_suite, save_suite

    run = _load(results)
    if not run.meta.get("config"):
        _fail("Only runs made from a config file can be packed, because tests must reload the model")  # fmt: skip
    suite = build_suite(run, per_artifact, model)
    root = run.meta.get("config_root") or "."
    suite["config_root"] = os.path.relpath(root, output.parent if output.parent.exists() else ".")
    save_suite(suite, output)
    guards = sum(c["kind"] == "guard" for c in suite["cases"])
    console.print(f"Saved {output}: {len(suite['cases']) - guards} known failures, {guards} guards. Run it with [bold]pytest {output}[/bold]")  # fmt: skip


@app.command()
def test(
    suite: Annotated[Path, typer.Argument(help="A .fracture.json suite")],
    config: Annotated[Path | None, typer.Option(help="Config of the new model, if it differs")] = None,
    model: Annotated[str | None, typer.Option(help="Model id in that config")] = None,
) -> None:  # fmt: skip
    """Check a model against a regression suite. Exits 1 if it became more fragile."""
    from .config import build_lab, load_config
    from .regression import run_suite

    content = json.loads(suite.read_text())
    if config:
        settings, root = load_config(config)
    else:
        settings, root = content["config"], suite.parent / content.get("config_root", ".")
    try:
        report = run_suite(content, *build_lab(settings, root), model=model)
    except (KeyError, ValueError) as error:
        _fail(error.args[0])
    known = (report.table["kind"] == "known").sum()
    guards = (report.table["kind"] == "guard").sum()
    console.print(f"{len(report.fixed)} of {known} known failures are fixed")
    console.print(f"{len(report.regressions)} of {guards} guards broke")
    for row in report.regressions.itertuples():
        console.print(f"  [red]✗[/red] {row.artifact} at {row.severity:.1%} on {row.sample}: damage {row.damage_then:.3f}, now {row.damage_now:.3f}")  # fmt: skip
    raise typer.Exit(0 if report.ok else 1)


@app.command()
def serve(
    results: Annotated[list[Path], typer.Option("--results", "-r", help="Repeat for several runs")],
    port: int = 8321,
    host: Annotated[str, typer.Option(help="0.0.0.0 makes it reachable from other machines")] = "127.0.0.1",
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:  # fmt: skip
    """Open the Failure Atlas."""
    from .server import serve as run_server

    loaded = [_load(r) for r in results]
    run_server({r.meta["name"]: r for r in loaded}, port, open_browser, host)


@app.command()
def site(
    results: Annotated[list[Path], typer.Option("--results", "-r", help="Repeat for several runs")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("site"),
    specimens: Annotated[int, typer.Option(help="Failures per run with the full 3D viewer")] = 8,
    films: Annotated[int | None, typer.Option(help="Thumbnails per run; all by default")] = None,
) -> None:
    """Export the Failure Atlas as a static website."""
    from .server import write_site

    loaded = [_load(r) for r in results]
    with console.status("Exporting") as status:
        write_site({r.meta["name"]: r for r in loaded}, output, specimens, films, status.update)
    console.print(f"Saved {output}. Any static host can serve it.")


@app.command()
def figures(
    results: ResultsOption = Path("results"),
    case: Annotated[str | None, typer.Option(help="Case to draw; a representative one by default")] = None,
) -> None:  # fmt: skip
    """Redraw all figures and the report of a saved run."""
    from .figures import export_figures
    from .report import write_report

    run = _load(results)
    for path in export_figures(run, results / "figures", case).values():
        console.print(f"Saved {path}")
    write_report(run, results)


@app.command()
def artifacts(modality: Annotated[str, typer.Argument(help="mri or image")] = "mri") -> None:
    """List the artifacts Fracture can simulate and the ranges it tests."""
    from .perturb import build

    table = Table(box=None, pad_edge=False, padding=(0, 3, 0, 0))
    for name in ("Name", "Measures", "At 50%", "At 100%"):
        table.add_column(name)
    try:
        kinds = build(modality)
    except KeyError:
        _fail(f"Unknown modality {modality!r}. Choose mri or image")
    for item in kinds.values():
        table.add_row(item.name, item.quantity, item.describe(0.5), item.describe(1.0))
    console.print(table)


if __name__ == "__main__":
    app()
