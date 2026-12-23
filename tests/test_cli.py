"""Every command, run the way a user runs it: from a config file to a static site."""

from __future__ import annotations

import getpass
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest
from typer.testing import CliRunner

import fracture
from fracture.cli import app

LOADERS = """
import numpy as np
from conftest import phantom, threshold_segmenter
from fracture.models import FunctionModel

def model(name, gain=1.0):
    return FunctionModel(lambda batch: threshold_segmenter(batch * gain), name)

def data(count=6):
    return [phantom(i) for i in range(count)]

def brightness(image):
    return float(image.mean())
"""

CONFIG = """
name: Phantom
task: {type: segmentation, regions: {Tumor: 1}}
profile: mri
models:
  - {id: steady, loader: "loaders.py:model", args: {name: steady}}
  - {id: touchy, loader: "loaders.py:model", args: {name: touchy, gain: 1.3}}
dataset: {loader: "loaders.py:data"}
artifacts: [noise, missing_modality, contrast]
measures: {brightness: "loaders.py:brightness", efc: "fracture.measures:efc"}
credit: Phantoms drawn by the tests, CC0
output: out
"""


def run(*args, code: int = 0) -> str:
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    return result.output


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("project")
    (folder / "loaders.py").write_text(LOADERS)
    (folder / "experiment.yaml").write_text(CONFIG)
    run("scan", "-c", folder / "experiment.yaml")
    return folder


def test_scan_writes_everything(project):
    written = {p.name for p in (project / "out").iterdir()}
    assert {
        "run.json",
        "records.jsonl",
        "evaluations.csv",
        "failures.json",
        "report.html",
    } <= written
    figures = {p.name for p in (project / "out" / "figures").iterdir()}
    assert {
        "failure_anatomy.png", "robustness_fingerprint.svg", "fracture_3d.png",
        "degradation.gif", "model_comparison.svg",
    } <= figures  # fmt: skip


def test_measures_from_the_config_reach_the_evaluations(project):
    import pandas as pd

    table = pd.read_csv(project / "out" / "evaluations.csv")
    for name in ("measure:brightness", "measure:efc"):
        assert name in table and table[name].notna().all()
    assert table["measure:efc"].between(0, 1).all()


def test_outputs_hold_no_machine_details(project):
    for path in (project / "out").rglob("*.*"):
        if path.suffix in (".json", ".jsonl", ".csv", ".html", ".svg"):
            text = path.read_text()
            assert getpass.getuser() not in text, path.name
            assert str(project) not in text, path.name


def test_a_moved_project_still_replays(project, tmp_path):
    moved = tmp_path / "elsewhere"
    shutil.copytree(project, moved)
    assert "Same result" in run("replay", "--case", "failure_0001", "-r", moved / "out")


def test_lab_is_built_once_under_concurrent_requests(project, tmp_path):
    """The atlas asks for several films at once, each of which needs the models."""
    copied = tmp_path / "copy"
    shutil.copytree(project, copied)
    loaders = copied / "loaders.py"
    loaders.write_text("import time; time.sleep(0.3)\n" + loaders.read_text())  # widen the race
    results = fracture.Results.load(copied / "out")
    with ThreadPoolExecutor(8) as pool:
        labs = list(pool.map(lambda _: results.lab()[0], range(8)))
    assert all(lab is labs[0] for lab in labs)


def test_replay_and_localize(project):
    out = project / "out"
    output = run("replay", "--case", "failure_0001", "-r", out, "--figure", project / "case.png")
    assert "Same image" in output and "Same weights" in output and "Same result" in output
    assert (project / "case.png").stat().st_size > 10_000
    noise = next(c for c in fracture.Results.load(out).failures if c["artifact"] == "noise")
    assert "is enough to cause" in run("localize", "--case", noise["id"], "-r", out)
    assert "failure_9999" in run("replay", "--case", "failure_9999", "-r", out, code=1)


def test_compare_accepts_both_spellings(project):
    out = project / "out"
    assert run("compare", out) == run("compare", "--runs", out)
    assert "steady" in run("compare", out)


def test_harden_and_compound(project):
    out = project / "out"
    run("harden", "--model", "touchy", "-r", out, "-o", project / "recipe.yaml")
    assert "noise" in (project / "recipe.yaml").read_text()
    run("compound", "-r", out, "--samples", 2)
    assert (out / "compound.csv").exists()


def test_pack_then_test(project):
    suite = project / "robustness.fracture.json"
    run("pack", "-r", project / "out", "-o", suite, "--model", "steady")
    assert not os.path.isabs(json.loads(suite.read_text())["config_root"])
    assert "0 of" in run("test", suite)
    worse = run("test", suite, "--config", project / "experiment.yaml", "--model", "touchy", code=1)
    assert "guards broke" in worse


def test_static_site(project):
    site = project / "site"
    run("site", "-r", project / "out", "-o", site, "--specimens", 2)
    index = json.loads((site / "data" / "index.json").read_text())
    assert [r["name"] for r in index["runs"]] == ["Phantom"]
    assert (site / "index.html").exists()
    assert len(list(site.rglob("image.nii.gz"))) >= 2
    summary = json.loads((site / "data" / index["runs"][0]["id"] / "run.json").read_text())
    assert summary["credit"] == "Phantoms drawn by the tests, CC0"
    hero = summary["hero"].split("~")
    # The opening scan is there for both networks, so the visitor can switch between them.
    assert {s.split("~")[0] for s in summary["specimens"] if s.split("~")[1:] == hero[1:]} == {
        "steady",
        "touchy",
    }
    assert list(site.rglob("films/*.webp"))


def test_errors_are_sentences(project, tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(CONFIG + "treshold: 0.3\n")
    message = run("scan", "-c", bad, code=1)
    assert "treshold" in message and "Traceback" not in message
    assert "run.json" in run("replay", "--case", "x", "-r", tmp_path, code=1)


def test_artifact_list():
    assert "misregistration" in run("artifacts", "mri")
