import gzip
import json

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from fracture.server import create_app
from fracture.server.site import pick_specimens


@pytest.fixture
def client(results):
    return TestClient(create_app({"Toy run": results}))


def test_index_and_overview(client, results):
    index = client.get("/data/index.json").json()
    assert index["live"] and index["runs"][0]["id"] == "toy-run"
    run = client.get("/data/toy-run/run.json").json()
    assert run["inferences"] == len(results.evaluations)
    assert run["findings"] and run["curves"]
    assert len(client.get("/data/toy-run/atlas.json").json()) == len(results.breakpoints)


def test_ladder_matches_the_scan(client, results):
    case = results.failures[0]
    key = f"{case['model']}~{case['sample']}~{case['artifact']}"
    ladder = client.get(f"/data/toy-run/specimens/{key}/ladder.json").json()
    at = {s["severity"]: s["damage"] for s in ladder["steps"]}
    assert case["severity"] in at  # the slider can stop exactly where the headline says
    assert sorted(at) == [s["severity"] for s in ladder["steps"]]
    for severity, damage in case["curve"]:
        if severity in at:
            assert at[severity] == pytest.approx(damage, abs=1e-4)
    raw = client.get(f"/data/toy-run/specimens/{key}/codes.nii.gz").content
    codes = np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(raw)).dataobj)
    assert codes.shape[-1] == 21 and set(np.unique(codes)) <= set(range(6))


def test_film(client, results):
    out = client.get(f"/data/toy-run/films/{results.failures[0]['id']}.webp")
    assert out.status_code == 200 and out.content[8:12] == b"WEBP"


@pytest.mark.parametrize("path", [
    "/data/nope/run.json", "/data/toy-run/films/failure_9999.webp", "/data/toy-run/films/..%2Frun.webp",
    "/data/toy-run/specimens/toy~phantom_0~rotation/ladder.json",
])  # fmt: skip
def test_unknown_things_are_404(client, path):
    assert client.get(path).status_code == 404


def test_specimens_spread_over_artifacts(results):
    chosen = pick_specimens(results, 3)
    assert len({a for *_, a in chosen}) == len({c["artifact"] for c in results.failures})


def test_payloads_are_strict_json(client):
    for name in ("run", "atlas"):
        json.loads(client.get(f"/data/toy-run/{name}.json").text, parse_constant=pytest.fail)


def test_lost_data_is_dimmed_and_nothing_else_changes():
    from fracture.server.payloads import dim_lost

    clean = np.array([0.0, 10.0, 20.0, 30.0])
    damaged = np.array([0.0, 0.0, 25.0, 0.0])
    shown = dim_lost(damaged, damaged, clean, lambda v: 0.3 * v)
    assert shown.tolist() == [0.0, 3.0, 25.0, 9.0]
    untouched = np.array([0.0, 11.0, 21.0, 31.0])
    assert dim_lost(untouched, untouched, clean, lambda v: 0.3 * v) is untouched


def test_web_app_and_figures_use_the_same_colors():
    from pathlib import Path

    from fracture.figures import style

    web = Path(__file__).parents[1] / "web" / "src"
    if not web.exists():
        pytest.skip("the web source is not part of the source distribution")
    models = (web / "data.ts").read_text()
    states = (web / "parts" / "legend.ts").read_text()
    sheet = (web / "styles.css").read_text().lower()
    assert all(color in models for color in style.MODELS)
    for color in (style.CORRECT, style.LOST, style.INVENTED, style.ALWAYS_WRONG):
        assert color in states
    for viewer in ("FilmViewer.tsx", "BrainViewer.tsx"):  # both take the codes' colors from there
        assert "CODE_COLORS" in (web / "parts" / viewer).read_text()
    for color in (style.PAPER, style.FILM, style.INK, style.HOLDS, style.BREAK):
        assert color.lower() in sheet


def test_surface_comes_with_every_scan_that_has_air_around_it(client, results):
    case = results.failures[0]
    key = f"{case['model']}~{case['sample']}~{case['artifact']}"
    raw = client.get(f"/data/toy-run/specimens/{key}/surface.nii.gz").content
    surface = np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(raw)).dataobj)
    image = client.get(f"/data/toy-run/specimens/{key}/image.nii.gz").content
    shape = nib.Nifti1Image.from_bytes(gzip.decompress(image)).shape
    assert surface.dtype == np.uint8 and surface.shape == shape[:3]
    assert surface.max() > 128 > surface.min()  # the surface lies inside the volume


def test_a_crop_with_no_air_has_no_surface():
    from fracture.server.payloads import solid
    from fracture.types import Sample

    assert solid(Sample("crop", np.full((1, 8, 8, 8), 50.0, np.float32)))
    assert not solid(
        Sample(
            "head",
            np.pad(np.full((1, 4, 4, 4), 50.0, np.float32), ((0, 0), (2, 2), (2, 2), (2, 2))),
        )
    )
