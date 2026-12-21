import json

import numpy as np
import pandas as pd
import pytest

import fracture
from conftest import phantom, threshold_segmenter
from fracture import stats
from fracture.counterfactual import compound, localize, localize_case, minimal_set
from fracture.findings import findings, rank_models
from fracture.harden import Recipe
from fracture.models import FunctionModel
from fracture.profiles import MRIProfile
from fracture.regression import build_suite, run_suite
from fracture.spatial import diagnose, error_map


def test_minimal_set_finds_exactly_what_matters():
    needed = {3, 11, 17}
    out, effect, used = minimal_set(range(24), lambda sets: [float(needed <= s) for s in sets], 0.5)
    assert out == needed
    assert min(effect[i] for i in needed) > max(effect[i] for i in range(24) if i not in needed)
    assert used < 120


def test_minimal_set_is_minimal_for_additive_damage():
    weights = np.random.default_rng(0).uniform(0, 1, 30)
    value = lambda s: sum(weights[i] for i in s)  # noqa: E731
    out, _, _ = minimal_set(range(30), lambda sets: [value(s) for s in sets], 5.0)
    assert value(out) > 5
    assert all(value(out - {i}) <= 5 for i in out)


def test_minimal_set_admits_when_there_is_none():
    assert minimal_set(range(5), lambda sets: [0.0] * len(sets), 0.5)[0] is None


def test_localize_blames_the_region_the_model_reads(lab):
    """The toy model is purely local, so only damage at the tumor can break it."""
    sample = phantom(2)
    kind = lab.profile.perturbations["missing_modality"]
    params = kind.at(1.0, {"channel": 0, "axis": 0, "from_end": False}, sample)
    criterion = lab.task.criterion("dice_drop", 0.2, True)
    found = localize(lab, lab.models[0], sample, kind, params, criterion, grid=5)
    assert found.damage_full > 0.2 and found.damage_cause > 0.2 >= found.damage_cure
    assert found.cause_distance_mm == 0
    assert found.cause_share < 0.35
    inside = found.influence[sample.target > 0].mean()
    assert inside > 5 * abs(found.influence[(sample.target == 0) & (sample.image[0] > 0)].mean())


def test_localize_from_a_saved_case(results):
    case = next(c for c in results.failures if c["artifact"] == "noise")
    assert localize_case(results, case["id"]).cause_share <= 1


def test_spatial_artifacts_cannot_be_localized(lab):
    from fracture.perturb.mri import Rotation3D

    with pytest.raises(ValueError, match="moves the anatomy"):
        localize(lab, lab.models[0], phantom(), Rotation3D(), {}, None)


def test_compound_only_counts_pairs_that_survive_alone(results):
    found = compound(results, fraction=0.9)
    assert (found.table[["damage_first", "damage_second"]].max(axis=1) <= 0.2).all()
    grid = found.matrix("toy")
    assert np.allclose(grid.to_numpy(), grid.to_numpy().T, equal_nan=True)


def test_error_map_loses_nothing():
    rng = np.random.default_rng(0)
    before, after, ref = rng.random((3, 10, 10, 10)) > 0.5
    codes = error_map(before, after, ref)
    np.testing.assert_array_equal(np.isin(codes, (1, 2, 4)), ref)
    np.testing.assert_array_equal(np.isin(codes, (1, 3, 5)), after)


def sphere(center, radius, shape=(30, 30, 30)):
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    return ((grid - np.array(center)) ** 2).sum(-1) <= radius**2


def test_diagnosis_names_the_failure():
    ref = sphere((12, 15, 15), 6)
    head = np.ones_like(ref)
    name = lambda after: diagnose("r", ref, after, ref, (1, 1, 1), head, np.eye(4))  # noqa: E731
    assert name(np.zeros_like(ref)).mode == "vanished"
    assert name(np.zeros_like(ref)).missing_structures == 1
    assert name(sphere((12, 15, 15), 4)).mode == "shrunk"
    assert name(sphere((12, 15, 15), 4)).boundary_shift_mm == pytest.approx(-2, abs=0.4)
    assert name(sphere((12, 15, 15), 8)).mode == "overgrown"
    assert name(sphere((12, 15, 15), 8)).boundary_shift_mm == pytest.approx(2, abs=0.4)
    assert name(ref).boundary_shift_mm == 0
    assert name(ref | sphere((24, 15, 15), 4)).mode == "hallucinated"
    assert name(np.roll(ref, 3, 1)).mode == "displaced"


def test_survivors_count_as_survivors():
    points = pd.Series([0.2, 0.4, np.nan, np.nan])
    curve = stats.fragility(points)
    at = lambda s: curve["intact"][np.searchsorted(curve["severity"], s)]  # noqa: E731
    assert (at(0.1), at(0.3), at(1.0)) == (1.0, 0.75, 0.5)
    assert stats.survived(points).mean() == pytest.approx(0.65)
    assert ((curve["low"] <= curve["intact"]) & (curve["intact"] <= curve["high"] + 1e-9)).all()


def test_paired_test_detects_a_real_gap_and_not_a_fake_one():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.2, 0.8, 60)
    assert stats.paired_test(base + 0.08 + rng.normal(0, 0.05, 60), base)[3] < 0.001
    false = [stats.paired_test(rng.normal(0, 1, 40), np.zeros(40), 2000)[3] < 0.05 for _ in range(200)]  # fmt: skip
    assert 0.01 <= np.mean(false) <= 0.1


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_findings_are_backed_by_the_tables(results):
    found = {f["kind"]: f for f in findings(results)}
    weakest = results.summary().sort_values("tolerance").iloc[0]
    assert found["weakest"]["artifact"] == weakest["artifact"]
    assert "silent" in found


def test_recipe_spends_effort_on_weaknesses(results, tmp_path):
    recipe = Recipe.from_results(results, "toy")
    summary = results.summary().set_index("artifact")["tolerance"]
    assert max(recipe.weights, key=recipe.weights.get) == summary.idxmin()
    assert sum(recipe.weights.values()) == pytest.approx(1, abs=1e-3)
    again = Recipe.load(recipe.save(tmp_path / "recipe.yaml"))
    a = recipe(phantom(), np.random.default_rng(4))
    b = again(phantom(), np.random.default_rng(4))
    np.testing.assert_array_equal(a.image, b.image)


def test_suite_passes_on_the_same_model_and_fails_on_a_worse_one(results, task, dataset):
    suite = json.loads(json.dumps(build_suite(results)))
    lab, data = results.lab()
    same = run_suite(suite, lab, data)
    assert same.ok and same.fixed.empty
    assert np.allclose(same.table["damage_then"], same.table["damage_now"], atol=1e-4)

    def fragile(batch):
        return threshold_segmenter(batch * 1.6)  # healthy tissue now sits closer to the cutoff

    worse = fracture.Fracture(FunctionModel(fragile, "toy"), task, MRIProfile(["noise", "missing_modality", "contrast"]))  # fmt: skip
    assert not run_suite(suite, worse, dataset).ok


pytest_plugins = ["pytester"]


def test_pytest_collects_suites(pytester, results):
    pytester.makepyfile(
        toy="""
        from conftest_copy import phantom, threshold_segmenter
        from fracture.models import FunctionModel
        def model(): return FunctionModel(threshold_segmenter, "toy")
        def data(): return [phantom(i) for i in range(4)]
        """
    )
    from pathlib import Path

    (pytester.path / "conftest_copy.py").write_text((Path(__file__).parent / "conftest.py").read_text())  # fmt: skip
    suite = build_suite(results)
    suite["config"] = {
        "task": {"type": "segmentation", "regions": {"Tumor": 1}}, "profile": "mri",
        "artifacts": ["noise", "missing_modality", "contrast"],
        "models": [{"id": "toy", "loader": "toy.py:model"}], "dataset": {"loader": "toy.py:data"},
    }  # fmt: skip
    (pytester.path / "robust.fracture.json").write_text(json.dumps(suite))
    outcome = pytester.runpytest("robust.fracture.json", "-p", "no:cacheprovider")
    known = sum(c["kind"] == "known" for c in suite["cases"])
    outcome.assert_outcomes(passed=len(suite["cases"]) - known, xfailed=known)


def _survival(means: dict[str, float], noise: float) -> pd.DataFrame:
    """Severity survived for 40 cases, with each model's own mean and a shared case effect."""
    rng = np.random.default_rng(0)
    case = rng.uniform(-0.15, 0.15, 40)
    return pd.DataFrame({m: np.clip(mu + case + rng.normal(0, noise, 40), 0, 1) for m, mu in means.items()})  # fmt: skip


@pytest.mark.parametrize(
    ("means", "noise", "claim"),
    [
        ({"A": 0.80, "B": 0.70, "C": 0.60}, 0.02, "A is the most robust overall"),
        ({"A": 0.80, "B": 0.80, "C": 0.60}, 0.02, "C is the least robust overall"),
        # A is clearly ahead of C, but neither step between neighbors is clear.
        ({"A": 0.80, "B": 0.79, "C": 0.78}, 0.06, "No single model is the most robust overall"),
        ({"A": 0.70, "B": 0.70, "C": 0.70}, 0.02, "No model is reliably more robust overall"),
    ],
)
def test_ranking_claims_only_what_every_pair_supports(means, noise, claim):
    """A lead over the weakest model alone is not "most robust"."""
    assert rank_models(_survival(means, noise))["claim"] == claim
