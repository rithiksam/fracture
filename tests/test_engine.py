import json

import numpy as np
import pytest

import fracture
from conftest import phantom, threshold_segmenter
from fracture import AdaptiveSearch, ExhaustiveSearch
from fracture.findings import breaking_rule, reach
from fracture.models import FunctionModel, OnnxModel, TorchModel
from fracture.perturb.mri import RicianNoise
from fracture.profiles import ImageProfile, MRIProfile
from fracture.server.payloads import run_payload
from fracture.types import Boxes, Sample


def test_scan_finds_reproducible_failures(results):
    assert len(results.breakpoints) == 4 * 3
    assert set(results.breakpoints["status"]) <= {"broke", "held"}
    assert results.failures
    for case in results.failures:
        again = results.replay(case["id"])
        assert again["still_fails"] and again["same_input"] and again["same_damage"]


def test_below_the_breaking_point_the_model_still_passes(results, lab, dataset):
    case = results.failures[0]
    sample = next(s for s in dataset if s.id == case["sample"])
    kind = lab.profile.perturbations[case["artifact"]]
    intact = case["outcome"]["intact_until"]
    image, params = kind(sample, intact, seed=case["seed"])
    base = lab.baseline(lab.models[0], sample)
    criterion = lab.task.criterion("dice_drop", 0.2, True)
    prediction = lab.infer(lab.models[0], [image.image])[0]
    assert lab.judge(prediction, base, sample, kind, params, criterion)["damage"] <= 0.2


def test_two_scans_agree_exactly(lab, dataset):
    a = lab.scan(dataset, progress=False).breakpoints
    b = lab.scan(dataset, progress=False).breakpoints
    assert a.equals(b)


def test_models_share_perturbed_inputs(dataset, task):
    calls = []

    class Counted(RicianNoise):
        def apply(self, sample, params):
            calls.append(params["sigma"])
            return super().apply(sample, params)

    models = [FunctionModel(threshold_segmenter, n) for n in ("a", "b", "c")]
    lab = fracture.Fracture(models, task, MRIProfile([Counted()]), workers=2)
    results = lab.scan(dataset, search=ExhaustiveSearch(levels=5), progress=False)
    assert len(results.evaluations) == 3 * 4 * 5
    assert len(calls) == 4 * 5


def test_interrupted_scan_resumes(lab, dataset, tmp_path):
    journal = tmp_path / "journal.jsonl"
    full = lab.scan(dataset, progress=False, journal=journal)
    lines = journal.read_text().splitlines()
    journal.write_text("\n".join(lines[:5]) + "\n" + lines[5][:40])  # cut off mid-write
    again = lab.scan(dataset, progress=False, journal=journal)
    assert again.breakpoints.equals(full.breakpoints)
    with pytest.raises(ValueError, match="different experiment"):
        lab.scan(dataset, progress=False, journal=journal, seed=7)


def test_samples_that_start_broken_are_reported_not_tested(task, dataset):
    blind = FunctionModel(lambda x: np.stack([np.ones_like(x[:, 0]), np.zeros_like(x[:, 0])], 1), "blind")  # fmt: skip
    results = fracture.Fracture(blind, task, MRIProfile(["noise"])).scan(dataset, progress=False)
    assert results.breakpoints.empty
    assert set(results.skipped["reason"]) == {"baseline below minimum"}
    assert not results.baselines["usable"].any()


def test_training_samples_are_refused(task, dataset):
    model = FunctionModel(threshold_segmenter, "leaky", trained_on=("phantom_1", dataset[2].content_hash()))  # fmt: skip
    results = fracture.Fracture(model, task, MRIProfile(["noise"])).scan(dataset, progress=False)
    assert set(results.skipped["sample"]) == {"phantom_1", "phantom_2"}
    assert set(results.breakpoints["sample"]) == {"phantom_0", "phantom_3"}


def test_without_labels_it_is_called_disagreement(lab, dataset):
    bare = [Sample(s.id, s.image, None, s.affine, s.channels) for s in dataset]
    results = lab.scan(bare, metric="dice_drop", progress=False)
    assert results.meta["criterion"]["metric"] == "disagreement"
    assert results.meta["criterion"]["against"] == "baseline prediction"
    assert not results.meta["labeled"]


def test_unknown_metric_is_explained(lab, dataset):
    with pytest.raises(ValueError, match="dice_drop"):
        lab.scan(dataset, metric="accuracy", progress=False)


def test_round_trip(results, tmp_path):
    results.export(tmp_path, figures=False)
    loaded = fracture.Results.load(tmp_path)
    assert loaded.failures == json.loads(json.dumps(results.failures))
    assert len(loaded.evaluations) == len(results.evaluations)
    with pytest.raises(RuntimeError, match="attach"):
        loaded.replay(loaded.failures[0]["id"])
    assert "NaN" not in (tmp_path / "failures.json").read_text()


def test_export_holds_no_user_details(results, tmp_path):
    import getpass

    results.export(tmp_path, figures=False)
    for path in tmp_path.rglob("*.*"):
        assert getpass.getuser() not in path.read_text()


def test_volumes_of_different_shapes(task):
    small = phantom(1)
    cut = Sample("cut", small.image[:, 2:-2], small.target[2:-2], small.affine, small.channels)
    lab = fracture.Fracture(FunctionModel(threshold_segmenter, "toy"), task, MRIProfile(["noise"]))
    assert len(lab.scan([phantom(0), cut], progress=False).breakpoints) == 2


def test_torch_and_onnx_give_the_same_answer(task, dataset, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")

    class Net(torch.nn.Module):
        def forward(self, x):
            score = (x.mean(1, keepdim=True) - 200) / 10
            return torch.cat([-score / 2, score / 2], 1)

    path = tmp_path / "net.onnx"
    torch.onnx.export(Net(), (torch.zeros(1, 2, 32, 36, 32),), str(path), input_names=["x"],
                      dynamic_axes={"x": {0: "n"}}, dynamo=False)  # fmt: skip
    models = [TorchModel(Net(), "torch", device="cpu"), OnnxModel(path, "onnx")]
    table = fracture.Fracture(models, task, MRIProfile(["noise"])).scan(dataset, progress=False).breakpoints  # fmt: skip
    wide = table.pivot(index="sample", columns="model", values="breaking_point")
    assert (wide["torch"] == wide["onnx"]).all()


def test_padding_to_a_divisor_is_undone():
    seen = []

    def spy(batch):
        seen.append(batch.shape)
        return batch

    model = FunctionModel(spy, "spy", divisor=16)
    batch = np.random.default_rng(0).normal(size=(1, 2, 32, 36, 30)).astype(np.float32)
    np.testing.assert_array_equal(model.predict(batch)[0], batch[0])
    assert seen == [(1, 2, 32, 48, 32)]


def test_classification():
    """A model that answers "bright" or "dark" from the mean."""

    def brightness(batch):
        p = 1 / (1 + np.exp(-(batch.mean((1, 2, 3)) - 127) / 20))
        return np.stack([1 - p, p], 1)

    images = [Sample(f"i{k}", np.full((3, 32, 32), v, np.float32), int(v > 127)) for k, v in enumerate((30, 200, 90))]  # fmt: skip
    lab = fracture.Fracture(FunctionModel(brightness, "b"), fracture.ClassificationTask(["dark", "bright"]), ImageProfile(["noise", "blur"]))  # fmt: skip
    results = lab.scan(images, failure_threshold=0.5, progress=False)
    blur = results.breakpoints.query("artifact == 'blur'")
    assert blur["breaking_point"].isna().all()  # blur cannot change the mean of a flat image
    assert results.meta["criterion"]["metric"] == "label_flip"


def test_detection_boxes_follow_a_rotation():
    """A perfect detector for one bright square should survive small rotations."""

    def detector(batch):
        out = []
        for image in batch:
            rows, cols = np.nonzero(image.mean(0) > 150)
            box = [[cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]] if rows.size else np.empty((0, 4))  # fmt: skip
            out.append(Boxes(np.array(box, float), np.ones(len(box), int), np.full(len(box), 0.9)))
        return out

    image = np.full((3, 96, 96), 20, np.float32)
    image[:, 20:44, 30:54] = 230
    sample = Sample("square", image, Boxes(np.array([[30, 20, 54, 44.0]]), np.array([1])))
    lab = fracture.Fracture(FunctionModel(detector, "d"), "detection", ImageProfile({"rotation": 40}))  # fmt: skip
    results = lab.scan([sample], failure_threshold=0.5, progress=False)
    assert results.breakpoints["status"].tolist() == ["held"]


def test_plain_pairs_are_accepted_as_a_dataset(task):
    s = phantom()
    lab = fracture.Fracture(FunctionModel(threshold_segmenter, "toy"), task, MRIProfile(["contrast"]))  # fmt: skip
    results = lab.scan([(s.image, s.target)], search=AdaptiveSearch(verify=0), progress=False)
    assert results.breakpoints["sample"].tolist() == ["sample_0000"]


def test_a_metric_can_target_one_region(dataset):
    """Core sits inside Tumor and has a breaking point of its own."""
    from scipy.ndimage import binary_erosion

    def nested(sample):
        target = sample.target + binary_erosion(sample.target, iterations=2)
        return Sample(sample.id, sample.image, target, sample.affine, sample.channels)

    def segment(batch):
        whole = batch.mean(1) > 200
        core = np.stack([binary_erosion(w, iterations=2) for w in whole])
        return np.stack([whole, core], 1).astype(np.float32)

    task = fracture.SegmentationTask({"Tumor": (1, 2), "Core": 2}, output="regions")
    lab = fracture.Fracture(FunctionModel(segment, "toy"), task, MRIProfile(["noise"]))
    data = [nested(s) for s in dataset]
    onset = {}
    for metric in ("dice_drop:Tumor", "dice_drop:Core"):
        results = lab.scan(data, metric=metric, progress=False)
        onset[metric] = results.breakpoints["breaking_point"].mean()
        case = results.failures[0]
        region = metric.split(":")[1]
        lost = case["baseline_metrics"][f"dice:{region}"] - case["metrics"][f"dice:{region}"]
        assert case["damage"] == pytest.approx(lost, abs=1e-4)
    assert onset["dice_drop:Core"] != onset["dice_drop:Tumor"]
    assert results.meta["criterion"]["title"] == "Dice lost on core"
    with pytest.raises(ValueError, match="Unknown segmentation failure metric"):
        lab.scan(data, metric="dice_drop:Liver", progress=False)


def test_the_documented_custom_artifact_works(task, dataset):
    """Runs the code block in docs/extending.md as it stands."""
    import re
    from pathlib import Path

    from fracture.perturb import MRI

    text = (Path(__file__).parents[1] / "docs" / "extending.md").read_text()
    exec(re.search(r"```python\n(.*?)```", text, re.S).group(1), {})
    try:
        lab = fracture.Fracture(FunctionModel(threshold_segmenter, "toy"), task, MRIProfile(["dead_coil"]))  # fmt: skip
        results = lab.scan(dataset, progress=False)
        assert len(results.failures) > 0
        assert results.replay(results.failures[0]["id"])["same_damage"]
    finally:
        MRI.pop("dead_coil", None)


def test_detection_end_to_end():
    """A detector that finds small bright squares loses them as the image blurs."""
    from scipy import ndimage

    def scene(index):
        image = np.zeros((3, 64, 64), np.float32)
        spots = [(8 + index, 10), (36, 34 + index)]
        for y, x in spots:
            image[:, y : y + 5, x : x + 5] = 220
        boxes = np.array([[x, y, x + 5, y + 5] for y, x in spots], np.float32)
        return Sample(f"scene_{index}", image, fracture.Boxes(boxes, np.ones(2, int)))

    def detect(batch):
        found = []
        for picture in batch.mean(1):
            areas = ndimage.find_objects(ndimage.label(picture > 150)[0])
            boxes = [[x.start, y.start, x.stop, y.stop] for y, x in areas]
            boxes = np.array(boxes, np.float32).reshape(-1, 4)
            found.append(fracture.Boxes(boxes, np.ones(len(boxes), int), np.full(len(boxes), 0.9)))
        return found

    profile = ImageProfile(["blur", "occlusion"], preprocess="none")
    lab = fracture.Fracture(FunctionModel(detect, "bright"), fracture.DetectionTask(), profile)
    results = lab.scan([scene(i) for i in range(3)], progress=False)
    assert results.baselines["f1"].tolist() == [1.0, 1.0, 1.0]
    blur = results.breakpoints[results.breakpoints["artifact"] == "blur"]
    assert blur["breaking_point"].notna().all()
    case = results.failures[0]
    assert results.replay(case["id"])["same_damage"]

    shown = run_payload(results)
    assert not shown["viewable"] and shown["hero"] is None
    assert shown["noun"] == "image" and "scan" not in str(shown["findings"])


def test_words_follow_the_direction_of_the_quantity():
    by_name = {
        p.name: reach(p.spec() | {"ticks": [p.describe(1.0)]})
        for p in ImageProfile().perturbations.values()
    }
    assert by_name["blur"] == "blur radius, up to 4% of width"
    assert by_name["compression"] == "JPEG quality, down to quality 1"
    assert (
        breaking_rule({"metric": "label_flip"}) == "A case breaks when the predicted label changes."
    )


def test_a_model_that_reads_affines_gets_the_one_of_each_image():
    from fracture.models import ModelAdapter

    seen = []

    class Geometric(ModelAdapter):
        uses_affine = True

        def forward(self, batch, affines):
            seen.extend(a[0, 0] for a in affines)
            return threshold_segmenter(batch)

    model = Geometric("geometric", activation="none")
    lab = fracture.Fracture(model, fracture.SegmentationTask({"Tumor": 1}), "mri", batch_size=2)
    a, b = phantom(0), phantom(1)
    b.affine[0, 0] = 3.0
    lab.infer(model, [a.image, b.image], [a.affine, b.affine])
    assert seen == [2.0, 3.0]
    with pytest.raises(ValueError, match="needs the affine"):
        lab.infer(model, [a.image])


def test_measures_are_recorded_and_change_nothing(dataset, task):
    model = FunctionModel(threshold_segmenter, "a")
    search = ExhaustiveSearch(levels=3)
    plain = fracture.Fracture(model, task, "mri").scan(dataset, search=search, progress=False)
    mean = fracture.Fracture(model, task, "mri", measures={"mean": lambda image: image.mean()})
    measured = mean.scan(dataset, search=search, progress=False)
    assert measured.breakpoints.equals(plain.breakpoints)
    first = dataset[0]
    assert measured.meta["samples"][first.id]["measure:mean"] == pytest.approx(first.image.mean())
    rows = [row for record in measured.records for row in record["rows"]]
    assert rows and all(isinstance(row["measure:mean"], float) for row in rows)
    # A damaged image is measured as the model saw it.
    record = next(r for r in measured.records if r["sample"] == first.id)
    kind = mean.profile.perturbations[record["artifact"]]
    row = record["rows"][-1]
    image, _ = kind(first, row["severity"], seed=42)
    assert row["measure:mean"] == pytest.approx(float(image.image.mean()), rel=1e-5)
