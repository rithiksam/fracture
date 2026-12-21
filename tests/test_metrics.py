import numpy as np
import pytest

from fracture import metrics
from fracture.types import Boxes

SPACING = (1.0, 2.0, 1.5)


def blobs(seed: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    noise = ndimage.gaussian_filter(rng.normal(size=(28, 30, 26)), 2.5)
    other = noise + 0.35 * ndimage.gaussian_filter(rng.normal(size=noise.shape), 2.5)
    return noise > 0.07, other > 0.07


@pytest.mark.parametrize("seed", range(4))
def test_against_monai(seed):
    torch = pytest.importorskip("torch")
    monai = pytest.importorskip("monai.metrics")
    pred, ref = blobs(seed)
    a, b = (torch.from_numpy(x[None, None].astype(np.float32)) for x in (pred, ref))
    ours = metrics.region_metrics(pred, ref, SPACING, surface_tolerance_mm=2.0)
    assert ours["dice"] == pytest.approx(monai.compute_dice(a, b).item(), abs=1e-5)
    assert ours["iou"] == pytest.approx(monai.compute_iou(a, b).item(), abs=1e-5)
    theirs = monai.compute_hausdorff_distance(a, b, percentile=95, spacing=SPACING).item()
    assert ours["hd95_mm"] == pytest.approx(theirs, abs=1e-3)
    # MONAI weighs surface elements by area, we count voxels, so only closeness is expected.
    surface = monai.compute_surface_dice(a, b, [2.0], spacing=SPACING).item()
    assert ours["surface_dice"] == pytest.approx(surface, abs=0.03)


def test_perfect_and_disjoint():
    ref = np.zeros((12, 12, 12), bool)
    ref[2:6, 2:6, 2:6] = True
    far = np.roll(ref, 6, 0)
    same = metrics.region_metrics(ref, ref, (1, 1, 1))
    assert (same["dice"], same["hd95_mm"], same["surface_dice"], same["volume_error"]) == (1, 0, 1, 0)  # fmt: skip
    assert metrics.dice(far, ref) == 0
    assert metrics.hausdorff95(*metrics.surface_distances(far, ref, (1, 1, 1))) == 6


def test_absent_region_has_no_dice():
    ref = np.zeros((8, 8, 8), bool)
    pred = ref.copy()
    pred[2:5, 2:5, 2:5] = True
    out = metrics.region_metrics(pred, ref, (1, 1, 1))
    assert np.isnan(out["dice"]) and np.isnan(out["volume_error"])
    assert out["components"] == 1


def test_empty_prediction_is_infinitely_far():
    ref = np.zeros((8, 8, 8), bool)
    ref[2:5, 2:5, 2:5] = True
    out = metrics.region_metrics(np.zeros_like(ref), ref, (1, 1, 1))
    assert out["dice"] == 0 and np.isinf(out["hd95_mm"]) and out["surface_dice"] == 0
    assert out["volume_error"] == -1


def test_spacing_scales_distances():
    ref = np.zeros((20, 20, 20), bool)
    ref[5:9, 5:9, 5:9] = True
    moved = np.roll(ref, 2, 2)
    one = metrics.hausdorff95(*metrics.surface_distances(moved, ref, (1, 1, 1)))
    three = metrics.hausdorff95(*metrics.surface_distances(moved, ref, (1, 1, 3)))
    assert three > one


def test_detection_matches_one_to_one():
    ref = Boxes(np.array([[0, 0, 10, 10], [20, 20, 30, 30.0]]), np.array([1, 2]))
    pred = Boxes(
        np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30.0]]),
        np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7]),
    )  # fmt: skip
    out = metrics.detection_f1(pred, ref)
    assert out["recall"] == 0.5  # the duplicate and the wrong class both miss
    assert out["precision"] == pytest.approx(1 / 3)
