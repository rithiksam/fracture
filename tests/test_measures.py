import numpy as np
from scipy.ndimage import gaussian_filter

from fracture.measures import efc


def test_efc_runs_from_focused_to_flat():
    point = np.zeros((1, 16, 16, 16))
    point[0, 8, 8, 8] = 5.0
    assert efc(point) == 0.0
    assert np.isclose(efc(np.full((1, 16, 16, 16), 3.0)), 1.0)


def test_efc_ignores_scale_and_rises_with_blur():
    rng = np.random.default_rng(0)
    image = np.zeros((32, 32, 32))
    image[8:24, 8:24, 8:24] = 1.0 + 0.1 * rng.standard_normal((16, 16, 16))
    assert np.isclose(efc(image), efc(40 * image))
    assert efc(gaussian_filter(image, 2)) > efc(image)


def test_efc_matches_mriqc_formula_and_has_no_answer_for_nothing():
    rng = np.random.default_rng(1)
    image = rng.random((20, 20, 20))
    n = image.size
    worst = n * (1.0 / np.sqrt(n)) * np.log(1.0 / np.sqrt(n))
    total = np.sqrt((image**2).sum())
    expected = (1.0 / worst) * np.sum((image / total) * np.log((image + 1e-16) / total))
    assert np.isclose(efc(image), expected)
    assert np.isnan(efc(np.zeros((4, 4))))
