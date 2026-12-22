"""The demo's networks, patients and 3D anatomy, from the files that ship with the package."""

import numpy as np
import pytest

from fracture import anatomy
from fracture.demo import DEMO_CONFIG, load, patients


def test_demo_patients_are_whole_brains_with_a_surface():
    shipped = patients()
    assert len(shipped) == 4
    for sample in shipped:
        assert sample.channels == ("FLAIR", "T1w", "T1Gd", "T2w")
        assert sample.image.shape[0] == 4 and sample.target.max() == 3
        volume, affine = sample.meta["surface"]
        assert volume.dtype == np.uint8 and affine.shape == (4, 4)
        # The surface is drawn from a finer scan than the one the network sees.
        assert (
            np.abs(affine[:3, :3]).sum(axis=0).max()
            < np.abs(sample.affine[:3, :3]).sum(axis=0).max()
        )


def test_demo_networks_find_the_tumor():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    sample = patients(1)[0]
    model = load("plain")
    model.device = "cpu"
    model.module.to("cpu")
    from fracture.engine import Fracture

    lab = Fracture(model, DEMO_CONFIG["task"], "mri")
    found = lab.infer(model, [sample.image], sample.affine)[0].value[0]
    truth = np.isin(sample.target, (1, 2, 3))
    assert 2 * (found & truth).sum() / (found.sum() + truth.sum()) > 0.8


def test_cortex_field_crosses_the_surface_level_at_the_brain_edge():
    grid = np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing="ij"), -1)
    brain = ((grid - 19.5) ** 2).sum(-1) < 16**2
    t1 = np.where(brain, 100.0, 0.0) + np.random.default_rng(0).normal(0, 2, brain.shape)
    field = anatomy.cortex(t1 * brain, brain)
    assert field[20, 20, 20] > anatomy.SURFACE  # inside
    assert field[0, 0, 0] < anatomy.SURFACE  # outside
    hull = anatomy.outline(brain)
    assert hull[20, 20, 20] > anatomy.SURFACE > hull[0, 0, 0]
