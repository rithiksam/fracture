import json

import numpy as np
import pytest

from conftest import phantom
from fracture.models import zscore_nonzero
from fracture.perturb import IMAGE, MRI, build
from fracture.perturb.mri import MotionArtifact, Rotation3D
from fracture.types import Sample


def picture() -> Sample:
    y, x = np.mgrid[0:96, 0:96] / 96
    image = np.stack([x, y, (x + y) / 2]) * 200 + 20
    image[:, 30:50, 40:70] = 240
    return Sample("picture", image.astype(np.float32), 0)


CASES = [(cls, phantom()) for cls in MRI.values()] + [(cls, picture()) for cls in IMAGE.values()]
IDS = [f"mri-{n}" for n in MRI] + [f"image-{n}" for n in IMAGE]


@pytest.mark.parametrize(("cls", "sample"), CASES, ids=IDS)
class TestContract:
    def test_zero_severity_changes_nothing(self, cls, sample):
        out, _ = cls()(sample, 0.0)
        assert out.image is sample.image

    def test_almost_zero_is_almost_nothing(self, cls, sample):
        """A jump at the origin would put a fake breaking point at the lowest severity."""
        out, _ = cls()(sample, 1e-5)
        limit = 0.02 if cls.name == "compression" else 2e-3  # even quality 100 rounds
        assert np.abs(out.image - sample.image).mean() < limit * sample.image.max()

    def test_full_severity_changes_something(self, cls, sample):
        out, _ = cls()(sample, 1.0)
        assert np.abs(out.image - sample.image).mean() > 0.01 * sample.image.max()

    def test_same_seed_same_pixels(self, cls, sample):
        a, _ = cls()(sample, 0.6, seed=3)
        b, _ = cls()(sample, 0.6, seed=3)
        np.testing.assert_array_equal(a.image, b.image)

    def test_parameters_survive_json_and_rebuild_the_failure(self, cls, sample):
        kind = cls()
        out, params = kind(sample, 0.7, seed=5)
        again = kind.apply(sample, json.loads(json.dumps(params)))
        np.testing.assert_array_equal(out.image, again.astype(np.float32))

    def test_input_is_not_modified(self, cls, sample):
        before = sample.image.copy()
        cls()(sample, 0.9)
        np.testing.assert_array_equal(before, sample.image)


def short_coverage() -> Sample:
    """Four sequences, and the first one has no data in a slab through the middle of the head."""
    sample = phantom(channels=4)
    image = sample.image.copy()
    image[0, :, :, 10:16] = 0.0
    return Sample(sample.id, image, sample.target, sample.affine, sample.channels)


MOVES = [n for n, c in MRI.items() if c.spatial or n == "misregistration"]
STAYS = [n for n in MRI if n not in MOVES]


@pytest.mark.parametrize("name", STAYS)
@pytest.mark.parametrize("severity", [1e-5, 0.8])
def test_empty_voxels_stay_empty(name, severity):
    """Outside the brain, or outside one sequence's coverage, there is no data to disturb."""
    sample = short_coverage()
    out, _ = MRI[name]()(sample, severity, seed=1)
    assert not out.image[sample.image == 0].any()


@pytest.mark.parametrize("name", MOVES)
def test_moving_a_sequence_leaves_no_faint_shell(name):
    sample = short_coverage()
    out, _ = MRI[name]()(sample, 0.6, seed=1)
    assert out.image[out.image != 0].min() > 0.3 * sample.image[sample.image != 0].min()


@pytest.mark.parametrize("name", list(MRI))
def test_the_network_sees_almost_the_same_scan_at_almost_zero(name):
    """Normalization that skips zeros counts 0.0001 as tissue, so a value appearing in an empty
    voxel is a large change to the network even when it is a tiny change to the pixels."""
    sample = short_coverage()
    out, _ = MRI[name]()(sample, 1e-5, seed=1)
    seen, clean = zscore_nonzero(out.image), zscore_nonzero(sample.image)
    assert np.abs(seen - clean).max() < 0.05


def test_motion_does_not_depend_on_the_scanner_origin():
    """TorchIO rotates about the world origin. Without recentering these two would differ."""
    kind = MotionArtifact()
    corner, far = phantom(origin=(0, 0, 0)), phantom(origin=(-90, 126, -72))
    params = kind.params(corner, 0.5, seed=1)
    np.testing.assert_allclose(kind.apply(corner, params), kind.apply(far, params), atol=0.05)


def test_torchio_still_rotates_about_the_world_origin():
    """If this fails, TorchIO fixed the problem and our recentering can be retired."""
    from torchio.data.io import nib_to_sitk
    from torchio.transforms import Motion

    shift = []
    for origin in ((0, 0, 0), (-60, -60, -60)):
        affine = np.eye(4)
        affine[:3, 3] = origin
        image = nib_to_sitk(np.zeros((1, 121, 121, 121), np.float32), affine, force_3d=True)
        motion = Motion(np.array([[10.0, 0, 0]]), np.zeros((1, 3)), np.array([0.3]), "linear")
        moved = motion.get_rigid_transforms(motion.degrees, motion.translation, image)[1]
        middle = np.array(image.TransformContinuousIndexToPhysicalPoint([60.0, 60.0, 60.0]))
        shift.append(np.linalg.norm(np.array(moved.TransformPoint(middle.tolist())) - middle))
    assert shift[0] > 10
    assert shift[1] < 1e-6


def test_fully_missing_modality_is_gone():
    out, params = MRI["missing_modality"]()(phantom(), 1.0)
    assert not out.image[params["channel"]].any()
    assert out.image[1 - params["channel"]].any()


def test_rotation_moves_labels_with_the_anatomy():
    sample, kind = phantom(), Rotation3D()
    params = kind.params(sample, 0.5, seed=2)
    image = kind.apply(sample, params)
    label = kind.warp((sample.target > 0)[None], params, sample)[0]
    bright = image.mean(0) > 200
    overlap = 2 * (bright & label).sum() / (bright.sum() + label.sum())
    assert overlap > 0.93
    unmoved = 2 * (bright & (sample.target > 0)).sum() / (bright.sum() + (sample.target > 0).sum())
    assert unmoved < overlap


def test_resolution_loss_preserves_mean_signal():
    sample = phantom()
    out, _ = MRI["resolution"]()(sample, 0.8)
    assert out.image.sum() == pytest.approx(sample.image.sum(), rel=0.12)


def test_bias_field_reaches_its_stated_ratio():
    flat = Sample("flat", np.full((1, 48, 48, 48), 100, np.float32), affine=np.eye(4))
    out, _ = MRI["bias_field"]()(flat, 1.0)
    assert out.image.max() / out.image.min() == pytest.approx(np.exp(2.4), rel=0.1)


def test_build_accepts_names_maxima_and_instances():
    assert build("mri", ["motion"])["motion"].maximum == 12
    assert build("mri", {"motion": 5})["motion"].maximum == 5
    assert build("mri", [MotionArtifact(3)])["motion"].maximum == 3
    with pytest.raises(KeyError, match="Available"):
        build("mri", ["wobble"])


def acquired(axis: int) -> Sample:
    """A box on a grid whose scanner stepped along ``axis`` between shots."""
    image = np.zeros((1, 40, 40, 40), np.float32)
    image[0, 14:26, 14:26, 14:26] = 100.0
    return Sample("acquired", image, affine=np.eye(4), meta={"phase_axis": axis})


def test_acquired_motion_at_zero_is_the_scan():
    sample = acquired(1)
    out, params = MRI["motion"]()(sample, 1e-6, seed=3)
    assert params["phase_axis"] == 1
    np.testing.assert_allclose(out.image, sample.image, atol=1e-3)


def test_acquired_motion_smears_along_the_phase_axis_only():
    """Movement between shots mixes whole blocks of phase-encoding lines, so the copies it
    leaves are spread along that axis and stay inside the object's extent on the others."""
    from fracture.perturb.mri import kspace_motion

    sample = acquired(0)
    out = kspace_motion(sample.image[0], (1.0, 1.0, 1.0), [[0, 0, 0]], [[0, 0, 3.0]], [0.3], axis=0)
    error = np.abs(out - sample.image[0])
    assert out.min() >= 0  # a magnitude image
    assert error[:10, 14:26, 14:26].max() > 1.0  # beyond the box along the phase axis
    assert error[14:26, :10, 14:26].max() < 1e-3  # nothing beyond it along the other axes
    assert error[14:26, 14:26, :8].max() < 1e-3


def test_ghosts_follow_the_phase_axis_when_known():
    for axis in range(3):
        assert MRI["ghosting"]().params(acquired(axis), 0.5, seed=7)["axis"] == axis
