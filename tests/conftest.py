"""A phantom head and a toy segmenter whose behavior is known exactly."""

from __future__ import annotations

import numpy as np
import pytest

import fracture
from fracture.models import FunctionModel
from fracture.profiles import MRIProfile
from fracture.types import Sample

SHAPE = (32, 36, 32)


def phantom(index: int = 0, channels: int = 2, origin=(0.0, 0.0, 0.0)) -> Sample:
    """A skull-stripped ellipsoid "head" at 100 with a bright spherical "tumor" at 300."""
    rng = np.random.default_rng(index)
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), -1).astype(float)
    middle = (np.array(SHAPE) - 1) / 2
    head = (((grid - middle) / (np.array(SHAPE) * 0.45)) ** 2).sum(-1) < 1
    place = middle + rng.uniform(-4, 4, 3)
    tumor = ((grid - place) ** 2).sum(-1) < rng.uniform(4.5, 6.5) ** 2
    texture = rng.normal(0, 4, (channels, *SHAPE))
    image = np.where(head, 100 + texture + 200 * tumor, 0).astype(np.float32)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = origin
    names = ("FLAIR", "T1w", "T2w", "T1Gd")[:channels]
    return Sample(f"phantom_{index}", image, (tumor & head).astype(np.int16), affine, names)


def threshold_segmenter(batch: np.ndarray) -> np.ndarray:
    """Calls a voxel tumor when the channel mean is above 200. Returns two-class softmax."""
    score = 1 / (1 + np.exp(-np.clip((batch.mean(1) - 200) / 10, -50, 50)))
    return np.stack([1 - score, score], 1)


@pytest.fixture
def sample() -> Sample:
    return phantom()


@pytest.fixture
def dataset() -> list[Sample]:
    return [phantom(i) for i in range(4)]


@pytest.fixture
def task() -> fracture.SegmentationTask:
    return fracture.SegmentationTask({"Tumor": 1})


@pytest.fixture
def lab(task) -> fracture.Fracture:
    profile = MRIProfile(["noise", "missing_modality", "contrast"])
    return fracture.Fracture(FunctionModel(threshold_segmenter, "toy"), task, profile, workers=4)


@pytest.fixture
def results(lab, dataset) -> fracture.Results:
    return lab.scan(dataset, failure_threshold=0.2, progress=False)
