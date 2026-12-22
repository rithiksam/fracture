"""Reading a scan's phase-encoding axis from its BIDS sidecar."""

import json

import nibabel as nib
import numpy as np
import pytest

from fracture.datasets import NiftiDataset, phase_axis

#: A file stored head-to-foot first, then right-left, then front-back: axis codes S, R, A.
STORED = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)


def write(folder, name, sidecar, affine=STORED):
    volume = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    nib.save(nib.Nifti1Image(volume, affine), folder / f"{name}.nii.gz")
    if sidecar is not None:
        (folder / f"{name}.json").write_text(json.dumps(sidecar))


@pytest.mark.parametrize(("code", "axis"), [("i", 2), ("j-", 0), ("k", 1)])
def test_bids_axis_follows_the_reorientation(tmp_path, code, axis):
    write(tmp_path, "scan", {"PhaseEncodingDirection": code})
    sample = NiftiDataset(tmp_path)[0]
    assert nib.aff2axcodes(sample.affine) == ("R", "A", "S")
    assert sample.meta["phase_axis"] == axis


def test_dicom_row_or_column_of_a_sagittal_slice():
    # Rows run front to back, columns head to foot, in DICOM's LPS world.
    orientation = [0, 1, 0, 0, 0, -1]
    ras = np.eye(4)
    row = phase_axis({"InPlanePhaseEncodingDirectionDICOM": "ROW", "ImageOrientationPatientDICOM": orientation}, ras)  # fmt: skip
    column = phase_axis({"InPlanePhaseEncodingDirectionDICOM": "COL", "ImageOrientationPatientDICOM": orientation}, ras)  # fmt: skip
    assert (row, column) == (1, 2)


def test_no_sidecar_or_no_axis_leaves_it_unknown(tmp_path):
    write(tmp_path, "a", None)
    write(tmp_path, "b", {"RepetitionTime": 2.3})
    assert all("phase_axis" not in sample.meta for sample in NiftiDataset(tmp_path))
    assert phase_axis({}, np.eye(4)) is None
