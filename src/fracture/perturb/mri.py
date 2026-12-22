"""MRI artifacts for 3D volumes.

Motion, ghosting, spike and bias field use TorchIO's simulations. Three wrappers sit on top:

* The affine is re-centered before TorchIO's motion transform. TorchIO rotates about the
  world origin rather than the head, so a volume whose origin is a corner gets an extra
  translation (about 15 mm for a 10 degree rotation of a 120 mm cube).
* A voxel that is exactly zero in a sequence holds no data: it lies outside the brain after
  skull stripping, or outside that sequence's field of view. Real artifacts happen before
  either, so they never put signal there, and intensity artifacts leave those voxels at
  zero. Artifacts that move a sequence move its empty region with it. Without this, an FFT
  round trip at zero motion leaves values like 0.0001 in empty voxels. Normalization that
  skips zeros, the BraTS convention, then counts them as tissue: on one BraTS scan with a
  short FLAIR coverage that changed the network's input by up to four standard deviations.
* Ghosting and spikes are rescaled to keep the volume's mean signal where they disturb it.

A scan as the scanner wrote it can say which voxel axis the scanner stepped along between
shots: ``sample.meta["phase_axis"]``. Motion and ghosting then follow that axis, and motion
returns the magnitude image, as the scanner does. Real motion scans from MR-ART showed why
this matters (``experiments/real_motion``): on a sagittal MPRAGE the last array axis, which
TorchIO's motion uses, is the readout, along which a head cannot move between lines.
"""

from __future__ import annotations

import numpy as np
import torch
import torchio as tio
from scipy import ndimage
from torchio.transforms import BiasField, Ghosting, Motion, Spike

from ..types import Sample
from .base import Perturbation, foreground, signal_scale

_AXES = ("left–right", "posterior–anterior", "inferior–superior")


def _unit_vector(rng: np.random.Generator, size: int = 3) -> np.ndarray:
    v = rng.normal(size=size)
    return v / np.linalg.norm(v)


def _round(values, digits: int = 6) -> list[float]:
    return [round(float(v), digits) for v in np.ravel(values)]


def centered_affine(sample: Sample) -> np.ndarray:
    """The sample's affine, shifted so that the volume center sits at the world origin."""
    affine = np.eye(4) if sample.affine is None else np.array(sample.affine, dtype=np.float64)
    center = (np.asarray(sample.shape) - 1) / 2
    affine[:3, 3] = -affine[:3, :3] @ center
    return affine


def _torchio(sample: Sample, transform: tio.Transform) -> np.ndarray:
    image = tio.ScalarImage(
        tensor=torch.from_numpy(np.array(sample.image, dtype=np.float32)),
        affine=centered_affine(sample),
    )
    return transform(tio.Subject(image=image)).image.data.numpy()


def keep_empty(original: np.ndarray, modified: np.ndarray) -> np.ndarray:
    """``modified``, with every voxel that was exactly zero in a channel of ``original`` at zero."""
    return np.where(original != 0, modified, 0.0).astype(np.float32)


def rigid_matrix(rotation_deg, translation_mm, spacing) -> tuple[np.ndarray, np.ndarray]:
    """Voxel-space ``(matrix, shift)`` for a rotation and translation given in mm."""
    rx, ry, rz = np.radians(rotation_deg)
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    rot = (
        np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    )
    scale = np.diag(spacing)
    return np.linalg.inv(scale) @ rot @ scale, np.asarray(translation_mm) / np.asarray(spacing)


def resample_rigid(
    array: np.ndarray, rotation_deg, translation_mm, spacing, mode="grid-constant"
) -> np.ndarray:
    """Rotate about the center and translate a single-channel volume."""
    matrix, shift = rigid_matrix(rotation_deg, translation_mm, spacing)
    center = (np.asarray(array.shape) - 1) / 2
    offset = center - matrix @ (center + shift)
    moved = ndimage.affine_transform(array, matrix, offset=offset, order=1, mode=mode)
    # The empty region moves with the data. Without this, interpolation leaves a shell of
    # near-zero values around it that zero-skipping normalization would count as tissue.
    has_data = (array != 0).astype(np.float32)
    kept = ndimage.affine_transform(has_data, matrix, offset=offset, order=1, mode=mode) >= 0.5
    return np.where(kept, moved, 0.0)


def kspace_motion(
    volume: np.ndarray, spacing, rotations_deg, translations_mm, times, axis: int
) -> np.ndarray:
    """Magnitude image of a head that moved during the scan.

    The head holds one position between movements: ``len(times) + 1`` positions, the first
    one where the volume is. Position i fills the k-space lines acquired between movements
    i and i + 1, along ``axis`` from one edge of k-space to the other. Then the position
    that filled the center is swapped with the first, as TorchIO does, so the head is where
    it was while the center was read and the image does not shift as a whole.
    """
    poses = [(np.zeros(3), np.zeros(3)), *zip(rotations_deg, translations_mm, strict=True)]
    size = volume.shape[axis]
    edges = np.rint(np.array([0.0, *times, 1.0]) * size).astype(int)
    middle = next(i for i in range(len(poses)) if edges[i] <= size // 2 < edges[i + 1])
    poses[0], poses[middle] = poses[middle], poses[0]
    spectrum = np.zeros(volume.shape, dtype=np.complex64)
    for (rotation, translation), low, high in zip(poses, edges[:-1], edges[1:], strict=True):
        if high <= low:
            continue
        moved = volume if not (np.any(rotation) or np.any(translation)) else resample_rigid(volume, rotation, translation, spacing)  # fmt: skip
        part = np.fft.fftshift(np.fft.fftn(moved.astype(np.float32)))
        block = [slice(None)] * 3
        block[axis] = slice(low, high)
        spectrum[tuple(block)] = part[tuple(block)]
    return np.abs(np.fft.ifftn(np.fft.ifftshift(spectrum))).astype(np.float32)


def _fill_mode(image: np.ndarray) -> str:
    """Air around a skull-stripped head is zero; a crop of a larger scan has more anatomy."""
    return "nearest" if foreground(image) is None else "grid-constant"


class MotionArtifact(Perturbation):
    """Rigid head movements at random times during the scan, in random directions.

    ``movements`` is how many times the head moves. Each of the ``movements + 1`` positions
    fills an equal share of k-space, give or take 30%.
    """

    name, title = "motion", "Motion"
    quantity, unit = "head movement", " mm"
    maximum = 12.0

    def __init__(self, maximum: float | None = None, movements: int = 2):
        super().__init__(maximum)
        if movements < 1:
            raise ValueError(f"motion: movements must be at least 1, got {movements}")
        self.movements = int(movements)

    def draw(self, sample, rng):
        n = self.movements
        step = 1 / (n + 1)
        return {
            "directions": [_unit_vector(rng).tolist() for _ in range(n)],
            "axes": [_unit_vector(rng).tolist() for _ in range(n)],
            "times": _round(np.arange(1, n + 1) * step + rng.uniform(-0.3, 0.3, n) * step),
        }

    def at(self, severity, drawn, sample):
        magnitude = self.physical(severity)
        params = {
            "translation_mm": [_round(np.array(d) * magnitude) for d in drawn["directions"]],
            # One degree per millimetre: both move cortex by a similar distance.
            "rotation_deg": [_round(np.array(a) * magnitude) for a in drawn["axes"]],
            "times": drawn["times"],
        }
        if sample.meta.get("phase_axis") is not None:
            params["phase_axis"] = int(sample.meta["phase_axis"])
        return params

    def apply(self, sample, params):
        if params.get("phase_axis") is not None:
            moved = [
                kspace_motion(channel, sample.spacing, params["rotation_deg"], params["translation_mm"], params["times"], params["phase_axis"])
                for channel in np.asarray(sample.image, dtype=np.float32)
            ]  # fmt: skip
            return keep_empty(sample.image, np.stack(moved))
        transform = Motion(
            degrees=np.asarray(params["rotation_deg"]),
            translation=np.asarray(params["translation_mm"]),
            times=np.asarray(params["times"]),
            image_interpolation="linear",
        )
        return keep_empty(sample.image, _torchio(sample, transform))


class GhostingArtifact(Perturbation):
    name, title = "ghosting", "Ghosting"
    quantity, unit = "ghost intensity", ""
    maximum = 2.0

    def draw(self, sample, rng):
        ghosts, axis = int(rng.integers(3, 8)), int(rng.integers(0, 3))
        if sample.meta.get("phase_axis") is not None:  # ghosts repeat along the phase axis
            axis = int(sample.meta["phase_axis"])
        return {"num_ghosts": ghosts, "axis": axis}

    def at(self, severity, drawn, sample):
        return {**drawn, "intensity": round(self.physical(severity), 6), "restore": 0.02}

    def apply(self, sample, params):
        transform = Ghosting(
            num_ghosts=params["num_ghosts"],
            axis=params["axis"],
            intensity=params["intensity"],
            restore=params["restore"],
        )
        return keep_empty(sample.image, _torchio(sample, transform))


class SpikeArtifact(Perturbation):
    name, title = "spike", "Spike"
    quantity, unit = "k-space spike height", "× peak"
    maximum = 1.5

    def draw(self, sample, rng):
        # Offsets from the k-space center, as a fraction of its width. Too close to the
        # center is a brightness change; too far is stripes finer than a voxel.
        offset = _unit_vector(rng) * rng.uniform(0.06, 0.2)
        return {"position": _round(0.5 + offset)}

    def at(self, severity, drawn, sample):
        return {**drawn, "intensity": round(self.physical(severity), 6)}

    def apply(self, sample, params):
        transform = Spike(
            spikes_positions=np.asarray([params["position"]]), intensity=params["intensity"]
        )
        return keep_empty(sample.image, _torchio(sample, transform))


class BiasFieldArtifact(Perturbation):
    name, title = "bias_field", "Bias field"
    quantity, unit = "brightest ÷ darkest", "×"
    #: Natural log of the peak-to-peak field ratio at severity 1 (e**2.4 is about 11x).
    maximum = 2.4
    order = 3

    def draw(self, sample, rng):
        count = sum(1 for x in range(4) for y in range(4 - x) for _ in range(4 - x - y))
        coefficients = rng.normal(size=count)
        coefficients[0] = 0.0  # a constant term is brightness, not bias
        log_field = np.log(
            BiasField.generate_bias_field(np.empty((1, 24, 24, 24)), self.order, coefficients)
        )
        return {"coefficients": (coefficients / np.ptp(log_field)).tolist()}

    def at(self, severity, drawn, sample):
        scale = self.physical(severity)
        return {
            "coefficients": _round(np.array(drawn["coefficients"]) * scale),
            "order": self.order,
        }

    def apply(self, sample, params):
        return _torchio(sample, BiasField(params["coefficients"], params["order"]))

    def describe(self, severity):
        return f"{np.exp(self.physical(severity)):.2g}×"


class ResolutionLoss(Perturbation):
    name, title = "resolution", "Resolution loss"
    quantity, unit = "slice thickness", " mm"
    maximum = 12.0

    def draw(self, sample, rng):
        return {"axis": int(rng.integers(0, 3))}

    def at(self, severity, drawn, sample):
        # Thinner than the native slices means nothing was lost.
        thickness = max(sample.spacing[drawn["axis"]], self.physical(severity))
        return {**drawn, "thickness_mm": round(float(thickness), 6)}

    def apply(self, sample, params):
        axis = params["axis"]
        native = sample.spacing[axis]
        size = sample.shape[axis]
        count = max(2, int(round(size * native / params["thickness_mm"])))
        if count >= size:
            return sample.image
        edges = np.linspace(0, size, count + 1)
        data = np.moveaxis(sample.image, axis + 1, -1).astype(np.float64)
        # Average signal over each thick slice, as a scanner's slice profile does.
        cumulative = np.concatenate([np.zeros((*data.shape[:-1], 1)), np.cumsum(data, -1)], -1)
        lower = np.floor(edges).astype(int).clip(0, size - 1)
        at_edges = cumulative[..., lower] + (edges - lower) * data[..., lower]
        thick = np.diff(at_edges, axis=-1) / np.diff(edges)
        # Interpolate back to the original grid so the model sees the shape it expects.
        centers = (edges[:-1] + edges[1:]) / 2 - 0.5
        position = np.interp(np.arange(size), centers, np.arange(count))
        left = np.floor(position).astype(int).clip(0, count - 2)
        weight = position - left
        out = thick[..., left] * (1 - weight) + thick[..., left + 1] * weight
        return keep_empty(sample.image, np.moveaxis(out, -1, axis + 1).astype(np.float32))

    def describe(self, severity):
        return f"{self.physical(severity):.2g} mm"


class RicianNoise(Perturbation):
    name, title = "noise", "Noise"
    quantity, unit = "noise ÷ signal", "%"
    #: Noise standard deviation as a fraction of the bright-tissue signal.
    maximum = 0.5

    def draw(self, sample, rng):
        return {"noise_seed": int(rng.integers(0, 2**31))}

    def at(self, severity, drawn, sample):
        return {**drawn, "sigma": round(self.physical(severity), 6)}

    def apply(self, sample, params):
        rng = np.random.default_rng(params["noise_seed"])
        sigma = params["sigma"] * signal_scale(sample.image)[:, None, None, None]
        real = sample.image + rng.normal(size=sample.image.shape) * sigma
        imaginary = rng.normal(size=sample.image.shape) * sigma
        # Magnitude images have Rician noise: it lifts dark tissue as well as scattering it.
        return keep_empty(sample.image, np.hypot(real, imaginary).astype(np.float32))

    def describe(self, severity):
        return f"{100 * self.physical(severity):.2g}%"


class MissingModality(Perturbation):
    """One sequence covers less and less of the head until it is gone.

    Scaling a sequence's brightness would be undone by per-channel normalization, so the
    severity axis is coverage: how much of the field of view was never acquired.
    """

    name, title = "missing_modality", "Missing modality"
    quantity, unit = "sequence not acquired", "%"
    min_channels = 2

    def __init__(self, maximum=None, channel: int | None = None):
        super().__init__(maximum)
        self.channel = channel

    def draw(self, sample, rng):
        channel = int(rng.integers(0, sample.image.shape[0]))
        return {
            "channel": channel if self.channel is None else self.channel,
            "axis": int(rng.integers(0, 3)),
            "from_end": bool(rng.integers(0, 2)),
        }

    def at(self, severity, drawn, sample):
        return {
            **drawn,
            "channel_name": sample.channel_name(drawn["channel"]),
            "missing_fraction": round(self.physical(severity), 6),
        }

    def apply(self, sample, params):
        channel, axis = params["channel"], params["axis"]
        occupied = np.flatnonzero(
            np.any(sample.image[channel] != 0, axis=tuple(a for a in range(3) if a != axis))
        )
        out = np.array(sample.image)
        if not occupied.size:
            return out
        first, last = occupied[0], occupied[-1] + 1
        count = int(round((last - first) * params["missing_fraction"]))
        span = slice(last - count, None) if params["from_end"] else slice(None, first + count)
        index = [slice(None)] * 3
        index[axis] = span
        if count:
            out[(channel, *index)] = 0.0
        return out

    def describe(self, severity):
        return f"{100 * self.physical(severity):.0f}%"


class Misregistration(Perturbation):
    name, title = "misregistration", "Misregistration"
    quantity, unit = "offset between sequences", " mm"
    min_channels = 2
    maximum = 20.0

    def __init__(self, maximum=None, channel: int | None = None):
        super().__init__(maximum)
        self.channel = channel

    def draw(self, sample, rng):
        channel = int(rng.integers(0, sample.image.shape[0]))
        return {
            "channel": channel if self.channel is None else self.channel,
            "direction": _unit_vector(rng).tolist(),
            "axis": _unit_vector(rng).tolist(),
        }

    def at(self, severity, drawn, sample):
        magnitude = self.physical(severity)
        return {
            "channel": drawn["channel"],
            "channel_name": sample.channel_name(drawn["channel"]),
            "translation_mm": _round(np.array(drawn["direction"]) * magnitude),
            "rotation_deg": _round(np.array(drawn["axis"]) * magnitude / 2),
        }

    def apply(self, sample, params):
        out = np.array(sample.image)
        channel = params["channel"]
        out[channel] = resample_rigid(
            sample.image[channel],
            params["rotation_deg"],
            params["translation_mm"],
            sample.spacing,
            _fill_mode(sample.image),
        )
        return out


class Rotation3D(Perturbation):
    name, title = "rotation", "Head rotation"
    quantity, unit = "head tilt", "°"
    spatial = True
    maximum = 60.0

    def draw(self, sample, rng):
        return {"axis": _unit_vector(rng).tolist()}

    def at(self, severity, drawn, sample):
        return {"rotation_deg": _round(np.array(drawn["axis"]) * self.physical(severity))}

    def _warp(self, array, params, sample, mode):
        rotation, spacing = params["rotation_deg"], sample.spacing
        return np.stack([resample_rigid(c, rotation, (0, 0, 0), spacing, mode) for c in array])

    def apply(self, sample, params):
        return self._warp(sample.image, params, sample, _fill_mode(sample.image))

    def warp(self, masks, params, sample):
        return self._warp(masks.astype(np.float32), params, sample, "grid-constant") >= 0.5


class ContrastShift(Perturbation):
    """Gamma change: the tissue contrast of a different scanner or protocol."""

    name, title = "contrast", "Contrast shift"
    quantity, unit = "gamma", ""
    #: Natural log of gamma at severity 1.
    maximum = 1.6

    def draw(self, sample, rng):
        return {"sign": int(rng.choice([-1, 1]))}

    def at(self, severity, drawn, sample):
        return {"gamma": round(float(np.exp(drawn["sign"] * self.physical(severity))), 6)}

    def apply(self, sample, params):
        scale = signal_scale(sample.image).reshape(-1, *[1] * (sample.image.ndim - 1))
        unit = np.clip(sample.image / scale, 0, None)
        return (unit ** params["gamma"] * scale).astype(np.float32)

    def describe(self, severity):
        gamma = np.exp(self.physical(severity))
        return f"γ {1 / gamma:.2g} or {gamma:.2g}"

    def label(self, severity, params):
        return f"γ {params['gamma']:.2f}"
