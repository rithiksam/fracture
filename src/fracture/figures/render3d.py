"""A small volume renderer: ray-marched isosurfaces in plain torch, no graphics stack.

The brain is drawn as a thin glass shell so that what happens inside stays visible. Opacity
comes from the viewing angle (edges are denser, as in real glass), and solid structures get
diffuse light, a rim light and ambient occlusion sampled from their own distance field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage

from .style import FILM, rgb


@dataclass
class Surface:
    mask: np.ndarray
    color: str
    #: 1 is solid; below that the surface is glass with this peak opacity.
    opacity: float = 1.0
    smoothing: float = 0.8


def _rotation(azimuth: float, elevation: float) -> np.ndarray:
    """Rows are the camera's right, up and towards-viewer axes in RAS coordinates."""
    a, e = np.radians(azimuth), np.radians(elevation)
    towards = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    right = np.array([-np.cos(a), np.sin(a), 0.0])
    return np.stack([right, np.cross(towards, right), towards])


class _Field:
    def __init__(self, values: np.ndarray, extent: np.ndarray, center: np.ndarray):
        self.data = torch.from_numpy(values.astype(np.float32))[None, None]
        self.extent = torch.tensor(extent, dtype=torch.float32)
        self.center = torch.tensor(center, dtype=torch.float32)

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        # grid_sample wants coordinates in (z, y, x) order of the array, scaled to [-1, 1].
        grid = ((points + self.center) / self.extent * 2).flip(-1)[None, None, None]
        out = torch.nn.functional.grid_sample(
            self.data, grid, align_corners=False, padding_mode="zeros"
        )
        return out.reshape(points.shape[:-1])

    def normal(self, points: torch.Tensor, step: float) -> torch.Tensor:
        offsets = torch.eye(3) * step
        gradient = torch.stack([self(points + o) - self(points - o) for o in offsets], -1)
        return -torch.nn.functional.normalize(gradient, dim=-1)


@dataclass
class _Hit:
    """One surface crossing per pixel, sparse: ``where`` indexes the flattened picture."""

    where: torch.Tensor
    depth: torch.Tensor
    paint: torch.Tensor
    cover: torch.Tensor


def _trace(
    surface: Surface, spacing, extent, center, axes, radius: float, pixels: int
) -> list[_Hit]:
    """March rays through one surface, skipping everything outside its bounding sphere."""
    values = surface.mask.astype(np.float32)
    smooth = ndimage.gaussian_filter(values, surface.smoothing)
    if not (smooth > 0.5).any():
        smooth = np.maximum(smooth, values * 0.75)  # keep structures of a few voxels
    inside = np.argwhere(smooth > 0.35)
    if not len(inside):
        return []
    points = (inside + 0.5) * np.array(spacing) - extent / 2 - center
    middle = (points.min(0) + points.max(0)) / 2
    voxel = float(np.mean(spacing))
    reach = float(np.linalg.norm(points - middle, axis=1).max()) + 2 * voxel

    field = _Field(smooth, extent, center)
    base, up = torch.tensor(rgb(surface.color)), axes
    line = torch.linspace(-radius, radius, pixels)
    v, u = torch.meshgrid(line.flip(0), line, indexing="ij")
    plane = torch.stack([u.reshape(-1), v.reshape(-1)], -1)
    target = torch.tensor(up.numpy() @ middle, dtype=torch.float32)
    where = ((plane - target[:2]).pow(2).sum(-1) < reach**2).nonzero(as_tuple=True)[0]
    origins = plane[where] @ up[:2]
    towards = up[2]

    solid = surface.opacity >= 1
    stride = (0.45 if solid else 0.8) * voxel
    depths = torch.arange(float(target[2]) + reach, float(target[2]) - reach - stride, -stride)
    key = torch.nn.functional.normalize(0.5 * up[0] + 0.8 * up[1] + 0.7 * up[2], dim=0)
    half = torch.nn.functional.normalize(key + towards, dim=0)
    alive = torch.arange(len(where))
    count = torch.zeros(len(where), dtype=torch.int64)
    previous = field(origins + towards * depths[0])
    hits = []
    for d in depths[1:]:
        current = field(origins[alive] + towards * d)
        crossing = ((previous < 0.5) != (current < 0.5)).nonzero(as_tuple=True)[0]
        if crossing.numel():
            f0, f1 = previous[crossing], current[crossing]
            at = d + stride * (f1 - 0.5) / (f1 - f0)
            spot = origins[alive[crossing]] + towards * at[:, None]
            normal = field.normal(spot, 0.75 * voxel)
            facing = (normal @ towards).abs().clamp(0, 1)
            light = (normal @ key).clamp(0, 1)
            gloss = (normal @ half).clamp(0, 1)
            if solid:
                blocked = sum(field(spot + normal * r * voxel) for r in (1.5, 3.0, 5.0)) / 3
                shade = (0.34 + 0.74 * light) * (1 - 0.75 * blocked).clamp(0.25, 1)
                shade = shade + 0.35 * (1 - facing) ** 3
                paint = base * shade[:, None] + 0.28 * gloss[:, None] ** 40
                cover = torch.ones_like(at)
            else:
                paint = base * (0.72 + 0.4 * light[:, None])
                cover = surface.opacity * (0.05 + 0.95 * (1 - facing) ** 2.2) + 0.16 * gloss**30
            hits.append(_Hit(where[alive[crossing]], at, paint.clamp(0, 1), cover.clamp(0, 1)))
            count[alive[crossing]] += 1
        previous = current
        finished = count[alive] >= (1 if solid else 4)
        if finished.any():
            alive, previous = alive[~finished], previous[~finished]
            if not len(alive):
                break
    return hits


def render(
    scenes: list[list[Surface]],
    spacing: tuple[float, ...],
    azimuth: float = 35,
    elevation: float = 18,
    size: int = 900,
    background: str = FILM,
    quality: int = 2,
) -> list[np.ndarray]:
    """Render scenes with one shared camera to ``(size, size, 3)`` images in ``[0, 1]``.

    A surface object that appears in several scenes is traced once.
    """
    everything = [s for scene in scenes for s in scene]
    extent = np.array(everything[0].mask.shape) * np.array(spacing)
    occupied = np.any([s.mask for s in everything], axis=0)
    center = (np.array(ndimage.center_of_mass(occupied)) + 0.5) * spacing - extent / 2
    corners = (np.argwhere(occupied) + 0.5) * np.array(spacing) - extent / 2 - center
    axes = torch.tensor(_rotation(azimuth, elevation), dtype=torch.float32)
    flat = corners @ axes[:2].numpy().T
    radius = float(np.abs(flat).max()) * 1.12

    pixels = size * quality
    traced: dict[int, list[_Hit]] = {}
    for surface in everything:
        if id(surface) not in traced:
            traced[id(surface)] = _trace(surface, spacing, extent, center, axes, radius, pixels)

    line = torch.linspace(-1, 1, pixels)
    glow = torch.exp(-1.6 * (line[:, None] ** 2 + line[None] ** 2))[..., None]
    plain = torch.tensor(rgb(background)) + 0.05 * glow * torch.tensor(rgb("#A2A4AB"))
    pictures = []
    for scene in scenes:
        hits = [(h, rank) for rank, s in enumerate(scene) for h in traced[id(s)]]
        color = plain.reshape(-1, 3).clone()
        if hits:
            where = torch.cat([h.where for h, _ in hits])
            # Neighboring surfaces touch exactly. Later ones win those ties, as polygon offset does.
            depth = torch.cat([h.depth + 0.15 * float(min(spacing)) * rank for h, rank in hits])
            paint = torch.cat([h.paint for h, _ in hits])
            cover = torch.cat([h.cover for h, _ in hits])
            # Far to near within each pixel, then blend the n-th layer of all pixels at once.
            order = depth.argsort(stable=True)
            order = order[where[order].argsort(stable=True)]
            where, paint, cover = where[order], paint[order], cover[order]
            first = torch.ones(len(where), dtype=torch.bool)
            first[1:] = where[1:] != where[:-1]
            starts = first.nonzero(as_tuple=True)[0]
            layer = torch.arange(len(where)) - starts[first.cumsum(0) - 1]
            for n in range(int(layer.max()) + 1):
                now = layer == n
                a = cover[now, None]
                color[where[now]] = color[where[now]] * (1 - a) + paint[now] * a
        picture = color.clamp(0, 1).reshape(pixels, pixels, 3).permute(2, 0, 1)[None]
        picture = torch.nn.functional.avg_pool2d(picture, quality)
        pictures.append(picture[0].permute(1, 2, 0).numpy())
    return pictures
