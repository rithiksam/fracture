import type { Volume } from "./nifti";

export type Size = [number, number, number];

/** In-place [1 2 1] blur along each axis, for interleaved channels. */
function soften(values: Uint8Array, [nx, ny, nz]: Size, channels = 1): void {
  const line = new Uint8Array(Math.max(nx, ny, nz));
  const run = (start: number, step: number, count: number) => {
    for (let i = 0, at = start; i < count; i++, at += step) line[i] = values[at]!;
    for (let i = 0, at = start; i < count; i++, at += step)
      values[at] = (line[i ? i - 1 : 0]! + 2 * line[i]! + line[i < count - 1 ? i + 1 : i]! + 2) >> 2;
  };
  const [dx, dy, dz] = [channels, nx * channels, nx * ny * channels];
  for (let c = 0; c < channels; c++) {
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) run(z * dz + y * dy + c, dx, nx);
    for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++) run(z * dz + x * dx + c, dy, ny);
    for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) run(y * dy + x * dx + c, dz, nz);
  }
}

export interface Box {
  low: Size;
  size: Size;
}

/** Soft masks of one frame's error codes inside a box: correct, lost, invented, wrong before. */
export function masks(codes: Uint8Array, [nx, ny]: Size, { low, size }: Box): Uint8Array {
  const [w, h, d] = size;
  const out = new Uint8Array(w * h * d * 4);
  let any = false;
  for (let z = 0; z < d; z++)
    for (let y = 0; y < h; y++)
      for (let x = 0, from = low[0] + nx * (y + low[1] + ny * (z + low[2])); x < w; x++, from++) {
        const code = codes[from]!;
        if (!code) continue;
        out[(x + w * (y + h * z)) * 4 + Math.min(code, 4) - 1] = 255;
        any = true;
      }
  if (any) soften(out, size, 4);
  return out;
}

/** Where the brain is (red) and how far every point is from it, in units of 1/4 mm (green). */
export function brainMask(clean: Uint8Array, size: Size, voxel: number): Uint8Array {
  const [nx, ny, nz] = size;
  const inside = new Uint8Array(clean.length);
  for (let i = 0; i < clean.length; i++) inside[i] = clean[i] ? 255 : 0;
  soften(inside, size);
  const far = new Float32Array(clean.length);
  for (let i = 0; i < far.length; i++) far[i] = inside[i]! > 8 ? 0 : 1e6;
  // Sweeping each axis both ways gives city-block distance; divided by the square root of three it
  // never exceeds the true one, so a ray can jump that far without passing through the surface.
  const sweep = (start: number, step: number, count: number) => {
    for (let i = 1, at = start + step; i < count; i++, at += step) if (far[at - step]! + 1 < far[at]!) far[at] = far[at - step]! + 1;
    for (let i = count - 2, at = start + step * i; i >= 0; i--, at -= step) if (far[at + step]! + 1 < far[at]!) far[at] = far[at + step]! + 1;
  };
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) sweep(nx * (y + ny * z), 1, nx);
  for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++) sweep(x + nx * ny * z, nx, ny);
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) sweep(x + nx * y, nx * ny, nz);
  const out = new Uint8Array(clean.length * 2);
  for (let i = 0; i < clean.length; i++) {
    out[2 * i] = inside[i]!;
    out[2 * i + 1] = Math.min(255, (far[i]! / 1.733) * voxel * 4);
  }
  return out;
}

export interface Extent {
  low: number[];
  high: number[];
  middle: number[];
}

/** First and last voxel along each axis, and the mean, of those that pass a test in any frame. */
export function occupied(volume: Volume, test: (value: number) => boolean, frames = volume.frames): Extent | null {
  const [nx, ny, nz] = volume.size;
  const low = [1e9, 1e9, 1e9], high = [-1, -1, -1], sum = [0, 0, 0];
  let n = 0, at = 0;
  for (let f = 0; f < frames; f++)
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
          if (!test(volume.data[at++]!)) continue;
          if (x < low[0]!) low[0] = x;
          if (y < low[1]!) low[1] = y;
          if (z < low[2]!) low[2] = z;
          if (x > high[0]!) high[0] = x;
          if (y > high[1]!) high[1] = y;
          if (z > high[2]!) high[2] = z;
          sum[0]! += x;
          sum[1]! += y;
          sum[2]! += z;
          n++;
        }
  return n ? { low, high, middle: sum.map((s) => s / n) } : null;
}

export const toMillimeters = (affine: number[][], v: number[]) =>
  affine.map((row) => row[0]! * v[0]! + row[1]! * v[1]! + row[2]! * v[2]! + row[3]!);

/** Voxel bounds as bounds in mm, relative to a center. */
export function measured(voxels: Extent, affine: number[][], center = [0, 0, 0]): Extent {
  const a = toMillimeters(affine, voxels.low.map((v) => v - 0.5));
  const b = toMillimeters(affine, voxels.high.map((v) => v + 0.5));
  return {
    low: a.map((v, i) => Math.min(v, b[i]!) - center[i]!),
    high: a.map((v, i) => Math.max(v, b[i]!) - center[i]!),
    middle: toMillimeters(affine, voxels.middle).map((v, i) => v - center[i]!),
  };
}
