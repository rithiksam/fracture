/** The few fields of a NIfTI-1 file that Fracture's own server writes. */
export interface Volume {
  data: Uint8Array;
  size: [number, number, number];
  frames: number;
  /** Voxel to millimeter, row by row. */
  affine: number[][];
}

export async function loadVolume(url: string): Promise<Volume> {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`${url} could not be loaded (${response.status})`);
  const packed = new Uint8Array(await response.arrayBuffer());
  const zipped = packed[0] === 0x1f && packed[1] === 0x8b;
  const buffer = zipped
    ? await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
    : packed.buffer;
  const view = new DataView(buffer);
  const dim = (i: number) => view.getInt16(40 + 2 * i, true);
  if (view.getInt16(70, true) !== 2) throw new Error("Expected an 8-bit volume");
  const size: [number, number, number] = [dim(1), dim(2), dim(3)];
  const frames = Math.max(1, dim(0) > 3 ? dim(4) : 1);
  const affine = [0, 1, 2].map((r) => [0, 1, 2, 3].map((c) => view.getFloat32(280 + 16 * r + 4 * c, true)));
  const start = view.getFloat32(108, true);
  return { data: new Uint8Array(buffer, start, size[0] * size[1] * size[2] * frames), size, frames, affine };
}
