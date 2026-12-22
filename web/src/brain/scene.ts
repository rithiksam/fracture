import { type Extent, type Size, brainMask, masks, measured, occupied } from "./fields";
import type { Volume } from "./nifti";
import { COPY, FRAGMENT, VERTEX } from "./shader";

export interface SceneData {
  /** One 8-bit volume per severity: the scan as the network received it. */
  scans: Volume;
  /** One volume per severity with the error code of every voxel. */
  codes: Volume;
  /** The cortex from the clean scan, at the scanner's own resolution when it is known. */
  surface: Volume | null;
}

export interface Look {
  ground: string;
  holds: string;
  broken: string;
  invented: string;
  before: string;
}

type Matrix = Float32Array;
const rgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
const REFINE = 24;
/** Value of the surface volume at the surface itself, see fracture/anatomy.py. */
const LEVEL = 128 / 255;

/** Millimeters, relative to a center, to texture coordinates. Column-major for WebGL. */
function toTexture(affine: number[][], dimensions: Size, center: number[], from: Size = [0, 0, 0]): Matrix {
  const [a, b, c] = affine as [number[], number[], number[]];
  const m = [a[0]!, a[1]!, a[2]!, b[0]!, b[1]!, b[2]!, c[0]!, c[1]!, c[2]!] as const;
  const [p, q, r, s, t, u, v, w, x] = m;
  const det = p * (t * x - u * w) - q * (s * x - u * v) + r * (s * w - t * v);
  const inverse = [
    [t * x - u * w, r * w - q * x, q * u - r * t],
    [u * v - s * x, p * x - r * v, r * s - p * u],
    [s * w - t * v, q * v - p * w, p * t - q * s],
  ].map((row) => row.map((value) => value / det));
  const shift = [0, 1, 2].map((i) => center[i]! - affine[i]![3]!);
  const out = new Float32Array(16);
  for (let row = 0; row < 3; row++) {
    const size = dimensions[row]!;
    let offset = 0.5 - from[row]!;
    for (let col = 0; col < 3; col++) {
      out[col * 4 + row] = inverse[row]![col]! / size;
      offset += inverse[row]![col]! * shift[col]!;
    }
    out[12 + row] = offset / size;
  }
  out[15] = 1;
  return out;
}

export class BrainScene {
  azimuth = 0;
  elevation = 0.42;
  /** Position between severity steps; whole numbers are steps, the rest is interpolated. */
  position = 0;
  /** 0 is a whole brain, 1 is cut open down to the tumor. */
  open = 1;
  glass = false;
  shift: [number, number] = [0, 0];
  zoom = 1;

  private gl: WebGL2RenderingContext;
  private programs: { march: WebGLProgram; copy: WebGLProgram };
  private places = new Map<string, WebGLUniformLocation | null>();
  private scans: WebGLTexture[] = [];
  private codes: WebGLTexture[] = [];
  private surface: WebGLTexture | null = null;
  private mask: WebGLTexture | null = null;
  private picture: { texture: WebGLTexture; frame: WebGLFramebuffer; width: number; height: number } | null = null;
  private bounds: { brain: Extent; tumor: Extent } | null = null;
  private block = false;
  private maps: { surface: Matrix; scan: Matrix; codes: Matrix } | null = null;
  private samples = 0;
  private float: boolean;
  /** Share of full resolution while something moves; follows the speed of the graphics chip. */
  private detail = 0.75;
  private last = 0;

  constructor(private canvas: HTMLCanvasElement, private look: Look) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("It has no WebGL 2.");
    this.gl = gl;
    this.float = !!gl.getExtension("EXT_color_buffer_float");
    this.programs = { march: this.build(FRAGMENT), copy: this.build(COPY) };
    gl.bindVertexArray(gl.createVertexArray());
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  }

  /** Replaces what is shown. The camera only moves when the head is a different one. */
  load({ scans, codes, surface }: SceneData, turn = true): void {
    const gl = this.gl;
    for (const old of [this.surface, this.mask, ...this.scans, ...this.codes]) gl.deleteTexture(old);
    const count = scans.size[0] * scans.size[1] * scans.size[2];
    const clean = scans.data.subarray(0, count);
    this.block = !surface;
    const all: Extent = { low: [0, 0, 0], high: scans.size.map((n) => n - 1), middle: scans.size.map((n) => (n - 1) / 2) };
    const brain = (surface && occupied(scans, (v) => v > 0, 1)) || all;
    const absolute = measured(brain, scans.affine);
    const center = absolute.low.map((v, i) => (v + absolute.high[i]!) / 2);
    const marked = occupied(codes, (v) => v > 0) ?? brain;
    const truth = occupied(codes, (v) => v === 1 || v === 2 || v === 4 || v === 5, 1) ?? marked;
    this.bounds = {
      brain: measured(brain, scans.affine, center),
      tumor: { ...measured(marked, scans.affine, center), middle: measured(truth, scans.affine, center).middle },
    };
    // Only the neighborhood of the prediction needs masks. The margin leaves room for its glow.
    const low = marked.low.map((v) => Math.max(0, v - 8)) as Size;
    const size = marked.high.map((v, i) => Math.min(scans.size[i]! - 1, v + 8) - low[i]! + 1) as Size;
    const shell = surface ?? { size: [1, 1, 1] as Size, data: new Uint8Array(1), affine: scans.affine };
    this.maps = {
      surface: toTexture(shell.affine, shell.size, center),
      scan: toTexture(scans.affine, scans.size, center),
      codes: toTexture(scans.affine, size, center, low),
    };
    this.surface = this.volume(shell.size, gl.R8, gl.RED, shell.data);
    const voxel = Math.hypot(...scans.affine.map((row) => row[0]!));
    this.mask = this.volume(scans.size, gl.RG8, gl.RG, brainMask(clean, scans.size, voxel));
    this.scans = [];
    this.codes = [];
    for (let f = 0; f < scans.frames; f++) {
      const frame = [f * count, (f + 1) * count] as const;
      this.scans.push(this.volume(scans.size, gl.R8, gl.RED, scans.data.subarray(...frame)));
      this.codes.push(this.volume(size, gl.RGBA8, gl.RGBA, masks(codes.data.subarray(...frame), scans.size, { low, size }), true));
    }
    // Look at the tumor from its own side of the head, a little from behind or from the front.
    if (turn) this.azimuth = this.facing();
    this.touch();
  }

  facing(): number {
    const [x, y] = this.bounds!.tumor.middle as [number, number];
    return Math.atan2(x >= 0 ? 1 : -1, y >= 0 ? 0.38 : -0.32);
  }

  private build(fragment: string): WebGLProgram {
    const gl = this.gl;
    const program = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]] as const) {
      const shader = gl.createShader(kind)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? "The shader did not compile.");
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "The shader did not link.");
    return program;
  }

  private volume(size: number[], inner: number, format: number, data: Uint8Array, levels = false): WebGLTexture {
    const gl = this.gl;
    const texture = gl.createTexture();
    const [w, h, d] = size as [number, number, number];
    gl.bindTexture(gl.TEXTURE_3D, texture);
    const depth = levels ? Math.min(5, 1 + Math.floor(Math.log2(Math.max(w, h, d)))) : 1;
    gl.texStorage3D(gl.TEXTURE_3D, depth, inner, w, h, d);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, w, h, d, format, gl.UNSIGNED_BYTE, data);
    if (levels) gl.generateMipmap(gl.TEXTURE_3D);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, levels ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    for (const axis of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, axis, gl.CLAMP_TO_EDGE);
    return texture;
  }

  /** Forget the refined picture, because something changed. */
  touch(): void {
    this.samples = 0;
  }

  /** Draws one frame. Returns whether another one would improve the picture. */
  draw(now: number, moving: boolean): boolean {
    const gl = this.gl;
    if (!this.bounds) return false;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const full = [this.canvas.clientWidth * ratio, this.canvas.clientHeight * ratio].map((v) => Math.max(2, Math.round(v))) as [number, number];
    if (this.canvas.width !== full[0] || this.canvas.height !== full[1]) {
      [this.canvas.width, this.canvas.height] = full;
      this.samples = 0;
    }
    if (moving) {
      const spent = now - this.last;
      if (spent > 4 && spent < 400) this.detail = Math.min(1, Math.max(0.3, this.detail * (spent > 26 ? 0.93 : spent < 18 ? 1.03 : 1)));
    }
    this.last = now;
    const scale = moving ? this.detail : 1;
    const [width, height] = full.map((v) => Math.max(2, Math.round(v * scale))) as [number, number];
    if (!this.picture || this.picture.width !== width || this.picture.height !== height) this.resize(width, height);
    if (moving) this.samples = 0;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.picture!.frame);
    gl.viewport(0, 0, width, height);
    this.march(width, height);
    const blend = this.float && this.samples > 0;
    if (blend) {
      gl.enable(gl.BLEND);
      gl.blendColor(0, 0, 0, 1 / (this.samples + 1));
      gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.BLEND);
    this.samples++;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, full[0], full[1]);
    gl.useProgram(this.programs.copy);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.picture!.texture);
    gl.uniform1i(this.at(this.programs.copy, "uPicture"), 0);
    gl.uniform2f(this.at(this.programs.copy, "uSize"), full[0], full[1]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return this.float && this.samples < REFINE;
  }

  private resize(width: number, height: number): void {
    const gl = this.gl;
    if (this.picture) {
      gl.deleteTexture(this.picture.texture);
      gl.deleteFramebuffer(this.picture.frame);
    }
    const texture = gl.createTexture(), frame = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, this.float ? gl.RGBA16F : gl.RGBA8, width, height);
    for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, f, gl.LINEAR);
    for (const f of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, f, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    this.picture = { texture, frame, width, height };
    this.samples = 0;
  }

  private at(program: WebGLProgram, name: string): WebGLUniformLocation | null {
    const key = `${program === this.programs.copy ? "copy" : "march"}.${name}`;
    if (!this.places.has(key)) this.places.set(key, this.gl.getUniformLocation(program, name));
    return this.places.get(key)!;
  }

  /** The removed octant: its corner sits behind most of the tumor, seen from the tumor's side. */
  private corner(): { corner: number[]; side: number[] } {
    const { brain, tumor } = this.bounds!;
    const side = [tumor.middle[0]! >= 0 ? 1 : -1, tumor.middle[1]! >= 0 ? 1 : -1, 1];
    const corner = side.map((s, i) => {
      const outer = s > 0 ? brain.high[i]! + 2 : brain.low[i]! - 2;
      const inner = s > 0 ? tumor.low[i]! : tumor.high[i]!;
      const target = tumor.middle[i]! + (inner - tumor.middle[i]!) * 0.62;
      return outer + (target - outer) * this.open;
    });
    return { corner, side };
  }

  private march(width: number, height: number): void {
    const { gl, look } = this;
    const program = this.programs.march;
    gl.useProgram(program);
    const u = (name: string) => this.at(program, name);
    const last = this.scans.length - 1;
    const low = Math.min(last, Math.max(0, Math.floor(this.position)));
    const high = Math.min(last, low + 1);
    const bind = (unit: number, name: string, texture: WebGLTexture) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_3D, texture);
      gl.uniform1i(u(name), unit);
    };
    bind(0, "uSurface", this.surface!);
    bind(1, "uMask", this.mask!);
    bind(2, "uScanA", this.scans[low]!);
    bind(3, "uScanB", this.scans[high]!);
    bind(4, "uCodesA", this.codes[low]!);
    bind(5, "uCodesB", this.codes[high]!);
    bind(6, "uClean", this.scans[0]!);

    const [a, e] = [this.azimuth, this.elevation];
    const towards = [Math.sin(a) * Math.cos(e), Math.cos(a) * Math.cos(e), Math.sin(e)];
    const right = [-Math.cos(a), Math.sin(a), 0];
    const up = [
      towards[1]! * right[2]! - towards[2]! * right[1]!,
      towards[2]! * right[0]! - towards[0]! * right[2]!,
      towards[0]! * right[1]! - towards[1]! * right[0]!,
    ];
    gl.uniformMatrix3fv(u("uCamera"), false, [...right, ...up, ...towards]);
    // Halton points: the refined picture is the average of many slightly shifted ones.
    const halton = (i: number, base: number) => {
      let [f, r] = [1, 0];
      for (; i > 0; i = Math.floor(i / base)) r += (f /= base) * (i % base);
      return r - 0.5;
    };
    const n = this.samples;
    gl.uniform2f(u("uJitter"), n ? halton(n, 2) : 0, n ? halton(n, 3) : 0);
    gl.uniform1f(u("uSeed"), n * 1.37);
    gl.uniform2f(u("uSize"), width, height);
    gl.uniform2f(u("uShift"), ...this.shift);
    const { brain, tumor } = this.bounds!;
    const radius = 0.5 * Math.hypot(...brain.high.map((v, i) => v - brain.low[i]!));
    const distance = radius * 4.2;
    gl.uniform1f(u("uDistance"), distance);
    gl.uniform1f(u("uZoom"), (2 * radius * 0.70) / distance / this.zoom);
    gl.uniform3fv(u("uGround"), rgb(look.ground));
    gl.uniform3fv(u("uHolds"), rgb(look.holds));
    gl.uniform3fv(u("uBreak"), rgb(look.broken));
    gl.uniform3fv(u("uInvented"), rgb(look.invented));
    gl.uniform3fv(u("uBefore"), rgb(look.before));
    gl.uniformMatrix4fv(u("uToSurface"), false, this.maps!.surface);
    gl.uniformMatrix4fv(u("uToScan"), false, this.maps!.scan);
    gl.uniformMatrix4fv(u("uToCodes"), false, this.maps!.codes);
    const grow = this.block ? 0 : 3;
    gl.uniform3fv(u("uLow"), brain.low.map((v) => v - grow));
    gl.uniform3fv(u("uHigh"), brain.high.map((v) => v + grow));
    gl.uniform3fv(u("uTumorLow"), tumor.low.map((v) => v - 5));
    gl.uniform3fv(u("uTumorHigh"), tumor.high.map((v) => v + 5));
    const { corner, side } = this.corner();
    gl.uniform3fv(u("uCorner"), corner);
    gl.uniform3fv(u("uSide"), side);
    gl.uniform1f(u("uMix"), Math.min(1, Math.max(0, this.position - low)));
    gl.uniform1f(u("uGlass"), this.glass ? 1 : 0);
    gl.uniform1f(u("uBlock"), this.block ? 1 : 0);
    gl.uniform1f(u("uLevel"), LEVEL);
  }

  dispose(): void {
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}
