/** Ray-marches one brain: the cortex from the clean scan, cut open on the scan the network got. */
export const VERTEX = `#version 300 es
void main() {
  vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;

export const FRAGMENT = `#version 300 es
precision highp float;
precision highp sampler3D;

uniform vec2 uSize;        // drawing buffer, pixels
uniform vec2 uJitter;      // sub-pixel offset of this frame
uniform vec2 uShift;       // where the brain sits, in units of the shorter side
uniform float uSeed;
uniform float uZoom;
uniform mat3 uCamera;      // columns: right, up, towards the viewer
uniform float uDistance;   // mm
uniform vec3 uGround, uHolds, uBreak, uInvented, uBefore;

uniform sampler3D uSurface, uMask, uClean, uScanA, uScanB, uCodesA, uCodesB;
uniform mat4 uToSurface, uToScan, uToCodes;   // mm to texture coordinates
uniform vec3 uLow, uHigh;           // bounds of the brain, mm
uniform vec3 uTumorLow, uTumorHigh; // bounds of everything predicted or annotated, mm
uniform vec3 uCorner, uSide;        // the removed octant: its corner and which way it opens
uniform float uMix, uGlass, uBlock, uLevel;

out vec4 color;

vec3 grid(mat4 to, vec3 p) { return (to * vec4(p, 1.0)).xyz; }
float tissue(vec3 p) { return texture(uSurface, grid(uToSurface, p)).r; }
vec2 mask(vec3 p) { return texture(uMask, grid(uToScan, p)).rg; }
float scan(vec3 p) {
  vec3 g = grid(uToScan, p);
  return mix(texture(uScanA, g).r, texture(uScanB, g).r, uMix);
}
// Trilinear sampling blurs a 2 mm scan on a large screen; a Catmull-Rom kernel keeps its edges.
// Eight linear taps stand in for the 64 voxels it covers.
float crisp(sampler3D from, vec3 g) {
  vec3 size = vec3(textureSize(from, 0)), at = g * size - 0.5, f = fract(at), base = floor(at);
  vec3 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec3 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
  // Middle pair as one linear tap, outer pair as single taps, axis by axis; corners are dropped.
  vec3 w12 = w1 + w2, middle = (base + w2 / w12 + 0.5) / size;
  vec3 before = (base - 0.5) / size, after = (base + 2.5) / size;
  float sum = w12.x * w12.y * w12.z * textureLod(from, middle, 0.0).r;
  float total = w12.x * w12.y * w12.z;
  #define TAP(place, weight) { float w = weight; sum += w * textureLod(from, place, 0.0).r; total += w; }
  TAP(vec3(before.x, middle.yz), w0.x * w12.y * w12.z)
  TAP(vec3(after.x, middle.yz), w3.x * w12.y * w12.z)
  TAP(vec3(middle.x, before.y, middle.z), w12.x * w0.y * w12.z)
  TAP(vec3(middle.x, after.y, middle.z), w12.x * w3.y * w12.z)
  TAP(vec3(middle.xy, before.z), w12.x * w12.y * w0.z)
  TAP(vec3(middle.xy, after.z), w12.x * w12.y * w3.z)
  return clamp(sum / total, 0.0, 1.0);
}
float film(vec3 p) {
  vec3 g = grid(uToScan, p);
  return uMix < 0.004 ? crisp(uScanA, g) : mix(crisp(uScanA, g), crisp(uScanB, g), uMix);
}
vec4 codes(vec3 p) {
  vec3 g = grid(uToCodes, p);
  return mix(textureLod(uCodesA, g, 0.0), textureLod(uCodesB, g, 0.0), uMix);
}
vec4 spread(vec3 p, float level) {
  vec3 g = grid(uToCodes, p);
  return mix(textureLod(uCodesA, g, level), textureLod(uCodesB, g, level), uMix);
}
// The largest of the masks: where two of them meet it dips, which draws the crack between them.
float body(vec4 c) { return max(max(c.r, c.g), max(c.b, c.a * 0.9)); }
float body(vec3 p) { return body(codes(p)); }

bool removed(vec3 p) { return all(greaterThan((p - uCorner) * uSide, vec3(0.0))); }

vec2 box(vec3 from, vec3 along, vec3 low, vec3 high) {
  vec3 a = (low - from) / along, b = (high - from) / along;
  vec3 near = min(a, b), far = max(a, b);
  return vec2(max(max(near.x, near.y), near.z), min(min(far.x, far.y), far.z));
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)) + uSeed) * 43758.5453); }

vec3 paint(vec4 c) {
  vec4 w = pow(max(c, 0.0001), vec4(6.0));
  return (uHolds * w.r + uBreak * w.g + uInvented * w.b + uBefore * w.a) / (w.r + w.g + w.b + w.a);
}
vec3 spill(vec3 p) {
  vec4 near = spread(p, 1.6), far = spread(p, 3.0);
  vec4 c = near * 0.35 + far * 0.8;
  return uHolds * c.r * 0.55 + uBreak * c.g * 1.15 + uInvented * c.b * 0.8;
}

vec3 cortex(vec3 p, vec3 n, vec3 view, vec3 key) {
  // The damage the scan took just below the surface, as a tint. A clean scan leaves none.
  vec3 below = p - n * 3.0;
  float harm = scan(below) - textureLod(uClean, grid(uToScan, below), 0.0).r;
  float open = 0.0;
  for (float r = 1.5; r < 9.0; r *= 1.75) open += smoothstep(uLevel * 0.5, uLevel * 1.1, tissue(p + n * r));
  float cavity = clamp(1.0 - open * 0.27, 0.12, 1.0);
  float light = max(dot(n, key), 0.0), facing = max(dot(n, view), 0.0);
  float fill = 0.5 + 0.5 * dot(n, uCamera[1]);
  float gloss = pow(max(dot(n, normalize(key + view)), 0.0), 38.0);
  vec3 base = vec3(0.90, 0.875, 0.85) * clamp(1.0 + 1.7 * harm, 0.12, 1.9);
  vec3 lit = base * (0.07 + 0.10 * fill + 0.60 * light) * mix(vec3(0.42, 0.33, 0.33), vec3(1.0), cavity) * cavity;
  lit += 0.10 * gloss * cavity + vec3(0.62, 0.68, 0.78) * pow(clamp(1.0 - facing, 0.0, 1.0), 3.5) * 0.42 * cavity;
  return lit + spill(p) * 0.9 * cavity;
}

vec3 cut(vec3 p, vec3 n) {
  vec3 inside = abs(p - uCorner);
  // Only the two other planes matter for the crease; the distance to its own plane is zero.
  vec3 away = mix(inside, vec3(1e3), step(0.5, abs(n)));
  float crease = 1.0 - 0.34 * exp(-min(min(away.x, away.y), away.z) / 5.0);
  float value = film(p);
  float level = abs(n.z) > 0.5 ? 1.0 : abs(n.x) > 0.5 ? 0.88 : 0.94;
  vec3 shown = mix(uGround * 1.15, vec3(0.97, 0.96, 0.94), pow(value, 0.86)) * level * crease;
  vec4 c = codes(p);
  float here = body(c);
  shown = mix(shown, paint(c), 0.62 * smoothstep(0.40, 0.48, here));
  return shown * (1.0 - 0.35 * clamp(here * 2.0, 0.0, 1.0)) + spill(p) * 0.34;
}

/** The prediction as a solid. Returns its color and depth; depth stays at 1e9 for a miss. */
vec4 prediction(vec3 from, vec3 along, vec3 key, float limit, float noise, out vec3 glow) {
  glow = vec3(0.0);
  vec2 reach = box(from, along, uTumorLow, uTumorHigh);
  float stop = min(reach.y, limit), dt = 0.8;
  float start = max(reach.x, 0.0);
  if (stop <= start) return vec4(0.0, 0.0, 0.0, 1e9);
  float t = start + dt * noise;
  for (int i = 0; i < 240 && t < stop; i++) {
    vec3 p = from + along * t;
    if (body(p) > 0.46) {
      float a = t - dt, b = t;
      for (int k = 0; k < 7; k++) { float m = 0.5 * (a + b); if (body(from + along * m) > 0.46) b = m; else a = m; }
      p = from + along * b;
      vec3 e = vec3(1.3, 0.0, 0.0);
      vec3 n = -normalize(vec3(body(p + e.xyy) - body(p - e.xyy), body(p + e.yxy) - body(p - e.yxy), body(p + e.yyx) - body(p - e.yyx)) + 1e-6);
      vec4 c = codes(p);
      vec3 base = paint(c);
      float light = max(dot(n, key), 0.0), facing = clamp(dot(n, -along), 0.0, 1.0);
      float gloss = pow(max(dot(n, normalize(key - along)), 0.0), 60.0);
      float crack = smoothstep(0.5, 1.0, min(c.r, c.g) / max(max(c.r, c.g), 0.001));
      float blocked = (body(p + n * 3.5) + body(p + n * 7.0)) * 0.42;
      vec3 lit = base * (0.40 + 0.86 * light) * clamp(1.0 - blocked, 0.42, 1.0);
      lit += base * pow(1.0 - facing, 2.4) * 0.5 + 0.38 * gloss;
      return vec4(mix(lit, uBreak * 0.16, crack * 0.8), b);
    }
    vec4 s = spread(p, 2.2);
    glow += (uHolds * s.r * 0.45 + uBreak * s.g * 1.1 + uInvented * s.b * 0.8) * 0.0075 * dt;
    t += dt;
  }
  return vec4(0.0, 0.0, 0.0, 1e9);
}

void main() {
  float unit = min(uSize.x, uSize.y);
  vec2 at = (gl_FragCoord.xy + uJitter - 0.5 * uSize) / unit - uShift;
  vec3 view = uCamera[2];
  vec3 from = view * uDistance;
  vec3 along = normalize(uCamera * vec3(at * uZoom, -1.0));
  along = mix(along, vec3(1e-5), lessThan(abs(along), vec3(1e-5)));
  vec3 key = normalize(uCamera * vec3(-0.55, 0.72, 0.52));

  float halo = exp(-dot(at, at) * 5.5);
  vec3 back = uGround + vec3(0.030, 0.034, 0.044) * halo;
  float noise = hash(gl_FragCoord.xy);

  vec2 span = box(from, along, uLow, uHigh);
  vec3 glassy = vec3(0.0);
  float through = 1.0, solid = 1e9;
  vec3 result = back, glow = vec3(0.0);
  // Through glass the prediction is always in view, and hides the folds behind it.
  if (uGlass > 0.5) {
    vec4 found = prediction(from, along, key, 1e9, noise, glow);
    if (found.w < 1e8) { result = found.rgb; span.y = min(span.y, found.w); }
  }

  if (span.y > max(span.x, 0.0)) {
    float t = max(span.x, 0.0);
    bool wasRemoved = false, inside = false;
    for (int i = 0; i < 260 && t < span.y; i++) {
      vec3 p = from + along * t;
      if (uGlass < 0.5 && removed(p)) {
        // Jump to where the ray leaves the octant; whatever is there is a cut face.
        vec3 leave = (uCorner - p) / along;
        vec3 ahead = mix(vec3(1e9), leave, lessThan(along * uSide, vec3(0.0)));
        float jump = min(min(ahead.x, ahead.y), ahead.z);
        t += jump + 0.002;
        if (t > span.y) break;
        vec3 q = from + along * t;
        if (uBlock > 0.5 || mask(q).r > 0.5) {
          vec3 n = jump == ahead.x ? vec3(uSide.x, 0, 0) : jump == ahead.y ? vec3(0, uSide.y, 0) : vec3(0, 0, uSide.z);
          solid = t;
          result = cut(q, n);
          break;
        }
        continue;
      }
      if (uBlock > 0.5) {
        vec3 middle = (uLow + uHigh) * 0.5, reach = (uHigh - uLow) * 0.5;
        vec3 face = abs((p - middle) / reach);
        vec3 n = face.x > face.y && face.x > face.z ? vec3(1, 0, 0) : face.y > face.z ? vec3(0, 1, 0) : vec3(0, 0, 1);
        solid = t;
        result = cut(p + along * 0.3, n);
        break;
      }
      float clear = mask(p).g * 64.0;
      if (clear > 2.5) { t += clear - 1.5; inside = false; continue; }
      float here = tissue(p);
      if (here > uLevel && !inside) {
        float a = t - 0.6, b = t;
        for (int k = 0; k < 5; k++) { float m = 0.5 * (a + b); if (tissue(from + along * m) > uLevel) b = m; else a = m; }
        p = from + along * b;
        vec3 e = vec3(0.9, 0.0, 0.0);
        vec3 n = -normalize(vec3(tissue(p + e.xyy) - tissue(p - e.xyy), tissue(p + e.yxy) - tissue(p - e.yxy), tissue(p + e.yyx) - tissue(p - e.yyx)) + 1e-6);
        if (uGlass < 0.5) { solid = b; result = cortex(p, n, -along, key); break; }
        float facing = abs(dot(n, along));
        float edge = pow(clamp(1.0 - facing, 0.0, 1.0), 2.4);
        float gloss = pow(max(dot(n, normalize(key - along)), 0.0), 46.0);
        float cover = clamp(0.035 + 0.42 * edge + 0.35 * gloss, 0.0, 0.8);
        glassy += through * cover * (vec3(0.60, 0.66, 0.74) * (0.55 + 0.6 * max(dot(n, key), 0.0)) + 0.4 * gloss + spill(p) * 2.0);
        through *= 1.0 - cover;
        inside = true;
        if (through < 0.08) break;
      }
      if (here < uLevel * 0.9) inside = false;
      t += uGlass > 0.5 ? 0.9 : 0.55;
    }
  }

  if (uGlass < 0.5) {
    vec4 found = prediction(from, along, key, solid + 0.4, noise, glow);
    if (found.w < 1e8) result = found.rgb;
  }
  result = result * through + glassy + glow;
  result += (noise - 0.5) / 255.0;
  color = vec4(result, 1.0);
}`;

/** Copies the accumulated picture to the canvas. */
export const COPY = `#version 300 es
precision highp float;
uniform sampler2D uPicture;
uniform vec2 uSize;
out vec4 color;
void main() {
  vec3 c = texture(uPicture, gl_FragCoord.xy / uSize).rgb;
  color = vec4(clamp(c, 0.0, 1.0), 1.0);
}`;
