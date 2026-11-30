// Rendering: walls and a faint field glow, then one quad per live particle.
// CA, CB, CC (colour projections of the chemistry) are prepended by the host.
struct V { cam: vec2f, scale: vec2f, viewport: vec2f, pointPx: f32, fieldGain: f32 }
@group(0) @binding(0) var<uniform> v: V;

fn hsv(h: f32, s: f32, val: f32) -> vec3f {
  let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3f(h) + k) * 6.0 - 3.0);
  return val * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), s);
}

// ---------- background: walls + faint field glow ----------
@group(0) @binding(1) var f0: texture_2d<f32>;
@group(0) @binding(2) var f1: texture_2d<f32>;
@group(0) @binding(3) var f2: texture_2d<f32>;
@group(0) @binding(4) var f3: texture_2d<f32>;
@group(0) @binding(5) var walls: texture_2d<f32>;

@vertex
fn bgVS(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var tri = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(tri[vi], 0.0, 1.0);
}
@fragment
fn bgFS(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let s = fc.xy / v.viewport * 2.0 - 1.0;
  let d = s / v.scale;
  if (abs(d.x) > GF * 0.5 || abs(d.y) > GF * 0.5) { return vec4f(0.015, 0.015, 0.02, 1.0); }
  let w = v.cam + d;
  let c = wrapCell(vec2i(floor(w)));
  if (textureLoad(walls, c, 0).r > 0.5) { return vec4f(0.45, 0.45, 0.47, 1.0); }
  if (v.fieldGain <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  var fv = array<vec4f, 4>(textureLoad(f0, c, 0), textureLoad(f1, c, 0), textureLoad(f2, c, 0), textureLoad(f3, c, 0));
  var col = vec3f(0.0);
  for (var k = 0u; k < 15u; k++) {
    col += hsv(f32(k) * 0.0625 + 0.03, 0.85, 1.0) * fv[k >> 2u][k & 3u];
  }
  col = vec3f(1.0) - exp(-col * v.fieldGain);
  return vec4f(col * 0.5, 1.0);
}

// ---------- particles ----------
@group(1) @binding(0) var<storage, read> ps: array<P>;
@group(1) @binding(1) var<storage, read> gn: array<Gn>;
struct VO { @builtin(position) pos: vec4f, @location(0) col: vec3f, @location(1) uv: vec2f }

@vertex
fn ptVS(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  let p = ps[ii];
  if ((p.flags & 1u) == 0u) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  var corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let c = corners[vi];
  let d = (fract((p.pos - v.cam) / GF + 0.5) - 0.5) * GF;
  let ndc = d * v.scale * vec2f(1.0, -1.0);
  o.pos = vec4f(ndc + c * v.pointPx * 2.0 / v.viewport, 0.0, 1.0);
  o.uv = c;
  var ca = CA; var cb = CB; var cc = CC;
  var a = 0.0; var b = 0.0; var l = 0.0;
  for (var k = 0u; k < 4u; k++) {
    a += dot(gn[ii].e[k], ca[k]);
    b += dot(gn[ii].e[k], cb[k]);
    l += dot(gn[ii].v[k], cc[k]);
  }
  let hue = atan2(b, a) / 6.2831853 + 0.5;
  let sat = clamp(length(vec2f(a, b)) * 2.2, 0.12, 1.0);
  let val = (0.65 + 0.35 * clamp(p.energy * 2.0, 0.0, 1.0)) * (0.85 + 0.15 * tanh(l));
  o.col = hsv(hue, sat, val);
  return o;
}
@fragment
fn ptFS(i: VO) -> @location(0) vec4f {
  if (v.pointPx > 1.6 && dot(i.uv, i.uv) > 1.0) { discard; }
  return vec4f(i.col, 0.92);
}
