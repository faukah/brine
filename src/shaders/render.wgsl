// Rendering: walls and a faint field glow, then one shaded ball per live particle, cut against its neighbours.
struct V { cam: vec2f, scale: vec2f, viewport: vec2f, radiusPx: f32, fieldGain: f32, paper: f32, motion: f32, p1: f32, p2: f32 }
const PAPER = vec3f(0.93, 0.915, 0.87);
@group(0) @binding(0) var<uniform> v: V;

fn hsv(h: f32, s: f32, val: f32) -> vec3f {
  let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3f(h) + k) * 6.0 - 3.0);
  return val * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), s);
}

// ---------- background: walls + faint field glow ----------
@group(0) @binding(1) var fld: texture_2d_array<f32>;
@group(0) @binding(2) var walls: texture_2d<f32>;

@vertex
fn bgVS(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var tri = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(tri[vi], 0.0, 1.0);
}
@fragment
fn bgFS(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let paper = v.paper > 0.5;
  let s = fc.xy / v.viewport * 2.0 - 1.0;
  let d = s / v.scale;
  if (abs(d.x) > GF * 0.5 || abs(d.y) > GF * 0.5) {
    return vec4f(select(vec3f(0.015, 0.015, 0.02), PAPER * 0.82, paper), 1.0);
  }
  let w = v.cam + d;
  let c = wrapCell(vec2i(floor(w)));
  if (textureLoad(walls, c, 0).r > 0.5) { return vec4f(select(vec3f(0.45, 0.45, 0.47), vec3f(0.3, 0.3, 0.32), paper), 1.0); }
  var col = vec3f(0.0);
  if (v.fieldGain > 0.0) {
    // every channel but presence, each in a hue of its own
    for (var l = 0u; l < L; l++) {
      let f = textureLoad(fld, c, l, 0);
      for (var m = 0u; m < 4u; m++) {
        let k = l * 4u + m;
        if (k < F - 1u) { col += hsv(f32(k) / f32(F) + 0.03, 0.85, 1.0) * f[m]; }
      }
    }
    col = (vec3f(1.0) - exp(-col * v.fieldGain)) * 0.5;
  }
  // on paper the field stains instead of glowing
  if (paper) {
    let m = max(col.r, max(col.g, col.b));
    return vec4f(PAPER * (vec3f(1.0) - (vec3f(m) - col) * 1.2 - vec3f(m) * 0.15), 1.0);
  }
  return vec4f(col, 1.0);
}

// ---------- particles ----------
@group(1) @binding(0) var<storage, read> ps: array<P>;
@group(1) @binding(1) var<storage, read> gn: array<Gn>;
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) col: vec3f,
  @location(1) uv: vec2f,
}

@vertex
fn ptVS(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  let p = ps[ii];
  if ((p.flags & 1u) == 0u) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  var corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let c = corners[vi];
  let d = (fract((p.pos - v.cam) / GF + 0.5) - 0.5) * GF;
  let ndc = d * v.scale * vec2f(1.0, -1.0);
  o.pos = vec4f(ndc + c * v.radiusPx * 2.0 / v.viewport, 0.0, 1.0);
  o.uv = c;
  // One colour each: which signals it calls on, since those decide the company it keeps, so a body of them
  // reads as one thing. Its line of descent only tints it.
  let val = 0.65 + 0.35 * clamp(p.energy * 2.0, 0.0, 1.0);
  var call = vec2f(0.0);
  var loud = 1e-3;
  for (var q = 0u; q < SIG; q++) {
    let vol = gn[ii].s[q >> 2u][q & 3u];
    let a = f32(q) * 6.2831853 / f32(SIG);
    call += vol * vec2f(cos(a), sin(a));
    loud += vol;
  }
  o.col = hsv(atan2(call.y, call.x) / 6.2831853 + 0.5 + 0.05 * (p.hue - 0.5), clamp(0.35 + length(call) / loud, 0.35, 1.0), val);
  // a bite that lands shows: the biter flashes white for the step
  if ((p.flags & 4u) != 0u) { o.col = mix(o.col, vec3f(1.0), 0.6); }
  // Or coloured by movement: which way it goes as the hue and how fast as the brightness, so that a body on
  // its way shows as one colour and whatever rests goes dark.
  if (v.motion > 0.5) {
    o.col = hsv(atan2(p.vel.y, p.vel.x) / 6.2831853 + 0.5, 1.0, clamp(length(p.vel) / 0.3, 0.06, 1.0));
  }
  return o;
}

struct FO {
  @location(0) col: vec4f,
  @builtin(frag_depth) depth: f32,
}

@fragment
fn ptFS(i: VO) -> FO {
  let r2 = dot(i.uv, i.uv);
  if (v.radiusPx > 1.2 && r2 > 1.0) { discard; }
  // how much of a ball there is to see at this size
  let detail = smoothstep(1.5, 5.0, v.radiusPx);
  let base = i.col;
  if (v.paper > 0.5) {
    // ink on paper: a coloured ring around a pale middle, see-through and laid over whatever is there
    let ring = mix(1.0, smoothstep(0.4, 0.75, r2), detail);
    return FO(vec4f(mix(PAPER, base * 0.72, 0.35 + 0.65 * ring), mix(0.9, 0.45 + 0.5 * ring, detail)), 0.0);
  }
  let n = vec3f(i.uv, sqrt(max(1.0 - r2, 0.0)));
  let l = normalize(vec3f(-0.45, 0.6, 0.66));
  let lit = max(dot(n, l), 0.0);
  let shine = pow(max(dot(n, normalize(l + vec3f(0.0, 0.0, 1.0))), 0.0), 24.0);
  let ball = base * (0.3 + 0.8 * lit) + vec3f(0.55) * shine;
  // Balls that overlap are cut where they meet: of all those over a pixel, the one whose centre is nearest is
  // drawn, so a crowd looks like cells pressed together.
  return FO(vec4f(mix(base, ball, detail), 1.0), min(r2, 1.0));
}
