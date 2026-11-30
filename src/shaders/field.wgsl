// Field pass: apply particle deltas, diffuse, decay, add sunlight.
struct Sun { pos: vec2f, inv: f32, power: f32, ch: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> dl: array<i32>;
@group(0) @binding(2) var<uniform> suns: array<Sun, K_SUN>;
@group(0) @binding(3) var s0: texture_2d<f32>;
@group(0) @binding(4) var s1: texture_2d<f32>;
@group(0) @binding(5) var s2: texture_2d<f32>;
@group(0) @binding(6) var s3: texture_2d<f32>;
@group(0) @binding(7) var d0: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var d1: texture_storage_2d<rgba32float, write>;
@group(0) @binding(9) var d2: texture_storage_2d<rgba32float, write>;
@group(0) @binding(10) var d3: texture_storage_2d<rgba32float, write>;
@group(0) @binding(11) var walls: texture_2d<f32>;

fn wall(c: vec2i) -> bool { return textureLoad(walls, c, 0).r > 0.5; }

// One cell's neighbourhood: neighbour coordinates and whether each is a wall.
struct Hood { x: vec2i, cl: vec2i, cr: vec2i, cu: vec2i, cd: vec2i, wl: bool, wr: bool, wu: bool, wd: bool, first: bool }

fn channels(src: texture_2d<f32>, h: Hood, k: u32, b: u32, add: vec4f) -> vec4f {
  var c = textureLoad(src, h.x, 0);
  var lap = vec4f(0.0);
  if (h.first) {
    c = vec4f(0.0);
  } else {
    // walls are impermeable: a wall neighbour mirrors this cell
    lap = select(textureLoad(src, h.cl, 0), c, h.wl) + select(textureLoad(src, h.cr, 0), c, h.wr)
        + select(textureLoad(src, h.cu, 0), c, h.wu) + select(textureLoad(src, h.cd, 0), c, h.wd) - 4.0 * c;
  }
  let di = vec4i(dl[b], dl[b + 1u], dl[b + 2u], dl[b + 3u]);
  if (any(di != vec4i(0))) { dl[b] = 0; dl[b + 1u] = 0; dl[b + 2u] = 0; dl[b + 3u] = 0; }
  let v = (c + u.diff[k] * lap) * u.decay[k] + vec4f(di) / SCALE + add;
  return max(v, vec4f(0.0));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= G || gid.y >= G) { return; }
  let x = vec2i(gid.xy);
  let idx = (gid.y * G + gid.x) * 16u;
  if (wall(x)) {
    textureStore(d0, x, vec4f(0.0));
    textureStore(d1, x, vec4f(0.0));
    textureStore(d2, x, vec4f(0.0));
    textureStore(d3, x, vec4f(0.0));
    for (var j = 0u; j < 16u; j++) { dl[idx + j] = 0; }
    return;
  }
  var h: Hood;
  h.x = x;
  h.cl = wrapCell(x + vec2i(-1, 0));
  h.cr = wrapCell(x + vec2i(1, 0));
  h.cu = wrapCell(x + vec2i(0, -1));
  h.cd = wrapCell(x + vec2i(0, 1));
  h.wl = wall(h.cl);
  h.wr = wall(h.cr);
  h.wu = wall(h.cu);
  h.wd = wall(h.cd);
  h.first = u.step == 0u;

  var add: array<vec4f, 4>;
  let xf = vec2f(x) + 0.5;
  for (var s = 0u; s < K_SUN; s++) {
    var d = abs(xf - suns[s].pos);
    d = min(d, vec2f(GF) - d);
    let g = suns[s].power * exp(-dot(d, d) * suns[s].inv);
    let ch = suns[s].ch;
    add[ch >> 2u][ch & 3u] += g;
  }
  // light that falls everywhere, on the six sun channels
  let amb = u.ambient / 6.0;
  add[0] += vec4f(amb);
  add[1] += vec4f(amb, amb, 0.0, 0.0);
  // primordial soup in the six sun channels
  if (h.first) { add[0] += vec4f(u.fieldInit); add[1] += vec4f(u.fieldInit, u.fieldInit, 0.0, 0.0); }

  textureStore(d0, x, channels(s0, h, 0u, idx, add[0]));
  textureStore(d1, x, channels(s1, h, 1u, idx + 4u, add[1]));
  textureStore(d2, x, channels(s2, h, 2u, idx + 8u, add[2]));
  textureStore(d3, x, channels(s3, h, 3u, idx + 12u, add[3]));
}
