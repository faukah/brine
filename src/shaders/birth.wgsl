// Pass B: dead slots look for a splitting parent and become its mutated child.
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> ps: array<P>;
@group(0) @binding(2) var<storage, read_write> gn: array<Gn>;
@group(0) @binding(3) var<storage, read_write> wt: array<u32>;
@group(0) @binding(4) var<storage, read_write> claim: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> occCur: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>, 16>;
@group(0) @binding(7) var walls: texture_2d<f32>;

// chemistry is a tradeoff: zero mean, unit norm
fn normE(i: u32) {
  var m = 0.0;
  for (var k = 0u; k < 4u; k++) { m += dot(gn[i].e[k], vec4f(1.0)); }
  m = m / 16.0;
  var n = 0.0;
  for (var k = 0u; k < 4u; k++) {
    let e = gn[i].e[k] - vec4f(m);
    gn[i].e[k] = e;
    n += dot(e, e);
  }
  let s = 1.0 / sqrt(max(n, 1e-8));
  for (var k = 0u; k < 4u; k++) { gn[i].e[k] = gn[i].e[k] * s; }
}

// ...and so is the push/pull: unit norm, so nobody can evolve to simply ignore the field
fn normV(i: u32) {
  var n = 0.0;
  for (var k = 0u; k < 4u; k++) { n += dot(gn[i].v[k], gn[i].v[k]); }
  let s = 1.0 / sqrt(max(n, 1e-8));
  for (var k = 0u; k < 4u; k++) { gn[i].v[k] = gn[i].v[k] * s; }
}

fn spawn(i: u32, s0: u32) {
  var rng = s0;
  var p: P;
  p.pos = vec2f(rs(&rng), rs(&rng)) * (GF - 0.01);
  p.vel = vec2f(0.0);
  p.energy = u.e0 * (0.5 + rs(&rng));
  p.age = 0.0;
  p.flags = 1u;
  p.childE = 0.0;
  p.h1 = 4u + u32(rs(&rng) * 61.0);
  p.h2 = 0u;
  if (rs(&rng) < 0.6) { p.h2 = 4u + u32(rs(&rng) * 29.0); }
  p.range = exp(rs(&rng) * 2.77);
  p.lineage = i;
  for (var k = 0u; k < 4u; k++) {
    gn[i].e[k] = vec4f(rn(&rng), rn(&rng), rn(&rng), rn(&rng));
    gn[i].v[k] = vec4f(rn(&rng), rn(&rng), rn(&rng), rn(&rng));
  }
  normE(i);
  normV(i);
  let wb = i * WORDS;
  for (var w = 0u; w < WORDS; w++) { wt[wb + w] = pcg(rng ^ (w * 0x9E3779B9u)); }
  ps[i] = p;
}

fn mutWord(w: u32, h: u32) -> u32 {
  let sh = ((h >> 8u) & 3u) * 8u;
  var nv = i32((h >> 24u) & 255u) - 128;                           // rare: brand new weight
  if (((h >> 18u) & 31u) != 0u) {
    let cur = i32(w << (24u - sh)) >> 24u;
    nv = cur + i32((h >> 10u) & 15u) + i32((h >> 14u) & 15u) - 15; // usual: small nudge
  }
  nv = clamp(nv, -127, 127);
  return (w & ~(0xFFu << sh)) | ((u32(nv) & 0xFFu) << sh);
}

@compute @workgroup_size(64)
fn init(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N) { return; }
  atomicStore(&claim[i], 0u);
  spawn(i, pcg(i ^ pcg(u.seed + 0x51ED270Bu)));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N) { return; }
  if ((ps[i].flags & 1u) != 0u) { return; }
  var rng = pcg(i ^ pcg(u.step * 31u + u.seed + 17u));
  var parent = N;
  for (var t = 0u; t < 8u; t++) {
    rng = pcg(rng);
    let q = rng % N;
    if ((ps[q].flags & 3u) == 3u) {
      let r = atomicCompareExchangeWeak(&claim[q], 0u, i + 1u);
      if (r.exchanged) { parent = q; break; }
    }
  }
  if (parent == N) {
    if (rs(&rng) < u.spawnProb) { spawn(i, rng); atomicAdd(&stats[8], 1u); }
    return;
  }

  let pp = ps[parent];
  var p: P;
  var q = pp.pos + (vec2f(rs(&rng), rs(&rng)) - 0.5) * 3.0;
  q = min(q - floor(q / GF) * GF, vec2f(GF - 0.001));
  if (textureLoad(walls, wrapCell(vec2i(floor(q))), 0).r > 0.5) { q = pp.pos; }
  p.pos = q;
  p.vel = pp.vel;
  p.energy = pp.childE;
  p.age = 0.0;
  p.flags = 1u;
  p.childE = 0.0;
  p.lineage = pp.lineage;

  // mutated chemistry
  var mc = u.mutChem;
  if (rs(&rng) < 0.02) { mc *= 8.0; }
  for (var k = 0u; k < 4u; k++) {
    gn[i].e[k] = gn[parent].e[k] + vec4f(rn(&rng), rn(&rng), rn(&rng), rn(&rng)) * mc;
    gn[i].v[k] = gn[parent].v[k] + vec4f(rn(&rng), rn(&rng), rn(&rng), rn(&rng)) * mc;
  }
  normE(i);
  normV(i);
  p.range = clamp(pp.range * exp(rn(&rng) * 0.08), 0.75, 24.0);

  // mutated architecture
  var h1 = i32(pp.h1);
  var h2 = i32(pp.h2);
  if (rs(&rng) < 0.08) { h1 += i32(rs(&rng) * 9.0) - 4; }
  if (h2 > 0 && rs(&rng) < 0.08) { h2 = max(h2 + i32(rs(&rng) * 9.0) - 4, 1); }
  if (rs(&rng) < 0.01) { if (h2 == 0) { h2 = 8; } else { h2 = 0; } }
  p.h1 = u32(clamp(h1, 2, 64));
  p.h2 = u32(clamp(h2, 0, 32));

  // mutated weights
  let wb = i * WORDS;
  let pb = parent * WORDS;
  let thr = u32(u.mutW * 16777216.0);
  for (var w = 0u; w < WORDS; w++) {
    var word = wt[pb + w];
    let h = pcg(rng ^ (w * 0x9E3779B9u));
    if ((h >> 8u) < thr) { word = mutWord(word, pcg(h)); }
    wt[wb + w] = word;
  }

  let c = wrapCell(vec2i(floor(p.pos)));
  atomicAdd(&occCur[u32(c.y) * G + u32(c.x)], 1u);
  atomicAdd(&stats[1], 1u);
  ps[i] = p;
}
