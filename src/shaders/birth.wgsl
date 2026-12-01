// Pass B: dead slots look for a splitting parent and become its mutated child.
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> ps: array<P>;
@group(0) @binding(2) var<storage, read_write> gn: array<Gn>;
@group(0) @binding(3) var<storage, read_write> wt: array<u32>;
@group(0) @binding(4) var<storage, read_write> claim: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> occCur: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>, 16>;
@group(0) @binding(7) var walls: texture_2d<f32>;
@group(0) @binding(8) var<storage, read_write> hs: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> ready: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> tabCur: array<u32>;
@group(0) @binding(11) var<storage, read_write> snapCur: array<vec4f>;
@group(0) @binding(12) var<storage, read_write> mail: array<atomic<i32>>;

// A newborn takes its slot: it signs in to its cell and leaves a snapshot marked as new, so that anyone still
// holding on to the slot's last owner lets go, and whatever mail that one had coming is thrown away.
fn settle(i: u32, born: P) {
  var p = born;
  let c = wrapCell(vec2i(floor(p.pos)));
  let ci = u32(c.y) * G + u32(c.x);
  let seat = atomicAdd(&occCur[ci], 1u);
  if (seat < KT) { tabCur[ci * KT + seat] = i; }
  p.flags |= seat << SEAT;
  snapCur[i] = vec4f(p.pos, p.energy, p.hue + 2.0);
  for (var k = 0u; k < 4u; k++) { atomicStore(&mail[i * 4u + k], 0); }
  ps[i] = p;
}

// chemistry is a tradeoff over the food channels: zero mean, unit norm
fn normE(i: u32) {
  var m = 0.0;
  for (var k = 0u; k < L; k++) { m += dot(gn[i].e[k] * foodMask(k), vec4f(1.0)); }
  m = m / f32(FOOD);
  var n = 0.0;
  for (var k = 0u; k < L; k++) {
    let e = (gn[i].e[k] - vec4f(m)) * foodMask(k);
    gn[i].e[k] = e;
    n += dot(e, e);
  }
  let s = 1.0 / sqrt(max(n, 1e-8));
  for (var k = 0u; k < L; k++) { gn[i].e[k] = gn[i].e[k] * s; }
}

// ...and so is the push/pull: unit norm, so nobody can evolve to simply ignore the field
fn normV(i: u32) {
  var n = 0.0;
  for (var k = 0u; k < L; k++) { n += dot(gn[i].v[k], gn[i].v[k]); }
  let s = 1.0 / sqrt(max(n, 1e-8));
  for (var k = 0u; k < L; k++) { gn[i].v[k] = gn[i].v[k] * s; }
}

// The founding colony a spot belongs to: the nearest of one randomly placed site per PATCH-sized square.
fn colony(pos: vec2f) -> u32 {
  let pc = vec2i(floor(pos / PATCH));
  let n = i32(G) / i32(PATCH);
  var best = 1e9;
  var id = 0u;
  for (var j = 0; j < 9; j++) {
    let q = pc + vec2i(j % 3 - 1, j / 3 - 1);
    let w = ((q % n) + n) % n;
    let key = pcg(u32(w.y * n + w.x) ^ pcg(u.seed + 0x2545F491u));
    let site = (vec2f(q) + vec2f(f32(key & 0xFFFFu), f32(key >> 16u)) / 65536.0) * PATCH;
    let d = distance(pos, site);
    if (d < best) { best = d; id = key; }
  }
  return id;
}

// A new particle from nothing. Its genome comes from `gseed`, so particles given the same one are clones.
fn spawn(i: u32, s0: u32, gseed: u32, pos: vec2f) {
  var rng = s0;
  var g = gseed;
  var p: P;
  p.pos = pos;
  p.vel = vec2f(0.0);
  p.energy = u.e0 * (0.5 + rs(&rng));
  p.age = 0.0;
  p.flags = 1u;
  p.childE = 0.0;
  p.heading = rs(&rng) * 6.2831853;
  p.h = HM / 5u + u32(rs(&g) * f32(HM - HM / 5u + 1u));
  p.hue = rs(&g);
  p.range = exp(rs(&g) * 2.77);
  p.bond = vec4u(0u);
  let wb = i * WORDS;
  for (var w = 0u; w < WORDS; w++) { wt[wb + w] = pcg(g ^ (w * 0x9E3779B9u)); }
  for (var k = 0u; k < L; k++) { gn[i].e[k] = vec4f(rn(&g), rn(&g), rn(&g), rn(&g)); }
  normE(i);
  for (var k = 0u; k < L; k++) {
    // With no craving, food pulls or pushes a newcomer only weakly and at random. With it, a newcomer is
    // drawn to what feeds it and put off by what poisons it.
    gn[i].v[k] = mix(vec4f(rn(&g), rn(&g), rn(&g), rn(&g)) * 0.4, gn[i].e[k], u.crave);
  }
  // Each newcomer is loud on a random few of the signal channels and drawn to those, the way cells that stick
  // to their own kind sort into tissues; the other channels mostly put it off. All of it then mutates like any
  // other chemistry. Presence starts out meaning nothing to it.
  for (var k = 0u; k < SV4; k++) { gn[i].s[k] = vec4f(0.0); }
  let sure = u32(rs(&g) * f32(SIG));
  for (var q = 0u; q < SIG; q++) {
    let loud = f32(rs(&g) < 0.4 || q == sure);
    let pull = mix(rn(&g) * 0.6, mix(-0.3 + rn(&g) * 0.3, 0.6 + 0.4 * rs(&g), loud), u.flock);
    let c = FOOD + q;
    gn[i].s[q >> 2u][q & 3u] = loud;
    gn[i].v[c >> 2u][c & 3u] = pull;
  }
  gn[i].v[L - 1u].w = 0.0;
  normV(i);
  // to which side of itself it leaves its signals: any, and any distance up to the furthest
  let side = rs(&g) * 6.2831853;
  gn[i].a = vec4f(vec2f(cos(side), sin(side)) * rs(&g), 0.0, 0.0);
  for (var j = 0u; j < MV4; j++) { hs[i * MV4 + j] = vec4f(0.0); }
  settle(i, p);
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
  // the world starts as a patchwork of clonal colonies, so each has a way of its own from the first step
  var rng = pcg(i ^ pcg(u.seed + 0x51ED270Bu));
  let pos = vec2f(rs(&rng), rs(&rng)) * (GF - 0.01);
  spawn(i, rng, colony(pos), pos);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N) { return; }
  if ((ps[i].flags & 1u) != 0u) { return; }
  var rng = pcg(i ^ pcg(u.step * 31u + u.seed + 17u));
  // whoever dies is replaced by the child of a parent close to where it died, so ground is held and taken
  var parent = N;
  let home = ps[i].pos;
  for (var t = 0u; t < 8u; t++) {
    let off = (vec2f(rs(&rng), rs(&rng)) + vec2f(rs(&rng), rs(&rng)) - 1.0) * u.turf;
    let cc = wrapCell(vec2i(floor(home + off)));
    let r = atomicLoad(&ready[u32(cc.y) * G + u32(cc.x)]);
    if (r == 0u) { continue; }
    let q = r - 1u;
    if ((ps[q].flags & 3u) == 3u) {
      let x = atomicCompareExchangeWeak(&claim[q], 0u, i + 1u);
      if (x.exchanged) { parent = q; break; }
    }
  }
  // now and then a child comes from anywhere instead, which is how empty ground gets settled
  if (parent == N && rs(&rng) < u.roam) {
    for (var t = 0u; t < 8u; t++) {
      rng = pcg(rng);
      let q = rng % N;
      if ((ps[q].flags & 3u) == 3u) {
        let x = atomicCompareExchangeWeak(&claim[q], 0u, i + 1u);
        if (x.exchanged) { parent = q; break; }
      }
    }
  }
  if (parent == N) {
    if (rs(&rng) < u.spawnProb) {
      let pos = vec2f(rs(&rng), rs(&rng)) * (GF - 0.01);
      spawn(i, rng, pcg(rng ^ 0xA511E9B3u), pos);
      atomicAdd(&stats[8], 1u);
    }
    return;
  }

  let pp = ps[parent];
  var p: P;
  var q = pp.pos + (vec2f(rs(&rng), rs(&rng)) - 0.5) * 2.0;
  q = min(q - floor(q / GF) * GF, vec2f(GF - 0.001));
  if (textureLoad(walls, wrapCell(vec2i(floor(q))), 0).r > 0.5) { q = pp.pos; }
  p.pos = q;
  p.vel = pp.vel;
  p.energy = pp.childE;
  p.age = 0.0;
  p.flags = 1u;
  p.childE = 0.0;
  p.heading = pp.heading;
  // born holding on to its parent; whether it stays is up to its net
  p.bond = vec4u(select(0u, parent + 1u, u.touch > 0.5), 0u, 0u, 0u);

  // mutated chemistry
  var mc = u.mutChem;
  if (rs(&rng) < 0.02) { mc *= 8.0; }
  for (var k = 0u; k < L; k++) {
    gn[i].e[k] = gn[parent].e[k] + vec4f(rn(&rng), rn(&rng), rn(&rng), rn(&rng)) * mc;
    gn[i].v[k] = gn[parent].v[k] + vec4f(rn(&rng), rn(&rng), rn(&rng), rn(&rng)) * mc;
  }
  for (var k = 0u; k < SV4; k++) {
    let s = gn[parent].s[k] + vec4f(rn(&rng), rn(&rng), rn(&rng), rn(&rng)) * mc;
    gn[i].s[k] = clamp(s, vec4f(0.0), vec4f(1.0)) * before(k, SIG);
  }
  let a = gn[parent].a.xy + vec2f(rn(&rng), rn(&rng)) * mc;
  gn[i].a = vec4f(a / max(length(a), 1.0), 0.0, 0.0);
  normE(i);
  normV(i);
  p.range = clamp(pp.range * exp(rn(&rng) * 0.08), 0.75, 24.0);

  // mutated architecture
  var h = i32(pp.h);
  if (rs(&rng) < 0.08) { h += (i32(rs(&rng) * 5.0) - 2) * i32(max(HM / 20u, 1u)); }
  p.h = u32(clamp(h, 2, i32(HM)));
  // a colour that drifts with descent, so relatives look alike
  p.hue = fract(pp.hue + rn(&rng) * mc * 0.15 + 1.0);
  // the child starts out in its parent's state of mind, and with what its parent last thought
  for (var j = 0u; j < MV4; j++) { hs[i * MV4 + j] = hs[parent * MV4 + j]; }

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

  atomicAdd(&stats[1], 1u);
  settle(i, p);
}
