// Pass A: every live particle senses, thinks, eats, excretes, writes, moves.
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> ps: array<P>;
@group(0) @binding(2) var<storage, read> gn: array<Gn>;
@group(0) @binding(3) var<storage, read> wt: array<u32>;
@group(0) @binding(4) var<storage, read_write> claim: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> dl: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read> occPrev: array<u32>;
@group(0) @binding(7) var<storage, read_write> occCur: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> stats: array<atomic<u32>, 16>;
@group(0) @binding(9) var f0: texture_2d<f32>;
@group(0) @binding(10) var f1: texture_2d<f32>;
@group(0) @binding(11) var f2: texture_2d<f32>;
@group(0) @binding(12) var f3: texture_2d<f32>;
@group(0) @binding(13) var samp: sampler;
@group(0) @binding(14) var walls: texture_2d<f32>;

fn loadAll(c: vec2i) -> array<vec4f, 4> {
  return array<vec4f, 4>(textureLoad(f0, c, 0), textureLoad(f1, c, 0), textureLoad(f2, c, 0), textureLoad(f3, c, 0));
}
fn sampAll(uv: vec2f) -> array<vec4f, 4> {
  return array<vec4f, 4>(
    textureSampleLevel(f0, samp, uv, 0.0), textureSampleLevel(f1, samp, uv, 0.0),
    textureSampleLevel(f2, samp, uv, 0.0), textureSampleLevel(f3, samp, uv, 0.0));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N) { return; }
  var p = ps[i];
  if ((p.flags & 1u) == 0u) { return; }
  var rng = pcg(i ^ pcg(u.step + u.seed * 7919u));
  var waste = 0.0;

  // a dead slot took our offspring last step: pay for it now
  if (atomicLoad(&claim[i]) != 0u) {
    atomicStore(&claim[i], 0u);
    p.energy -= p.childE + u.splitCost;
    waste += u.splitCost;
  }
  p.flags = 1u;

  let cell = wrapCell(vec2i(floor(p.pos)));
  let ci = u32(cell.y) * G + u32(cell.x);
  if (textureLoad(walls, cell, 0).r > 0.5) {
    p.flags = 0u;
    ps[i] = p;
    atomicAdd(&stats[2], 1u);
    return;
  }

  // ---- chemistry: absorb a share of the local cell ----
  var c = loadAll(cell);
  let share = min(u.absorb, 1.0 / f32(max(occPrev[ci], 1u)));
  var gain = 0.0;
  var delta: array<vec4f, 4>;
  var wd: array<vec4f, 4>; // waste distribution: what poisons me
  var fd: array<vec4f, 4>; // flesh distribution: what feeds me
  var wsum = 0.0;
  var fsum = 0.0;
  for (var k = 0u; k < 4u; k++) {
    var e = gn[i].e[k];
    var a = c[k] * share;
    if (k == 3u) { a.w = 0.0; e.w = 0.0; } // channel 15 is presence, not food
    gain += dot(e, a);
    waste += dot(vec4f(1.0) - e, a);
    delta[k] = -a;
    wd[k] = max(-e, vec4f(0.0));
    fd[k] = max(e, vec4f(0.0));
    wsum += dot(wd[k], vec4f(1.0));
    fsum += dot(fd[k], vec4f(1.0));
  }

  // ---- sense: gradients at the evolved range ----
  let uv = p.pos / GF;
  let dr = p.range / GF;
  var xp = sampAll(uv + vec2f(dr, 0.0));
  var xm = sampAll(uv - vec2f(dr, 0.0));
  var yp = sampAll(uv + vec2f(0.0, dr));
  var ym = sampAll(uv - vec2f(0.0, dr));
  var x: array<vec4f, 13>;
  var force = vec2f(0.0);
  for (var k = 0u; k < 4u; k++) {
    // relative (Weber-law) gradients, so faint trails still give a direction
    let gx = tanh((xp[k] - xm[k]) / (xp[k] + xm[k] + vec4f(u.senseEps)) * u.senseGain);
    let gy = tanh((yp[k] - ym[k]) / (yp[k] + ym[k] + vec4f(u.senseEps)) * u.senseGain);
    x[k] = c[k] / (vec4f(1.0) + c[k]) * 2.0 - 1.0;
    x[4u + k] = gx;
    x[8u + k] = gy;
    let v = gn[i].v[k];
    force += vec2f(dot(v, gx), dot(v, gy));
  }
  x[12] = vec4f(tanh(p.energy * 0.5) * 2.0 - 1.0, p.vel.x, p.vel.y, 1.0);

  // ---- the particle's own neural net ----
  let wb = i * WORDS;
  let h1 = p.h1;
  let h2 = p.h2;
  var hid: array<vec4f, 16>;
  for (var h = 0u; h < h1; h++) {
    let b = wb + h * IN_V4;
    var acc = 0.0;
    for (var j = 0u; j < IN_V4; j++) { acc += dot(unpack4x8snorm(wt[b + j]), x[j]); }
    hid[h >> 2u][h & 3u] = tanh(acc * 0.5547002); // 4 / sqrt(52 inputs)
  }
  var hid2: array<vec4f, 8>;
  var n2 = h2;
  if (h2 == 0u) {
    n2 = min(h1, H2M);
    for (var j = 0u; j < 8u; j++) { hid2[j] = hid[j]; }
  } else {
    let g2 = 4.0 / sqrt(f32(h1));
    let nj = (h1 + 3u) >> 2u;
    for (var k = 0u; k < h2; k++) {
      let b = wb + W1 + k * 16u;
      var acc = 0.0;
      for (var j = 0u; j < nj; j++) { acc += dot(unpack4x8snorm(wt[b + j]), hid[j]); }
      hid2[k >> 2u][k & 3u] = tanh(acc * g2);
    }
  }
  var o: array<f32, 20>;
  let g3 = 4.0 / sqrt(f32(n2));
  let nj3 = (n2 + 3u) >> 2u;
  for (var q = 0u; q < OUT; q++) {
    let b = wb + W1 + W2 + q * 8u;
    var acc = 0.0;
    for (var j = 0u; j < nj3; j++) { acc += dot(unpack4x8snorm(wt[b + j]), hid2[j]); }
    o[q] = acc * g3;
  }

  // ---- energy books ----
  let np = f32(52u * h1 + h1 * h2 + n2 * OUT);
  let ageF = p.age / u.ageScale;
  let cost = u.basal * (1.0 + ageF * ageF) + u.paramCost * np + u.moveCost * dot(p.vel, p.vel);
  waste = (waste + cost) * (1.0 - u.heat);
  p.energy += gain - cost;

  // ---- write to the field: gate, amount, aim ----
  var wrote = 0u;
  if (o[2] > 0.0 && p.energy > 0.0) {
    var aim: array<vec4f, 4>;
    var asum = 0.0;
    for (var k = 0u; k < 4u; k++) {
      let b = 4u + k * 4u;
      var a = max(vec4f(o[b], o[b + 1u], o[b + 2u], o[b + 3u]), vec4f(0.0));
      if (k == 3u) { a.w = 0.0; }
      aim[k] = a * a;
      asum += dot(aim[k], vec4f(1.0));
    }
    if (asum > 1e-6) {
      let ew = p.energy * u.writeMax / (1.0 + exp(-o[3]));
      p.energy -= ew;
      for (var k = 0u; k < 4u; k++) { delta[k] += aim[k] * (ew / asum); }
      wrote = 1u;
    }
  }
  for (var k = 0u; k < 4u; k++) { delta[k] += wd[k] * (waste / max(wsum, 1e-6)); }

  p.age += 1.0;
  let dead = p.energy <= 0.0 || rs(&rng) < u.hazard * (1.0 + ageF * ageF);

  if (dead) {
    p.flags = 0u;
    if (p.energy > 0.0) {
      for (var k = 0u; k < 4u; k++) { delta[k] += fd[k] * (p.energy / max(fsum, 1e-6)); }
    }
    atomicAdd(&stats[2], 1u);
  } else {
    // ---- split gate + how much energy the child gets ----
    if (o[0] > 0.0 && p.energy > u.splitMinE) {
      p.flags = 3u;
      p.childE = (p.energy - u.splitCost) * clamp(1.0 / (1.0 + exp(-o[1])), 0.1, 0.9);
      atomicAdd(&stats[7], 1u);
    }
    // ---- move: chemistry pushes/pulls along gradients, crowding pushes apart ----
    let px = 1.0 / GF;
    let crowd = vec2f(
      textureSampleLevel(f3, samp, uv + vec2f(px, 0.0), 0.0).w - textureSampleLevel(f3, samp, uv - vec2f(px, 0.0), 0.0).w,
      textureSampleLevel(f3, samp, uv + vec2f(0.0, px), 0.0).w - textureSampleLevel(f3, samp, uv - vec2f(0.0, px), 0.0).w);
    p.vel = p.vel * u.friction + force * u.forceGain - crowd * (0.5 * u.pressure) + (vec2f(rs(&rng), rs(&rng)) - 0.5) * u.noise;
    let sp = length(p.vel);
    if (sp > u.maxSpeed) { p.vel *= u.maxSpeed / sp; }
    var q = p.pos + p.vel;
    q = min(q - floor(q / GF) * GF, vec2f(GF - 0.001));
    let nc = wrapCell(vec2i(floor(q)));
    if (textureLoad(walls, nc, 0).r > 0.5) {
      p.vel = -0.5 * p.vel;
      atomicAdd(&occCur[ci], 1u);
    } else {
      p.pos = q;
      atomicAdd(&occCur[u32(nc.y) * G + u32(nc.x)], 1u);
    }
    // leave presence, splatted bilinearly so a particle does not push itself around
    let sp0 = p.pos - 0.5;
    let fl = floor(sp0);
    let fr = sp0 - fl;
    let b0 = vec2i(fl);
    for (var j = 0u; j < 4u; j++) {
      let off = vec2i(i32(j & 1u), i32(j >> 1u));
      let wgt = mix(1.0 - fr.x, fr.x, f32(off.x)) * mix(1.0 - fr.y, fr.y, f32(off.y));
      let cc = wrapCell(b0 + off);
      atomicAdd(&dl[(u32(cc.y) * G + u32(cc.x)) * 16u + 15u], i32(wgt * u.presence * SCALE));
    }
    atomicAdd(&stats[0], 1u);
    atomicAdd(&stats[3], u32(clamp(p.energy, 0.0, 50.0) * 4.0));
    atomicAdd(&stats[4], u32(np) >> 6u);
    atomicAdd(&stats[5], u32(p.age) >> 7u);
    atomicAdd(&stats[6], wrote);
    atomicAdd(&stats[9], u32(length(p.vel) * 64.0));
  }

  let base = ci * 16u;
  for (var k = 0u; k < 4u; k++) {
    for (var j = 0u; j < 4u; j++) {
      let d = i32(round(clamp(delta[k][j], -1000.0, 1000.0) * SCALE));
      if (d != 0) { atomicAdd(&dl[base + k * 4u + j], d); }
    }
  }
  ps[i] = p;
}
