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
@group(0) @binding(15) var<storage, read_write> hs: array<vec4f>;
@group(0) @binding(16) var<storage, read_write> ready: array<atomic<u32>>;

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
    let e = gn[i].e[k];
    let a = c[k] * share * foodMask(k); // signals and presence are not food
    wd[k] = max(-e, vec4f(0.0));
    fd[k] = max(e, vec4f(0.0));
    let kept = dot(fd[k], a) - dot(wd[k], a) * u.tox;
    gain += kept;
    waste += dot(a, vec4f(1.0)) - kept;
    delta[k] = -a;
    wsum += dot(wd[k], vec4f(1.0));
    fsum += dot(fd[k], vec4f(1.0));
  }
  let h = p.h;
  let np = f32(h * (24u + h + OUT));
  let cost = u.basal + u.paramCost * np + u.moveCost * dot(p.vel, p.vel);

  // ---- sense: gradients at the evolved range ----
  let uv = p.pos / GF;
  let dr = p.range / GF;
  var xp = sampAll(uv + vec2f(dr, 0.0));
  var xm = sampAll(uv - vec2f(dr, 0.0));
  var yp = sampAll(uv + vec2f(0.0, dr));
  var ym = sampAll(uv - vec2f(0.0, dr));
  var x: array<vec4f, 6>;
  var force = vec2f(0.0);
  let slope = u.cling / (2.0 * p.range);
  for (var k = 0u; k < 4u; k++) {
    // food: relative (Weber-law) gradients, so faint trails still give a direction
    let rx = tanh((xp[k] - xm[k]) / (xp[k] + xm[k] + vec4f(u.senseEps)) * u.senseGain);
    let ry = tanh((yp[k] - ym[k]) / (yp[k] + ym[k] + vec4f(u.senseEps)) * u.senseGain);
    // signals: plain gradients, so the pull grows with how many are calling and a crowd can hold together
    let ax = clamp((xp[k] - xm[k]) * slope, vec4f(-1.0), vec4f(1.0));
    let ay = clamp((yp[k] - ym[k]) * slope, vec4f(-1.0), vec4f(1.0));
    let food = foodMask(k);
    let gx = mix(ax, rx, food);
    let gy = mix(ay, ry, food);
    x[k] = c[k] / (vec4f(1.0) + c[k]) * 2.0 - 1.0;
    let v = gn[i].v[k];
    force += vec2f(dot(v, gx), dot(v, gy));
  }
  // everything else a particle knows, in its own frame so that behaviour does not depend on compass direction
  let fwd = vec2f(cos(p.heading), sin(p.heading));
  let side = vec2f(-fwd.y, fwd.x);
  x[4] = vec4f(dot(force, fwd) * 0.5, dot(force, side) * 0.5, length(p.vel), tanh((gain - cost) * 200.0));
  let near = f32(occPrev[ci]);
  x[5] = vec4f(tanh(p.energy * 0.5) * 2.0 - 1.0, tanh(p.age / u.ageScale) * 2.0 - 1.0, near / (near + 2.0) * 2.0 - 1.0, 1.0);

  // ---- the particle's own recurrent net ----
  let wb = i * WORDS;
  let sb = i * HV4;
  let nh = (h + 3u) >> 2u;
  var prev: array<vec4f, 5>;
  for (var j = 0u; j < HV4; j++) { prev[j] = hs[sb + j]; }
  var hid: array<vec4f, 5>;
  let gh = 1.6 / sqrt(f32(h)); // just short of chaos, so a mood lasts
  for (var k = 0u; k < h; k++) {
    let bx = wb + k * IN_V4;
    var ax = 0.0;
    for (var j = 0u; j < IN_V4; j++) { ax += dot(unpack4x8snorm(wt[bx + j]), x[j]); }
    let bh = wb + WX + k * HV4;
    var ah = 0.0;
    for (var j = 0u; j < nh; j++) { ah += dot(unpack4x8snorm(wt[bh + j]), prev[j]); }
    hid[k >> 2u][k & 3u] = tanh(ax * 0.6123724 + ah * gh); // 3 / sqrt(24 inputs)
  }
  for (var j = 0u; j < HV4; j++) { hs[sb + j] = hid[j]; }
  var o: array<f32, 22>;
  let go = 4.0 / sqrt(f32(h));
  for (var q = 0u; q < OUT; q++) {
    let b = wb + WX + WH + q * HV4;
    var acc = 0.0;
    for (var j = 0u; j < nh; j++) { acc += dot(unpack4x8snorm(wt[b + j]), hid[j]); }
    o[q] = acc * go;
  }

  // ---- energy books ----
  waste = (waste + cost) * (1.0 - u.heat);
  p.energy += gain - cost;

  // ---- write to the field, at a spot the net aims at: energy if it chooses to, signals always ----
  var far: array<vec4f, 4>;
  var wrote = 0u;
  if (o[2] > 0.0 && p.energy > 0.0) {
    var aim: array<vec4f, 4>;
    var asum = 0.0;
    for (var k = 0u; k < 3u; k++) {
      let b = 4u + k * 4u;
      let a = max(vec4f(o[b], o[b + 1u], o[b + 2u], o[b + 3u]), vec4f(0.0)) * foodMask(k);
      aim[k] = a * a;
      asum += dot(aim[k], vec4f(1.0));
    }
    if (asum > 1e-6) {
      let ew = p.energy * u.writeMax / (1.0 + exp(-o[3]));
      p.energy -= ew;
      for (var k = 0u; k < 3u; k++) { far[k] = aim[k] * (ew / asum); }
      wrote = 1u;
    }
  }
  // five signal channels nobody can eat: the genome says which are this one's, the net turns each up or down
  let say = gn[i].s[0] * u.signal * (vec4f(0.2) + 1.8 / (vec4f(1.0) + exp(-vec4f(o[14], o[15], o[16], o[17]))));
  let say4 = gn[i].s[1].x * u.signal * (0.2 + 1.8 / (1.0 + exp(-o[18])));
  far[2] += vec4f(0.0, 0.0, say.x, say.y) * (vec4f(1.0) - u.decay[2]);
  far[3] += vec4f(say.z, say.w, say4, 0.0) * (vec4f(1.0) - u.decay[3]);
  var tc = wrapCell(vec2i(floor(p.pos + (fwd * tanh(o[20]) + side * tanh(o[21])) * AIM)));
  if (textureLoad(walls, tc, 0).r > 0.5) { tc = cell; }
  let tb = (u32(tc.y) * G + u32(tc.x)) * 16u;
  for (var k = 0u; k < 4u; k++) {
    for (var j = 0u; j < 4u; j++) {
      let d = i32(round(far[k][j] * SCALE));
      if (d != 0) { atomicAdd(&dl[tb + k * 4u + j], d); }
    }
  }
  for (var k = 0u; k < 4u; k++) { delta[k] += wd[k] * (waste / max(wsum, 1e-6)); }

  p.age += 1.0;
  let ageF = p.age / u.ageScale;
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
    // ---- move: chemistry pulls along gradients, as hard as the net says ----
    let thrust = 2.0 / (1.0 + exp(-o[19]));
    // crowding pushes back the harder the denser it gets, which is what gives a body its size
    let px = 1.0 / GF;
    let slopeP = vec2f(
      textureSampleLevel(f3, samp, uv + vec2f(px, 0.0), 0.0).w - textureSampleLevel(f3, samp, uv - vec2f(px, 0.0), 0.0).w,
      textureSampleLevel(f3, samp, uv + vec2f(0.0, px), 0.0).w - textureSampleLevel(f3, samp, uv - vec2f(0.0, px), 0.0).w);
    let push = clamp(slopeP * (-0.5 * u.crowd * c[3].w), vec2f(-2.0), vec2f(2.0));
    p.vel = p.vel * u.friction + (force * thrust + push) * u.forceGain + (vec2f(rs(&rng), rs(&rng)) - 0.5) * u.noise;
    let sp = length(p.vel);
    if (sp > u.maxSpeed) { p.vel *= u.maxSpeed / sp; }
    if (sp > 0.02) { p.heading = atan2(p.vel.y, p.vel.x); }
    var q = p.pos + p.vel;
    q = min(q - floor(q / GF) * GF, vec2f(GF - 0.001));
    let nc = wrapCell(vec2i(floor(q)));
    var at = ci;
    if (textureLoad(walls, nc, 0).r > 0.5) {
      p.vel = -0.5 * p.vel;
    } else {
      p.pos = q;
      at = u32(nc.y) * G + u32(nc.x);
    }
    atomicAdd(&occCur[at], 1u);
    // tell the cell there is a parent here for whoever dies nearby
    if (p.flags == 3u) { atomicStore(&ready[at], i + 1u); }
    // leave presence, splatted bilinearly so a particle does not pull itself around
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
    atomicAdd(&stats[4], u32(np) >> 5u);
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
