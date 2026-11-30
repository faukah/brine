// Pass A: every live particle senses, thinks, eats, excretes, writes, holds on, shares, bites and moves.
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
// Who was in each cell, and where and how everyone was, when the last step ended. Particles act on each other
// through these and through the mail, never on each other's live state.
@group(0) @binding(17) var<storage, read> tabPrev: array<u32>;
@group(0) @binding(18) var<storage, read_write> tabCur: array<u32>;
@group(0) @binding(19) var<storage, read> snapPrev: array<vec4f>; // pos, energy (below zero: dead), hue (+2: born last step)
@group(0) @binding(20) var<storage, read_write> snapCur: array<vec4f>;
@group(0) @binding(21) var<storage, read_write> mail: array<atomic<i32>>; // per particle: tug x, tug y, energy, tugs

const GRASP: f32 = 1.5; // how far a particle can reach to hold or bite, in cells
const BODY: f32 = 0.6;  // how far apart two that touch sit, and how long a bond at rest is
const SNAP: f32 = 4.0;  // a bond stretched past this breaks

fn loadAll(c: vec2i) -> array<vec4f, 4> {
  return array<vec4f, 4>(textureLoad(f0, c, 0), textureLoad(f1, c, 0), textureLoad(f2, c, 0), textureLoad(f3, c, 0));
}
// How much particle i likes what a feeler finds: food counts by its logarithm, so faint trails still lead
// somewhere; signals count plainly, so a crowd calls louder than one; crowding counts against, by its square.
fn taste(i: u32, f: array<vec4f, 4>) -> f32 {
  var like = 0.0;
  for (var k = 0u; k < 4u; k++) {
    let food = log(vec4f(1.0) + f[k] / u.senseEps) * u.senseGain;
    like += dot(gn[i].v[k], mix(f[k] * u.cling, food, foodMask(k)));
  }
  return like - u.crowd * f[3].w * f[3].w;
}
fn sampAll(uv: vec2f) -> array<vec4f, 4> {
  return array<vec4f, 4>(
    textureSampleLevel(f0, samp, uv, 0.0), textureSampleLevel(f1, samp, uv, 0.0),
    textureSampleLevel(f2, samp, uv, 0.0), textureSampleLevel(f3, samp, uv, 0.0));
}
fn post(j: u32, slot: u32, v: f32) {
  let q = i32(round(v * SCALE));
  if (q != 0) { atomicAdd(&mail[j * 4u + slot], q); }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N) { return; }
  var p = ps[i];
  if ((p.flags & 1u) == 0u) {
    snapCur[i] = vec4f(0.0, 0.0, -1.0, 0.0);
    return;
  }
  var rng = pcg(i ^ pcg(u.step + u.seed * 7919u));
  var waste = 0.0;

  // what the others did to this one since its last turn: tugs on bonds, gifts and bites
  let mb = i * 4u;
  let tug = vec2f(f32(atomicExchange(&mail[mb], 0)), f32(atomicExchange(&mail[mb + 1u], 0))) / SCALE;
  let got = f32(atomicExchange(&mail[mb + 2u], 0)) / SCALE;
  let tugs = f32(atomicExchange(&mail[mb + 3u], 0));
  p.energy += got;
  p.flags = 1u;

  // a dead slot took our offspring last step: pay for it now
  let kid = atomicLoad(&claim[i]);
  if (kid != 0u) {
    atomicStore(&claim[i], 0u);
    p.energy -= p.childE + u.splitCost;
    waste += u.splitCost;
  }

  let cell = wrapCell(vec2i(floor(p.pos)));
  let ci = u32(cell.y) * G + u32(cell.x);
  if (textureLoad(walls, cell, 0).r > 0.5) {
    p.flags = 0u;
    ps[i] = p;
    snapCur[i] = vec4f(0.0, 0.0, -1.0, 0.0);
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
  let np = f32(h * (IN_V4 * 4u + h + OUT));
  let cost = u.basal + u.paramCost * np + u.moveCost * dot(p.vel, p.vel);

  // ---- company: lean away from anyone touching, and find the nearest it has no hold on ----
  var push = vec2f(0.0);
  var nd = 1e9;
  var nj = N;
  var nv = vec2f(0.0);
  var ns = vec4f(0.0);
  // with touch off nobody finds anybody, and all that is left is the field
  let cells = select(0, 9, u.touch > 0.5);
  for (var k = 0; k < cells; k++) {
    let cc = wrapCell(cell + vec2i(k % 3 - 1, k / 3 - 1));
    let cb = u32(cc.y) * G + u32(cc.x);
    let cnt = min(occPrev[cb], KT);
    for (var s = 0u; s < cnt; s++) {
      let j = tabPrev[cb * KT + s];
      if (j == i) { continue; }
      let sj = snapPrev[j];
      let d = toward(p.pos, sj.xy);
      let r = length(d);
      if (r < BODY) {
        // two on the same spot part in whatever direction their numbers say
        let a = f32(pcg(i) & 1023u) * 0.00613592;
        push -= select(d / max(r, 1e-3), vec2f(cos(a), sin(a)), r < 0.01) * (BODY - r);
      }
      if (r < nd && !any(p.bond == vec4u(j + 1u))) { nd = r; nj = j; nv = d; ns = sj; }
    }
  }
  let met = nj != N && nd < GRASP;

  // ---- bonds: let go of the dead and the far; each of the rest pulls both ends to where they just touch ----
  var pull = tug;
  var links = 0u;
  var theirs = vec4f(1e9); // energy of each one it holds
  for (var b = 0u; b < 4u; b++) {
    let jb = p.bond[b];
    if (jb == 0u) { continue; }
    let sj = snapPrev[jb - 1u];
    let d = toward(p.pos, sj.xy);
    let r = length(d);
    // a slot whose owner was born last step holds a stranger now
    if (sj.z <= 0.0 || sj.w >= 2.0 || r > SNAP) { p.bond[b] = 0u; continue; }
    links++;
    theirs[b] = sj.z;
    let s = d * ((r - BODY) / max(r, 0.05));
    pull += s;
    post(jb - 1u, 0u, -s.x);
    post(jb - 1u, 1u, -s.y);
    atomicAdd(&mail[(jb - 1u) * 4u + 3u], 1);
  }
  // the child born last step holds on to this one; hold it back, if a hand is free
  if (kid != 0u && cells > 0) {
    for (var b = 0u; b < 4u; b++) {
      if (p.bond[b] == 0u) { p.bond[b] = kid; break; }
    }
  }
  let drag = pull / max(f32(links) + tugs, 1.0);

  // ---- sense: three feelers ahead, fanned out, each as far as this one's range ----
  let fwd = vec2f(cos(p.heading), sin(p.heading));
  let side = vec2f(-fwd.y, fwd.x);
  let cf = cos(u.fan);
  let sf = sin(u.fan);
  let reach = p.range / GF;
  let uv = p.pos / GF;
  var likeL = taste(i, sampAll(uv + (fwd * cf - side * sf) * reach));
  var likeC = taste(i, sampAll(uv + fwd * reach));
  var likeR = taste(i, sampAll(uv + (fwd * cf + side * sf) * reach));
  var x: array<vec4f, 8>;
  for (var k = 0u; k < 4u; k++) { x[k] = c[k] / (vec4f(1.0) + c[k]) * 2.0 - 1.0; }
  // everything else a particle knows, in its own frame so that behaviour does not depend on compass direction
  x[4] = vec4f(tanh(likeC - 0.5 * (likeL + likeR)), tanh(likeR - likeL), length(p.vel), tanh((gain - cost + got) * 200.0));
  let near = f32(occPrev[ci]);
  x[5] = vec4f(tanh(p.energy * 0.5) * 2.0 - 1.0, tanh(p.age / u.ageScale) * 2.0 - 1.0, near / (near + 2.0) * 2.0 - 1.0, 1.0);
  // the nearest it does not hold: how close, how alike in descent, how much richer; and how many it holds
  let close = select(0.0, 1.0 - nd / GRASP, met);
  let nhat = nv / max(nd, 0.05);
  let kin = 1.0 - 4.0 * abs(fract(ns.w - p.hue + 0.5) - 0.5);
  x[6] = vec4f(close * 2.0 - 1.0, select(0.0, kin, met), select(0.0, tanh(ns.z - p.energy), met), f32(links) * 0.5 - 1.0);
  x[7] = vec4f(dot(nhat, fwd) * close, dot(nhat, side) * close, tanh(dot(drag, fwd)), tanh(dot(drag, side)));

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
    hid[k >> 2u][k & 3u] = tanh(ax * 0.5303301 + ah * gh); // 3 / sqrt(32 inputs)
  }
  for (var j = 0u; j < HV4; j++) { hs[sb + j] = hid[j]; }
  var o: array<f32, 27>;
  let go = 4.0 / sqrt(f32(h));
  for (var q = 0u; q < OUT; q++) {
    let b = wb + WX + WH + q * HV4;
    var acc = 0.0;
    for (var j = 0u; j < nh; j++) { acc += dot(unpack4x8snorm(wt[b + j]), hid[j]); }
    o[q] = acc * go;
  }

  // ---- hands: let go of everyone, or give to those it holds and take hold of the nearest ----
  var gave = 0u;
  var gripped = false;
  if (o[22] < -2.0) {
    p.bond = vec4u(0u);
  } else {
    let rate = u.share * 0.5 * max(tanh(o[23]), 0.0);
    var spent = 0.0;
    for (var b = 0u; b < 4u; b++) {
      if (p.bond[b] != 0u && theirs[b] < p.energy && rate > 0.0) {
        let g = rate * (p.energy - theirs[b]);
        post(p.bond[b] - 1u, 2u, g);
        spent += g;
        gave = 1u;
      }
    }
    p.energy -= spent;
    if (o[22] > 1.0 && met) {
      for (var b = 0u; b < 4u; b++) {
        if (p.bond[b] == 0u) { p.bond[b] = nj + 1u; gripped = true; break; }
      }
    }
  }
  // ---- teeth: bite the nearest it does not hold. A bite takes more the more the biter, with everyone it
  // holds behind it, outweighs the bitten, and nothing from an equal or from its own kind; part of it feeds,
  // the rest is spilt. Trying costs either way. ----
  var bit = 0u;
  if (o[24] > 1.0 && met && !gripped) {
    var heft = p.energy;
    for (var b = 0u; b < 4u; b++) { heft += select(0.0, theirs[b], theirs[b] < 1e8); }
    let edge = clamp((heft - ns.z) / max(heft, 1e-3), 0.0, 1.0) * smoothstep(0.6, 0.2, kin);
    let take = min(u.bite * edge, 0.25 * ns.z);
    post(nj, 2u, -take);
    p.energy += take * u.spoils - u.bite * 0.05;
    waste += take * (1.0 - u.spoils) + u.bite * 0.05;
    if (take > 0.0) { p.flags |= 4u; } // for the renderer
    bit = 1u;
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
  var tc = wrapCell(vec2i(floor(p.pos + fwd * (tanh(o[20]) * AIM))));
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
    snapCur[i] = vec4f(p.pos, -1.0, 0.0);
    atomicAdd(&stats[2], 1u);
  } else {
    // ---- split gate + how much energy the child gets ----
    if (o[0] > 0.0 && p.energy > u.splitMinE) {
      p.flags |= 2u;
      p.childE = (p.energy - u.splitCost) * clamp(1.0 / (1.0 + exp(-o[1])), 0.1, 0.9);
      atomicAdd(&stats[7], 1u);
    }
    // ---- move: always forward, steering for whichever feeler likes what it finds; the net sets pace and
    // agility, and how much the nearest stranger and the drag of its bonds count in the choice ----
    let pace = u.speed * 2.0 / (1.0 + exp(-o[19]));
    let agile = u.turn * 2.0 / (1.0 + exp(-o[21]));
    let guide = (nhat * (close * tanh(o[25])) + drag / max(length(drag), 1.0) * tanh(o[26])) * u.heed;
    likeL += dot(fwd * cf - side * sf, guide);
    likeC += dot(fwd, guide);
    likeR += dot(fwd * cf + side * sf, guide);
    var steer = 0.0;
    if (likeC < likeL && likeC < likeR) {
      steer = sign(rs(&rng) - 0.5); // worst straight ahead: pick a side
    } else if (likeL > likeC || likeR > likeC) {
      steer = sign(likeR - likeL);
    }
    p.heading += steer * agile + (rs(&rng) - 0.5) * u.noise;
    p.vel = vec2f(cos(p.heading), sin(p.heading)) * pace;
    // on top of its own way it is shoved by those too close and dragged by its bonds
    var shove = push * u.firm + drag * u.spring;
    shove /= max(length(shove), 1.0);
    var q = p.pos + p.vel + shove;
    q = min(q - floor(q / GF) * GF, vec2f(GF - 0.001));
    let nc = wrapCell(vec2i(floor(q)));
    var at = ci;
    if (textureLoad(walls, nc, 0).r > 0.5) {
      p.heading += 3.1415927;
    } else {
      p.pos = q;
      at = u32(nc.y) * G + u32(nc.x);
    }
    // sign in to the cell, so the neighbours find this one next step
    let seat = atomicAdd(&occCur[at], 1u);
    if (seat < KT) { tabCur[at * KT + seat] = i; }
    snapCur[i] = vec4f(p.pos, p.energy, p.hue);
    // tell the cell there is a parent here for whoever dies nearby
    if ((p.flags & 2u) != 0u) { atomicStore(&ready[at], i + 1u); }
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
    atomicAdd(&stats[10], links);
    atomicAdd(&stats[11], bit);
    atomicAdd(&stats[12], gave);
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
