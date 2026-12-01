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
@group(0) @binding(9) var fld: texture_2d_array<f32>;
@group(0) @binding(10) var samp: sampler;
@group(0) @binding(11) var walls: texture_2d<f32>;
@group(0) @binding(12) var<storage, read_write> hs: array<vec4f>; // per particle: its net's state, then what it last put out
@group(0) @binding(13) var<storage, read_write> ready: array<atomic<u32>>;
// Who was in each cell, and where and how everyone was, when the last step ended. Particles act on each other
// through these and through the mail, never on each other's live state.
@group(0) @binding(14) var<storage, read> tabPrev: array<u32>;
@group(0) @binding(15) var<storage, read_write> tabCur: array<u32>;
@group(0) @binding(16) var<storage, read> snapPrev: array<vec4f>; // pos, energy (below zero: dead), hue (+2: born last step)
@group(0) @binding(17) var<storage, read_write> snapCur: array<vec4f>;
@group(0) @binding(18) var<storage, read_write> mail: array<atomic<i32>>; // per particle: tug x, tug y, energy, tugs
@group(0) @binding(19) var<storage, read> order: array<u32>; // the slots, in the order of their particles' cells

const GRASP: f32 = 1.5; // how far a particle can reach to hold or bite, in cells
const BODY: f32 = 0.6;  // how far apart two that touch sit, and how long a bond at rest is
const SNAP: f32 = 4.0;  // a bond stretched past this breaks
const FEEL: f32 = 1.0;  // how far either side of itself one that drifts feels the slope of the field, in cells

fn loadAll(c: vec2i) -> array<vec4f, L> {
  var f: array<vec4f, L>;
  for (var k = 0u; k < L; k++) { f[k] = textureLoad(fld, c, k, 0); }
  return f;
}
// How much particle i likes what a feeler finds: food counts by its logarithm, so faint trails still lead
// somewhere; signals count plainly, so a crowd calls louder than one; crowding counts against, by its square.
// For one that drifts a loud signal counts by its logarithm too: one caller still counts in full, but a heap of
// them does not pull so hard that its own members are thrown back and forth across it.
fn taste(i: u32, f: array<vec4f, L>) -> f32 {
  var like = 0.0;
  let soft = u.passive > 0.5;
  for (var k = 0u; k < L; k++) {
    let food = log(vec4f(1.0) + f[k] / u.senseEps) * u.senseGain;
    let call = select(f[k], log(vec4f(1.0) + f[k]), soft) * u.cling;
    like += dot(gn[i].v[k], mix(call, food, foodMask(k)));
  }
  let crowd = f[L - 1u].w;
  return like - u.crowd * crowd * crowd;
}
fn sampAll(uv: vec2f) -> array<vec4f, L> {
  var f: array<vec4f, L>;
  for (var k = 0u; k < L; k++) { f[k] = textureSampleLevel(fld, samp, uv, k, 0.0); }
  return f;
}
// Where a particle touches the field. One that steers stands on a single cell. One that drifts lies over the four
// cells around it, each by how much of it is there, which is also how a filtered read of the field at its spot
// weighs them: so what it takes and leaves is centred on itself and pulls it nowhere.
struct Foot { c: array<u32, 4>, w: array<f32, 4> }
fn foot(pos: vec2f, own: u32, spread: bool) -> Foot {
  var f: Foot;
  if (!spread) {
    let c = wrapCell(vec2i(floor(pos)));
    f.c[0] = select(u32(c.y) * G + u32(c.x), own, textureLoad(walls, c, 0).r > 0.5);
    f.w[0] = 1.0;
    return f;
  }
  let s = pos - 0.5;
  let fl = floor(s);
  let fr = s - fl;
  for (var j = 0u; j < 4u; j++) {
    let off = vec2i(i32(j & 1u), i32(j >> 1u));
    let c = wrapCell(vec2i(fl) + off);
    // what would land in a wall stays where the particle is
    f.c[j] = select(u32(c.y) * G + u32(c.x), own, textureLoad(walls, c, 0).r > 0.5);
    f.w[j] = mix(1.0 - fr.x, fr.x, f32(off.x)) * mix(1.0 - fr.y, fr.y, f32(off.y));
  }
  return f;
}
// Adds v to every channel of the cells a footprint covers. Amounts too small for the fixed point are rounded up
// or down by chance, so nothing is lost on average.
fn leave(f: Foot, v: array<vec4f, L>, rng: ptr<function, u32>) {
  for (var j = 0u; j < 4u; j++) {
    if (f.w[j] <= 0.0) { continue; }
    let b = f.c[j] * F;
    for (var k = 0u; k < L; k++) {
      for (var m = 0u; m < 4u; m++) {
        let x = clamp(v[k][m], -1000.0, 1000.0) * f.w[j] * SCALE;
        if (x == 0.0) { continue; }
        let d = i32(floor(x + rs(rng)));
        if (d != 0) { atomicAdd(&dl[b + k * 4u + m], d); }
      }
    }
  }
}
fn post(j: u32, slot: u32, v: f32) {
  let q = i32(round(v * SCALE));
  if (q != 0) { atomicAdd(&mail[j * 4u + slot], q); }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= N) { return; }
  // cell by cell, not slot by slot: see order.wgsl
  let i = order[gid.x];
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

  // ---- chemistry: absorb a share of what is under it ----
  let drifts = u.passive > 0.5;
  let here = foot(p.pos, ci, drifts);
  var c: array<vec4f, L>;
  if (drifts) { c = sampAll(p.pos / GF); } else { c = loadAll(cell); }
  let share = min(u.absorb, 1.0 / f32(max(occPrev[ci], 1u)));
  // Two economies. Kin: it takes from the field only what feeds it, what a poison costs it is spent while the
  // poison stays, and its waste and its remains are food for its own kind. Strangers: it takes its share of
  // everything, and what it cannot use leaves it, with its waste, as what poisons it and so feeds others.
  let own = u.excrete > 0.5;
  var gain = 0.0;
  var delta: array<vec4f, L>;
  var wd: array<vec4f, L>; // which channels its waste goes to
  var fd: array<vec4f, L>; // which channels its remains go to
  var wsum = 0.0;
  var fsum = 0.0;
  for (var k = 0u; k < L; k++) {
    let e = gn[i].e[k];
    let a = c[k] * share * foodMask(k); // signals and presence are not food
    let good = max(e, vec4f(0.0));
    let bad = max(-e, vec4f(0.0));
    let hurt = dot(bad, a) * u.tox;
    let kept = dot(good, a) - hurt;
    gain += kept;
    if (own) {
      waste += hurt;
      delta[k] = -good * a;
      wd[k] = good;
      fd[k] = good;
    } else {
      waste += dot(a, vec4f(1.0)) - kept;
      delta[k] = -a;
      wd[k] = bad;
      fd[k] = good;
    }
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

  // ---- sense, as far as this one's range. One that steers has three feelers ahead, fanned out. One that
  // drifts feels the slope of what it likes, which is also what moves it. ----
  let fwd = vec2f(cos(p.heading), sin(p.heading));
  let side = vec2f(-fwd.y, fwd.x);
  let cf = cos(u.fan);
  let sf = sin(u.fan);
  let reach = p.range / GF;
  let uv = p.pos / GF;
  var likeL = 0.0;
  var likeC = 0.0;
  var likeR = 0.0;
  var slope = vec2f(0.0);
  var better = vec2f(0.0); // ahead, to the right
  if (drifts) {
    // two pairs of probes across it, turned to a new angle every step so that no compass direction is favoured
    let th = rs(&rng) * 6.2831853;
    var acc = vec2f(0.0);
    for (var k = 0u; k < 4u; k++) {
      let d = vec2f(cos(th + f32(k) * 1.5707963), sin(th + f32(k) * 1.5707963));
      acc += d * taste(i, sampAll(uv + d * (FEEL / GF)));
    }
    slope = acc / (2.0 * FEEL);
    better = vec2f(dot(acc, fwd), dot(acc, side));
  } else {
    likeL = taste(i, sampAll(uv + (fwd * cf - side * sf) * reach));
    likeC = taste(i, sampAll(uv + fwd * reach));
    likeR = taste(i, sampAll(uv + (fwd * cf + side * sf) * reach));
    better = vec2f(likeC - 0.5 * (likeL + likeR), likeR - likeL);
  }
  // the nearest it does not hold: how close, which way, how alike in descent
  let close = select(0.0, 1.0 - nd / GRASP, met);
  let nhat = nv / max(nd, 0.05);
  let kin = 1.0 - 4.0 * abs(fract(ns.w - p.hue + 0.5) - 0.5);

  // ---- the particle's own recurrent net. It thinks on every u.think-th step and in between goes by what it
  // last thought: reading a net's weights is most of what a step costs. Whose turn it is goes by tile, so
  // that those taken one after the other think together. ----
  let wb = i * WORDS;
  let sb = i * MV4;
  let every = max(u32(u.think), 1u);
  let tile = (u32(cell.y) / TILE) * (G / TILE) + u32(cell.x) / TILE;
  var o: array<f32, OUT>;
  if ((tile + u.step) % every == 0u) {
    var x: array<vec4f, IN_V4>;
    for (var k = 0u; k < L; k++) { x[k] = c[k] / (vec4f(1.0) + c[k]) * 2.0 - 1.0; }
    // everything else a particle knows, in its own frame so that behaviour does not depend on compass direction
    x[L] = vec4f(tanh(better.x), tanh(better.y), length(p.vel), tanh((gain - cost + got) * 200.0));
    let near = f32(occPrev[ci]);
    x[L + 1u] = vec4f(tanh(p.energy * 0.5) * 2.0 - 1.0, tanh(p.age / u.ageScale) * 2.0 - 1.0, near / (near + 2.0) * 2.0 - 1.0, 1.0);
    // the nearest it does not hold: how close, how alike, how much richer; and how many it holds
    x[L + 2u] = vec4f(close * 2.0 - 1.0, select(0.0, kin, met), select(0.0, tanh(ns.z - p.energy), met), f32(links) * 0.5 - 1.0);
    x[L + 3u] = vec4f(dot(nhat, fwd) * close, dot(nhat, side) * close, tanh(dot(drag, fwd)), tanh(dot(drag, side)));

    let nh = (h + 3u) >> 2u;
    var prev: array<vec4f, HV4>;
    for (var j = 0u; j < HV4; j++) { prev[j] = hs[sb + j]; }
    var hid: array<vec4f, HV4>;
    let gx = 3.0 / sqrt(f32(IN_V4 * 4u));
    let gh = 1.6 / sqrt(f32(h)); // just short of chaos, so a mood lasts
    for (var k = 0u; k < h; k++) {
      let bx = wb + k * IN_V4;
      var ax = 0.0;
      for (var j = 0u; j < IN_V4; j++) { ax += dot(unpack4x8snorm(wt[bx + j]), x[j]); }
      let bh = wb + WX + k * HV4;
      var ah = 0.0;
      for (var j = 0u; j < nh; j++) { ah += dot(unpack4x8snorm(wt[bh + j]), prev[j]); }
      hid[k >> 2u][k & 3u] = tanh(ax * gx + ah * gh);
    }
    for (var j = 0u; j < HV4; j++) { hs[sb + j] = hid[j]; }
    let go = 4.0 / sqrt(f32(h));
    for (var q = 0u; q < OUT; q++) {
      let b = wb + WX + WH + q * HV4;
      var acc = 0.0;
      for (var j = 0u; j < nh; j++) { acc += dot(unpack4x8snorm(wt[b + j]), hid[j]); }
      o[q] = acc * go;
    }
    // kept for the steps it does not think on, if there are any
    if (every > 1u) {
      for (var j = 0u; j < OV4; j++) {
        var v = vec4f(0.0);
        for (var m = 0u; m < 4u; m++) { if (j * 4u + m < OUT) { v[m] = o[j * 4u + m]; } }
        hs[sb + HV4 + j] = v;
      }
    }
  } else {
    for (var j = 0u; j < OV4; j++) {
      let v = hs[sb + HV4 + j];
      for (var m = 0u; m < 4u; m++) { if (j * 4u + m < OUT) { o[j * 4u + m] = v[m]; } }
    }
  }

  // ---- hands: let go of everyone, or give to those it holds and take hold of the nearest ----
  var gave = 0u;
  var gripped = false;
  let grip = o[O_ACT + 3u];
  if (grip < -2.0) {
    p.bond = vec4u(0u);
  } else {
    let rate = u.share * 0.5 * max(tanh(o[O_ACT + 4u]), 0.0);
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
    if (grip > 1.0 && met) {
      for (var b = 0u; b < 4u; b++) {
        if (p.bond[b] == 0u) { p.bond[b] = nj + 1u; gripped = true; break; }
      }
    }
  }
  // ---- teeth: bite the nearest it does not hold. A bite takes more the more the biter, with everyone it
  // holds behind it, outweighs the bitten, and nothing from an equal or from its own kind; part of it feeds,
  // the rest is spilt. Trying costs either way. ----
  var bit = 0u;
  if (o[O_ACT + 5u] > 1.0 && met && !gripped) {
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
  var far: array<vec4f, L>;
  var wrote = 0u;
  if (o[2] > 0.0 && p.energy > 0.0) {
    var aim: array<vec4f, L>;
    var asum = 0.0;
    for (var ch = 0u; ch < FOOD; ch++) {
      let a = max(o[O_AIM + ch], 0.0);
      aim[ch >> 2u][ch & 3u] = a * a;
      asum += a * a;
    }
    if (asum > 1e-6) {
      let ew = p.energy * u.writeMax / (1.0 + exp(-o[3]));
      p.energy -= ew;
      for (var k = 0u; k < L; k++) { far[k] = aim[k] * (ew / asum); }
      wrote = 1u;
    }
  }
  // signal channels nobody can eat: the genome says which are this one's, the net turns each up or down
  for (var q = 0u; q < SIG; q++) {
    let ch = FOOD + q;
    let vol = gn[i].s[q >> 2u][q & 3u] * u.signal * (0.2 + 1.8 / (1.0 + exp(-o[O_SIG + q])));
    far[ch >> 2u][ch & 3u] += vol * (1.0 - u.decay[ch >> 2u][ch & 3u]);
  }
  // Where it writes. One that steers aims along its own heading, ahead or behind. One that drifts writes to one
  // side of itself, the side its genome names: a family all writes to the same side, and what gathers there pulls
  // or pushes the lot of them the same way, so a heap that likes its own signals travels and one alone does not.
  var aim = fwd * (tanh(o[O_ACT + 1u]) * AIM);
  if (drifts) { aim = gn[i].a.xy * u.aim; }
  leave(foot(p.pos + aim, ci, drifts), far, &rng);
  for (var k = 0u; k < L; k++) { delta[k] += wd[k] * (waste / max(wsum, 1e-6)); }

  p.age += 1.0;
  let ageF = p.age / u.ageScale;
  let dead = p.energy <= 0.0 || rs(&rng) < u.hazard * (1.0 + ageF * ageF);

  if (dead) {
    p.flags = 0u;
    if (p.energy > 0.0) {
      for (var k = 0u; k < L; k++) { delta[k] += fd[k] * (p.energy / max(fsum, 1e-6)); }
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
    if (drifts) {
      // ---- move: pushed up the slope of what it likes and slowed by drag. The net has no say; it comes to
      // rest where the pushes balance ----
      p.vel = p.vel * u.glide + slope * u.force + vec2f(rn(&rng), rn(&rng)) * u.noise;
      let sp = length(p.vel);
      let top = u.speed * 2.0;
      if (sp > top) { p.vel *= top / sp; }
      if (sp > 1e-4) { p.heading = atan2(p.vel.y, p.vel.x); }
    } else {
      // ---- move: always forward, steering for whichever feeler likes what it finds; the net sets pace and
      // agility, and how much the nearest stranger and the drag of its bonds count in the choice ----
      let pace = u.speed * 2.0 / (1.0 + exp(-o[O_ACT]));
      let agile = u.turn * 2.0 / (1.0 + exp(-o[O_ACT + 2u]));
      let guide = (nhat * (close * tanh(o[O_ACT + 6u])) + drag / max(length(drag), 1.0) * tanh(o[O_ACT + 7u])) * u.heed;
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
    }
    // on top of its own way it is shoved by those too close and dragged by its bonds
    var shove = push * u.firm + drag * u.spring;
    shove /= max(length(shove), 1.0);
    var q = p.pos + p.vel + shove;
    q = min(q - floor(q / GF) * GF, vec2f(GF - 0.001));
    let nc = wrapCell(vec2i(floor(q)));
    var at = ci;
    if (textureLoad(walls, nc, 0).r > 0.5) {
      p.heading += 3.1415927;
      p.vel = -p.vel;
    } else {
      p.pos = q;
      at = u32(nc.y) * G + u32(nc.x);
    }
    // sign in to the cell, so the neighbours find this one next step
    let seat = atomicAdd(&occCur[at], 1u);
    if (seat < KT) { tabCur[at * KT + seat] = i; }
    p.flags |= seat << SEAT;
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
      atomicAdd(&dl[(u32(cc.y) * G + u32(cc.x)) * F + F - 1u], i32(wgt * u.presence * SCALE));
    }
    atomicAdd(&stats[0], 1u);
    atomicAdd(&stats[3], u32(clamp(p.energy, 0.0, 50.0) * 4.0));
    atomicAdd(&stats[4], u32(np / 256.0 + rs(&rng))); // rounded by chance, so the sum stays true
    atomicAdd(&stats[5], u32(p.age) >> 7u);
    atomicAdd(&stats[6], wrote);
    atomicAdd(&stats[9], u32(length(p.vel) * 64.0));
    atomicAdd(&stats[14], u32(length(p.vel) < 0.05));
    atomicAdd(&stats[10], links);
    atomicAdd(&stats[11], bit);
    atomicAdd(&stats[12], gave);
    // how much it is drawn to what feeds it
    var drawn = 0.0;
    var vv = 0.0;
    for (var k = 0u; k < L; k++) {
      let vf = gn[i].v[k] * foodMask(k);
      drawn += dot(vf, gn[i].e[k]);
      vv += dot(vf, vf);
    }
    atomicAdd(&stats[13], u32((drawn / sqrt(max(vv, 1e-8)) + 1.0) * 32.0 + rs(&rng)));
  }

  leave(here, delta, &rng);
  ps[i] = p;
}
