// Shared by every shader. N, G, GI, GF are prepended by the host.
const F: u32 = 16u;
const IN_V4: u32 = 8u;    // 16 field values + (better ahead, better right, speed, net gain) + (energy, age, crowd, 1)
                          // + nearest other (closeness, kinship, its energy against mine, my bonds) + (it ahead, it right, bond drag ahead, drag right)
const HM: u32 = 20u;      // widest recurrent state
const HV4: u32 = 5u;      // HM / 4
const OUT: u32 = 27u;     // split gate, child share, write gate, write amount, 10 food aims, 5 signal volumes, pace, aim, agility,
                          // grip, give, bite, approach, follow
const WX: u32 = 160u;     // HM * IN_V4 words: input -> state
const WH: u32 = 100u;     // HM * HV4 words: state -> state
const WORDS: u32 = 395u;  // WX + WH + OUT * HV4 u32 words per particle, 4 int8 weights each
const KT: u32 = 4u;       // particles a cell can list for its neighbours to find
const K_SUN: u32 = 24u;
const SCALE: f32 = 65536.0;
const PATCH: f32 = 32.0;   // size of a founding colony, in cells; G is a multiple of it
const AIM: f32 = 3.0;       // how far ahead of or behind itself a particle can write, in cells

struct U {
  step: u32, seed: u32, mode: u32, pad: u32,
  absorb: f32, basal: f32, paramCost: f32, moveCost: f32,
  turn: f32, fan: f32, speed: f32, noise: f32,
  splitMinE: f32, splitCost: f32, writeMax: f32, ageScale: f32,
  mutW: f32, mutChem: f32, spawnProb: f32, senseGain: f32,
  hazard: f32, fieldInit: f32, e0: f32, sun: f32,
  senseEps: f32, heat: f32, presence: f32, ambient: f32,
  signal: f32, tox: f32, turf: f32, roam: f32,
  cling: f32, crowd: f32, spring: f32, firm: f32,
  bite: f32, spoils: f32, share: f32, heed: f32,
  touch: f32,
  decay: array<vec4f, 4>,
  diff: array<vec4f, 4>,
}
struct P {
  pos: vec2f, vel: vec2f,
  energy: f32, age: f32, flags: u32, childE: f32,
  h: u32, hue: f32, range: f32, heading: f32,
  bond: vec4u, // who it holds on to, as slot + 1; 0 is an empty hand
}
// e: what taking in each channel is worth. v: which way each channel pulls. s: how loud this one is on each of
// the five signal channels (s[0] and s[1].x).
struct Gn { e: array<vec4f, 4>, v: array<vec4f, 4>, s: array<vec4f, 2> }

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rs(s: ptr<function, u32>) -> f32 { *s = pcg(*s); return f32(*s >> 8u) * (1.0 / 16777216.0); }
fn rn(s: ptr<function, u32>) -> f32 { return (rs(s) + rs(s) + rs(s) + rs(s) - 2.0) * 1.7320508; }
// Channels 0..9 are food (0..5 lit, 6..9 only ever excreted), 10..14 are
// signals nobody can eat, 15 is presence. This picks the food out of texture k.
fn foodMask(k: u32) -> vec4f {
  if (k < 2u) { return vec4f(1.0); }
  if (k == 2u) { return vec4f(1.0, 1.0, 0.0, 0.0); }
  return vec4f(0.0);
}
// The short way from a to b on the torus.
fn toward(a: vec2f, b: vec2f) -> vec2f { let d = b - a; return d - GF * round(d / GF); }
fn wrapCell(c: vec2i) -> vec2i { return ((c % GI) + GI) % GI; }
