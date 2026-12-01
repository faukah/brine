// Shared by every shader. The host prepends N, G, GI, GF; the widest recurrent state a net may have, HM (a
// multiple of four) with HV4 = HM / 4; and the number of field channels F with L = F / 4, the layers of the
// field texture, four channels to a layer.
//
// Channels in order: LIT food channels that get light, then food only life fills, up to FOOD; then SIG signals
// nobody can eat; the last one is presence.
const SIG: u32 = F / 4u + 1u;
const FOOD: u32 = F - SIG - 1u;
const LIT: u32 = 3u * F / 8u;
const SV4: u32 = (SIG + 3u) / 4u; // vec4s that hold a genome's say on the signal channels
const LMAX: u32 = 8u;             // layers the uniform block has room for
// Net inputs: F field values + (better ahead, better right, speed, net gain) + (energy, age, crowd, 1)
// + nearest other (closeness, kinship, its energy against mine, my bonds) + (it ahead, it right, bond drag
// ahead, drag right).
const IN_V4: u32 = L + 4u;
// Net outputs: split gate, child share, write gate, write amount; from O_AIM one aim per food channel; from
// O_SIG one volume per signal; from O_ACT pace, aim, agility, grip, give, bite, approach, follow.
const OUT: u32 = F + 11u;
const O_AIM: u32 = 4u;
const O_SIG: u32 = 4u + FOOD;
const O_ACT: u32 = O_SIG + SIG;
const OV4: u32 = (OUT + 3u) / 4u; // vec4s that hold a net's outputs
const MV4: u32 = HV4 + OV4;       // vec4s of a particle's mind: its net's state, then what it last put out
const WX: u32 = HM * IN_V4;            // words: input -> state
const WH: u32 = HM * HV4;              // words: state -> state
const WORDS: u32 = WX + WH + OUT * HV4; // u32 words per particle, 4 int8 weights each
const KT: u32 = 4u;       // particles a cell can list for its neighbours to find
const K_SUN: u32 = 256u; // most suns there can be; u.suns of them shine
const SCALE: f32 = 65536.0;
const PATCH: f32 = 32.0;   // size of a founding colony, in cells; G is a multiple of it
const AIM: f32 = 3.0;       // how far ahead of or behind itself a particle can write, in cells
const TILE: u32 = 8u;       // side of the squares of cells the particles are taken in, one after the other
const BLOCK: u32 = 64u;     // tiles counted up together
const SEAT: u32 = 8u;       // the bit of a particle's flags from which its seat in its cell is kept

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
  touch: f32, excrete: f32, crave: f32, leak: f32,
  suns: f32, drift: f32, glow: f32,
  passive: f32, force: f32, glide: f32, flock: f32,
  aim: f32, think: f32,
  decay: array<vec4f, LMAX>,
  diff: array<vec4f, LMAX>,
}
struct P {
  pos: vec2f, vel: vec2f,
  energy: f32, age: f32, flags: u32, childE: f32,
  h: u32, hue: f32, range: f32, heading: f32,
  bond: vec4u, // who it holds on to, as slot + 1; 0 is an empty hand
}
// flags: 1 alive, 2 ready to split, 4 its bite landed this step; from bit SEAT up, which seat it took among those
// that signed in to its cell this step.
// e: what taking in each channel is worth. v: which way each channel pulls. s: how loud this one is on each
// signal channel, signal q in s[q / 4][q % 4]. a.xy: to which side of itself one that drifts leaves its signals,
// and how far, as a share of u.aim.
struct Gn { e: array<vec4f, L>, v: array<vec4f, L>, s: array<vec4f, SV4>, a: vec4f }

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rs(s: ptr<function, u32>) -> f32 { *s = pcg(*s); return f32(*s >> 8u) * (1.0 / 16777216.0); }
fn rn(s: ptr<function, u32>) -> f32 { return (rs(s) + rs(s) + rs(s) + rs(s) - 2.0) * 1.7320508; }
// One for each of the four channels of layer k that comes before channel `end`.
fn before(k: u32, end: u32) -> vec4f {
  return select(vec4f(0.0), vec4f(1.0), vec4u(4u * k) + vec4u(0u, 1u, 2u, 3u) < vec4u(end));
}
// Picks the food out of layer k.
fn foodMask(k: u32) -> vec4f { return before(k, FOOD); }
// The short way from a to b on the torus.
fn toward(a: vec2f, b: vec2f) -> vec2f { let d = b - a; return d - GF * round(d / GF); }
fn wrapCell(c: vec2i) -> vec2i { return ((c % GI) + GI) % GI; }
