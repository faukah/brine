// Shared by every shader. N, G, GI, GF are prepended by the host.
const F: u32 = 16u;
const IN_V4: u32 = 13u;   // 16 values + 16 d/dx + 16 d/dy + (energy, vx, vy, 1)
const H1M: u32 = 64u;     // widest first hidden layer
const H2M: u32 = 32u;     // widest second hidden layer
const OUT: u32 = 20u;     // split gate, child share, write gate, write amount, F-dim aim
const W1: u32 = 832u;     // H1M * IN_V4 words
const W2: u32 = 512u;     // H2M * H1M / 4 words
const WORDS: u32 = 1504u; // u32 words per particle, 4 int8 weights each
const K_SUN: u32 = 12u;
const SCALE: f32 = 65536.0;

struct U {
  step: u32, seed: u32, mode: u32, pad: u32,
  absorb: f32, basal: f32, paramCost: f32, moveCost: f32,
  friction: f32, forceGain: f32, maxSpeed: f32, noise: f32,
  splitMinE: f32, splitCost: f32, writeMax: f32, ageScale: f32,
  mutW: f32, mutChem: f32, spawnProb: f32, senseGain: f32,
  hazard: f32, fieldInit: f32, e0: f32, sun: f32,
  senseEps: f32, heat: f32, pressure: f32, presence: f32,
  ambient: f32,
  decay: array<vec4f, 4>,
  diff: array<vec4f, 4>,
}
struct P {
  pos: vec2f, vel: vec2f,
  energy: f32, age: f32, flags: u32, childE: f32,
  h1: u32, h2: u32, range: f32, lineage: u32,
}
struct Gn { e: array<vec4f, 4>, v: array<vec4f, 4> }

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rs(s: ptr<function, u32>) -> f32 { *s = pcg(*s); return f32(*s >> 8u) * (1.0 / 16777216.0); }
fn rn(s: ptr<function, u32>) -> f32 { return (rs(s) + rs(s) + rs(s) + rs(s) - 2.0) * 1.7320508; }
fn wrapCell(c: vec2i) -> vec2i { return ((c % GI) + GI) % GI; }
