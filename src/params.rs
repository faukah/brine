//! Tunable simulation parameters.
//!
//! The order of [`SPECS`] is the order of the `f32` block in the shader
//! uniform `U` (see `shaders/common.wgsl`); the two must stay in step.

use bytemuck::{Pod, Zeroable};

/// One tunable: its uniform slot is its index in [`SPECS`].
pub struct Spec {
  pub name:    &'static str,
  pub default: f32,
  pub min:     f32,
  pub max:     f32,
  /// Whether a slider for it should be logarithmic.
  pub log:     bool,
  pub help:    &'static str,
}

const fn spec(
  name: &'static str,
  default: f32,
  min: f32,
  max: f32,
  log: bool,
  help: &'static str,
) -> Spec {
  Spec {
    name,
    default,
    min,
    max,
    log,
    help,
  }
}

pub const COUNT: usize = 49;

/// Floats that bring the block of tunables up to the 16-byte boundary the
/// shader's arrays start on.
pub const TAIL: usize = (4 - COUNT % 4) % 4;

const fn same(a: &str, b: &str) -> bool {
  let (a, b) = (a.as_bytes(), b.as_bytes());
  if a.len() != b.len() {
    return false;
  }
  let mut i = 0;
  while i < a.len() {
    if a[i] != b[i] {
      return false;
    }
    i += 1;
  }
  true
}

/// Slot of the tunable called `name`. A name that is not in [`SPECS`] runs
/// off its end, which fails the build.
const fn slot(name: &str) -> usize {
  let mut i = 0;
  while !same(SPECS[i].name, name) {
    i += 1;
  }
  i
}

/// The tunables the host reads itself.
const SUN: usize = slot("sun");
const LEAK: usize = slot("leak");
const DRIFT: usize = slot("drift");
const GLOW: usize = slot("glow");

pub const SPECS: [Spec; COUNT] = [
  spec(
    "absorb",
    0.05,
    0.005,
    0.5,
    true,
    "most of its cell's food a particle takes in per step",
  ),
  spec(
    "basal",
    0.001,
    1e-4,
    0.02,
    true,
    "energy per step just to exist",
  ),
  spec(
    "param_cost",
    5e-9,
    1e-9,
    1e-5,
    true,
    "energy per step per active network weight",
  ),
  spec(
    "move_cost",
    0.001,
    1e-5,
    0.05,
    true,
    "energy per step per speed squared",
  ),
  spec(
    "turn",
    0.25,
    0.0,
    1.5,
    false,
    "radians a particle of middling agility turns per step",
  ),
  spec(
    "fan",
    0.6,
    0.05,
    1.5,
    false,
    "angle between the middle feeler and the outer two, in radians",
  ),
  spec(
    "speed",
    0.6,
    0.0,
    2.0,
    false,
    "cells a particle of middling pace moves per step",
  ),
  spec(
    "noise",
    0.02,
    0.0,
    2.0,
    false,
    "random wobble per step: of the heading, in radians, or of the velocity \
     of one that does not steer, in cells",
  ),
  spec(
    "split_min_e",
    0.6,
    0.1,
    5.0,
    false,
    "energy needed before a particle may split",
  ),
  spec(
    "split_cost",
    0.02,
    0.0,
    0.5,
    false,
    "energy lost by the parent on a split",
  ),
  spec(
    "write_max",
    0.01,
    0.0,
    0.1,
    false,
    "max fraction of own energy written to the field per step",
  ),
  spec(
    "age_scale",
    300.0,
    200.0,
    50000.0,
    true,
    "steps; the chance of dying grows with (age / this)^2",
  ),
  spec(
    "mut_w",
    0.02,
    0.0,
    0.3,
    false,
    "per-word weight mutation probability at birth",
  ),
  spec(
    "mut_chem",
    0.04,
    0.0,
    0.5,
    false,
    "chemistry mutation size at birth",
  ),
  spec(
    "spawn_prob",
    2e-5,
    1e-7,
    1.0,
    true,
    "per dead slot per step: spontaneous random organism",
  ),
  spec(
    "sense_gain",
    3.0,
    0.1,
    20.0,
    true,
    "how much food counts when steering",
  ),
  spec(
    "hazard",
    1e-4,
    1e-7,
    1e-2,
    true,
    "baseline chance of dying per step",
  ),
  spec(
    "field_init",
    0.3,
    0.0,
    2.0,
    false,
    "primordial soup in the sun channels at reset",
  ),
  spec(
    "e0",
    1.5,
    0.1,
    10.0,
    false,
    "energy of a spontaneous organism",
  ),
  spec(
    "sun",
    0.0045,
    0.0,
    0.05,
    true,
    "peak energy injected per cell per step at a sun's centre",
  ),
  spec(
    "sense_eps",
    0.002,
    1e-5,
    0.1,
    true,
    "food level below which a feeler stops telling more from less",
  ),
  spec(
    "heat",
    0.1,
    0.0,
    1.0,
    false,
    "share of spent energy lost as heat; the rest is excreted into the field",
  ),
  spec(
    "presence",
    1.0,
    0.0,
    4.0,
    false,
    "what every live particle leaves in the presence channel per step",
  ),
  spec(
    "ambient",
    0.0,
    0.0,
    0.1,
    false,
    "light every cell gets per step, spread over the sun channels",
  ),
  spec(
    "signal",
    1.0,
    0.0,
    4.0,
    false,
    "how loud particles are on the five signal channels",
  ),
  spec(
    "tox",
    1.0,
    0.0,
    1.0,
    false,
    "how much of an absorbed poison's worth a particle loses",
  ),
  spec(
    "turf",
    5.0,
    1.0,
    64.0,
    true,
    "how far from a death, in cells, the parent of its replacement may be",
  ),
  spec(
    "roam",
    0.01,
    0.0,
    1.0,
    false,
    "chance per step that an empty slot takes a child from anywhere instead",
  ),
  spec(
    "cling",
    16.0,
    0.0,
    64.0,
    false,
    "how much a signal counts when steering",
  ),
  spec(
    "crowd",
    0.01,
    0.0,
    1.0,
    false,
    "how much crowding counts against a spot when steering; it grows with the \
     square of the crowd",
  ),
  spec(
    "spring",
    0.35,
    0.0,
    1.0,
    false,
    "how much of the way back to its resting length a bond pulls per step",
  ),
  spec(
    "firm",
    0.5,
    0.0,
    1.0,
    false,
    "how hard particles that overlap push each other apart",
  ),
  spec(
    "bite",
    0.02,
    0.0,
    0.5,
    true,
    "most energy one bite takes, off a stranger far poorer than the biter; a \
     twentieth of it is what trying costs",
  ),
  spec(
    "spoils",
    0.5,
    0.0,
    1.0,
    false,
    "share of a bite the biter keeps; the rest is spilt as waste",
  ),
  spec(
    "share",
    0.1,
    0.0,
    1.0,
    false,
    "most of the difference in energy a particle gives per step to one it \
     holds",
  ),
  spec(
    "heed",
    1.0,
    0.0,
    8.0,
    false,
    "how much the nearest stranger and the drag of bonds count when steering",
  ),
  spec(
    "touch",
    0.0,
    0.0,
    1.0,
    false,
    "above a half, particles shove, hold, feed and bite each other; below, \
     they meet only through the field",
  ),
  spec(
    "excrete",
    1.0,
    0.0,
    1.0,
    false,
    "above a half, a particle takes from the field only what feeds it and its \
     waste feeds its own kind; below, it takes its share of everything and \
     its waste is what poisons it",
  ),
  spec(
    "crave",
    1.0,
    0.0,
    1.0,
    false,
    "how far a newcomer starts out drawn to what feeds it; it mutates from \
     there",
  ),
  spec(
    "leak",
    0.03,
    0.0001,
    0.2,
    true,
    "least share of the food in a cell that is lost each step",
  ),
  spec("suns", 256.0, 1.0, 256.0, true, "how many suns shine"),
  spec(
    "drift",
    3.0,
    0.1,
    100.0,
    true,
    "how fast the suns wander, against one lap in 8,000 to 24,000 steps",
  ),
  spec(
    "glow",
    0.5,
    0.1,
    3.0,
    true,
    "how wide the suns are, against 1% to 3% of the world",
  ),
  spec(
    "passive",
    0.0,
    0.0,
    1.0,
    false,
    "above a half, a particle does not steer: the field pushes it toward what \
     it likes and it comes to rest where the pushes balance",
  ),
  spec(
    "force",
    1.0,
    0.001,
    10.0,
    true,
    "how hard the field pushes a particle that does not steer",
  ),
  spec(
    "glide",
    0.9,
    0.0,
    0.999,
    false,
    "share of its velocity a particle that does not steer keeps each step",
  ),
  spec(
    "flock",
    1.0,
    0.0,
    1.0,
    false,
    "how far a newcomer starts out drawn to the signals it makes and put off \
     by the rest; at zero each signal pulls or pushes it at random",
  ),
  spec(
    "aim",
    0.0,
    0.0,
    8.0,
    false,
    "how far to one side of itself a particle that does not steer may leave \
     its signals, in cells. Which side is in its genome, so a family that \
     likes its own signals travels",
  ),
  spec(
    "think",
    1.0,
    1.0,
    16.0,
    false,
    "a net thinks on every so-manieth step and its particle goes by what it \
     last thought in between; fractions are dropped. Running the nets is most \
     of what a step costs",
  ),
];

/// Current value of every tunable, laid out exactly as the shader reads it.
#[repr(transparent)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Params(pub [f32; COUNT]);

impl Default for Params {
  fn default() -> Self {
    Self(core::array::from_fn(|i| SPECS[i].default))
  }
}

impl Params {
  /// Sets a tunable by name; `false` if there is none called that.
  pub fn set(&mut self, name: &str, value: f32) -> bool {
    SPECS.iter().position(|s| s.name == name).is_some_and(|i| {
      self.0[i] = value;
      true
    })
  }

  pub const fn sun(&self) -> f32 {
    self.0[SUN]
  }

  pub const fn leak(&self) -> f32 {
    self.0[LEAK]
  }

  pub const fn drift(&self) -> f32 {
    self.0[DRIFT]
  }

  pub const fn glow(&self) -> f32 {
    self.0[GLOW]
  }
}
