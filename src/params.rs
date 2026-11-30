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

pub const COUNT: usize = 30;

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

/// The one tunable the host reads itself.
const SUN: usize = slot("sun");

pub const SPECS: [Spec; COUNT] = [
  spec(
    "absorb",
    0.05,
    0.005,
    0.5,
    true,
    "max fraction of the local cell a particle absorbs per step",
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
    5e-8,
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
    "friction",
    0.85,
    0.5,
    0.99,
    false,
    "velocity kept each step",
  ),
  spec(
    "force_gain",
    0.1,
    0.0,
    0.5,
    false,
    "how hard chemistry pushes along field gradients",
  ),
  spec(
    "max_speed",
    2.0,
    0.25,
    4.0,
    false,
    "speed limit in cells per step",
  ),
  spec(
    "noise",
    0.003,
    0.0,
    0.3,
    false,
    "brownian jitter in cells per step",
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
    "steps; upkeep and death hazard grow with (age / this)^2",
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
    1e-2,
    true,
    "per dead slot per step: spontaneous random organism",
  ),
  spec(
    "sense_gain",
    3.0,
    0.1,
    20.0,
    true,
    "sharpness of gradient sensing",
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
    0.003,
    1e-4,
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
    "field level below which gradients fade out",
  ),
  spec(
    "heat",
    0.3,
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
    0.012,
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
    0.3,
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
    4.0,
    0.0,
    64.0,
    false,
    "how hard a signal gradient pulls",
  ),
  spec(
    "crowd",
    0.02,
    0.0,
    1.0,
    false,
    "how hard crowding pushes back; it grows with the square of the crowd",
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
}
