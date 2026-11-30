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

pub const COUNT: usize = 25;

/// Slot of the sun strength, the one parameter the host reads itself.
const SUN: usize = 19;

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
    0.002,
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
    0.01,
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
    3000.0,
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
    2e-5,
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
    1.0,
    0.0,
    1.0,
    false,
    "1: unassimilated food and upkeep are lost; less: excreted as waste",
  ),
  spec(
    "pressure",
    0.15,
    0.0,
    1.0,
    false,
    "crowding: push down the gradient of the presence channel",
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
    0.05,
    false,
    "light every cell gets per step, spread over the sun channels",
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
