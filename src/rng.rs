//! Small deterministic generator for world layout (suns, mazes, colours).
//!
//! Everything random on the GPU side uses its own hash; this only seeds the
//! handful of host-side choices, and matches the generator the browser
//! prototype used so a seed gives the same world in both.

/// Mulberry32.
pub struct Rng(u32);

impl Rng {
  pub const fn new(seed: u32) -> Self {
    Self(seed)
  }

  /// Next value in `[0, 1)`.
  pub fn next(&mut self) -> f64 {
    self.0 = self.0.wrapping_add(0x6D2B_79F5);
    let a = self.0;
    let mut t = (a ^ (a >> 15)).wrapping_mul(1 | a);
    t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(0x3D | t)) ^ t;
    f64::from(t ^ (t >> 14)) / 4_294_967_296.0
  }
}
