//! Where the world a window shows is stepped: on this machine's GPU, or by a
//! server the window watches.

use eframe::wgpu;

use crate::{
  params::Params,
  sim::{Shape, Sim, Stats, View},
  walls::Layout,
  watch::Watch,
};

pub enum Engine {
  Here(Box<Sim>),
  There(Box<Watch>),
}

impl Engine {
  /// Camera and look, to change them.
  pub fn view(&mut self) -> &mut View {
    match self {
      Self::Here(sim) => &mut sim.view,
      Self::There(watch) => &mut watch.view,
    }
  }

  /// Camera and look as they are.
  pub fn looks(&self) -> View {
    match self {
      Self::Here(sim) => sim.view,
      Self::There(watch) => watch.view,
    }
  }

  pub fn params(&mut self) -> &mut Params {
    match self {
      Self::Here(sim) => &mut sim.params,
      Self::There(watch) => &mut watch.params,
    }
  }

  /// What the parameters go back to when asked.
  pub fn defaults(&self) -> Params {
    match self {
      Self::Here(sim) => sim.defaults,
      Self::There(watch) => watch.defaults,
    }
  }

  pub fn shape(&self) -> Shape {
    match self {
      Self::Here(sim) => sim.shape(),
      Self::There(watch) => watch.shape(),
    }
  }

  /// Cells per side of the field.
  pub fn g(&self) -> u32 {
    self.shape().grid
  }

  pub fn seed(&self) -> u32 {
    match self {
      Self::Here(sim) => sim.seed(),
      Self::There(watch) => watch.seed(),
    }
  }

  pub fn step_count(&self) -> u32 {
    match self {
      Self::Here(sim) => sim.step_count(),
      Self::There(watch) => watch.step_count(),
    }
  }

  pub fn stats(&self) -> Stats {
    match self {
      Self::Here(sim) => sim.stats(),
      Self::There(watch) => watch.stats(),
    }
  }

  /// A number that changes whenever there is something new to draw: the
  /// steps taken here, or the frames that came in from there.
  pub fn moment(&self) -> u32 {
    match self {
      Self::Here(sim) => sim.step_count(),
      Self::There(watch) => watch.frames(),
    }
  }

  /// How much comes in from a server, for the HUD; nothing for a world
  /// stepped here.
  pub fn link(&self) -> String {
    match self {
      Self::Here(_) => String::new(),
      Self::There(watch) => {
        let (frames, bytes) = watch.rate();
        format!("  {frames:.0} frames/s  {:.1} MB/s", bytes / 1e6)
      },
    }
  }

  /// Starts a fresh world from `seed`, keeping walls, view and parameters.
  pub fn reset(&mut self, seed: u32) {
    match self {
      Self::Here(sim) => sim.reset(seed),
      Self::There(watch) => watch.reset(seed),
    }
  }

  /// Paints a stroke of wall, or with `value` 0 of no wall.
  pub fn stroke(&mut self, from: [f32; 2], to: [f32; 2], r: f32, value: u8) {
    match self {
      Self::Here(sim) => sim.walls.stroke(from, to, r, value),
      Self::There(watch) => watch.stroke(from, to, r, value),
    }
  }

  /// Lays the walls out as the layout at `index` of [`Layout::ALL`].
  pub fn layout(&mut self, index: usize) {
    match self {
      Self::Here(sim) => {
        let seed = sim.seed();
        sim
          .walls
          .layout(Layout::ALL[index % Layout::ALL.len()], seed);
      },
      Self::There(watch) => watch.layout(index),
    }
  }

  pub fn clear_walls(&mut self) {
    match self {
      Self::Here(sim) => sim.walls.clear(),
      Self::There(watch) => watch.clear_walls(),
    }
  }

  /// Whether the walls changed since they were last drawn.
  pub fn walls_dirty(&self) -> bool {
    match self {
      Self::Here(sim) => sim.walls.dirty(),
      Self::There(watch) => watch.walls.dirty(),
    }
  }

  /// Draws the world into `target`, which is `width` by `height` pixels.
  pub fn render(
    &mut self,
    target: &wgpu::TextureView,
    width: u32,
    height: u32,
  ) {
    match self {
      Self::Here(sim) => sim.render(target, width, height),
      Self::There(watch) => watch.render(target, width, height),
    }
  }
}
