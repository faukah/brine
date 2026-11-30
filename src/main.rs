//! brine: particles that each carry their own mutating neural net, living
//! on a shared field tensor.
//!
//! They read the field, absorb from it and write to it. Each has a chemistry
//! (what each food channel is worth to it, which channels it steers towards,
//! which signals it calls on) and a small recurrent net that sets its pace
//! and agility, when it splits, what it writes where, whom it holds on to,
//! feeds or bites. Children inherit both, mutated, are born holding on to
//! their parent and take the place of whoever died nearby.

mod app;
mod headless;
mod params;
mod rng;
mod shot;
mod sim;
mod walls;

use std::path::PathBuf;

use misstep::{OptionExt as _, Result, bail};
use pound::Parse;

use crate::{sim::Sim, walls::Layout};

/// Particles with their own mutating neural nets, living on a shared field.
#[derive(Parse)]
#[pound(name = "brine")]
pub struct Args {
  /// Particle slots. Each takes 1.5 KiB of GPU memory for its network.
  #[pound(short, long, default = "1048576")]
  n: u32,

  /// Cells per side of the field.
  #[pound(long, default = "2048")]
  grid: u32,

  /// World seed.
  #[pound(long, default = "1")]
  seed: u32,

  /// Walls to start with: none, border, gridN or mazeN.
  #[pound(long)]
  layout: Option<String>,

  /// Override a parameter, as name=value. Repeatable.
  #[pound(long)]
  set: Vec<String>,

  /// Run without a window for this many steps, then write a frame.
  #[pound(long)]
  headless: Option<u32>,

  /// Where a headless run, or a window given --frames, writes its frame.
  #[pound(short, long, default = "frame.png")]
  output: PathBuf,

  /// Window: take a screenshot after this many frames, report the rates
  /// and quit.
  #[pound(long)]
  frames: Option<u64>,

  /// Draw ink on paper instead of lit balls in the dark.
  #[pound(long)]
  paper: bool,

  /// Side of headless frames in pixels.
  #[pound(long, default = "1024")]
  size: u32,

  /// Headless: print stats every this many steps.
  #[pound(long, default = "1000")]
  every: u32,

  /// Headless: also write this many evenly spaced intermediate frames.
  #[pound(long, default = "0")]
  shots: u32,

  /// Headless: also write a frame zoomed this much onto a sun.
  #[pound(long)]
  closeup: Option<f32>,

  /// Which sun --closeup looks at.
  #[pound(long, default = "0")]
  sun: usize,
}

impl Args {
  /// Applies the layout and parameter overrides to a fresh simulation.
  fn apply(&self, sim: &mut Sim) -> Result<()> {
    if let Some(name) = &self.layout {
      let layout = Layout::parse(name)
        .with_context(|| format!("unknown layout {name:?}"))?;
      sim.walls.layout(layout, self.seed);
    }
    sim.view.paper = self.paper;
    for pair in &self.set {
      let (name, value) = pair
        .split_once('=')
        .with_context(|| format!("--set wants name=value, got {pair:?}"))?;
      let value: f32 = value.parse()?;
      if !sim.params.set(name, value) {
        let known: Vec<_> = params::SPECS.iter().map(|s| s.name).collect();
        bail!("unknown parameter {name:?}; known: {}", known.join(", "));
      }
    }
    Ok(())
  }
}

fn main() -> Result<()> {
  misstep::install_panic_hook();
  let args = Args::parse();
  match args.headless {
    Some(steps) => headless::run(&args, steps),
    None => app::run(args),
  }
}
