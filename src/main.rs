//! brine: particles that each carry their own mutating neural net, living
//! on a shared field tensor.
//!
//! They read the field, absorb from it and write to it. Each has a chemistry
//! (what each food channel is worth to it, which channels it steers towards,
//! which signals it calls on) and a recurrent net that sets its pace and
//! agility, when it splits and what it writes where. Children inherit both,
//! mutated, and take the place of whoever died nearby. What a particle
//! spends goes back into the field, as food for its own kind or for others.
//!
//! With `touch` on they also shove, hold, feed and bite each other; see
//! [`WORLDS`] for the ready-made combinations.

mod app;
mod control;
mod engine;
mod headless;
mod params;
mod rng;
mod serve;
mod shot;
mod sim;
mod walls;
mod watch;
mod wire;

use std::path::PathBuf;

use misstep::{OptionExt as _, Result, bail, ensure};
use pound::Parse;

use crate::{
  sim::{Shape, Sim},
  walls::Layout,
};

/// A ready-made world: how many particles on how large a field, how wide
/// their nets may get, and the parameters that differ from the defaults.
struct World {
  name:     &'static str,
  n:        u32,
  grid:     u32,
  brain:    u32,
  channels: u32,
  set:      &'static [(&'static str, f32)],
}

const WORLDS: [World; 4] = [
  // Nearly two particles a cell, lit by a few wide suns that wander, with
  // dark between them. Nobody steers: the field pushes each one, so weakly
  // that one alone stays where it is and only a crowd moves anything. Each
  // signal pulls or pushes a newcomer at random, so kinds chase, flee and
  // ring each other instead of sorting. Each leaves its signals to one side
  // of itself, the side its genome names, so a heap of kin that likes its
  // own signals travels, with whoever it draws in tow. Its net only decides
  // when it splits, what it writes and how loud it calls, and a net that
  // thinks on every eighth step does that as well as one that thinks on
  // each. Lives are long, and newcomers with random genomes fill the empty
  // slots as dust.
  World {
    name:     "sea",
    n:        1_048_576,
    grid:     768,
    brain:    20,
    channels: 16,
    set:      &[
      ("passive", 1.0),
      ("force", 0.1),
      ("glide", 0.6),
      ("flock", 0.0),
      ("aim", 3.0),
      ("think", 8.0),
      ("cling", 48.0),
      ("crowd", 0.0),
      ("noise", 0.0),
      ("sun", 0.02),
      ("suns", 8.0),
      ("glow", 3.0),
      ("drift", 0.3),
      ("age_scale", 1000.0),
      ("spawn_prob", 0.05),
    ],
  },
  // Few particles with big nets that meet only through the field. It is lit
  // by many small wandering suns alone, leaks, and poisons as much as it
  // feeds; what a particle spends comes back as food for its own kind.
  World {
    name:     "brains",
    n:        131_072,
    grid:     736,
    brain:    96,
    channels: 16,
    set:      &[],
  },
  // Many particles with small nets that shove, hold, feed and bite each
  // other around the suns.
  World {
    name:     "creatures",
    n:        1_048_576,
    grid:     2048,
    brain:    20,
    channels: 16,
    set:      &[
      ("touch", 1.0),
      ("tox", 0.3),
      ("sun", 0.008),
      ("field_init", 0.1),
      ("param_cost", 5e-8),
      ("excrete", 0.0),
      ("crave", 0.0),
      ("leak", 0.0007),
      ("heat", 0.3),
      ("suns", 24.0),
      ("drift", 1.0),
      ("glow", 1.0),
    ],
  },
  // Many particles with small nets under light that falls everywhere, which
  // start out as a web of veins and rings.
  World {
    name:     "webs",
    n:        1_048_576,
    grid:     2048,
    brain:    20,
    channels: 16,
    set:      &[
      ("tox", 0.3),
      ("ambient", 0.004),
      ("sun", 0.003),
      ("param_cost", 5e-8),
      ("excrete", 0.0),
      ("crave", 0.0),
      ("leak", 0.0007),
      ("heat", 0.3),
      ("suns", 24.0),
      ("drift", 1.0),
      ("glow", 1.0),
    ],
  },
];

/// Particles with their own mutating neural nets, living on a shared field.
#[derive(Parse)]
#[pound(name = "brine")]
#[expect(
  clippy::struct_excessive_bools,
  reason = "each is a switch on the command line"
)]
pub struct Args {
  /// Which world to run: sea (1M particles that do not steer, pushed around
  /// by the field, in heaps around a few wide suns with dust between), brains
  /// (131k that steer, with nets of up to 15k weights, around many small
  /// suns), creatures (1M with small nets that hold, feed and bite each
  /// other) or webs (1M with small nets that steer under light that falls
  /// everywhere).
  #[pound(long, default = "sea")]
  world: String,

  /// Particle slots, instead of the world's.
  #[pound(short, long)]
  n: Option<u32>,

  /// Widest recurrent state a particle's net may evolve, instead of the
  /// world's: a multiple of 4 up to 128. A net that wide has
  /// brain * (brain + 2 * channels + 27) weights of one byte each.
  #[pound(long)]
  brain: Option<u32>,

  /// Channels of the field, instead of the world's: 16, 24 or 32. With 16
  /// they are the hand-set ones the older worlds were tuned on; otherwise
  /// each gets a decay and a spread of its own from the seed.
  #[pound(long)]
  channels: Option<u32>,

  /// Cells per side of the field, instead of the world's.
  #[pound(long)]
  grid: Option<u32>,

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

  /// Colour particles by which way and how fast they move instead of by
  /// what they are.
  #[pound(long)]
  motion: bool,

  /// Side of headless frames in pixels.
  #[pound(long, default = "1024")]
  size: u32,

  /// Headless: print stats every this many steps.
  #[pound(long, default = "1000")]
  every: u32,

  /// Headless: time each pass of a step on the GPU and print the averages
  /// with the stats.
  #[pound(long)]
  profile: bool,

  /// Headless: also write this many evenly spaced intermediate frames.
  #[pound(long, default = "0")]
  shots: u32,

  /// Headless: take those intermediate frames from only this many steps at
  /// the end of the run.
  #[pound(long)]
  shots_over: Option<u32>,

  /// Headless: also write a frame zoomed this much onto a sun.
  #[pound(long)]
  closeup: Option<f32>,

  /// Which sun --closeup looks at.
  #[pound(long, default = "0")]
  sun: usize,

  /// Start from the world saved in this snapshot instead of a fresh one. Its
  /// size, parameters and walls are the snapshot's; --set still applies.
  #[pound(long)]
  load: Option<PathBuf>,

  /// Headless: save the world to this snapshot at the end of the run.
  #[pound(long)]
  save: Option<PathBuf>,

  /// Send one command to a running window and print its answer, instead of
  /// running anything. `help` lists the commands.
  #[pound(long)]
  ask: Option<String>,

  /// Socket a window or a server listens on and --ask talks to, instead of
  /// brine.sock in the runtime directory.
  #[pound(long)]
  socket: Option<PathBuf>,

  /// Which GPU to use, counted from 0 in the order the system lists them,
  /// instead of the fastest. Renderers that compute on the CPU are not
  /// counted; a number too high lists the GPUs.
  #[pound(long)]
  gpu: Option<usize>,

  /// Run without a window, for windows elsewhere to watch: step the world
  /// until killed and listen on --socket.
  #[pound(long)]
  serve: bool,

  /// Open a window on a world that a brine --serve steps, instead of on one
  /// stepped here: the path of its socket, or the machine it runs on as ssh
  /// reaches it. What the window gets is where the particles are, and it
  /// draws them itself.
  #[pound(long)]
  watch: Option<String>,

  /// How brine is called on the machine --watch names.
  #[pound(long, default = "brine")]
  remote: String,

  /// Join standard input and output to a server's socket; what --watch runs
  /// on the machine it names.
  #[pound(long)]
  pipe: bool,
}

impl Args {
  fn world(&self) -> Result<&'static World> {
    WORLDS
      .iter()
      .find(|w| w.name == self.world)
      .with_context(|| {
        let known: Vec<_> = WORLDS.iter().map(|w| w.name).collect();
        format!(
          "unknown world {:?}; known: {}",
          self.world,
          known.join(", ")
        )
      })
  }

  /// Where a window listens for commands, and where --ask sends one.
  fn socket(&self) -> PathBuf {
    self.socket.clone().unwrap_or_else(control::default_path)
  }

  /// Particle slots, grid side, net width and channels: those of the snapshot
  /// to load, else what was asked for, else the world's.
  fn shape(&self) -> Result<Shape> {
    if let Some(path) = &self.load {
      return sim::shape_of(path);
    }
    let world = self.world()?;
    Ok(Shape {
      n:        self.n.unwrap_or(world.n),
      grid:     self.grid.unwrap_or(world.grid),
      brain:    self.brain.unwrap_or(world.brain),
      channels: self.channels.unwrap_or(world.channels),
    })
  }

  /// Applies the world, the layout, the snapshot to load and the parameter
  /// overrides to a fresh simulation.
  fn apply(&self, sim: &mut Sim) -> Result<()> {
    for &(name, value) in self.world()?.set {
      ensure!(sim.params.set(name, value), "world sets unknown {name:?}");
    }
    sim.defaults = sim.params;
    if let Some(name) = &self.layout {
      let layout = Layout::parse(name)
        .with_context(|| format!("unknown layout {name:?}"))?;
      sim.walls.layout(layout, self.seed);
    }
    sim.view.paper = self.paper;
    sim.view.motion = self.motion;
    if let Some(path) = &self.load {
      sim.load(path)?;
    }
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
  if let Some(line) = &args.ask {
    println!("{}", control::ask(&args.socket(), line)?);
    return Ok(());
  }
  if args.pipe {
    return control::pipe(&args.socket());
  }
  if args.serve {
    return serve::run(&args);
  }
  match args.headless {
    Some(steps) => headless::run(&args, steps),
    None => app::run(args),
  }
}
