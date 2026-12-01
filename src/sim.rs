//! The simulation on the GPU: buffers, pipelines, one step, one frame.
//!
//! A step is four compute passes over shared buffers:
//!
//! 1. `particle.wgsl`: every live particle reads the field and its neighbours,
//!    runs its own recurrent net, eats, excretes, writes, holds on, shares,
//!    bites and moves, leaving its field changes in a fixed-point delta buffer.
//! 2. `birth.wgsl`: every dead slot looks for a parent that wants to split and
//!    becomes its mutated child.
//! 3. `field.wgsl`: the field takes the deltas, diffuses, decays and gets its
//!    light.
//! 4. `order.wgsl`: the slots are put in the order of the cells their particles
//!    are in, which is the order the next step takes them in.
//!
//! The field is one `rgba32float` array texture, four channels to a layer,
//! ping-ponged with a second one; `parity` says which is current.
//!
//! Particles never read each other's live state. They find each other
//! through a per-cell table of who was there when the last step ended, read
//! a snapshot of where and how everyone was then, and act on each other
//! through a mailbox of fixed-point sums that its owner empties on its turn.
//! Table and snapshot are ping-ponged like the field.

use core::array;
use std::sync::{
  Arc,
  atomic::{AtomicU8, AtomicU32, Ordering},
};

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use misstep::{Result, bail, ensure};

use crate::{
  params::{self, Params},
  rng::Rng,
  walls::Walls,
};

mod snapshot;

pub use snapshot::shape_of;

/// Size of the shader's `P` (particle state) struct.
const P_BYTES: u64 = 64;
/// Position, energy and hue of a particle as the last step left it.
const SNAP_BYTES: u64 = 16;
/// Tug, energy and tug count sent to a particle by others.
const MAIL_BYTES: u64 = 16;
/// Particles a cell lists for its neighbours to find.
const TABLE_SLOTS: u64 = 4;
/// Most channels a field can have; the uniform block has room for these.
const MAX_CHANNELS: usize = 32;
/// Most suns there can be; the `suns` tunable says how many shine.
const K_SUN: usize = 256;
const STATS_BYTES: u64 = 64;
/// Timestamps a timed step takes: one before and one after each pass.
const STAMPS: u32 = 2 * PASSES.len() as u32;
const STAMP_BYTES: u64 = STAMPS as u64 * 8;
/// Depth buffer the world is drawn with: how far a pixel is from the centre
/// of the particle drawn there.
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// How large a simulation is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Shape {
  /// Particle slots.
  pub n:        u32,
  /// Cells per side of the field.
  pub grid:     u32,
  /// Widest recurrent state a particle's net may evolve.
  pub brain:    u32,
  /// Channels of the field. In order: food that gets light, food only life
  /// fills, signals nobody can eat, and presence.
  pub channels: u32,
}

impl Shape {
  fn check(self) -> Result<()> {
    ensure!(self.n >= 64, "need at least 64 particles");
    ensure!(
      (8..=128).contains(&self.brain) && self.brain.is_multiple_of(4),
      "brain must be a multiple of 4 in 8..=128"
    );
    ensure!(
      (64..=4096).contains(&self.grid) && self.grid.is_multiple_of(32),
      "grid must be a multiple of 32 in 64..=4096"
    );
    ensure!(
      matches!(self.channels, 16 | 24 | 32),
      "channels must be 16, 24 or 32"
    );
    Ok(())
  }

  /// Signal channels; `SIG` in the shaders.
  const fn signals(self) -> u32 {
    self.channels / 4 + 1
  }

  /// Food channels; `FOOD` in the shaders.
  const fn food(self) -> u32 {
    self.channels - self.signals() - 1
  }

  /// Food channels that get light; `LIT` in the shaders.
  const fn lit(self) -> u32 {
    3 * self.channels / 8
  }

  /// Layers of the field texture, four channels each.
  const fn layers(self) -> u32 {
    self.channels / 4
  }

  /// Size of the shader's `Gn` (chemistry) struct: a worth and a pull per
  /// channel and a volume per signal, in whole `vec4f`s, and one more for
  /// where its signals land.
  const fn genome_bytes(self) -> u64 {
    (2 * self.layers() + self.signals().div_ceil(4) + 1) as u64 * 16
  }

  /// Size of a particle's mind: one `f32` for each unit of its net's state
  /// and for each of its outputs, in whole `vec4f`s.
  const fn mind_bytes(self) -> u64 {
    (self.brain / 4 + (self.channels + 11).div_ceil(4)) as u64 * 16
  }

  /// Largest network a particle can evolve, in int8 weights: every state
  /// unit reads every input and every state unit, every output reads every
  /// state unit. The net takes in every channel and sixteen other things,
  /// and puts out eleven things besides one per channel but presence.
  pub const fn max_weights(self) -> u64 {
    let h = self.brain as u64;
    let channels = self.channels as u64;
    h * (channels + 16 + h + channels + 11)
  }

  /// Bytes of GPU memory the network weights of all particles take.
  pub const fn weight_bytes(self) -> u64 {
    self.n as u64 * self.max_weights()
  }
}

/// The device a simulation of this shape needs from `adapter`.
pub fn device_descriptor(
  adapter: &wgpu::Adapter,
  shape: Shape,
) -> wgpu::DeviceDescriptor<'static> {
  let need = shape.weight_bytes();
  // Smooth gradient sensing wants linear filtering of the float field, and
  // timing the passes wants timestamps.
  let features = adapter.features()
    & (wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::TIMESTAMP_QUERY);
  wgpu::DeviceDescriptor {
    label: Some("brine"),
    required_features: features,
    required_limits: wgpu::Limits {
      max_storage_buffer_binding_size: need.max(128 << 20),
      max_buffer_size: need.max(256 << 20),
      max_texture_dimension_2d: 8192,
      // The particle pass alone binds sixteen.
      max_storage_buffers_per_shader_stage: 16,
      ..wgpu::Limits::default()
    },
    ..Default::default()
  }
}

/// Fails early, with a readable reason, if `adapter` cannot hold the weights.
pub fn check_adapter(adapter: &wgpu::Adapter, shape: Shape) -> Result<()> {
  let limits = adapter.limits();
  let have = limits
    .max_storage_buffer_binding_size
    .min(limits.max_buffer_size);
  let need = shape.weight_bytes();
  ensure!(
    have >= need,
    "{} particles need a {} MiB weight buffer, this GPU allows {} MiB; lower \
     --n, --brain or --channels",
    shape.n,
    need >> 20,
    have >> 20
  );
  Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
  step:   u32,
  seed:   u32,
  mode:   u32,
  pad:    u32,
  params: Params,
  tail:   [f32; params::TAIL],
  decay:  [f32; MAX_CHANNELS],
  diff:   [f32; MAX_CHANNELS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SunGpu {
  pos:   [f32; 2],
  inv:   f32,
  power: f32,
  ch:    u32,
  pad:   [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewGpu {
  cam:        [f32; 2],
  scale:      [f32; 2],
  viewport:   [f32; 2],
  radius_px:  f32,
  field_gain: f32,
  paper:      f32,
  motion:     f32,
  pad:        [f32; 2],
}

/// A drifting gaussian energy source.
struct Sun {
  centre: [f64; 2],
  swing:  [f64; 2],
  rate:   [f64; 2],
  phase:  [f64; 2],
  sigma:  f64,
  power:  f64,
  ch:     u32,
}

/// Averages over the steps since the previous readback.
#[derive(Clone, Copy, Default)]
pub struct Stats {
  pub pop:       f32,
  pub births:    f32,
  pub deaths:    f32,
  pub energy:    f32,
  /// Active network weights per particle.
  pub weights:   f32,
  pub age:       f32,
  pub writers:   f32,
  pub splitters: f32,
  pub spawns:    f32,
  pub speed:     f32,
  /// Share that move less than a twentieth of a cell a step.
  pub still:     f32,
  /// Others each particle holds on to.
  pub bonds:     f32,
  pub biters:    f32,
  pub givers:    f32,
  /// How far its pull towards food follows what feeds it, -1 to 1.
  pub drawn:     f32,
}

impl Stats {
  /// The numbers on one line.
  pub fn line(&self) -> String {
    format!(
      "pop {:>7.0}  births {:>6.1}  deaths {:>6.1}  E {:.2}  weights {:>4.0}  \
       age {:>5.0}  split {:>2.0}%  write {:>2.0}%  speed {:.3}  still \
       {:>2.0}%  bonds {:.2}  bite {:>2.0}%  give {:>2.0}%  drawn {:+.2}",
      self.pop,
      self.births,
      self.deaths,
      self.energy,
      self.weights,
      self.age,
      self.splitters * 100.0,
      self.writers * 100.0,
      self.speed,
      self.still * 100.0,
      self.bonds,
      self.biters * 100.0,
      self.givers * 100.0,
      self.drawn,
    )
  }
}

/// The compute passes of a step, in order.
pub const PASSES: [&str; 4] = ["particles", "birth", "field", "order"];

/// The entry points of `order.wgsl`, in the order they run.
const ORDERING: [&str; 6] = [
  "tiles",
  "blocks",
  "scanBlocks",
  "scanTiles",
  "scanCells",
  "place",
];
/// Side of a tile in cells and tiles to a block; `TILE` and `BLOCK` in the
/// shaders.
const TILE: u32 = 8;
const BLOCK: u32 = 64;

/// GPU timestamps around each pass of the last step.
struct Timers {
  set:     wgpu::QuerySet,
  resolve: wgpu::Buffer,
  read:    wgpu::Buffer,
}

/// Camera and look.
#[derive(Clone, Copy, PartialEq)]
pub struct View {
  /// Centre of the view in cells.
  pub centre:     [f32; 2],
  pub zoom:       f32,
  pub field_gain: f32,
  /// Radius particles are drawn with, in cells.
  pub radius:     f32,
  /// Ink on paper instead of lit balls in the dark.
  pub paper:      bool,
  /// Colour particles by which way and how fast they move instead of by
  /// what they are.
  pub motion:     bool,
}

/// What a binding slot holds; its binding number is its position.
#[derive(Clone, Copy)]
enum Slot {
  Uniform,
  Storage,
  ReadOnly,
  /// A float texture and whether it may be linearly filtered.
  Texture(bool),
  /// The field, to read, and whether it may be linearly filtered.
  Field(bool),
  /// A sampler and whether it filters.
  Sampler(bool),
  FieldOut,
}

fn layout(
  device: &wgpu::Device,
  label: &str,
  visibility: wgpu::ShaderStages,
  slots: &[Slot],
) -> wgpu::BindGroupLayout {
  let buffer = |ty| {
    wgpu::BindingType::Buffer {
      ty,
      has_dynamic_offset: false,
      min_binding_size: None,
    }
  };
  let entries: Vec<_> = (0..)
    .zip(slots)
    .map(|(binding, slot)| {
      let ty = match *slot {
        Slot::Uniform => buffer(wgpu::BufferBindingType::Uniform),
        Slot::Storage => {
          buffer(wgpu::BufferBindingType::Storage { read_only: false })
        },
        Slot::ReadOnly => {
          buffer(wgpu::BufferBindingType::Storage { read_only: true })
        },
        Slot::Texture(filterable) => {
          wgpu::BindingType::Texture {
            sample_type:    wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled:   false,
          }
        },
        Slot::Field(filterable) => {
          wgpu::BindingType::Texture {
            sample_type:    wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled:   false,
          }
        },
        Slot::Sampler(true) => {
          wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
        },
        Slot::Sampler(false) => {
          wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering)
        },
        Slot::FieldOut => {
          wgpu::BindingType::StorageTexture {
            access:         wgpu::StorageTextureAccess::WriteOnly,
            format:         wgpu::TextureFormat::Rgba32Float,
            view_dimension: wgpu::TextureViewDimension::D2Array,
          }
        },
      };
      wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
      }
    })
    .collect();
  device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
    label:   Some(label),
    entries: &entries,
  })
}

fn bind(
  device: &wgpu::Device,
  label: &str,
  layout: &wgpu::BindGroupLayout,
  resources: Vec<wgpu::BindingResource<'_>>,
) -> wgpu::BindGroup {
  let entries: Vec<_> = (0..)
    .zip(resources)
    .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
    .collect();
  device.create_bind_group(&wgpu::BindGroupDescriptor {
    label: Some(label),
    layout,
    entries: &entries,
  })
}

fn compute_pipeline(
  device: &wgpu::Device,
  label: &str,
  layout: &wgpu::BindGroupLayout,
  module: &wgpu::ShaderModule,
  entry_point: &str,
) -> wgpu::ComputePipeline {
  let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
    label:              Some(label),
    bind_group_layouts: &[Some(layout)],
    immediate_size:     0,
  });
  device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
    label: Some(label),
    layout: Some(&layout),
    module,
    entry_point: Some(entry_point),
    compilation_options: wgpu::PipelineCompilationOptions::default(),
    cache: None,
  })
}

/// How far each of the five signal channels of a 16-channel field carries,
/// in cells.
const REACH: [f32; 5] = [2.0, 4.5, 10.0, 22.0, 48.0];

/// How the channels of a field behave.
struct Physics {
  /// Share of a cell that survives a step.
  decay: [f32; MAX_CHANNELS],
  /// Share of a cell that spreads to its neighbours in a step.
  diff:  [f32; MAX_CHANNELS],
  /// How many times the `leak` parameter a food channel loses at least;
  /// zero for the rest.
  leak:  [f32; MAX_CHANNELS],
}

impl Physics {
  /// A 16-channel field has the channels the older worlds were tuned on. Any
  /// other gives every channel a decay and a spread of its own, drawn from
  /// the seed.
  fn new(shape: Shape, seed: u32) -> Self {
    let mut physics = if shape.channels == 16 {
      Self::classic()
    } else {
      Self::random(shape, seed)
    };
    // Presence is gone in a moment.
    let presence = shape.channels as usize - 1;
    physics.decay[presence] = 0.5;
    physics.diff[presence] = 0.2;
    physics
  }

  /// Lit food is a slow resource, excreted food runs from lasting to
  /// fleeting and the signals differ in reach.
  fn classic() -> Self {
    let mut decay = [0.9993_f32; MAX_CHANNELS];
    let mut diff = [0.12_f32; MAX_CHANNELS];
    let mut leak = [0.0_f32; MAX_CHANNELS];
    let excreted = [(0.9995, 0.2), (0.998, 0.15), (0.99, 0.1), (0.96, 0.05)];
    for (c, (keep, spread)) in (6..).zip(excreted) {
      decay[c] = keep;
      diff[c] = spread;
    }
    for (c, reach) in (10..).zip(REACH) {
      diff[c] = 0.22;
      decay[c] = signal_decay(reach);
    }
    leak[..10].fill(1.0);
    Self { decay, diff, leak }
  }

  /// Food channels lose between a third of the `leak` parameter and three
  /// times it, and spread slowly or fast. Signal channels carry from 2 to 48
  /// cells, one in each stretch of that range.
  fn random(shape: Shape, seed: u32) -> Self {
    let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9) ^ 0x00C4_A77E);
    let mut decay = [1.0_f32; MAX_CHANNELS];
    let mut diff = [0.0_f32; MAX_CHANNELS];
    let mut leak = [0.0_f32; MAX_CHANNELS];
    let food = shape.food() as usize;
    for c in 0..food {
      leak[c] = 3.0_f64.powf(2.0_f64.mul_add(rng.next(), -1.0)) as f32;
      diff[c] = 0.2_f64.mul_add(rng.next(), 0.02) as f32;
    }
    let signals = f64::from(shape.signals());
    for q in 0..shape.signals() {
      let along = (f64::from(q) + rng.next()) / signals;
      diff[food + q as usize] = 0.22;
      decay[food + q as usize] =
        signal_decay((2.0 * 24.0_f64.powf(along)) as f32);
    }
    Self { decay, diff, leak }
  }
}

/// Decay that lets a signal spreading at 0.22 a step carry `reach` cells: a
/// steady source spreads over about `sqrt(diff / (1 - decay))` cells.
fn signal_decay(reach: f32) -> f32 {
  1.0 - 0.22 / (reach * reach)
}

/// Suns for a field `g` cells wide, shining on the first `lit` channels in
/// turn.
fn make_suns(seed: u32, g: u32, lit: u32) -> [Sun; K_SUN] {
  let mut rng = Rng::new(seed.wrapping_mul(2_654_435_761));
  let g = f64::from(g);
  let tau = core::f64::consts::TAU;
  array::from_fn(|k| {
    let mut pair = |f: &dyn Fn(f64) -> f64| [f(rng.next()), f(rng.next())];
    let centre = pair(&|r| r * g);
    let swing = pair(&|r| 0.2_f64.mul_add(r, 0.08) * g);
    let rate = pair(&|r| tau / 16000.0_f64.mul_add(r, 8000.0));
    let phase = pair(&|r| r * std::f64::consts::TAU);
    Sun {
      centre,
      swing,
      rate,
      phase,
      sigma: 0.02_f64.mul_add(rng.next(), 0.011) * g,
      power: 0.8_f64.mul_add(rng.next(), 0.6),
      ch: k as u32 % lit,
    }
  })
}

pub struct Sim {
  device: wgpu::Device,
  queue:  wgpu::Queue,

  shape:      Shape,
  seed:       u32,
  step_count: u32,
  /// Steps asked of the GPU since the start, and how many it has done.
  asked:      u32,
  done:       Arc<AtomicU32>,
  parity:     usize,
  filterable: bool,

  pub params:   Params,
  /// What the parameters go back to when asked.
  pub defaults: Params,
  pub view:     View,
  pub walls:    Walls,

  suns:      [Sun; K_SUN],
  sun_pos:   [[f32; 2]; K_SUN],
  /// Steps the suns have wandered, at `drift` a step.
  sun_clock: f64,
  physics:   Physics,

  uniform_buf: wgpu::Buffer,
  sun_buf:     wgpu::Buffer,
  view_buf:    wgpu::Buffer,
  stats_buf:   wgpu::Buffer,
  stats_read:  wgpu::Buffer,
  delta_buf:   wgpu::Buffer,
  /// Per cell, a particle there that is ready to split.
  ready_buf:   wgpu::Buffer,
  /// The slots in the order the next step takes them in.
  order_buf:   wgpu::Buffer,
  /// How many dead slots the ordering has placed.
  tail_buf:    wgpu::Buffer,
  occ:         [wgpu::Buffer; 2],
  mail_buf:    wgpu::Buffer,
  walls_tex:   wgpu::Texture,
  // The rest of what a step reads, kept at hand for saving and loading.
  state:       wgpu::Buffer,
  genome:      wgpu::Buffer,
  weights:     wgpu::Buffer,
  mind:        wgpu::Buffer,
  claim:       wgpu::Buffer,
  table:       [wgpu::Buffer; 2],
  snap:        [wgpu::Buffer; 2],
  field_tex:   [wgpu::Texture; 2],

  pipe_particles:  wgpu::ComputePipeline,
  pipe_birth:      wgpu::ComputePipeline,
  pipe_init:       wgpu::ComputePipeline,
  pipe_field:      wgpu::ComputePipeline,
  pipe_order:      [wgpu::ComputePipeline; ORDERING.len()],
  pipe_background: wgpu::RenderPipeline,
  pipe_points:     wgpu::RenderPipeline,

  // Indexed by parity.
  bg_particles: [wgpu::BindGroup; 2],
  bg_birth:     [wgpu::BindGroup; 2],
  bg_field:     [wgpu::BindGroup; 2],
  bg_order:     [wgpu::BindGroup; 2],
  bg_view:      [wgpu::BindGroup; 2],
  bg_points:    wgpu::BindGroup,
  /// Depth buffer for [`Self::render`] and the size it was made for.
  depth:        Option<(u32, u32, wgpu::TextureView)>,

  timers:        Option<Timers>,
  stats:         Stats,
  stats_step:    u32,
  /// Mapping state of an outstanding readback and the steps it covers.
  stats_pending: Option<(Arc<AtomicU8>, u32)>,
}

impl Sim {
  /// Builds every GPU resource and seeds the world.
  ///
  /// `format` is the format of the textures [`Self::render`] will draw to.
  pub fn new(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    shape: Shape,
    seed: u32,
    format: wgpu::TextureFormat,
  ) -> Result<Self> {
    shape.check()?;
    let Shape {
      n,
      grid: g,
      brain,
      channels,
    } = shape;
    let filterable = device
      .features()
      .contains(wgpu::Features::FLOAT32_FILTERABLE);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
      device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
      })
    };
    let cells = u64::from(g) * u64::from(g);
    let storage = wgpu::BufferUsages::STORAGE;
    let copy_dst = wgpu::BufferUsages::COPY_DST;
    let uniform = wgpu::BufferUsages::UNIFORM | copy_dst;
    // What a saved world holds can be copied out of the GPU and back in.
    let kept = storage | wgpu::BufferUsages::COPY_SRC | copy_dst;
    let state = buffer("state", u64::from(n) * P_BYTES, kept);
    let genome = buffer("genome", u64::from(n) * shape.genome_bytes(), kept);
    let weights = buffer("weights", shape.weight_bytes(), kept);
    let mind = buffer("mind", u64::from(n) * shape.mind_bytes(), kept);
    let claim = buffer("claim", u64::from(n) * 4, kept);
    let delta_buf =
      buffer("delta", cells * u64::from(channels) * 4, storage | copy_dst);
    let ready_buf = buffer("ready", cells * 4, storage | copy_dst);
    let tiles = u64::from(g / TILE).pow(2);
    let order_buf = buffer("order", u64::from(n) * 4, storage | copy_dst);
    let start_buf = buffer("starts", cells * 4, storage);
    let sums_buf = buffer(
      "sums",
      (tiles + tiles.div_ceil(u64::from(BLOCK))) * 4,
      storage,
    );
    let tail_buf = buffer("tail", 4, storage | copy_dst);
    let occ = [0, 1].map(|_| buffer("occupancy", cells * 4, kept));
    let table = [0, 1].map(|_| buffer("table", cells * TABLE_SLOTS * 4, kept));
    let snap =
      [0, 1].map(|_| buffer("snapshot", u64::from(n) * SNAP_BYTES, kept));
    let mail_buf = buffer("mail", u64::from(n) * MAIL_BYTES, kept);
    let stats_buf = buffer(
      "stats",
      STATS_BYTES,
      storage | wgpu::BufferUsages::COPY_SRC | copy_dst,
    );
    let stats_read = buffer(
      "stats readback",
      STATS_BYTES,
      wgpu::BufferUsages::MAP_READ | copy_dst,
    );
    let uniform_buf = buffer("uniforms", size_of::<Uniforms>() as u64, uniform);
    let sun_buf = buffer("suns", (K_SUN * size_of::<SunGpu>()) as u64, uniform);
    let view_buf = buffer("view", size_of::<ViewGpu>() as u64, uniform);

    let texture = |label: &str, layers, format, usage| {
      device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
          width:                 g,
          height:                g,
          depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
      })
    };
    let field_tex: [wgpu::Texture; 2] = array::from_fn(|_| {
      texture(
        "field",
        shape.layers(),
        wgpu::TextureFormat::Rgba32Float,
        wgpu::TextureUsages::TEXTURE_BINDING
          | wgpu::TextureUsages::STORAGE_BINDING
          | wgpu::TextureUsages::COPY_SRC
          | wgpu::TextureUsages::COPY_DST,
      )
    });
    let field: [wgpu::TextureView; 2] = array::from_fn(|p| {
      field_tex[p].create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
      })
    });
    let walls_tex = texture(
      "walls",
      1,
      wgpu::TextureFormat::R8Unorm,
      wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    let walls_view =
      walls_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let filter = if filterable {
      wgpu::FilterMode::Linear
    } else {
      wgpu::FilterMode::Nearest
    };
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
      label: Some("field sampler"),
      address_mode_u: wgpu::AddressMode::Repeat,
      address_mode_v: wgpu::AddressMode::Repeat,
      mag_filter: filter,
      min_filter: filter,
      ..Default::default()
    });

    let common = format!(
      "const N: u32 = {n}u;\nconst G: u32 = {g}u;\nconst GI: i32 = \
       {g};\nconst GF: f32 = {g}.0;\nconst HM: u32 = {brain}u;\nconst HV4: \
       u32 = {}u;\nconst F: u32 = {channels}u;\nconst L: u32 = {}u;\n{}",
      brain / 4,
      shape.layers(),
      include_str!("shaders/common.wgsl")
    );
    // wgpu counts the turns of every shader loop, to break out of one that
    // would never end, and guards every integer division. The counting alone
    // took a third of a step, the guards a twentieth of what was left.
    let checks = wgpu::ShaderRuntimeChecks {
      force_loop_bounding: false,
      int_div_checks: false,
      ..wgpu::ShaderRuntimeChecks::checked()
    };
    let module = |label: &str, body: &str| {
      let descriptor = wgpu::ShaderModuleDescriptor {
        label:  Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{common}\n{body}").into()),
      };
      // SAFETY: every loop in the shaders is a `for` over a counter that only
      // goes up, to a bound that does not change while it runs, so none runs
      // forever. Every integer divisor is a positive constant, a size of the
      // world, or `max(.., 1)`, so none is zero and none is -1. Accesses stay
      // bounds-checked.
      unsafe { device.create_shader_module_trusted(descriptor, checks) }
    };
    let mod_particles =
      module("particles", include_str!("shaders/particle.wgsl"));
    let mod_birth = module("birth", include_str!("shaders/birth.wgsl"));
    let mod_field = module("field", include_str!("shaders/field.wgsl"));
    let mod_order = module("order", include_str!("shaders/order.wgsl"));
    let mod_render = module("render", include_str!("shaders/render.wgsl"));

    let compute = wgpu::ShaderStages::COMPUTE;
    let lay_particles = layout(device, "particles", compute, &[
      Slot::Uniform,
      Slot::Storage,
      Slot::ReadOnly,
      Slot::ReadOnly,
      Slot::Storage,
      Slot::Storage,
      Slot::ReadOnly,
      Slot::Storage,
      Slot::Storage,
      Slot::Field(filterable),
      Slot::Sampler(filterable),
      Slot::Texture(true),
      Slot::Storage,
      Slot::Storage,
      Slot::ReadOnly,
      Slot::Storage,
      Slot::ReadOnly,
      Slot::Storage,
      Slot::Storage,
      Slot::ReadOnly,
    ]);
    let lay_order = layout(device, "order", compute, &[
      Slot::ReadOnly,
      Slot::ReadOnly,
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
    ]);
    let lay_birth = layout(device, "birth", compute, &[
      Slot::Uniform,
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
      Slot::Texture(true),
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
      Slot::Storage,
    ]);
    let lay_field = layout(device, "field", compute, &[
      Slot::Uniform,
      Slot::Storage,
      Slot::Uniform,
      Slot::Field(false),
      Slot::FieldOut,
      Slot::Texture(true),
    ]);
    let lay_view =
      layout(device, "view", wgpu::ShaderStages::VERTEX_FRAGMENT, &[
        Slot::Uniform,
        Slot::Field(false),
        Slot::Texture(true),
      ]);
    let lay_points = layout(device, "points", wgpu::ShaderStages::VERTEX, &[
      Slot::ReadOnly,
      Slot::ReadOnly,
    ]);

    let pipe_particles = compute_pipeline(
      device,
      "particles",
      &lay_particles,
      &mod_particles,
      "main",
    );
    let pipe_birth =
      compute_pipeline(device, "birth", &lay_birth, &mod_birth, "main");
    let pipe_init =
      compute_pipeline(device, "init", &lay_birth, &mod_birth, "init");
    let pipe_field =
      compute_pipeline(device, "field", &lay_field, &mod_field, "main");
    let pipe_order = ORDERING.map(|entry| {
      compute_pipeline(device, "order", &lay_order, &mod_order, entry)
    });

    let render_layout =
      device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label:              Some("render"),
        bind_group_layouts: &[Some(&lay_view), Some(&lay_points)],
        immediate_size:     0,
      });
    // Particles write how far each pixel is from their centre as its depth,
    // so where several overlap the nearest wins; the background ignores it.
    let render_pipeline =
      |label: &str, vertex: &str, fragment: &str, blend, nearest: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
          label:          Some(label),
          layout:         Some(&render_layout),
          vertex:         wgpu::VertexState {
            module:              &mod_render,
            entry_point:         Some(vertex),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers:             &[],
          },
          primitive:      wgpu::PrimitiveState::default(),
          depth_stencil:  Some(wgpu::DepthStencilState {
            format:              DEPTH,
            depth_write_enabled: Some(nearest),
            depth_compare:       Some(if nearest {
              wgpu::CompareFunction::LessEqual
            } else {
              wgpu::CompareFunction::Always
            }),
            stencil:             wgpu::StencilState::default(),
            bias:                wgpu::DepthBiasState::default(),
          }),
          multisample:    wgpu::MultisampleState::default(),
          fragment:       Some(wgpu::FragmentState {
            module:              &mod_render,
            entry_point:         Some(fragment),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets:             &[Some(wgpu::ColorTargetState {
              format,
              blend,
              write_mask: wgpu::ColorWrites::ALL,
            })],
          }),
          multiview_mask: None,
          cache:          None,
        })
      };
    let pipe_background =
      render_pipeline("background", "bgVS", "bgFS", None, false);
    let pipe_points = render_pipeline(
      "points",
      "ptVS",
      "ptFS",
      Some(wgpu::BlendState {
        color: wgpu::BlendComponent {
          src_factor: wgpu::BlendFactor::SrcAlpha,
          dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
          operation:  wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
          src_factor: wgpu::BlendFactor::One,
          dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
          operation:  wgpu::BlendOperation::Add,
        },
      }),
      true,
    );

    // Parity p: field[p] is current and field[1 - p] is next; occ[p], table[p]
    // and snap[p] are what the previous step left and their other halves
    // what this one fills in.
    let field_res = |p: usize| wgpu::BindingResource::TextureView(&field[p]);
    let walls_res = || wgpu::BindingResource::TextureView(&walls_view);
    let bg_particles = [0_usize, 1].map(|p| {
      let mut r = vec![
        uniform_buf.as_entire_binding(),
        state.as_entire_binding(),
        genome.as_entire_binding(),
        weights.as_entire_binding(),
        claim.as_entire_binding(),
        delta_buf.as_entire_binding(),
        occ[p].as_entire_binding(),
        occ[1 - p].as_entire_binding(),
        stats_buf.as_entire_binding(),
      ];
      r.push(field_res(p));
      r.push(wgpu::BindingResource::Sampler(&sampler));
      r.push(walls_res());
      r.push(mind.as_entire_binding());
      r.push(ready_buf.as_entire_binding());
      r.push(table[p].as_entire_binding());
      r.push(table[1 - p].as_entire_binding());
      r.push(snap[p].as_entire_binding());
      r.push(snap[1 - p].as_entire_binding());
      r.push(mail_buf.as_entire_binding());
      r.push(order_buf.as_entire_binding());
      bind(device, "particles", &lay_particles, r)
    });
    let bg_order = [0_usize, 1].map(|p| {
      bind(device, "order", &lay_order, vec![
        state.as_entire_binding(),
        occ[1 - p].as_entire_binding(),
        start_buf.as_entire_binding(),
        sums_buf.as_entire_binding(),
        order_buf.as_entire_binding(),
        tail_buf.as_entire_binding(),
      ])
    });
    let bg_birth = [0_usize, 1].map(|p| {
      bind(device, "birth", &lay_birth, vec![
        uniform_buf.as_entire_binding(),
        state.as_entire_binding(),
        genome.as_entire_binding(),
        weights.as_entire_binding(),
        claim.as_entire_binding(),
        occ[1 - p].as_entire_binding(),
        stats_buf.as_entire_binding(),
        walls_res(),
        mind.as_entire_binding(),
        ready_buf.as_entire_binding(),
        table[1 - p].as_entire_binding(),
        snap[1 - p].as_entire_binding(),
        mail_buf.as_entire_binding(),
      ])
    });
    let bg_field = [0_usize, 1].map(|p| {
      bind(device, "field", &lay_field, vec![
        uniform_buf.as_entire_binding(),
        delta_buf.as_entire_binding(),
        sun_buf.as_entire_binding(),
        field_res(p),
        field_res(1 - p),
        walls_res(),
      ])
    });
    let bg_view = [0_usize, 1].map(|p| {
      bind(device, "view", &lay_view, vec![
        view_buf.as_entire_binding(),
        field_res(p),
        walls_res(),
      ])
    });
    let bg_points = bind(device, "points", &lay_points, vec![
      state.as_entire_binding(),
      genome.as_entire_binding(),
    ]);

    if let Some(error) = pollster::block_on(scope.pop()) {
      bail!("GPU setup failed: {error}");
    }

    let half = g as f32 / 2.0;
    let mut sim = Self {
      device: device.clone(),
      queue: queue.clone(),
      shape,
      seed,
      step_count: 0,
      asked: 0,
      done: Arc::default(),
      parity: 0,
      filterable,
      params: Params::default(),
      defaults: Params::default(),
      view: View {
        centre:     [half, half],
        zoom:       1.0,
        field_gain: 0.06,
        // small enough that a crowded world still shows gaps
        radius:     (0.5 * g as f32 / (shape.n as f32).sqrt()).clamp(0.2, 0.5),
        paper:      false,
        motion:     false,
      },
      walls: Walls::new(g),
      suns: make_suns(seed, g, shape.lit()),
      sun_pos: [[0.0; 2]; K_SUN],
      sun_clock: 0.0,
      physics: Physics::new(shape, seed),
      uniform_buf,
      sun_buf,
      view_buf,
      stats_buf,
      stats_read,
      delta_buf,
      ready_buf,
      order_buf,
      tail_buf,
      occ,
      mail_buf,
      walls_tex,
      state,
      genome,
      weights,
      mind,
      claim,
      table,
      snap,
      field_tex,
      pipe_particles,
      pipe_birth,
      pipe_init,
      pipe_field,
      pipe_order,
      pipe_background,
      pipe_points,
      depth: None,
      bg_particles,
      bg_birth,
      bg_field,
      bg_order,
      bg_view,
      bg_points,
      timers: None,
      stats: Stats {
        pop: n as f32,
        ..Stats::default()
      },
      stats_step: 0,
      stats_pending: None,
    };
    sim.reset(seed);
    Ok(sim)
  }

  pub const fn shape(&self) -> Shape {
    self.shape
  }

  pub const fn n(&self) -> u32 {
    self.shape.n
  }

  pub const fn g(&self) -> u32 {
    self.shape.grid
  }

  pub const fn seed(&self) -> u32 {
    self.seed
  }

  pub const fn step_count(&self) -> u32 {
    self.step_count
  }

  pub const fn stats(&self) -> Stats {
    self.stats
  }

  /// Whether gradient sensing gets linear filtering of the field.
  pub const fn filterable(&self) -> bool {
    self.filterable
  }

  /// Where sun `k` was at the last step, in cells.
  pub const fn sun_pos(&self, k: usize) -> [f32; 2] {
    self.sun_pos[k % K_SUN]
  }

  /// The channels' decay, with every food channel losing at least its share
  /// of the `leak` parameter per step.
  fn leaky_decay(&self) -> [f32; MAX_CHANNELS] {
    let leak = self.params.leak();
    array::from_fn(|c| {
      self.physics.decay[c].min(leak.mul_add(-self.physics.leak[c], 1.0))
    })
  }

  fn write_uniforms(&mut self) {
    let uniforms = Uniforms {
      step:   self.step_count,
      seed:   self.seed,
      mode:   0,
      pad:    0,
      params: self.params,
      tail:   [0.0; params::TAIL],
      decay:  self.leaky_decay(),
      diff:   self.physics.diff,
    };
    self.queue.write_buffer(
      &self.uniform_buf,
      0,
      bytemuck::bytes_of(&uniforms),
    );

    let side = f64::from(self.shape.grid);
    let time = self.sun_clock;
    let strength = self.params.sun();
    let glow = f64::from(self.params.glow());
    let suns: [SunGpu; K_SUN] = array::from_fn(|k| {
      let sun = &self.suns[k];
      let x = sun.swing[0]
        .mul_add(sun.rate[0].mul_add(time, sun.phase[0]).sin(), sun.centre[0]);
      let y = sun.swing[1]
        .mul_add(sun.rate[1].mul_add(time, sun.phase[1]).cos(), sun.centre[1]);
      SunGpu {
        pos:   [x.rem_euclid(side) as f32, y.rem_euclid(side) as f32],
        inv:   (0.5 / (sun.sigma * glow).powi(2)) as f32,
        power: strength * sun.power as f32,
        ch:    sun.ch,
        pad:   [0; 3],
      }
    });
    self.sun_pos = suns.map(|s| s.pos);
    self
      .queue
      .write_buffer(&self.sun_buf, 0, bytemuck::cast_slice(&suns));
  }

  fn flush_walls(&mut self) {
    let Some(data) = self.walls.take_dirty() else {
      return;
    };
    self.queue.write_texture(
      wgpu::TexelCopyTextureInfo {
        texture:   &self.walls_tex,
        mip_level: 0,
        origin:    wgpu::Origin3d::ZERO,
        aspect:    wgpu::TextureAspect::All,
      },
      data,
      wgpu::TexelCopyBufferLayout {
        offset:         0,
        bytes_per_row:  Some(self.shape.grid),
        rows_per_image: None,
      },
      wgpu::Extent3d {
        width:                 self.shape.grid,
        height:                self.shape.grid,
        depth_or_array_layers: 1,
      },
    );
  }

  /// Has the next step take the particles slot by slot. It leaves them in
  /// the order of their cells for the steps after it, but a world that was
  /// just made or loaded has no such order yet.
  fn unordered(&self) {
    let slots: Vec<u32> = (0..self.shape.n).collect();
    self
      .queue
      .write_buffer(&self.order_buf, 0, bytemuck::cast_slice(&slots));
  }

  /// Starts a fresh world from `seed`, keeping walls, view and parameters.
  pub fn reset(&mut self, seed: u32) {
    self.seed = seed;
    self.step_count = 0;
    self.sun_clock = 0.0;
    self.parity = 0;
    self.suns = make_suns(seed, self.shape.grid, self.shape.lit());
    self.physics = Physics::new(self.shape, seed);
    self.write_uniforms();
    self.flush_walls();
    self.unordered();
    let mut encoder = self
      .device
      .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.clear_buffer(&self.stats_buf, 0, None);
    encoder.clear_buffer(&self.delta_buf, 0, None);
    encoder.clear_buffer(&self.ready_buf, 0, None);
    encoder.clear_buffer(&self.mail_buf, 0, None);
    for occ in &self.occ {
      encoder.clear_buffer(occ, 0, None);
    }
    {
      let mut pass =
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
      pass.set_pipeline(&self.pipe_init);
      pass.set_bind_group(0, &self.bg_birth[0], &[]);
      pass.dispatch_workgroups(self.shape.n.div_ceil(64), 1, 1);
    }
    self.queue.submit([encoder.finish()]);
    self.stats_step = 0;
  }

  /// Advances the world one step. Returns once the work is queued; pass the
  /// index to [`Self::wait`] to block until the GPU has done it.
  pub fn step(&mut self) -> wgpu::SubmissionIndex {
    self.write_uniforms();
    self.flush_walls();
    let p = self.parity;
    let mut encoder = self
      .device
      .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.clear_buffer(&self.occ[1 - p], 0, None);
    encoder.clear_buffer(&self.ready_buf, 0, None);
    encoder.clear_buffer(&self.tail_buf, 0, None);
    let slots = self.shape.n.div_ceil(64);
    let cells = self.shape.grid / 8;
    let tiles = (self.shape.grid / TILE).pow(2).div_ceil(64);
    let blocks = (self.shape.grid / TILE).pow(2).div_ceil(BLOCK).div_ceil(64);
    // What each pass runs: pipelines on one set of bindings, each over so
    // many workgroups.
    let particles = [(&self.pipe_particles, [slots, 1])];
    let birth = [(&self.pipe_birth, [slots, 1])];
    let field = [(&self.pipe_field, [cells, cells])];
    let counts = [tiles, blocks, 1, blocks, tiles, slots];
    let order: [_; ORDERING.len()] =
      array::from_fn(|k| (&self.pipe_order[k], [counts[k], 1]));
    let passes: [(&wgpu::BindGroup, &[_]); PASSES.len()] = [
      (&self.bg_particles[p], &particles),
      (&self.bg_birth[p], &birth),
      (&self.bg_field[p], &field),
      (&self.bg_order[p], &order),
    ];
    for (k, (group, runs)) in (0..).zip(passes) {
      let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label:            Some(PASSES[k as usize]),
        timestamp_writes: self.timers.as_ref().map(|timers| {
          wgpu::ComputePassTimestampWrites {
            query_set:                     &timers.set,
            beginning_of_pass_write_index: Some(2 * k),
            end_of_pass_write_index:       Some(2 * k + 1),
          }
        }),
      });
      pass.set_bind_group(0, group, &[]);
      for &(pipeline, [x, y]) in runs {
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(x, y, 1);
      }
    }
    if let Some(timers) = &self.timers {
      encoder.resolve_query_set(&timers.set, 0..STAMPS, &timers.resolve, 0);
      encoder.copy_buffer_to_buffer(
        &timers.resolve,
        0,
        &timers.read,
        0,
        STAMP_BYTES,
      );
    }
    let index = self.queue.submit([encoder.finish()]);
    let done = Arc::clone(&self.done);
    self.queue.on_submitted_work_done(move || {
      done.fetch_add(1, Ordering::Release);
    });
    self.asked = self.asked.wrapping_add(1);
    self.parity ^= 1;
    self.step_count += 1;
    self.sun_clock += f64::from(self.params.drift());
    index
  }

  /// Has every step from now on time its passes; see [`Self::pass_ms`].
  pub fn time_passes(&mut self) -> Result<()> {
    ensure!(
      self
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY),
      "this GPU has no timestamp queries"
    );
    let buffer = |label, usage| {
      self.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: STAMP_BYTES,
        usage,
        mapped_at_creation: false,
      })
    };
    self.timers = Some(Timers {
      set:     self.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("pass timers"),
        ty:    wgpu::QueryType::Timestamp,
        count: STAMPS,
      }),
      resolve: buffer(
        "timestamps",
        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
      ),
      read:    buffer(
        "timestamps readback",
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
      ),
    });
    Ok(())
  }

  /// Blocks until the last step is done and says how many milliseconds the
  /// GPU spent in each of its [`PASSES`]. Needs [`Self::time_passes`].
  pub fn pass_ms(&self) -> Result<[f32; PASSES.len()]> {
    let Some(timers) = &self.timers else {
      bail!("the passes are not being timed");
    };
    timers.read.map_async(wgpu::MapMode::Read, .., |_| {});
    self.device.poll(wgpu::PollType::Wait {
      submission_index: None,
      timeout:          None,
    })?;
    let ticks: [u64; STAMPS as usize] = {
      let view = timers.read.get_mapped_range(..)?;
      bytemuck::pod_read_unaligned(&view)
    };
    timers.read.unmap();
    let ms = f64::from(self.queue.get_timestamp_period()) / 1e6;
    Ok(array::from_fn(|k| {
      (ticks[2 * k + 1].saturating_sub(ticks[2 * k]) as f64 * ms) as f32
    }))
  }

  /// How many of the steps asked for the GPU has yet to finish.
  pub fn pending(&self) -> Result<u32> {
    self.device.poll(wgpu::PollType::Poll)?;
    Ok(self.asked.wrapping_sub(self.done.load(Ordering::Acquire)))
  }

  /// Blocks until the GPU has finished the given submission.
  pub fn wait(&self, index: wgpu::SubmissionIndex) -> Result<()> {
    self.device.poll(wgpu::PollType::Wait {
      submission_index: Some(index),
      timeout:          None,
    })?;
    Ok(())
  }

  /// Draws the world into `target`, which is `width` by `height` pixels.
  pub fn render(
    &mut self,
    target: &wgpu::TextureView,
    width: u32,
    height: u32,
  ) {
    self.flush_walls();
    if !matches!(self.depth, Some((w, h, _)) if w == width && h == height) {
      let texture = self.device.create_texture(&wgpu::TextureDescriptor {
        label:           Some("depth"),
        size:            wgpu::Extent3d {
          width,
          height,
          depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count:    1,
        dimension:       wgpu::TextureDimension::D2,
        format:          DEPTH,
        usage:           wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats:    &[],
      });
      let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
      self.depth = Some((width, height, view));
    }
    let (w, h) = (width as f32, height as f32);
    // Pixels per cell.
    let ppc = w.min(h) / self.shape.grid as f32 * self.view.zoom;
    let view = ViewGpu {
      cam:        self.view.centre,
      scale:      [2.0 * ppc / w, 2.0 * ppc / h],
      viewport:   [w, h],
      radius_px:  (ppc * self.view.radius).max(0.6),
      field_gain: self.view.field_gain,
      paper:      f32::from(u8::from(self.view.paper)),
      motion:     f32::from(u8::from(self.view.motion)),
      pad:        [0.0; 2],
    };
    self
      .queue
      .write_buffer(&self.view_buf, 0, bytemuck::bytes_of(&view));
    let mut encoder = self
      .device
      .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
      let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label:                    Some("world"),
        color_attachments:        &[Some(wgpu::RenderPassColorAttachment {
          view:           target,
          depth_slice:    None,
          resolve_target: None,
          ops:            wgpu::Operations {
            load:  wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            store: wgpu::StoreOp::Store,
          },
        })],
        depth_stencil_attachment: self.depth.as_ref().map(|(_, _, view)| {
          wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
              load:  wgpu::LoadOp::Clear(1.0),
              store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: None,
          }
        }),
        timestamp_writes:         None,
        occlusion_query_set:      None,
        multiview_mask:           None,
      });
      pass.set_bind_group(0, &self.bg_view[self.parity], &[]);
      pass.set_bind_group(1, &self.bg_points, &[]);
      pass.set_pipeline(&self.pipe_background);
      pass.draw(0..3, 0..1);
      pass.set_pipeline(&self.pipe_points);
      pass.draw(0..6, 0..self.shape.n);
    }
    self.queue.submit([encoder.finish()]);
  }

  /// Asks the GPU for the counters gathered since the last request. The
  /// counters are `u32` sums over every particle and step, so this has to be
  /// called every few dozen steps to keep them from wrapping.
  pub fn request_stats(&mut self) {
    if self.stats_pending.is_some() {
      return;
    }
    let mut encoder = self
      .device
      .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(
      &self.stats_buf,
      0,
      &self.stats_read,
      0,
      STATS_BYTES,
    );
    encoder.clear_buffer(&self.stats_buf, 0, None);
    self.queue.submit([encoder.finish()]);
    let steps = (self.step_count - self.stats_step).max(1);
    self.stats_step = self.step_count;
    let state = Arc::new(AtomicU8::new(0));
    let done = Arc::clone(&state);
    self
      .stats_read
      .map_async(wgpu::MapMode::Read, .., move |result| {
        done.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
      });
    self.stats_pending = Some((state, steps));
  }

  /// Picks up a readback asked for by [`Self::request_stats`], if it is in.
  pub fn poll_stats(&mut self) -> Result<()> {
    let Some((state, steps)) = &self.stats_pending else {
      return Ok(());
    };
    self.device.poll(wgpu::PollType::Poll)?;
    let steps = *steps as f32;
    match state.load(Ordering::Acquire) {
      0 => return Ok(()),
      1 => {},
      _ => {
        self.stats_pending = None;
        bail!("reading the stats buffer back failed");
      },
    }
    self.stats_pending = None;
    let raw: [u32; 16] = {
      let view = self.stats_read.get_mapped_range(..)?;
      bytemuck::pod_read_unaligned(&view)
    };
    self.stats_read.unmap();
    let a = raw.map(|v| v as f32);
    let alive = a[0].max(1.0);
    self.stats = Stats {
      pop:       a[0] / steps,
      births:    a[1] / steps,
      deaths:    a[2] / steps,
      energy:    a[3] / 4.0 / alive,
      weights:   a[4] * 256.0 / alive,
      age:       a[5] * 128.0 / alive,
      writers:   a[6] / alive,
      splitters: a[7] / alive,
      spawns:    a[8] / steps,
      speed:     a[9] / 64.0 / alive,
      still:     a[14] / alive,
      bonds:     a[10] / alive,
      biters:    a[11] / alive,
      givers:    a[12] / alive,
      drawn:     a[13] / 32.0 / alive - 1.0,
    };
    Ok(())
  }

  /// Requests the counters and blocks until they are in.
  pub fn read_stats(&mut self) -> Result<Stats> {
    self.request_stats();
    self.device.poll(wgpu::PollType::Wait {
      submission_index: None,
      timeout:          None,
    })?;
    self.poll_stats()?;
    Ok(self.stats)
  }
}
