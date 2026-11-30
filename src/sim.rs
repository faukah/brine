//! The simulation on the GPU: buffers, pipelines, one step, one frame.
//!
//! A step is three compute passes over shared buffers:
//!
//! 1. `particle.wgsl`: every live particle reads the field and its neighbours,
//!    runs its own recurrent net, eats, excretes, writes, holds on, shares,
//!    bites and moves, leaving its field changes in a fixed-point delta buffer.
//! 2. `birth.wgsl`: every dead slot looks for a parent that wants to split and
//!    becomes its mutated child.
//! 3. `field.wgsl`: the field takes the deltas, diffuses, decays and gets its
//!    light.
//!
//! The field is 16 channels in four `rgba32float` textures, ping-ponged
//! between two sets; `parity` says which set is current.
//!
//! Particles never read each other's live state. They find each other
//! through a per-cell table of who was there when the last step ended, read
//! a snapshot of where and how everyone was then, and act on each other
//! through a mailbox of fixed-point sums that its owner empties on its turn.
//! Table and snapshot are ping-ponged like the field.

use core::array;
use std::sync::{
  Arc,
  atomic::{AtomicU8, Ordering},
};

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use misstep::{Result, bail, ensure};

use crate::{
  params::{self, Params},
  rng::Rng,
  walls::Walls,
};

/// `u32` words of network weights per particle, four int8 weights each.
const WORDS: u64 = 395;
/// Size of the shader's `P` (particle state) and `Gn` (chemistry) structs.
const P_BYTES: u64 = 64;
const GN_BYTES: u64 = 160;
/// Recurrent state per particle: five `vec4f`.
const MIND_BYTES: u64 = 80;
/// Position, energy and hue of a particle as the last step left it.
const SNAP_BYTES: u64 = 16;
/// Tug, energy and tug count sent to a particle by others.
const MAIL_BYTES: u64 = 16;
/// Particles a cell lists for its neighbours to find.
const TABLE_SLOTS: u64 = 4;
const CHANNELS: u64 = 16;
const K_SUN: usize = 24;
/// Channels the suns feed; the rest only life fills.
const SUN_CH: usize = 6;
const STATS_BYTES: u64 = 64;

/// Largest network a particle can evolve, in weights.
pub const MAX_WEIGHTS: u32 = 1580;

/// Bytes of GPU memory the network weights of `n` particles take.
pub const fn weight_bytes(n: u32) -> u64 {
  n as u64 * WORDS * 4
}

/// The device this simulation needs from `adapter` for `n` particles.
pub fn device_descriptor(
  adapter: &wgpu::Adapter,
  n: u32,
) -> wgpu::DeviceDescriptor<'static> {
  let need = weight_bytes(n);
  // Smooth gradient sensing wants linear filtering of the float field.
  let features = adapter.features() & wgpu::Features::FLOAT32_FILTERABLE;
  wgpu::DeviceDescriptor {
    label: Some("brine"),
    required_features: features,
    required_limits: wgpu::Limits {
      max_storage_buffer_binding_size: need.max(128 << 20),
      max_buffer_size: need.max(256 << 20),
      max_texture_dimension_2d: 8192,
      // The particle pass alone binds fifteen.
      max_storage_buffers_per_shader_stage: 16,
      ..wgpu::Limits::default()
    },
    ..Default::default()
  }
}

/// Fails early, with a readable reason, if `adapter` cannot hold the weights.
pub fn check_adapter(adapter: &wgpu::Adapter, n: u32) -> Result<()> {
  let limits = adapter.limits();
  let have = limits
    .max_storage_buffer_binding_size
    .min(limits.max_buffer_size);
  let need = weight_bytes(n);
  ensure!(
    have >= need,
    "{n} particles need a {} MiB weight buffer, this GPU allows {} MiB; lower \
     --n",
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
  decay:  [f32; 16],
  diff:   [f32; 16],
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
  pad:        [f32; 3],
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
  /// Others each particle holds on to.
  pub bonds:     f32,
  pub biters:    f32,
  pub givers:    f32,
}

/// Camera and look.
pub struct View {
  /// Centre of the view in cells.
  pub centre:     [f32; 2],
  pub zoom:       f32,
  pub field_gain: f32,
  /// Radius particles are drawn with, in cells.
  pub radius:     f32,
  /// Ink on paper instead of lit balls in the dark.
  pub paper:      bool,
}

/// What a binding slot holds; its binding number is its position.
#[derive(Clone, Copy)]
enum Slot {
  Uniform,
  Storage,
  ReadOnly,
  /// A float texture and whether it may be linearly filtered.
  Texture(bool),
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
            view_dimension: wgpu::TextureViewDimension::D2,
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

/// How far each of the five signal channels carries, in cells.
const REACH: [f32; 5] = [2.0, 4.5, 10.0, 22.0, 48.0];

/// Per-channel field physics: how much of a cell survives a step and how
/// much of it spreads to its neighbours. Lit food is a slow resource,
/// excreted food runs from lasting to fleeting, signals differ in reach and
/// presence is gone in a moment.
fn channel_physics() -> ([f32; 16], [f32; 16]) {
  let mut decay = [0.9993_f32; 16];
  let mut diff = [0.12_f32; 16];
  let excreted = [(0.9995, 0.2), (0.998, 0.15), (0.99, 0.1), (0.96, 0.05)];
  for (c, (keep, spread)) in (SUN_CH..).zip(excreted) {
    decay[c] = keep;
    diff[c] = spread;
  }
  for (c, reach) in (SUN_CH + excreted.len()..).zip(REACH) {
    // A steady source spreads over about sqrt(diff / (1 - decay)) cells.
    diff[c] = 0.22;
    decay[c] = 1.0 - 0.22 / (reach * reach);
  }
  decay[15] = 0.5;
  diff[15] = 0.2;
  (decay, diff)
}

fn make_suns(seed: u32, g: u32) -> [Sun; K_SUN] {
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
      ch: (k % SUN_CH) as u32,
    }
  })
}

pub struct Sim {
  device: wgpu::Device,
  queue:  wgpu::Queue,

  n:          u32,
  g:          u32,
  seed:       u32,
  step_count: u32,
  parity:     usize,
  filterable: bool,

  pub params: Params,
  pub view:   View,
  pub walls:  Walls,

  suns:    [Sun; K_SUN],
  sun_pos: [[f32; 2]; K_SUN],
  decay:   [f32; 16],
  diff:    [f32; 16],

  uniform_buf: wgpu::Buffer,
  sun_buf:     wgpu::Buffer,
  view_buf:    wgpu::Buffer,
  stats_buf:   wgpu::Buffer,
  stats_read:  wgpu::Buffer,
  delta_buf:   wgpu::Buffer,
  /// Per cell, a particle there that is ready to split.
  ready_buf:   wgpu::Buffer,
  occ:         [wgpu::Buffer; 2],
  mail_buf:    wgpu::Buffer,
  walls_tex:   wgpu::Texture,

  pipe_particles:  wgpu::ComputePipeline,
  pipe_birth:      wgpu::ComputePipeline,
  pipe_init:       wgpu::ComputePipeline,
  pipe_field:      wgpu::ComputePipeline,
  pipe_background: wgpu::RenderPipeline,
  pipe_points:     wgpu::RenderPipeline,

  // Indexed by parity.
  bg_particles: [wgpu::BindGroup; 2],
  bg_birth:     [wgpu::BindGroup; 2],
  bg_field:     [wgpu::BindGroup; 2],
  bg_view:      [wgpu::BindGroup; 2],
  bg_points:    wgpu::BindGroup,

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
    n: u32,
    g: u32,
    seed: u32,
    format: wgpu::TextureFormat,
  ) -> Result<Self> {
    ensure!(n >= 64, "need at least 64 particles");
    ensure!(
      (64..=4096).contains(&g) && g.is_multiple_of(32),
      "grid must be a multiple of 32 in 64..=4096"
    );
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
    let state = buffer("state", u64::from(n) * P_BYTES, storage);
    let genome = buffer("genome", u64::from(n) * GN_BYTES, storage);
    let weights = buffer("weights", weight_bytes(n), storage);
    let mind = buffer("mind", u64::from(n) * MIND_BYTES, storage);
    let claim = buffer("claim", u64::from(n) * 4, storage);
    let delta_buf = buffer("delta", cells * CHANNELS * 4, storage | copy_dst);
    let ready_buf = buffer("ready", cells * 4, storage | copy_dst);
    let occ =
      [0, 1].map(|_| buffer("occupancy", cells * 4, storage | copy_dst));
    let table =
      [0, 1].map(|_| buffer("table", cells * TABLE_SLOTS * 4, storage));
    let snap =
      [0, 1].map(|_| buffer("snapshot", u64::from(n) * SNAP_BYTES, storage));
    let mail_buf =
      buffer("mail", u64::from(n) * MAIL_BYTES, storage | copy_dst);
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

    let extent = wgpu::Extent3d {
      width:                 g,
      height:                g,
      depth_or_array_layers: 1,
    };
    let texture = |label: &str, format, usage| {
      device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
      })
    };
    let field: [[wgpu::TextureView; 4]; 2] = array::from_fn(|_| {
      array::from_fn(|_| {
        texture(
          "field",
          wgpu::TextureFormat::Rgba32Float,
          wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING,
        )
        .create_view(&wgpu::TextureViewDescriptor::default())
      })
    });
    let walls_tex = texture(
      "walls",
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
       {g};\nconst GF: f32 = {g}.0;\n{}",
      include_str!("shaders/common.wgsl")
    );
    let module = |label: &str, body: &str| {
      device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label:  Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{common}\n{body}").into()),
      })
    };
    let mod_particles =
      module("particles", include_str!("shaders/particle.wgsl"));
    let mod_birth = module("birth", include_str!("shaders/birth.wgsl"));
    let mod_field = module("field", include_str!("shaders/field.wgsl"));
    let mod_render = module("render", include_str!("shaders/render.wgsl"));

    let compute = wgpu::ShaderStages::COMPUTE;
    let field_in = Slot::Texture(filterable);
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
      field_in,
      field_in,
      field_in,
      field_in,
      Slot::Sampler(filterable),
      Slot::Texture(true),
      Slot::Storage,
      Slot::Storage,
      Slot::ReadOnly,
      Slot::Storage,
      Slot::ReadOnly,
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
      Slot::Texture(false),
      Slot::Texture(false),
      Slot::Texture(false),
      Slot::Texture(false),
      Slot::FieldOut,
      Slot::FieldOut,
      Slot::FieldOut,
      Slot::FieldOut,
      Slot::Texture(true),
    ]);
    let lay_view =
      layout(device, "view", wgpu::ShaderStages::VERTEX_FRAGMENT, &[
        Slot::Uniform,
        Slot::Texture(false),
        Slot::Texture(false),
        Slot::Texture(false),
        Slot::Texture(false),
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

    let render_layout =
      device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label:              Some("render"),
        bind_group_layouts: &[Some(&lay_view), Some(&lay_points)],
        immediate_size:     0,
      });
    let render_pipeline = |label: &str, vertex: &str, fragment: &str, blend| {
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
        depth_stencil:  None,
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
    let pipe_background = render_pipeline("background", "bgVS", "bgFS", None);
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
    );

    // Parity p: field[p] is current and field[1 - p] is next; occ[p], table[p]
    // and snap[p] are what the previous step left and their other halves
    // what this one fills in.
    let views =
      |p: usize| field[p].iter().map(wgpu::BindingResource::TextureView);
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
      r.extend(views(p));
      r.push(wgpu::BindingResource::Sampler(&sampler));
      r.push(walls_res());
      r.push(mind.as_entire_binding());
      r.push(ready_buf.as_entire_binding());
      r.push(table[p].as_entire_binding());
      r.push(table[1 - p].as_entire_binding());
      r.push(snap[p].as_entire_binding());
      r.push(snap[1 - p].as_entire_binding());
      r.push(mail_buf.as_entire_binding());
      bind(device, "particles", &lay_particles, r)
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
      let mut r = vec![
        uniform_buf.as_entire_binding(),
        delta_buf.as_entire_binding(),
        sun_buf.as_entire_binding(),
      ];
      r.extend(views(p));
      r.extend(views(1 - p));
      r.push(walls_res());
      bind(device, "field", &lay_field, r)
    });
    let bg_view = [0_usize, 1].map(|p| {
      let mut r = vec![view_buf.as_entire_binding()];
      r.extend(views(p));
      r.push(walls_res());
      bind(device, "view", &lay_view, r)
    });
    let bg_points = bind(device, "points", &lay_points, vec![
      state.as_entire_binding(),
      genome.as_entire_binding(),
    ]);

    if let Some(error) = pollster::block_on(scope.pop()) {
      bail!("GPU setup failed: {error}");
    }

    let (decay, diff) = channel_physics();
    let half = g as f32 / 2.0;
    let mut sim = Self {
      device: device.clone(),
      queue: queue.clone(),
      n,
      g,
      seed,
      step_count: 0,
      parity: 0,
      filterable,
      params: Params::default(),
      view: View {
        centre:     [half, half],
        zoom:       1.0,
        field_gain: 0.06,
        radius:     0.5,
        paper:      false,
      },
      walls: Walls::new(g),
      suns: make_suns(seed, g),
      sun_pos: [[0.0; 2]; K_SUN],
      decay,
      diff,
      uniform_buf,
      sun_buf,
      view_buf,
      stats_buf,
      stats_read,
      delta_buf,
      ready_buf,
      occ,
      mail_buf,
      walls_tex,
      pipe_particles,
      pipe_birth,
      pipe_init,
      pipe_field,
      pipe_background,
      pipe_points,
      bg_particles,
      bg_birth,
      bg_field,
      bg_view,
      bg_points,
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

  pub const fn n(&self) -> u32 {
    self.n
  }

  pub const fn g(&self) -> u32 {
    self.g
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

  fn write_uniforms(&mut self) {
    let uniforms = Uniforms {
      step:   self.step_count,
      seed:   self.seed,
      mode:   0,
      pad:    0,
      params: self.params,
      tail:   [0.0; params::TAIL],
      decay:  self.decay,
      diff:   self.diff,
    };
    self.queue.write_buffer(
      &self.uniform_buf,
      0,
      bytemuck::bytes_of(&uniforms),
    );

    let side = f64::from(self.g);
    let time = f64::from(self.step_count);
    let strength = self.params.sun();
    let suns: [SunGpu; K_SUN] = array::from_fn(|k| {
      let sun = &self.suns[k];
      let x = sun.swing[0]
        .mul_add(sun.rate[0].mul_add(time, sun.phase[0]).sin(), sun.centre[0]);
      let y = sun.swing[1]
        .mul_add(sun.rate[1].mul_add(time, sun.phase[1]).cos(), sun.centre[1]);
      SunGpu {
        pos:   [x.rem_euclid(side) as f32, y.rem_euclid(side) as f32],
        inv:   (1.0 / (2.0 * sun.sigma * sun.sigma)) as f32,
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
        bytes_per_row:  Some(self.g),
        rows_per_image: None,
      },
      wgpu::Extent3d {
        width:                 self.g,
        height:                self.g,
        depth_or_array_layers: 1,
      },
    );
  }

  /// Starts a fresh world from `seed`, keeping walls, view and parameters.
  pub fn reset(&mut self, seed: u32) {
    self.seed = seed;
    self.step_count = 0;
    self.parity = 0;
    self.suns = make_suns(seed, self.g);
    self.write_uniforms();
    self.flush_walls();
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
      pass.dispatch_workgroups(self.n.div_ceil(64), 1, 1);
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
    {
      let mut pass =
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
      let slots = self.n.div_ceil(64);
      pass.set_pipeline(&self.pipe_particles);
      pass.set_bind_group(0, &self.bg_particles[p], &[]);
      pass.dispatch_workgroups(slots, 1, 1);
      pass.set_pipeline(&self.pipe_birth);
      pass.set_bind_group(0, &self.bg_birth[p], &[]);
      pass.dispatch_workgroups(slots, 1, 1);
      pass.set_pipeline(&self.pipe_field);
      pass.set_bind_group(0, &self.bg_field[p], &[]);
      pass.dispatch_workgroups(self.g / 8, self.g / 8, 1);
    }
    let index = self.queue.submit([encoder.finish()]);
    self.parity ^= 1;
    self.step_count += 1;
    index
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
    let (w, h) = (width as f32, height as f32);
    // Pixels per cell.
    let ppc = w.min(h) / self.g as f32 * self.view.zoom;
    let view = ViewGpu {
      cam:        self.view.centre,
      scale:      [2.0 * ppc / w, 2.0 * ppc / h],
      viewport:   [w, h],
      radius_px:  (ppc * self.view.radius).max(0.6),
      field_gain: self.view.field_gain,
      paper:      f32::from(u8::from(self.view.paper)),
      pad:        [0.0; 3],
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
        depth_stencil_attachment: None,
        timestamp_writes:         None,
        occlusion_query_set:      None,
        multiview_mask:           None,
      });
      pass.set_bind_group(0, &self.bg_view[self.parity], &[]);
      pass.set_bind_group(1, &self.bg_points, &[]);
      pass.set_pipeline(&self.pipe_background);
      pass.draw(0..3, 0..1);
      pass.set_pipeline(&self.pipe_points);
      pass.draw(0..6, 0..self.n);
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
      weights:   a[4] * 32.0 / alive,
      age:       a[5] * 128.0 / alive,
      writers:   a[6] / alive,
      splitters: a[7] / alive,
      spawns:    a[8] / steps,
      speed:     a[9] / 64.0 / alive,
      bonds:     a[10] / alive,
      biters:    a[11] / alive,
      givers:    a[12] / alive,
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
