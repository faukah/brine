//! Run without a window: step, print stats, write PNG frames.

use std::{
  path::{Path, PathBuf},
  time::Instant,
};

use eframe::wgpu;
use misstep::{Result, ResultExt as _};

use crate::{
  Args,
  shot,
  sim::{self, Sim},
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Offscreen target and the buffer its pixels are read back through.
struct Camera {
  size:     u32,
  /// Bytes per row in the readback buffer, which wgpu wants padded.
  stride:   u32,
  texture:  wgpu::Texture,
  readback: wgpu::Buffer,
}

impl Camera {
  fn new(device: &wgpu::Device, size: u32) -> Self {
    let stride =
      (size * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
      label:           Some("frame"),
      size:            wgpu::Extent3d {
        width:                 size,
        height:                size,
        depth_or_array_layers: 1,
      },
      mip_level_count: 1,
      sample_count:    1,
      dimension:       wgpu::TextureDimension::D2,
      format:          FORMAT,
      usage:           wgpu::TextureUsages::RENDER_ATTACHMENT
        | wgpu::TextureUsages::COPY_SRC,
      view_formats:    &[],
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
      label:              Some("frame readback"),
      size:               u64::from(stride) * u64::from(size),
      usage:              wgpu::BufferUsages::MAP_READ
        | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    Self {
      size,
      stride,
      texture,
      readback,
    }
  }

  /// Renders the world and writes it to `path` as a PNG.
  fn shoot(
    &self,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sim: &mut Sim,
    path: &Path,
  ) -> Result<()> {
    let view = self
      .texture
      .create_view(&wgpu::TextureViewDescriptor::default());
    sim.render(&view, self.size, self.size);
    let mut encoder =
      device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
      wgpu::TexelCopyTextureInfo {
        texture:   &self.texture,
        mip_level: 0,
        origin:    wgpu::Origin3d::ZERO,
        aspect:    wgpu::TextureAspect::All,
      },
      wgpu::TexelCopyBufferInfo {
        buffer: &self.readback,
        layout: wgpu::TexelCopyBufferLayout {
          offset:         0,
          bytes_per_row:  Some(self.stride),
          rows_per_image: None,
        },
      },
      wgpu::Extent3d {
        width:                 self.size,
        height:                self.size,
        depth_or_array_layers: 1,
      },
    );
    queue.submit([encoder.finish()]);
    self.readback.map_async(wgpu::MapMode::Read, .., |_| {});
    device.poll(wgpu::PollType::Wait {
      submission_index: None,
      timeout:          None,
    })?;
    let row = self.size as usize * 4;
    let pixels: Vec<u8> = {
      let mapped = self.readback.get_mapped_range(..)?;
      mapped
        .chunks(self.stride as usize)
        .flat_map(|line| line.iter().take(row).copied())
        .collect()
    };
    self.readback.unmap();

    shot::write_png(path, [self.size, self.size], &pixels)
  }
}

/// `frame.png` becomes `frame_<tag>.png`.
fn tagged(path: &Path, tag: &str) -> PathBuf {
  let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
  path.with_file_name(format!("{stem}_{tag}.png"))
}

pub fn run(args: &Args, steps: u32) -> Result<()> {
  let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
    backends: wgpu::Backends::PRIMARY,
    ..wgpu::InstanceDescriptor::new_without_display_handle()
  });
  let adapter = pollster::block_on(instance.request_adapter(
    &wgpu::RequestAdapterOptions {
      power_preference: wgpu::PowerPreference::HighPerformance,
      ..Default::default()
    },
  ))
  .context("finding a GPU")?;
  sim::check_adapter(&adapter, args.n)?;
  let (device, queue) = pollster::block_on(
    adapter.request_device(&sim::device_descriptor(&adapter, args.n)),
  )
  .context("opening the GPU")?;

  let mut sim =
    Sim::new(&device, &queue, args.n, args.grid, args.seed, FORMAT)?;
  args.apply(&mut sim)?;
  let info = adapter.get_info();
  println!(
    "{} ({:?})  n={}  grid={}  weights={} MiB  filtering={}",
    info.name,
    info.backend,
    sim.n(),
    sim.g(),
    sim::weight_bytes(sim.n()) >> 20,
    sim.filterable(),
  );

  let camera = Camera::new(&device, args.size);
  let every = args.every.max(1);
  let shot_every = steps.checked_div(args.shots).filter(|&n| n > 0);
  let mut lap = Instant::now();
  for step in 1..=steps {
    let index = sim.step();
    // Never let more than a few steps queue up ahead of the GPU.
    if step % 8 == 0 {
      sim.wait(index)?;
    }
    if step % 32 == 0 || step % every == 0 || step == steps {
      sim.read_stats()?;
    }
    if step % every == 0 || step == steps {
      let s = sim.stats();
      let rate = f64::from(every) / lap.elapsed().as_secs_f64();
      lap = Instant::now();
      println!(
        "step {step:>7}  pop {:>7.0}  births {:>6.1}  deaths {:>6.1}  E \
         {:.2}  weights {:>4.0}  age {:>5.0}  split {:>2.0}%  write \
         {:>2.0}%  speed {:.3}  bonds {:.2}  bite {:>2.0}%  give {:>2.0}%  \
         {rate:.0} steps/s",
        s.pop,
        s.births,
        s.deaths,
        s.energy,
        s.weights,
        s.age,
        s.splitters * 100.0,
        s.writers * 100.0,
        s.speed,
        s.bonds,
        s.biters * 100.0,
        s.givers * 100.0,
      );
    }
    if let Some(n) = shot_every
      && step % n == 0
      && step != steps
    {
      camera.shoot(
        &device,
        &queue,
        &mut sim,
        &tagged(&args.output, &step.to_string()),
      )?;
    }
  }
  camera.shoot(&device, &queue, &mut sim, &args.output)?;

  if let Some(zoom) = args.closeup {
    sim.view.centre = sim.sun_pos(args.sun);
    sim.view.zoom = zoom;
    camera.shoot(&device, &queue, &mut sim, &tagged(&args.output, "zoom"))?;
  }
  Ok(())
}
