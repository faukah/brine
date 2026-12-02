//! Run without a window: step, print stats, write PNG frames.

use std::{
  mem,
  path::{Path, PathBuf},
  time::Instant,
};

use eframe::wgpu;
use misstep::{Result, ResultExt as _, bail, ensure};

use crate::{
  Args,
  shot::{Camera, FORMAT},
  sim::{self, Sim},
};

/// `frame.png` becomes `frame_<tag>.png`.
fn tagged(path: &Path, tag: &str) -> PathBuf {
  let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
  path.with_file_name(format!("{stem}_{tag}.png"))
}

/// A GPU opened without a window, and a fresh world on it.
pub struct Gpu {
  pub device: wgpu::Device,
  pub queue:  wgpu::Queue,
  /// What the GPU calls itself.
  pub name:   String,
  pub sim:    Sim,
}

/// The GPU with this number among `adapters`, in the order the system lists
/// them. Renderers that compute on the CPU are not counted.
pub fn pick(
  adapters: Vec<wgpu::Adapter>,
  index: usize,
) -> Result<wgpu::Adapter> {
  let mut cards: Vec<wgpu::Adapter> = adapters
    .into_iter()
    .filter(|adapter| adapter.get_info().device_type != wgpu::DeviceType::Cpu)
    .collect();
  if index < cards.len() {
    return Ok(cards.swap_remove(index));
  }
  ensure!(
    !cards.is_empty(),
    "no GPU is visible, only renderers that compute on the CPU"
  );
  let known: Vec<String> = (0..)
    .zip(&cards)
    .map(|(k, adapter): (usize, _)| {
      let info = adapter.get_info();
      let line = format!(
        "  {k}: {} ({:?}) {}",
        info.name, info.backend, info.device_pci_bus_id
      );
      line.trim_end().to_owned()
    })
    .collect();
  bail!("there is no GPU {index}; there are:\n{}", known.join("\n"))
}

/// Opens the GPU asked for, or the fastest, and starts the world asked for
/// on it.
pub fn open(args: &Args) -> Result<Gpu> {
  let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
    backends: wgpu::Backends::PRIMARY,
    ..wgpu::InstanceDescriptor::new_without_display_handle()
  });
  let adapter = match args.gpu {
    Some(index) => {
      let all = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
      pick(pollster::block_on(all), index)?
    },
    None => {
      pollster::block_on(instance.request_adapter(
        &wgpu::RequestAdapterOptions {
          power_preference: wgpu::PowerPreference::HighPerformance,
          ..Default::default()
        },
      ))
      .context("finding a GPU")?
    },
  };
  let shape = args.shape()?;
  sim::check_adapter(&adapter, shape)?;
  let (device, queue) = pollster::block_on(
    adapter.request_device(&sim::device_descriptor(&adapter, shape)),
  )
  .context("opening the GPU")?;

  let mut sim = Sim::new(&device, &queue, shape, args.seed, FORMAT)?;
  args.apply(&mut sim)?;
  let info = adapter.get_info();
  let name = format!("{} ({:?})", info.name, info.backend);
  println!(
    "{name}  n={}  grid={}  channels={}  weights={} MiB  filtering={}",
    sim.n(),
    sim.g(),
    shape.channels,
    shape.weight_bytes() >> 20,
    sim.filterable(),
  );
  Ok(Gpu {
    device,
    queue,
    name,
    sim,
  })
}

pub fn run(args: &Args, steps: u32) -> Result<()> {
  let Gpu {
    device,
    queue,
    mut sim,
    ..
  } = open(args)?;

  let camera = Camera::new(&device, args.size);
  let every = args.every.max(1);
  let shot_span = args.shots_over.unwrap_or(steps).min(steps);
  let shot_from = steps - shot_span;
  let shot_every = shot_span.checked_div(args.shots).filter(|&n| n > 0);
  if args.profile {
    sim.time_passes()?;
  }
  // What each pass took in each step since the last report. Other programs
  // use the GPU too, so the median is reported: it ignores the steps they
  // held up.
  let mut spent: [Vec<f32>; sim::PASSES.len()] = Default::default();
  let mut lap = Instant::now();
  for step in 1..=steps {
    let index = sim.step();
    if args.profile {
      for (pass, ms) in spent.iter_mut().zip(sim.pass_ms()?) {
        pass.push(ms);
      }
    }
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
        "step {:>7}  {}  {rate:.0} steps/s",
        sim.step_count(),
        s.line()
      );
      if args.profile {
        let each: Vec<String> = sim::PASSES
          .iter()
          .zip(&mut spent)
          .map(|(name, pass)| {
            let mut pass = mem::take(pass);
            pass.sort_by(f32::total_cmp);
            let ms = pass.get(pass.len() / 2).copied().unwrap_or(0.0);
            format!("{name} {ms:.2} ms")
          })
          .collect();
        println!("              {}", each.join("  "));
      }
    }
    if let Some(n) = shot_every
      && step > shot_from
      && (step - shot_from).is_multiple_of(n)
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
  if let Some(path) = &args.save {
    sim.save(path)?;
    println!("saved {}", path.display());
  }
  Ok(())
}
