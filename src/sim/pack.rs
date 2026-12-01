//! Packing the world up for a window elsewhere: `pack.wgsl` makes two words
//! of every particle and one of every cell's glow, and they are read back.

use std::sync::{
  Arc,
  atomic::{AtomicU8, Ordering},
};

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use misstep::{Result, bail};

use super::{Sim, Slot, bind, compute_pipeline, layout, module};

/// Bytes a particle packs into.
const REC_BYTES: u64 = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LookGpu {
  gain:   f32,
  motion: u32,
  pad:    [u32; 2],
}

/// The world as a step left it, as `pack.wgsl` describes it.
pub struct Packed {
  /// The step it was taken after.
  pub step:   u32,
  /// Two words a slot, zeroes where nobody is.
  pub recs:   Vec<[u32; 2]>,
  /// A word a cell, row by row, if the ground was asked for.
  pub ground: Option<Vec<u32>>,
}

/// What it takes to pack the world up; made when it is first asked for.
pub struct Packer {
  look:    wgpu::Buffer,
  recs:    wgpu::Buffer,
  ground:  wgpu::Buffer,
  /// Both of them, one after the other, where they can be read.
  read:    wgpu::Buffer,
  balls:   wgpu::ComputePipeline,
  cells:   wgpu::ComputePipeline,
  /// Indexed by parity, as the field is.
  groups:  [wgpu::BindGroup; 2],
  /// Mapping state of an outstanding readback, the step it shows, and
  /// whether it holds the ground.
  pending: Option<(Arc<AtomicU8>, u32, bool)>,
}

impl Packer {
  fn new(sim: &Sim) -> Self {
    let device = &sim.device;
    let slots = u64::from(sim.shape.n) * REC_BYTES;
    let cells = u64::from(sim.shape.grid).pow(2) * 4;
    let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
      device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
      })
    };
    let written = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let look = buffer(
      "look",
      size_of::<LookGpu>() as u64,
      wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    let recs = buffer("packed particles", slots, written);
    let ground = buffer("packed ground", cells, written);
    let read = buffer(
      "packed readback",
      slots + cells,
      wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let shader = module(device, sim.shape, "pack", &[
      include_str!("../shaders/tint.wgsl"),
      include_str!("../shaders/pack.wgsl"),
    ]);
    let slots = layout(device, "pack", wgpu::ShaderStages::COMPUTE, &[
      Slot::Uniform,
      Slot::ReadOnly,
      Slot::ReadOnly,
      Slot::Field(false),
      Slot::Storage,
      Slot::Storage,
    ]);
    let groups = [0, 1].map(|p: usize| {
      let field = sim.field_tex[p].create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
      });
      bind(device, "pack", &slots, vec![
        look.as_entire_binding(),
        sim.state.as_entire_binding(),
        sim.genome.as_entire_binding(),
        wgpu::BindingResource::TextureView(&field),
        recs.as_entire_binding(),
        ground.as_entire_binding(),
      ])
    });
    Self {
      balls: compute_pipeline(device, "pack", &slots, &shader, "balls"),
      cells: compute_pipeline(device, "pack", &slots, &shader, "cells"),
      look,
      recs,
      ground,
      read,
      groups,
      pending: None,
    }
  }
}

impl Sim {
  /// Whether a packing asked for by [`Self::pack`] is still to be picked up.
  pub fn packing(&self) -> bool {
    self.packer.as_ref().is_some_and(|p| p.pending.is_some())
  }

  /// Asks the GPU to pack the world up as the steps asked for so far leave
  /// it: every particle, coloured by movement if `motion`, and with `ground`
  /// the glow of every cell at `gain`. Returns what [`Self::wait`] can wait
  /// for, or nothing while an earlier packing is still to be picked up.
  pub fn pack(
    &mut self,
    gain: f32,
    motion: bool,
    ground: bool,
  ) -> Option<wgpu::SubmissionIndex> {
    if self.packing() {
      return None;
    }
    let packer = self.packer.take().unwrap_or_else(|| Packer::new(self));
    let look = LookGpu {
      gain,
      motion: u32::from(motion),
      pad: [0; 2],
    };
    self
      .queue
      .write_buffer(&packer.look, 0, bytemuck::bytes_of(&look));
    let mut encoder = self
      .device
      .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
      let mut pass =
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
      pass.set_bind_group(0, &packer.groups[self.parity], &[]);
      pass.set_pipeline(&packer.balls);
      pass.dispatch_workgroups(self.shape.n.div_ceil(64), 1, 1);
      if ground {
        let side = self.shape.grid / 8;
        pass.set_pipeline(&packer.cells);
        pass.dispatch_workgroups(side, side, 1);
      }
    }
    let slots = packer.recs.size();
    encoder.copy_buffer_to_buffer(&packer.recs, 0, &packer.read, 0, slots);
    if ground {
      encoder.copy_buffer_to_buffer(
        &packer.ground,
        0,
        &packer.read,
        slots,
        packer.ground.size(),
      );
    }
    let index = self.queue.submit([encoder.finish()]);
    let state = Arc::new(AtomicU8::new(0));
    let done = Arc::clone(&state);
    packer
      .read
      .map_async(wgpu::MapMode::Read, .., move |result| {
        done.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
      });
    self.packer = Some(Packer {
      pending: Some((state, self.step_count, ground)),
      ..packer
    });
    Some(index)
  }

  /// Picks up what [`Self::pack`] asked for, if it is in.
  pub fn packed(&mut self) -> Result<Option<Packed>> {
    let Some(packer) = &mut self.packer else {
      return Ok(None);
    };
    let Some((state, step, ground)) = &packer.pending else {
      return Ok(None);
    };
    self.device.poll(wgpu::PollType::Poll)?;
    let (step, ground) = (*step, *ground);
    match state.load(Ordering::Acquire) {
      0 => return Ok(None),
      1 => packer.pending = None,
      _ => {
        packer.pending = None;
        bail!("reading the packed world back failed");
      },
    }
    let slots = packer.recs.size() as usize;
    let mut recs = vec![[0_u32; 2]; self.shape.n as usize];
    let mut cells =
      vec![0_u32; if ground { packer.ground.size() / 4 } else { 0 } as usize];
    {
      let mapped = packer.read.get_mapped_range(..)?;
      bytemuck::cast_slice_mut::<_, u8>(&mut recs)
        .copy_from_slice(&mapped[..slots]);
      if ground {
        bytemuck::cast_slice_mut::<_, u8>(&mut cells)
          .copy_from_slice(&mapped[slots..]);
      }
    }
    packer.read.unmap();
    Ok(Some(Packed {
      step,
      recs,
      ground: ground.then_some(cells),
    }))
  }
}
