//! Saving a world to a file and loading it back.
//!
//! A snapshot is a header, the tunables, the walls, and then the raw contents
//! of everything a step reads: particles, genomes, nets, states of mind,
//! claims, mail, and what the last step left of the occupancy, the neighbour
//! table, the particle snapshot and the field. A world of a million
//! particles with small nets takes about 2 GB, nearly all of it nets.

use std::{
  fs::File,
  io::{BufReader, BufWriter, Read, Write},
  path::Path,
};

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use misstep::{Result, ResultExt as _, ensure};

use super::{Physics, Shape, Sim, make_suns};
use crate::params::{self, Params};

const MAGIC: [u8; 8] = *b"brine\0\0\x02";

/// Most bytes of a buffer moved between the GPU and the file in one go.
const CHUNK: u64 = 64 << 20;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Header {
  magic:     [u8; 8],
  n:         u32,
  grid:      u32,
  brain:     u32,
  channels:  u32,
  seed:      u32,
  step:      u32,
  /// How many tunables follow, twice over: their values, then the values
  /// they go back to.
  tunables:  u32,
  pad:       u32,
  sun_clock: f64,
}

impl Header {
  fn read(input: &mut impl Read, path: &Path) -> Result<Self> {
    let mut header = Self::zeroed();
    input
      .read_exact(bytemuck::bytes_of_mut(&mut header))
      .with_context(|| format!("reading {}", path.display()))?;
    ensure!(
      header.magic == MAGIC,
      "{} is not a brine snapshot",
      path.display()
    );
    Ok(header)
  }

  const fn shape(&self) -> Shape {
    Shape {
      n:        self.n,
      grid:     self.grid,
      brain:    self.brain,
      channels: self.channels,
    }
  }
}

/// The shape of the world saved in `path`.
pub fn shape_of(path: &Path) -> Result<Shape> {
  let mut file =
    File::open(path).with_context(|| format!("opening {}", path.display()))?;
  Ok(Header::read(&mut file, path)?.shape())
}

impl Sim {
  /// The buffers a snapshot holds, in the order it holds them: those every
  /// step shares, then what the last step left for the next.
  const fn kept(&self) -> [&wgpu::Buffer; 9] {
    let p = self.parity;
    [
      &self.state,
      &self.genome,
      &self.weights,
      &self.mind,
      &self.claim,
      &self.mail_buf,
      &self.occ[p],
      &self.table[p],
      &self.snap[p],
    ]
  }

  /// Bytes in one layer of the field.
  fn layer_bytes(&self) -> u64 {
    u64::from(self.shape.grid).pow(2) * 16
  }

  /// One layer of the current field, as the source or target of a copy.
  const fn layer(&self, layer: u32) -> wgpu::TexelCopyTextureInfo<'_> {
    wgpu::TexelCopyTextureInfo {
      texture:   &self.field_tex[self.parity],
      mip_level: 0,
      origin:    wgpu::Origin3d {
        x: 0,
        y: 0,
        z: layer,
      },
      aspect:    wgpu::TextureAspect::All,
    }
  }

  const fn layer_layout(&self) -> wgpu::TexelCopyBufferLayout {
    wgpu::TexelCopyBufferLayout {
      offset:         0,
      bytes_per_row:  Some(self.shape.grid * 16),
      rows_per_image: None,
    }
  }

  const fn layer_extent(&self) -> wgpu::Extent3d {
    wgpu::Extent3d {
      width:                 self.shape.grid,
      height:                self.shape.grid,
      depth_or_array_layers: 1,
    }
  }

  /// Runs `encoder`, which fills the first `len` bytes of `staging`, and
  /// writes those to `out`.
  fn drain(
    &self,
    staging: &wgpu::Buffer,
    encoder: wgpu::CommandEncoder,
    len: u64,
    out: &mut impl Write,
  ) -> Result<()> {
    self.queue.submit([encoder.finish()]);
    staging.map_async(wgpu::MapMode::Read, ..len, |_| {});
    self.device.poll(wgpu::PollType::Wait {
      submission_index: None,
      timeout:          None,
    })?;
    out.write_all(&staging.get_mapped_range(..len)?)?;
    staging.unmap();
    Ok(())
  }

  /// Writes the whole world to `path`: every particle with its genome, net
  /// and state of mind, the field, the walls, the tunables and the clock.
  pub fn save(&self, path: &Path) -> Result<()> {
    let writing = || format!("writing {}", path.display());
    let file = File::create(path)
      .with_context(|| format!("creating {}", path.display()))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);
    let Shape {
      n,
      grid,
      brain,
      channels,
    } = self.shape;
    let header = Header {
      magic: MAGIC,
      n,
      grid,
      brain,
      channels,
      seed: self.seed,
      step: self.step_count,
      tunables: params::COUNT as u32,
      pad: 0,
      sun_clock: self.sun_clock,
    };
    out
      .write_all(bytemuck::bytes_of(&header))
      .and_then(|()| out.write_all(bytemuck::cast_slice(&self.params.0)))
      .and_then(|()| out.write_all(bytemuck::cast_slice(&self.defaults.0)))
      .and_then(|()| out.write_all(self.walls.bytes()))
      .with_context(writing)?;

    let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
      label:              Some("snapshot staging"),
      size:               CHUNK.max(self.layer_bytes()),
      usage:              wgpu::BufferUsages::MAP_READ
        | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let encoder = || {
      self
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
    };
    for buffer in self.kept() {
      let mut offset = 0;
      while offset < buffer.size() {
        let len = (buffer.size() - offset).min(CHUNK);
        let mut copy = encoder();
        copy.copy_buffer_to_buffer(buffer, offset, &staging, 0, len);
        self
          .drain(&staging, copy, len, &mut out)
          .with_context(writing)?;
        offset += len;
      }
    }
    for layer in 0..self.shape.layers() {
      let mut copy = encoder();
      copy.copy_texture_to_buffer(
        self.layer(layer),
        wgpu::TexelCopyBufferInfo {
          buffer: &staging,
          layout: self.layer_layout(),
        },
        self.layer_extent(),
      );
      self
        .drain(&staging, copy, self.layer_bytes(), &mut out)
        .with_context(writing)?;
    }
    out.flush().with_context(writing)?;
    Ok(())
  }

  /// Replaces the world with the one saved in `path`, which has to be of the
  /// same shape: [`shape_of`] tells. Tunables, walls and clock come along;
  /// the view stays.
  pub fn load(&mut self, path: &Path) -> Result<()> {
    let reading = || format!("reading {}", path.display());
    let file = File::open(path)
      .with_context(|| format!("opening {}", path.display()))?;
    let mut input = BufReader::with_capacity(1 << 20, file);
    let header = Header::read(&mut input, path)?;
    ensure!(
      header.shape() == self.shape,
      "{} holds a world of another size",
      path.display()
    );
    ensure!(
      header.tunables as usize == params::COUNT,
      "{} was saved with {} tunables and this build has {}",
      path.display(),
      header.tunables,
      params::COUNT
    );
    let mut tunables = [Params::default(); 2];
    for set in &mut tunables {
      input
        .read_exact(bytemuck::cast_slice_mut(&mut set.0))
        .with_context(reading)?;
    }
    input
      .read_exact(self.walls.bytes_mut())
      .with_context(reading)?;
    [self.params, self.defaults] = tunables;
    self.seed = header.seed;
    self.step_count = header.step;
    self.stats_step = header.step;
    self.sun_clock = header.sun_clock;
    self.parity = 0;
    self.suns = make_suns(self.seed, self.shape.grid, self.shape.lit());
    self.physics = Physics::new(self.shape, self.seed);

    let mut chunk = vec![0_u8; CHUNK.max(self.layer_bytes()) as usize];
    for buffer in self.kept() {
      let mut offset = 0;
      while offset < buffer.size() {
        let len = (buffer.size() - offset).min(CHUNK);
        let bytes = &mut chunk[..len as usize];
        input.read_exact(bytes).with_context(reading)?;
        self.queue.write_buffer(buffer, offset, bytes);
        // Hand each piece over at once, so they do not pile up in memory.
        self.queue.submit(None);
        offset += len;
      }
    }
    for layer in 0..self.shape.layers() {
      let bytes = &mut chunk[..self.layer_bytes() as usize];
      input.read_exact(bytes).with_context(reading)?;
      self.queue.write_texture(
        self.layer(layer),
        bytes,
        self.layer_layout(),
        self.layer_extent(),
      );
    }
    let mut encoder = self
      .device
      .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.clear_buffer(&self.stats_buf, 0, None);
    encoder.clear_buffer(&self.delta_buf, 0, None);
    encoder.clear_buffer(&self.ready_buf, 0, None);
    self.queue.submit([encoder.finish()]);
    self.write_uniforms();
    self.flush_walls();
    self.unordered();
    Ok(())
  }
}
