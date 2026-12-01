//! Writing frames to disk.

use std::{fs::File, io::BufWriter, path::Path};

use eframe::wgpu;
use misstep::{Result, ResultExt as _, bail, ensure};

use crate::sim::Sim;

/// Format of the textures the world is drawn to. egui expects textures that
/// are not sRGB-aware, and so do the shaders.
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Offscreen target and the buffer its pixels are read back through.
pub struct Camera {
  size:     u32,
  /// Bytes per row in the readback buffer, which wgpu wants padded.
  stride:   u32,
  texture:  wgpu::Texture,
  readback: wgpu::Buffer,
}

impl Camera {
  pub fn new(device: &wgpu::Device, size: u32) -> Self {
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
  pub fn shoot(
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

    write_png(path, [self.size, self.size], &pixels)
  }
}

/// Writes a square frame of `sim` to `path` as a line on the control socket
/// asks for it. `place` is nothing for the whole world, `view` for what
/// `sim.view` shows, or a centre and a zoom; a number before it is the side
/// in pixels.
pub fn command(
  device: &wgpu::Device,
  queue: &wgpu::Queue,
  sim: &mut Sim,
  path: &Path,
  place: &[&str],
) -> Result<String> {
  let (size, place) = match place.split_first() {
    Some((first, rest)) if first.parse::<u32>().is_ok() => {
      (first.parse::<u32>()?, rest)
    },
    _ => (2048, place),
  };
  ensure!(
    (64..=8192).contains(&size),
    "a frame is 64 to 8192 pixels wide"
  );
  let half = sim.g() as f32 / 2.0;
  let (centre, zoom): ([f32; 2], f32) = match place {
    [] => ([half, half], 1.0),
    ["view"] => (sim.view.centre, sim.view.zoom),
    [x, y, zoom] => ([x.parse()?, y.parse()?], zoom.parse()?),
    _ => bail!("shot wants: path [size] [view | x y zoom]"),
  };
  let camera = Camera::new(device, size);
  let seen = (sim.view.centre, sim.view.zoom);
  (sim.view.centre, sim.view.zoom) = (centre, zoom);
  let shot = camera.shoot(device, queue, sim, path);
  (sim.view.centre, sim.view.zoom) = seen;
  shot?;
  Ok(format!(
    "wrote {}  centre {:.1} {:.1}  zoom {zoom:.2}",
    path.display(),
    centre[0],
    centre[1],
  ))
}

/// Writes tightly packed RGBA8 pixels as a PNG.
pub fn write_png(path: &Path, size: [u32; 2], rgba: &[u8]) -> Result<()> {
  let file = File::create(path)
    .with_context(|| format!("creating {}", path.display()))?;
  let mut encoder = png::Encoder::new(BufWriter::new(file), size[0], size[1]);
  encoder.set_color(png::ColorType::Rgba);
  encoder.set_depth(png::BitDepth::Eight);
  encoder
    .write_header()
    .and_then(|mut writer| writer.write_image_data(rgba))
    .with_context(|| format!("writing {}", path.display()))?;
  println!("wrote {}", path.display());
  Ok(())
}
