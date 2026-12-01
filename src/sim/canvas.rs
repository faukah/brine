//! Drawing a world into a texture: its ground first, then a ball for each
//! particle.

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;

use super::View;

/// Depth buffer the world is drawn with: how far a pixel is from the centre
/// of the particle drawn there.
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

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

/// The pipelines of `look.wgsl` and what they need besides the world itself.
pub struct Canvas {
  device:   wgpu::Device,
  queue:    wgpu::Queue,
  /// Cells per side of the world.
  grid:     u32,
  view_buf: wgpu::Buffer,
  ground:   wgpu::RenderPipeline,
  balls:    wgpu::RenderPipeline,
  /// Depth buffer and the size it was made for.
  depth:    Option<([u32; 2], wgpu::TextureView)>,
}

impl Canvas {
  /// `module` is `look.wgsl` with what it asks for. `layouts` are those of
  /// its two bind groups, the first of which starts with
  /// [`Self::view_buf`]. `format` is that of the textures to draw to.
  pub fn new(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    module: &wgpu::ShaderModule,
    layouts: [&wgpu::BindGroupLayout; 2],
    format: wgpu::TextureFormat,
    grid: u32,
  ) -> Self {
    let view_buf = device.create_buffer(&wgpu::BufferDescriptor {
      label:              Some("view"),
      size:               size_of::<ViewGpu>() as u64,
      usage:              wgpu::BufferUsages::UNIFORM
        | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let layout =
      device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label:              Some("render"),
        bind_group_layouts: &layouts.map(Some),
        immediate_size:     0,
      });
    // Particles write how far each pixel is from their centre as its depth,
    // so where several overlap the nearest wins; the ground ignores it.
    let pipeline =
      |label: &str, vertex: &str, fragment: &str, blend, nearest: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
          label:          Some(label),
          layout:         Some(&layout),
          vertex:         wgpu::VertexState {
            module,
            entry_point: Some(vertex),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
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
            module,
            entry_point: Some(fragment),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
              format,
              blend,
              write_mask: wgpu::ColorWrites::ALL,
            })],
          }),
          multiview_mask: None,
          cache:          None,
        })
      };
    let ground = pipeline("background", "bgVS", "bgFS", None, false);
    let balls = pipeline(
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
    Self {
      device: device.clone(),
      queue: queue.clone(),
      grid,
      view_buf,
      ground,
      balls,
      depth: None,
    }
  }

  /// The uniforms every drawing reads: the first binding of the first group.
  pub const fn view_buf(&self) -> &wgpu::Buffer {
    &self.view_buf
  }

  /// Draws the ground and `balls` particles into `target`, which is `size`
  /// pixels, as `view` looks at them.
  pub fn draw(
    &mut self,
    target: &wgpu::TextureView,
    size: [u32; 2],
    view: &View,
    groups: [&wgpu::BindGroup; 2],
    balls: u32,
  ) {
    if !matches!(self.depth, Some((made, _)) if made == size) {
      let texture = self.device.create_texture(&wgpu::TextureDescriptor {
        label:           Some("depth"),
        size:            wgpu::Extent3d {
          width:                 size[0],
          height:                size[1],
          depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count:    1,
        dimension:       wgpu::TextureDimension::D2,
        format:          DEPTH,
        usage:           wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats:    &[],
      });
      let depth = texture.create_view(&wgpu::TextureViewDescriptor::default());
      self.depth = Some((size, depth));
    }
    let [w, h] = size.map(|side| side as f32);
    // Pixels per cell.
    let ppc = w.min(h) / self.grid as f32 * view.zoom;
    let uniforms = ViewGpu {
      cam:        view.centre,
      scale:      [2.0 * ppc / w, 2.0 * ppc / h],
      viewport:   [w, h],
      radius_px:  (ppc * view.radius).max(0.6),
      field_gain: view.field_gain,
      paper:      f32::from(u8::from(view.paper)),
      motion:     f32::from(u8::from(view.motion)),
      pad:        [0.0; 2],
    };
    self
      .queue
      .write_buffer(&self.view_buf, 0, bytemuck::bytes_of(&uniforms));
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
        depth_stencil_attachment: self.depth.as_ref().map(|(_, view)| {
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
      pass.set_bind_group(0, groups[0], &[]);
      pass.set_bind_group(1, groups[1], &[]);
      pass.set_pipeline(&self.ground);
      pass.draw(0..3, 0..1);
      pass.set_pipeline(&self.balls);
      pass.draw(0..6, 0..balls);
    }
    self.queue.submit([encoder.finish()]);
  }
}
