//! A world that is stepped elsewhere, as a window here sees it: frames come
//! in from a `brine --serve` and are drawn with this machine's GPU, and what
//! is done to the world here is asked of the server.
//!
//! The view is this window's own. Parameters, pace and walls are the
//! server's, and others may change them too. A change made here shows at
//! once and is sent; what the server says of them counts again once it has
//! acted on everything this window sent.

use std::{
  io::{self, BufReader, Read, Write},
  sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
    mpsc,
  },
  thread,
  time::{Duration, Instant},
};

use eframe::wgpu;
use misstep::{Report, Result, bail};

use crate::{
  control::{self, Carrier},
  params::Params,
  sim::{self, Canvas, Shape, Slot, Stats, View},
  walls::{Layout, Walls},
  wire::{self, Ask, Look, Rect, Shown, Status, Tell},
};

/// Bytes of a particle as `far.wgsl` reads it.
const REC_BYTES: u64 = 8;
/// Cells the rectangle asked for starts and ends on multiples of, so that
/// it does not change with every pixel the view moves.
const COARSE: f32 = 8.0;

/// Fills a square texture of the world's size with a byte or four a cell.
fn fill(queue: &wgpu::Queue, texture: &wgpu::Texture, data: &[u8]) {
  let grid = texture.width();
  queue.write_texture(
    wgpu::TexelCopyTextureInfo {
      texture,
      mip_level: 0,
      origin: wgpu::Origin3d::ZERO,
      aspect: wgpu::TextureAspect::All,
    },
    data,
    wgpu::TexelCopyBufferLayout {
      offset:         0,
      bytes_per_row:  Some(data.len() as u32 / grid),
      rows_per_image: None,
    },
    wgpu::Extent3d {
      width:                 grid,
      height:                grid,
      depth_or_array_layers: 1,
    },
  );
}

/// The cells a window of `size` pixels shows of a world `grid` cells wide,
/// and some around them, so that moving the view shows something before the
/// next frame is in. Without a size, all of them.
fn seen(view: &View, size: Option<[u32; 2]>, grid: u32) -> Rect {
  let Some(size) = size else {
    return Rect::all(grid);
  };
  let [wide, high] = size.map(|pixels| pixels as f32);
  let side = grid as f32;
  let ppc = wide.min(high) / side * view.zoom;
  let span = |centre: f32, pixels: f32| {
    let cells = (pixels / ppc).mul_add(1.5, 2.0 * COARSE);
    if cells >= side {
      return (0, grid);
    }
    let from = ((centre - cells / 2.0) / COARSE).floor() * COARSE;
    let width = (cells / COARSE).ceil() * COARSE;
    (from.rem_euclid(side) as u32, (width as u32).min(grid))
  };
  let across = span(view.centre[0], wide);
  let down = span(view.centre[1], high);
  Rect {
    x: across.0,
    y: down.0,
    w: across.1,
    h: down.1,
  }
}

/// Counts the bytes that are read through it.
struct Counted {
  input: Box<dyn Read + Send>,
  bytes: Arc<AtomicU64>,
}

impl Read for Counted {
  fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
    let read = self.input.read(into)?;
    self.bytes.fetch_add(read as u64, Ordering::Relaxed);
    Ok(read)
  }
}

pub struct Watch {
  pub view:     View,
  pub params:   Params,
  pub defaults: Params,
  pub walls:    Walls,
  /// What the server last said in words.
  pub note:     Option<String>,

  shape:   Shape,
  adapter: String,
  status:  Status,
  /// Frames taken in so far.
  frames:  u32,
  /// Bytes that came in so far.
  bytes:   Arc<AtomicU64>,
  /// When the two were last looked at, what they were then, and the frames
  /// and bytes a second that came of it.
  lap:     (Instant, u32, u64),
  rate:    (f32, f32),

  out:  Box<dyn Write + Send>,
  told: mpsc::Receiver<Result<Tell>>,
  /// Kept for as long as the connection is.
  _ssh: Option<Carrier>,
  /// Asks sent so far.
  sent: u32,
  /// Why nothing more can be sent, once that is so.
  lost: Option<String>,

  /// The parameters and the pace as the server has them, as far as this
  /// window knows, and the ask after which it has them so.
  agreed:    Params,
  params_at: u32,
  pace:      (bool, f32),
  pace_at:   u32,
  walls_at:  u32,
  look:      Option<Look>,

  queue:      wgpu::Queue,
  canvas:     Canvas,
  recs:       wgpu::Buffer,
  balls:      u32,
  /// The glow of every cell as it was last sent: red, green, blue, nothing.
  ground:     Vec<u8>,
  ground_tex: wgpu::Texture,
  walls_tex:  wgpu::Texture,
  groups:     [wgpu::BindGroup; 2],
}

impl Watch {
  /// Connects to the server at `target` as [`control::reach`] does, and
  /// waits for it to say what world it has. `wake` is called whenever
  /// something came in. `format` is the format of the textures
  /// [`Self::render`] will draw to.
  pub fn connect(
    line: control::Line,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    wake: impl Fn() + Send + 'static,
  ) -> Result<Self> {
    let control::Line {
      input,
      mut output,
      ssh,
    } = line;
    writeln!(output, "{}", wire::WATCH)?;
    output.flush()?;
    let bytes = Arc::new(AtomicU64::new(0));
    let counted = Counted {
      input,
      bytes: Arc::clone(&bytes),
    };
    let mut input = BufReader::with_capacity(1 << 20, counted);
    let Tell::Hello(hello) = wire::read(&mut input, 0)? else {
      bail!("the server does not start by saying what world it has");
    };
    let shape = hello.shape;
    let grid = shape.grid;
    let (tell, told) = mpsc::sync_channel(2);
    thread::spawn(move || {
      loop {
        let next = wire::read(&mut input, grid);
        let over = next.is_err();
        if tell.send(next).is_err() || over {
          return;
        }
        wake();
      }
    });

    let shader = sim::module(device, shape, "far", &[
      include_str!("shaders/look.wgsl"),
      include_str!("shaders/far.wgsl"),
    ]);
    let lay_view =
      sim::layout(device, "view", wgpu::ShaderStages::VERTEX_FRAGMENT, &[
        Slot::Uniform,
        Slot::Texture(true),
        Slot::Texture(true),
      ]);
    let lay_points =
      sim::layout(device, "points", wgpu::ShaderStages::VERTEX, &[
        Slot::ReadOnly,
      ]);
    let canvas = Canvas::new(
      device,
      queue,
      &shader,
      [&lay_view, &lay_points],
      format,
      grid,
    );
    let recs = device.create_buffer(&wgpu::BufferDescriptor {
      label:              Some("particles"),
      size:               u64::from(shape.n) * REC_BYTES,
      usage:              wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let texture = |label: &str, format| {
      device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
          width:                 grid,
          height:                grid,
          depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
          | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
      })
    };
    let ground_tex = texture("ground", wgpu::TextureFormat::Rgba8Unorm);
    let walls_tex = texture("walls", wgpu::TextureFormat::R8Unorm);
    let whole = wgpu::TextureViewDescriptor::default();
    let groups = [
      sim::bind(device, "view", &lay_view, vec![
        canvas.view_buf().as_entire_binding(),
        wgpu::BindingResource::TextureView(&ground_tex.create_view(&whole)),
        wgpu::BindingResource::TextureView(&walls_tex.create_view(&whole)),
      ]),
      sim::bind(device, "points", &lay_points, vec![
        recs.as_entire_binding(),
      ]),
    ];

    let status = hello.status;
    Ok(Self {
      view: View::whole(shape),
      params: status.params,
      defaults: hello.defaults,
      walls: Walls::new(grid),
      note: None,
      shape,
      adapter: hello.adapter,
      status,
      frames: 0,
      bytes,
      lap: (Instant::now(), 0, 0),
      rate: (0.0, 0.0),
      out: output,
      told,
      _ssh: ssh,
      sent: 0,
      lost: None,
      agreed: status.params,
      params_at: 0,
      pace: (status.paused != 0, status.target),
      pace_at: 0,
      walls_at: 0,
      look: None,
      queue: queue.clone(),
      canvas,
      recs,
      balls: 0,
      ground: vec![0; grid as usize * grid as usize * 4],
      ground_tex,
      walls_tex,
      groups,
    })
  }

  pub const fn shape(&self) -> Shape {
    self.shape
  }

  /// The GPU the world is stepped on.
  pub fn adapter(&self) -> &str {
    &self.adapter
  }

  pub const fn seed(&self) -> u32 {
    self.status.seed
  }

  pub const fn step_count(&self) -> u32 {
    self.status.step
  }

  pub const fn stats(&self) -> Stats {
    self.status.stats
  }

  /// Steps a second the server takes.
  pub const fn sps(&self) -> f32 {
    self.status.sps
  }

  /// Whether the server holds the world still, and the steps a second it
  /// aims for otherwise.
  pub const fn pace(&self) -> (bool, f32) {
    self.pace
  }

  /// Frames taken in so far.
  pub const fn frames(&self) -> u32 {
    self.frames
  }

  /// Frames and bytes a second that come in.
  pub const fn rate(&self) -> (f32, f32) {
    self.rate
  }

  fn ask(&mut self, ask: Ask) {
    if self.lost.is_none()
      && let Err(error) = ask.write(&mut self.out)
    {
      self.lost = Some(format!("the server is gone: {error}"));
    }
    self.sent += 1;
  }

  pub fn reset(&mut self, seed: u32) {
    self.ask(Ask::Reset(seed));
  }

  pub fn save(&mut self) {
    self.ask(Ask::Save);
  }

  pub fn stroke(&mut self, from: [f32; 2], to: [f32; 2], r: f32, value: u8) {
    self.walls.stroke(from, to, r, value);
    self.ask(Ask::Stroke { from, to, r, value });
    self.walls_at = self.sent;
  }

  /// Lays the walls out as the layout at `index` of [`Layout::ALL`].
  pub fn layout(&mut self, index: usize) {
    let seed = self.status.seed;
    self
      .walls
      .layout(Layout::ALL[index % Layout::ALL.len()], seed);
    self.ask(Ask::Layout {
      index: index as u32,
      seed,
    });
    self.walls_at = self.sent;
  }

  pub fn clear_walls(&mut self) {
    self.walls.clear();
    self.ask(Ask::Clear);
    self.walls_at = self.sent;
  }

  /// Takes in a frame: what it shows, and what it says of the world as far
  /// as the server knew of everything asked of it from here.
  fn take(&mut self, shown: Shown) {
    let Shown {
      status,
      rect,
      recs,
      ground,
      walls,
    } = shown;
    self.status = status;
    self.frames += 1;
    if status.seen >= self.params_at {
      self.params = status.params;
      self.agreed = status.params;
    }
    if status.seen >= self.pace_at {
      self.pace = (status.paused != 0, status.target);
    }
    if let Some(bits) = walls
      && status.seen >= self.walls_at
    {
      wire::unbits(&bits, self.walls.bytes_mut());
    }
    self.balls = recs.len().min(self.shape.n as usize) as u32;
    self.queue.write_buffer(
      &self.recs,
      0,
      bytemuck::cast_slice(&recs[..self.balls as usize]),
    );
    if let Some(rgb) = ground {
      let grid = self.shape.grid as usize;
      let (x0, y0, w) = (rect.x as usize, rect.y as usize, rect.w as usize);
      for (row, line) in rgb.chunks_exact(3 * w).enumerate() {
        let y = (y0 + row) % grid;
        for (column, cell) in line.as_chunks::<3>().0.iter().enumerate() {
          let at = (y * grid + (x0 + column) % grid) * 4;
          self.ground[at..at + 3].copy_from_slice(cell);
        }
      }
      fill(&self.queue, &self.ground_tex, &self.ground);
    }
  }

  /// Takes in what the server sent since the last call, and asks of it what
  /// changed here since: parameters, and the pace as `pace` gives it, which
  /// is set to the server's where that changed instead. `size` is the size
  /// of the window's picture of the world in pixels, once it has one.
  pub fn sync(
    &mut self,
    pace: &mut (bool, f32),
    size: Option<[u32; 2]>,
  ) -> Result<()> {
    if let Some(lost) = &self.lost {
      bail!("{lost}");
    }
    let before = self.pace;
    loop {
      match self.told.try_recv() {
        Ok(Ok(Tell::Frame(shown))) => self.take(shown),
        Ok(Ok(Tell::Note(text))) => self.note = Some(text),
        Ok(Ok(Tell::Hello(_))) => {},
        Ok(Err(report)) => {
          let lost = format!("the server is gone: {report:#}");
          self.lost = Some(lost.clone());
          return Err(Report::msg(lost));
        },
        Err(mpsc::TryRecvError::Empty) => break,
        Err(mpsc::TryRecvError::Disconnected) => {
          let lost = "the server is gone".to_owned();
          self.lost = Some(lost.clone());
          return Err(Report::msg(lost));
        },
      }
    }
    let lap = self.lap.0.elapsed();
    if lap >= Duration::from_secs(1) {
      let bytes = self.bytes.load(Ordering::Relaxed);
      let per = |count: f32| count / lap.as_secs_f32();
      self.rate = (
        per((self.frames - self.lap.1) as f32),
        per((bytes - self.lap.2) as f32),
      );
      self.lap = (Instant::now(), self.frames, bytes);
    }
    // The pace is the server's unless it was changed here just now.
    if *pace == before {
      *pace = self.pace;
    } else {
      self.pace = *pace;
      self.ask(Ask::Pace {
        paused: pace.0,
        target: pace.1,
      });
      self.pace_at = self.sent;
    }
    let changed: Vec<(usize, f32)> = (0..)
      .zip(self.params.0)
      .zip(self.agreed.0)
      .filter(|((_, here), there)| here.to_bits() != there.to_bits())
      .map(|(here, _)| here)
      .collect();
    for (slot, value) in changed {
      self.ask(Ask::Set {
        slot: slot as u32,
        value,
      });
      self.params_at = self.sent;
    }
    self.agreed = self.params;
    let look = Look {
      rect:   seen(&self.view, size, self.shape.grid),
      gain:   self.view.field_gain,
      motion: u32::from(self.view.motion),
    };
    if self.look != Some(look) {
      self.look = Some(look);
      self.ask(Ask::Look(look));
    }
    Ok(())
  }

  /// Draws the world as the last frame showed it into `target`, which is
  /// `width` by `height` pixels.
  pub fn render(
    &mut self,
    target: &wgpu::TextureView,
    width: u32,
    height: u32,
  ) {
    if let Some(walls) = self.walls.take_dirty() {
      fill(&self.queue, &self.walls_tex, walls);
    }
    self.canvas.draw(
      target,
      [width, height],
      &self.view,
      [&self.groups[0], &self.groups[1]],
      self.balls,
    );
  }
}
