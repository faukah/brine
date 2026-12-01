//! The window: the world as an image, a HUD over it, controls beside it.

use std::{
  mem,
  path::{self, Path, PathBuf},
  sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
  },
  thread,
  time::{Duration, Instant},
};

use eframe::{egui, egui_wgpu, wgpu};
use misstep::{OptionExt as _, Report, Result, bail, ensure};

use crate::{
  Args,
  control,
  params::SPECS,
  shot::{self, Camera, FORMAT},
  sim::{self, Sim},
  walls::Layout,
};

/// What the control socket understands. Paths are the window's own and may
/// not hold spaces.
const COMMANDS: &str = "\
stats                    numbers of the last few steps
view                     where the window looks: centre in cells, and zoom
look <x> <y> <zoom>      point the window somewhere
shot <path> [size] [view | <x> <y> <zoom>]
                         write a square frame: the whole world, what the
                         window shows, or a place
get [name...]            values of tunables
set <name>=<value>...    change tunables
save <path>              save the world to a snapshot
load <path>              replace the world with a snapshot of the same size
pause | resume           stop stepping, or go on";

/// Never redraw the window faster than this.
const MIN_FRAME: Duration = Duration::from_millis(8);
/// Never redraw the world faster than this for its steps alone: every
/// redraw is time the GPU does not step in.
const MIN_WORLD_FRAME: Duration = Duration::from_millis(16);

/// What the keys and the pointer do, as the legend shows it: two to a row,
/// the pointer, the view and the pace on the left, the world and how it is
/// drawn on the right.
const KEYS: [(&str, &str); 17] = [
  ("drag", "paint wall"),
  ("R", "next world"),
  ("shift drag", "erase wall"),
  ("shift R", "restart this world"),
  ("[ ]", "brush size"),
  ("L", "next layout of walls"),
  ("right/middle drag", "pan"),
  ("C", "clear walls"),
  ("scroll", "zoom"),
  ("F", "field glow"),
  ("0", "reset view"),
  ("B", "ink on paper"),
  ("space", "pause"),
  ("M", "colour by movement"),
  (", .", "slower, faster"),
  ("H", "hide the panel"),
  ("?", "hide this legend"),
];

/// The texture the world is drawn to, shown by egui as an image.
struct Target {
  size: [u32; 2],
  view: wgpu::TextureView,
  id:   egui::TextureId,
}

/// What the world was last drawn with, at which step, and when.
struct Drawn {
  view: sim::View,
  size: [u32; 2],
  step: u32,
  at:   Instant,
}

/// A run that screenshots its own window after some frames and quits, to
/// check that the world really reaches the screen.
struct Smoke {
  frames: u64,
  output: PathBuf,
  seen:   u64,
  asked:  bool,
  saved:  Arc<AtomicBool>,
}

impl Smoke {
  /// Counts a frame. Returns true once the screenshot is on disk. `rates`
  /// is printed when the screenshot is asked for, since encoding it stalls
  /// the frames after.
  fn tick(
    &mut self,
    ctx: &egui::Context,
    rates: impl FnOnce() -> String,
  ) -> bool {
    self.seen += 1;
    if self.seen >= self.frames && !self.asked {
      self.asked = true;
      println!("{}", rates());
      let output = self.output.clone();
      let saved = Arc::clone(&self.saved);
      ctx.request_screenshot(move |image| {
        let size = image.size.map(|side| side as u32);
        if let Err(report) = shot::write_png(&output, size, image.as_raw()) {
          eprintln!("{report:#}");
        }
        saved.store(true, Ordering::Relaxed);
      });
    }
    self.saved.load(Ordering::Relaxed)
  }
}

/// How fast the world is stepped and the window drawn.
struct Pace {
  /// Steps per second to aim for.
  target_sps:  f32,
  /// Milliseconds a frame may take, steps and drawing together.
  budget_ms:   f32,
  /// Fractional steps owed.
  owed:        f32,
  /// Smoothed milliseconds a step takes, with its share of the drawing.
  step_ms:     f32,
  /// Steps the GPU had yet to finish when the last frame left.
  queued:      u32,
  /// Whether the last frame queued as many steps as the budget allows.
  capped:      bool,
  /// Steps to queue per call while the window is out of sight.
  batch:       f32,
  /// Whether the window was drawn since the last call to `logic`.
  shown:       bool,
  sps:         f32,
  fps:         f32,
  last_frame:  Instant,
  stats_steps: u32,
}

struct App {
  gpu:     egui_wgpu::RenderState,
  adapter: String,
  sim:     Sim,
  target:  Option<Target>,

  paused: bool,
  pace:   Pace,
  /// `None` has the world drawn anew whatever it was last drawn with.
  drawn:  Option<Drawn>,

  layout:      usize,
  brush:       f32,
  /// Where the previous wall stroke ended, in cells.
  last_paint:  Option<[f32; 2]>,
  /// Glow level to restore when the field view is toggled back on.
  glow:        f32,
  show_panel:  bool,
  show_legend: bool,
  error:       Option<String>,
  /// What came of the last snapshot asked for in the panel.
  notice:      Option<String>,
  smoke:       Option<Smoke>,
  /// Lines other processes send over the control socket.
  control:     Option<mpsc::Receiver<control::Request>>,
  socket:      PathBuf,
}

impl App {
  fn new(cc: &eframe::CreationContext<'_>, args: &Args) -> Result<Self> {
    let gpu = cc
      .wgpu_render_state
      .clone()
      .context("eframe did not start its wgpu renderer")?;
    let shape = args.shape()?;
    sim::check_adapter(&gpu.adapter, shape)?;
    let mut sim = Sim::new(&gpu.device, &gpu.queue, shape, args.seed, FORMAT)?;
    args.apply(&mut sim)?;
    let layout = args
      .layout
      .as_deref()
      .and_then(Layout::parse)
      .and_then(|l| Layout::ALL.iter().position(|&a| a == l))
      .unwrap_or(0);
    let info = gpu.adapter.get_info();
    let socket = args.socket();
    let wake = cc.egui_ctx.clone();
    let (control, error) =
      match control::listen(&socket, move || wake.request_repaint()) {
        Ok(incoming) => (Some(incoming), None),
        Err(report) => (None, Some(format!("{report:#}"))),
      };
    Ok(Self {
      adapter: format!("{} ({:?})", info.name, info.backend),
      glow: sim.view.field_gain,
      gpu,
      sim,
      target: None,
      paused: false,
      pace: Pace {
        target_sps:  1000.0,
        budget_ms:   32.0,
        owed:        0.0,
        step_ms:     8.0,
        queued:      0,
        capped:      false,
        batch:       4.0,
        shown:       true,
        sps:         0.0,
        fps:         60.0,
        last_frame:  Instant::now(),
        stats_steps: 0,
      },
      drawn: None,
      layout,
      brush: 5.0,
      last_paint: None,
      show_panel: true,
      show_legend: true,
      error,
      notice: None,
      control,
      socket,
      smoke: args.frames.map(|frames| {
        Smoke {
          frames,
          output: args.output.clone(),
          seen: 0,
          asked: false,
          saved: Arc::default(),
        }
      }),
    })
  }

  /// Remembers the first thing that went wrong, to show it in the panel.
  fn note<T>(&mut self, result: Result<T>) {
    if let Err(report) = result {
      self.error.get_or_insert_with(|| format!("{report:#}"));
    }
  }

  /// Answers whatever came in over the control socket since the last frame.
  fn answer(&mut self) {
    let Some(control) = &self.control else {
      return;
    };
    let requests: Vec<control::Request> = control.try_iter().collect();
    for request in requests {
      let text = self
        .obey(&request.line)
        .unwrap_or_else(|report| format!("error: {report:#}"));
      // Whoever asked may have hung up since, and then nobody is left to
      // tell.
      drop(request.answer.send(text));
    }
  }

  /// Does what one line from the control socket asks, and says what came of
  /// it.
  fn obey(&mut self, line: &str) -> Result<String> {
    let words: Vec<&str> = line.split_whitespace().collect();
    match words.as_slice() {
      [] | ["help"] => Ok(COMMANDS.to_owned()),
      ["stats"] => {
        Ok(format!(
          "step {}  {}  {:.0} steps/s{}",
          self.sim.step_count(),
          self.sim.stats().line(),
          self.pace.sps,
          if self.paused { "  paused" } else { "" },
        ))
      },
      ["view"] => {
        let view = &self.sim.view;
        Ok(format!(
          "centre {:.1} {:.1}  zoom {:.2}  world {} cells",
          view.centre[0],
          view.centre[1],
          view.zoom,
          self.sim.g(),
        ))
      },
      ["look", x, y, zoom] => {
        self.sim.view.centre = [x.parse()?, y.parse()?];
        self.sim.view.zoom = zoom.parse::<f32>()?.clamp(1.0, 64.0);
        Ok("ok".to_owned())
      },
      ["shot", path, place @ ..] => self.shoot(Path::new(path), place),
      ["get", names @ ..] => {
        let wanted = SPECS
          .iter()
          .zip(&self.sim.params.0)
          .filter(|(spec, _)| names.is_empty() || names.contains(&spec.name))
          .map(|(spec, value)| format!("{}={value}", spec.name));
        Ok(wanted.collect::<Vec<_>>().join("\n"))
      },
      ["set", pairs @ ..] if !pairs.is_empty() => {
        for pair in pairs {
          let (name, value) = pair
            .split_once('=')
            .with_context(|| format!("set wants name=value, got {pair:?}"))?;
          ensure!(
            self.sim.params.set(name, value.parse()?),
            "unknown parameter {name:?}"
          );
        }
        Ok("ok".to_owned())
      },
      ["save", path] => {
        self.sim.save(Path::new(path))?;
        Ok(format!("saved {path}"))
      },
      ["load", path] => {
        self.sim.load(Path::new(path))?;
        self.drawn = None;
        Ok(format!("loaded {path}"))
      },
      ["pause"] => {
        self.paused = true;
        Ok("paused".to_owned())
      },
      ["resume"] => {
        self.paused = false;
        Ok("running".to_owned())
      },
      _ => bail!("unknown command {line:?}; help lists them"),
    }
  }

  /// Writes a square frame to `path`: of the whole world, of what the window
  /// shows, or of a place given as centre and zoom. A leading number is the
  /// side in pixels.
  fn shoot(&mut self, path: &Path, place: &[&str]) -> Result<String> {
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
    let half = self.sim.g() as f32 / 2.0;
    let (centre, zoom): ([f32; 2], f32) = match place {
      [] => ([half, half], 1.0),
      ["view"] => (self.sim.view.centre, self.sim.view.zoom),
      [x, y, zoom] => ([x.parse()?, y.parse()?], zoom.parse()?),
      _ => bail!("shot wants: path [size] [view | x y zoom]"),
    };
    let camera = Camera::new(&self.gpu.device, size);
    let seen = (self.sim.view.centre, self.sim.view.zoom);
    (self.sim.view.centre, self.sim.view.zoom) = (centre, zoom);
    let shot =
      camera.shoot(&self.gpu.device, &self.gpu.queue, &mut self.sim, path);
    (self.sim.view.centre, self.sim.view.zoom) = seen;
    shot?;
    Ok(format!(
      "wrote {}  centre {:.1} {:.1}  zoom {zoom:.2}",
      path.display(),
      centre[0],
      centre[1],
    ))
  }

  /// One line on how fast the window is running.
  fn rates(&self) -> String {
    format!(
      "{}: {:.0} steps/s  {:.0} fps  {:.2} ms/step  pop {:.0}  step {}{}",
      self.adapter,
      self.pace.sps,
      self.pace.fps,
      self.pace.step_ms,
      self.sim.stats().pop,
      self.sim.step_count(),
      self
        .error
        .as_ref()
        .map_or_else(String::new, |e| format!("  ERROR {e}")),
    )
  }

  /// Queues the steps of this frame and does not wait for them: the GPU
  /// works through them while the frame is built, and showing the frame
  /// waits for them anyway. `dt` is the time since the last frame in seconds.
  ///
  /// A window out of sight gets no frames, and this is then called only a
  /// few times a second. So `hidden` queues what the GPU gets through
  /// between two calls, found by trial: more after a call that finds it
  /// idle, less after one that finds it behind.
  fn advance(&mut self, dt: f32, hidden: bool) {
    let pending = match self.sim.pending() {
      Ok(pending) => pending,
      Err(report) => {
        self.note::<()>(Err(report));
        0
      },
    };
    let finished = self.pace.queued.saturating_sub(pending);
    // A frame that held as many steps as the budget allows took as long as
    // they did, and the drawing: that is what a step costs here.
    if finished > 0 && self.pace.capped && !hidden {
      let each = dt * 1000.0 / finished as f32;
      self.pace.step_ms =
        (each - self.pace.step_ms).mul_add(0.1, self.pace.step_ms);
    }
    if hidden && pending > 0 {
      self.pace.batch *= 0.9;
    } else if hidden && self.pace.capped {
      self.pace.batch = self.pace.batch.mul_add(1.2, 1.0);
    }
    self.pace.batch = self.pace.batch.clamp(1.0, 1024.0);
    let mut steps = 0_u32;
    self.pace.capped = false;
    if !self.paused {
      let most = if hidden {
        self.pace.batch
      } else {
        (self.pace.budget_ms / self.pace.step_ms).clamp(1.0, 512.0)
      };
      self.pace.owed = self
        .pace
        .target_sps
        .mul_add(dt.min(0.1), self.pace.owed)
        .min(most);
      // Where showing a frame does not wait for the GPU, steps would pile
      // up: never more than two frames' worth.
      let room = (2 * most.ceil() as u32).saturating_sub(pending);
      steps = (self.pace.owed as u32).min(room);
      self.pace.capped = steps as f32 > most - 1.0;
      self.pace.owed -= steps as f32;
      for _ in 0..steps {
        self.sim.step();
      }
    }
    self.pace.queued = pending + steps;
    self.pace.sps = (finished as f32 / dt.max(1e-4) - self.pace.sps)
      .mul_add(0.05, self.pace.sps);
    self.pace.fps =
      (1.0 / dt.max(1e-4) - self.pace.fps).mul_add(0.05, self.pace.fps);

    // The counters are u32 sums over particles and steps: drain them often.
    self.pace.stats_steps += steps;
    if self.pace.stats_steps >= 16 {
      self.pace.stats_steps = 0;
      self.sim.request_stats();
    }
    let polled = self.sim.poll_stats();
    self.note(polled);
  }

  fn set_layout(&mut self, index: usize) {
    self.layout = index % Layout::ALL.len();
    let seed = self.sim.seed();
    self.sim.walls.layout(Layout::ALL[self.layout], seed);
  }

  fn toggle_glow(&mut self) {
    let view = &mut self.sim.view;
    if view.field_gain > 0.0 {
      self.glow = view.field_gain;
      view.field_gain = 0.0;
    } else {
      view.field_gain = self.glow.max(0.05);
    }
  }

  fn keys(&mut self, ui: &egui::Ui) {
    use egui::Key;
    if ui.ctx().egui_wants_keyboard_input() {
      return;
    }
    let (pressed, shift) = ui.input(|i| {
      let keys = [
        Key::Space,
        Key::R,
        Key::L,
        Key::C,
        Key::F,
        Key::H,
        Key::B,
        Key::M,
        Key::Num0,
        Key::OpenBracket,
        Key::CloseBracket,
        Key::Comma,
        Key::Period,
        Key::Questionmark,
        Key::Slash,
      ];
      (keys.map(|k| i.key_pressed(k)), i.modifiers.shift)
    });
    let [
      space,
      next,
      walls,
      clear,
      glow,
      panel,
      paper,
      motion,
      zero,
      smaller,
      larger,
      slower,
      faster,
      legend,
      slash,
    ] = pressed;
    if space {
      self.paused = !self.paused;
    }
    if next {
      let seed = self.sim.seed().wrapping_add(u32::from(!shift));
      self.sim.reset(seed);
      self.drawn = None;
    }
    if walls {
      self.set_layout(self.layout + 1);
    }
    if clear {
      self.sim.walls.clear();
      self.layout = 0;
    }
    if glow {
      self.toggle_glow();
    }
    if panel {
      self.show_panel = !self.show_panel;
    }
    if legend || slash {
      self.show_legend = !self.show_legend;
    }
    if paper {
      self.sim.view.paper = !self.sim.view.paper;
    }
    if motion {
      self.sim.view.motion = !self.sim.view.motion;
    }
    if zero {
      self.reset_view();
    }
    if smaller {
      self.brush = (self.brush - 1.0).max(1.0);
    }
    if larger {
      self.brush = (self.brush + 1.0).min(40.0);
    }
    if slower {
      self.pace.target_sps = (self.pace.target_sps / 2.0).max(1.0);
    }
    if faster {
      self.pace.target_sps = (self.pace.target_sps * 2.0).min(4000.0);
    }
  }

  fn reset_view(&mut self) {
    let half = self.sim.g() as f32 / 2.0;
    self.sim.view.centre = [half, half];
    self.sim.view.zoom = 1.0;
  }

  /// Makes sure the offscreen target matches the panel's size in pixels.
  fn fit_target(&mut self, size: [u32; 2]) {
    let stale = self.target.as_ref().is_none_or(|t| t.size != size);
    if stale {
      let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label:           Some("world"),
        size:            wgpu::Extent3d {
          width:                 size[0],
          height:                size[1],
          depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count:    1,
        dimension:       wgpu::TextureDimension::D2,
        format:          FORMAT,
        usage:           wgpu::TextureUsages::RENDER_ATTACHMENT
          | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats:    &[],
      });
      let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
      let mut renderer = self.gpu.renderer.write();
      let filter = wgpu::FilterMode::Nearest;
      let id = match &self.target {
        Some(old) => {
          renderer.update_egui_texture_from_wgpu_texture(
            &self.gpu.device,
            &view,
            filter,
            old.id,
          );
          old.id
        },
        None => {
          renderer.register_native_texture(&self.gpu.device, &view, filter)
        },
      };
      drop(renderer);
      self.target = Some(Target { size, view, id });
    }
  }

  /// The world itself: draws it and handles pointer input on it.
  fn world(&mut self, ui: &mut egui::Ui) {
    let (rect, response) = ui
      .allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
    let ppp = ui.pixels_per_point();
    let size =
      [rect.width(), rect.height()].map(|v| (v * ppp).round().max(1.0));
    let g = self.sim.g() as f32;
    // Screen pixels per cell, and a point on screen in cells.
    let ppc = size[0].min(size[1]) / g * self.sim.view.zoom;
    let centre = self.sim.view.centre;
    let to_world = |pos: egui::Pos2| {
      let d = (pos - rect.center()) * ppp / ppc;
      [centre[0] + d.x, centre[1] + d.y]
    };

    let (scroll, pinch, shift, primary) = ui.input(|i| {
      (
        i.smooth_scroll_delta.y,
        i.zoom_delta(),
        i.modifiers.shift,
        i.pointer.primary_down(),
      )
    });
    if let Some(pos) = response.hover_pos() {
      let factor = pinch * (scroll * 0.004).exp();
      if (factor - 1.0).abs() > 1e-4 {
        let before = to_world(pos);
        let view = &mut self.sim.view;
        let zoom = (view.zoom * factor).clamp(1.0, 64.0);
        // Keep the cell under the pointer where it is.
        let keep = 1.0 - view.zoom / zoom;
        view.centre[0] =
          (before[0] - view.centre[0]).mul_add(keep, view.centre[0]);
        view.centre[1] =
          (before[1] - view.centre[1]).mul_add(keep, view.centre[1]);
        view.zoom = zoom;
      }
    }
    if response.dragged_by(egui::PointerButton::Secondary)
      || response.dragged_by(egui::PointerButton::Middle)
    {
      let d = response.drag_delta() * ppp / ppc;
      self.sim.view.centre[0] -= d.x;
      self.sim.view.centre[1] -= d.y;
    }
    self.sim.view.centre = self.sim.view.centre.map(|c| c.rem_euclid(g));

    let painting = primary && response.is_pointer_button_down_on();
    match response.interact_pointer_pos().filter(|_| painting) {
      Some(pos) => {
        let here = to_world(pos);
        let from = self.last_paint.unwrap_or(here);
        let value = if shift { 0 } else { 255 };
        self.sim.walls.stroke(from, here, self.brush, value);
        self.last_paint = Some(here);
      },
      None => self.last_paint = None,
    }

    let pixels = size.map(|v| v as u32);
    self.fit_target(pixels);
    let Some(target) = &self.target else {
      return;
    };
    // Drawn again only if it would look different: after a step, though not
    // more often than the eye needs, or when the view or the walls changed.
    let changed = self.sim.walls.dirty()
      || self
        .drawn
        .as_ref()
        .is_none_or(|d| d.view != self.sim.view || d.size != pixels);
    let step = self.sim.step_count();
    let due = self
      .drawn
      .as_ref()
      .is_none_or(|d| d.step != step && d.at.elapsed() >= MIN_WORLD_FRAME);
    if changed || due {
      self.sim.render(&target.view, pixels[0], pixels[1]);
      self.drawn = Some(Drawn {
        view: self.sim.view,
        size: pixels,
        step,
        at: Instant::now(),
      });
    }
    let painter = ui.painter_at(rect);
    let uv =
      egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    painter.image(target.id, rect, uv, egui::Color32::WHITE);

    let stats = self.sim.stats();
    let hud = format!(
      "zoom={:.1}x  pop={:.0}  {:.1}/{:.0} steps/s  {:.0} fps  {}px{}",
      self.sim.view.zoom,
      stats.pop,
      self.pace.sps,
      self.pace.target_sps,
      self.pace.fps,
      pixels[0].min(pixels[1]),
      if self.paused { "  PAUSED" } else { "" },
    );
    let at = rect.left_top() + egui::vec2(10.0, 8.0);
    let font = egui::FontId::monospace(13.0);
    for (offset, colour) in
      [(1.0, egui::Color32::BLACK), (0.0, egui::Color32::WHITE)]
    {
      painter.text(
        at + egui::vec2(offset, offset),
        egui::Align2::LEFT_TOP,
        &hud,
        font.clone(),
        colour,
      );
    }
  }

  fn controls(&mut self, ui: &mut egui::Ui) {
    ui.heading("brine");
    ui.small(&self.adapter);
    let shape = self.sim.shape();
    ui.small(format!(
      "{} particles, up to {} weights each ({} MiB), {}² × {} field",
      shape.n,
      shape.max_weights(),
      shape.weight_bytes() >> 20,
      shape.grid,
      shape.channels,
    ));
    if let Some(error) = &self.error {
      ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    ui.separator();

    ui.horizontal(|ui| {
      let label = if self.paused { "resume" } else { "pause" };
      if ui.button(label).clicked() {
        self.paused = !self.paused;
      }
      if ui.button("restart").clicked() {
        self.sim.reset(self.sim.seed());
        self.drawn = None;
      }
      if ui.button("next world").clicked() {
        self.sim.reset(self.sim.seed().wrapping_add(1));
        self.drawn = None;
      }
    });
    ui.label(format!(
      "seed {}   step {}",
      self.sim.seed(),
      self.sim.step_count()
    ));
    let save = ui.button("save snapshot").on_hover_text(
      "writes the whole world to a file in the working directory, to start \
       from again with --load; the nets make it large",
    );
    if save.clicked() {
      let name =
        format!("brine-{}-{}.snap", self.sim.seed(), self.sim.step_count());
      let path = path::absolute(&name).unwrap_or_else(|_| name.into());
      self.notice = Some(match self.sim.save(&path) {
        Ok(()) => format!("saved {}", path.display()),
        Err(report) => format!("{report:#}"),
      });
    }
    if let Some(notice) = &self.notice {
      ui.small(notice);
    }
    if self.control.is_some() {
      ui.small(format!("listening on {}", self.socket.display()));
    }
    ui.add(
      egui::Slider::new(&mut self.pace.target_sps, 1.0..=4000.0)
        .logarithmic(true)
        .text("steps/s"),
    );
    ui.add(
      egui::Slider::new(&mut self.pace.budget_ms, 2.0..=60.0).text("ms/frame"),
    )
    .on_hover_text("time per frame: more is faster but choppier");
    ui.separator();

    let s = self.sim.stats();
    egui::Grid::new("stats").num_columns(2).show(ui, |ui| {
      let mut row = |name: &str, value: String| {
        ui.label(name);
        ui.monospace(value);
        ui.end_row();
      };
      row("population", format!("{:.0}", s.pop));
      row("births / step", format!("{:.1}", s.births));
      row("deaths / step", format!("{:.1}", s.deaths));
      row("spawns / step", format!("{:.2}", s.spawns));
      row("energy", format!("{:.2}", s.energy));
      row("weights in use", format!("{:.0}", s.weights));
      row("age", format!("{:.0}", s.age));
      row("speed", format!("{:.3}", s.speed));
      row("at rest", format!("{:.0}%", s.still * 100.0));
      row("want to split", format!("{:.0}%", s.splitters * 100.0));
      row("writing", format!("{:.0}%", s.writers * 100.0));
      row("bonds each", format!("{:.2}", s.bonds));
      row("giving", format!("{:.0}%", s.givers * 100.0));
      row("biting", format!("{:.0}%", s.biters * 100.0));
      row("drawn to food", format!("{:+.2}", s.drawn));
      row("ms / step", format!("{:.2}", self.pace.step_ms));
    });
    ui.separator();

    let mut layout = self.layout;
    egui::ComboBox::from_label("walls")
      .selected_text(Layout::ALL[self.layout].label())
      .show_ui(ui, |ui| {
        for (i, option) in Layout::ALL.iter().enumerate() {
          ui.selectable_value(&mut layout, i, option.label());
        }
      });
    if layout != self.layout {
      self.set_layout(layout);
    }
    ui.add(egui::Slider::new(&mut self.brush, 1.0..=40.0).text("brush"));
    let view = &mut self.sim.view;
    ui.add(
      egui::Slider::new(&mut view.field_gain, 0.0..=2.0).text("field glow"),
    );
    ui.add(
      egui::Slider::new(&mut view.radius, 0.2..=2.0).text("particle size"),
    );
    ui.checkbox(&mut view.paper, "ink on paper");
    ui.checkbox(&mut view.motion, "colour by movement")
      .on_hover_text("hue: which way it moves; brightness: how fast");
    if ui.button("reset view").clicked() {
      self.reset_view();
    }
    ui.separator();

    egui::CollapsingHeader::new("parameters")
      .default_open(true)
      .show(ui, |ui| {
        if ui.button("defaults").clicked() {
          self.sim.params = self.sim.defaults;
        }
        for (spec, value) in SPECS.iter().zip(&mut self.sim.params.0) {
          ui.add(
            egui::Slider::new(value, spec.min..=spec.max)
              .logarithmic(spec.log)
              // where a logarithmic slider that starts at zero really starts
              .smallest_positive(f64::from(spec.max) * 1e-3)
              .text(spec.name),
          )
          .on_hover_text(spec.help);
        }
      });
  }

  /// The legend of keys in the bottom left corner of the world, or, while
  /// it is hidden, the key that brings it back. Clicks go through it.
  fn legend(&self, ctx: &egui::Context) {
    let frame = egui::Frame::new()
      .fill(egui::Color32::from_black_alpha(200))
      .corner_radius(4.0)
      .inner_margin(8.0);
    egui::Area::new(egui::Id::unique("legend"))
      .anchor(egui::Align2::LEFT_BOTTOM, [10.0, -10.0])
      .interactable(false)
      .show(ctx, |ui| {
        frame.show(ui, |ui| {
          if !self.show_legend {
            ui.small("? keys");
            return;
          }
          egui::Grid::new("keys")
            .num_columns(4)
            .spacing([10.0, 3.0])
            .show(ui, |ui| {
              for row in KEYS.chunks(2) {
                for (key, does) in row {
                  ui.label(egui::RichText::new(*key).monospace().strong());
                  ui.label(*does);
                }
                ui.end_row();
              }
            });
        });
      });
  }
}

impl eframe::App for App {
  fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
    let spare = MIN_FRAME.saturating_sub(self.pace.last_frame.elapsed());
    if !spare.is_zero() {
      thread::sleep(spare);
    }
    let now = Instant::now();
    let dt = (now - self.pace.last_frame).as_secs_f32();
    self.pace.last_frame = now;
    // eframe goes on calling this for a window it gets no frames for
    let hidden = !mem::take(&mut self.pace.shown);
    self.advance(dt, hidden);
    self.answer();
    if let Some(mut smoke) = self.smoke.take() {
      if smoke.tick(ctx, || self.rates()) {
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
      } else {
        self.smoke = Some(smoke);
      }
    }
    ctx.request_repaint();
  }

  fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
    self.pace.shown = true;
    self.keys(ui);
    if self.show_panel {
      egui::Panel::right("controls")
        .default_size(310.0)
        .show(ui, |ui| {
          egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
        });
    }
    egui::CentralPanel::default()
      .frame(egui::Frame::NONE)
      .show(ui, |ui| self.world(ui));
    self.legend(ui.ctx());
  }
}

/// Opens the window and runs until it is closed.
pub fn run(args: Args) -> Result<()> {
  let shape = args.shape()?;
  let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
  setup.instance_descriptor.backends = wgpu::Backends::PRIMARY;
  setup.power_preference = wgpu::PowerPreference::HighPerformance;
  setup.device_descriptor =
    Arc::new(move |adapter| sim::device_descriptor(adapter, shape));
  let options = eframe::NativeOptions {
    viewport: egui::ViewportBuilder::default()
      .with_title("brine")
      .with_inner_size([1500.0, 1040.0]),
    renderer: eframe::Renderer::Wgpu,
    wgpu_options: egui_wgpu::WgpuConfiguration {
      // The simulation paces the frames, not the display.
      surface: egui_wgpu::SurfaceConfig {
        present_mode:                  wgpu::PresentMode::AutoNoVsync,
        desired_maximum_frame_latency: Some(2),
      },
      wgpu_setup: setup.into(),
      ..Default::default()
    },
    ..Default::default()
  };
  eframe::run_native(
    "brine",
    options,
    Box::new(move |cc| Ok(Box::new(App::new(cc, &args)?))),
  )
  .map_err(|error| Report::msg(error.to_string()))
}
