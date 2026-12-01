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
use misstep::{OptionExt as _, Report, Result, bail};

use crate::{
  Args,
  control,
  engine::Engine,
  headless,
  params::SPECS,
  shot::{self, FORMAT},
  sim::{self, Sim},
  walls::Layout,
  watch::Watch,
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
  engine:  Engine,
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
    let info = gpu.adapter.get_info();
    let here = format!("{} ({:?})", info.name, info.backend);
    let socket = args.socket();
    let wake = cc.egui_ctx.clone();
    let mut control = None;
    let mut error = None;
    let mut pace = (false, 1000.0);
    let (engine, adapter) = if let Some(target) = &args.watch {
      let line = control::reach(target, &args.remote, args.socket.as_deref())?;
      let mut watch =
        Watch::connect(line, &gpu.device, &gpu.queue, FORMAT, move || {
          wake.request_repaint();
        })?;
      watch.view.paper = args.paper;
      watch.view.motion = args.motion;
      pace = watch.pace();
      let adapter = format!("{here}, watching {target}: {}", watch.adapter());
      (Engine::There(Box::new(watch)), adapter)
    } else {
      let shape = args.shape()?;
      sim::check_adapter(&gpu.adapter, shape)?;
      let mut sim =
        Sim::new(&gpu.device, &gpu.queue, shape, args.seed, FORMAT)?;
      args.apply(&mut sim)?;
      match control::listen(&socket, move || wake.request_repaint()) {
        Ok(incoming) => control = Some(incoming),
        Err(report) => error = Some(format!("{report:#}")),
      }
      (Engine::Here(Box::new(sim)), here)
    };
    let layout = args
      .layout
      .as_deref()
      .and_then(Layout::parse)
      .and_then(|l| Layout::ALL.iter().position(|&a| a == l))
      .unwrap_or(0);
    Ok(Self {
      adapter,
      glow: engine.looks().field_gain,
      gpu,
      engine,
      target: None,
      paused: pace.0,
      pace: Pace {
        target_sps:  pace.1,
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
      // Nobody watches a window: a connection that asks to is dropped.
      let control::Request::Line { line, answer } = request else {
        continue;
      };
      let text = self
        .obey(&line)
        .unwrap_or_else(|report| format!("error: {report:#}"));
      // Whoever asked may have hung up since, and then nobody is left to
      // tell.
      drop(answer.send(text));
    }
  }

  /// Does what one line from the control socket asks, and says what came of
  /// it.
  fn obey(&mut self, line: &str) -> Result<String> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let Engine::Here(sim) = &mut self.engine else {
      bail!("this window only watches a world; ask the server that steps it");
    };
    match words.as_slice() {
      [] | ["help"] => Ok(COMMANDS.to_owned()),
      ["stats"] => {
        Ok(format!(
          "step {}  {}  {:.0} steps/s{}",
          sim.step_count(),
          sim.stats().line(),
          self.pace.sps,
          if self.paused { "  paused" } else { "" },
        ))
      },
      ["view"] => {
        let view = &sim.view;
        Ok(format!(
          "centre {:.1} {:.1}  zoom {:.2}  world {} cells",
          view.centre[0],
          view.centre[1],
          view.zoom,
          sim.g(),
        ))
      },
      ["look", x, y, zoom] => {
        sim.view.centre = [x.parse()?, y.parse()?];
        sim.view.zoom = zoom.parse::<f32>()?.clamp(1.0, 64.0);
        Ok("ok".to_owned())
      },
      ["shot", path, place @ ..] => {
        let gpu = &self.gpu;
        shot::command(&gpu.device, &gpu.queue, sim, Path::new(path), place)
      },
      ["pause"] => {
        self.paused = true;
        Ok("paused".to_owned())
      },
      ["resume"] => {
        self.paused = false;
        Ok("running".to_owned())
      },
      _ => {
        if words.first() == Some(&"load") {
          self.drawn = None;
        }
        control::tune(sim, &words)
          .unwrap_or_else(|| bail!("unknown command {line:?}; help lists them"))
      },
    }
  }

  /// One line on how fast the window is running.
  fn rates(&self) -> String {
    format!(
      "{}: {:.0} steps/s  {:.0} fps  {:.2} ms/step  pop {:.0}  step {}{}{}",
      self.adapter,
      self.pace.sps,
      self.pace.fps,
      self.pace.step_ms,
      self.engine.stats().pop,
      self.engine.step_count(),
      self.engine.link(),
      self
        .error
        .as_ref()
        .map_or_else(String::new, |e| format!("  ERROR {e}")),
    )
  }

  /// Has the world go on: steps it if it is stepped here, and otherwise
  /// takes in what its server sent and tells it what changed here. `dt` is
  /// the time since the last frame in seconds.
  fn advance(&mut self, dt: f32, hidden: bool) {
    let done = match &mut self.engine {
      Engine::Here(sim) => {
        Self::step(sim, &mut self.pace, self.paused, dt, hidden)
      },
      Engine::There(watch) => {
        let mut pace = (self.paused, self.pace.target_sps);
        let size = self.target.as_ref().map(|target| target.size);
        let synced = watch.sync(&mut pace, size);
        (self.paused, self.pace.target_sps) = pace;
        self.pace.sps = watch.sps();
        self.pace.step_ms = 1000.0 / watch.sps().max(1.0);
        if let Some(note) = watch.note.take() {
          self.notice = Some(note);
        }
        synced
      },
    };
    self.note(done);
    self.pace.fps =
      (1.0 / dt.max(1e-4) - self.pace.fps).mul_add(0.05, self.pace.fps);
  }

  /// Queues the steps of this frame and does not wait for them: the GPU
  /// works through them while the frame is built, and showing the frame
  /// waits for them anyway.
  ///
  /// A window out of sight gets no frames, and this is then called only a
  /// few times a second. So `hidden` queues what the GPU gets through
  /// between two calls, found by trial: more after a call that finds it
  /// idle, less after one that finds it behind.
  fn step(
    sim: &mut Sim,
    pace: &mut Pace,
    paused: bool,
    dt: f32,
    hidden: bool,
  ) -> Result<()> {
    let pending = sim.pending()?;
    let finished = pace.queued.saturating_sub(pending);
    // A frame that held as many steps as the budget allows took as long as
    // they did, and the drawing: that is what a step costs here.
    if finished > 0 && pace.capped && !hidden {
      let each = dt * 1000.0 / finished as f32;
      pace.step_ms = (each - pace.step_ms).mul_add(0.1, pace.step_ms);
    }
    if hidden && pending > 0 {
      pace.batch *= 0.9;
    } else if hidden && pace.capped {
      pace.batch = pace.batch.mul_add(1.2, 1.0);
    }
    pace.batch = pace.batch.clamp(1.0, 1024.0);
    let mut steps = 0_u32;
    pace.capped = false;
    if !paused {
      let most = if hidden {
        pace.batch
      } else {
        (pace.budget_ms / pace.step_ms).clamp(1.0, 512.0)
      };
      pace.owed = pace.target_sps.mul_add(dt.min(0.1), pace.owed).min(most);
      // Where showing a frame does not wait for the GPU, steps would pile
      // up: never more than two frames' worth.
      let room = (2 * most.ceil() as u32).saturating_sub(pending);
      steps = (pace.owed as u32).min(room);
      pace.capped = steps as f32 > most - 1.0;
      pace.owed -= steps as f32;
      for _ in 0..steps {
        sim.step();
      }
    }
    pace.queued = pending + steps;
    pace.sps =
      (finished as f32 / dt.max(1e-4) - pace.sps).mul_add(0.05, pace.sps);

    // The counters are u32 sums over particles and steps: drain them often.
    pace.stats_steps += steps;
    if pace.stats_steps >= 16 {
      pace.stats_steps = 0;
      sim.request_stats();
    }
    sim.poll_stats()
  }

  fn set_layout(&mut self, index: usize) {
    self.layout = index % Layout::ALL.len();
    self.engine.layout(self.layout);
  }

  fn toggle_glow(&mut self) {
    let view = self.engine.view();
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
      let seed = self.engine.seed().wrapping_add(u32::from(!shift));
      self.engine.reset(seed);
      self.drawn = None;
    }
    if walls {
      self.set_layout(self.layout + 1);
    }
    if clear {
      self.engine.clear_walls();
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
    let view = self.engine.view();
    view.paper ^= paper;
    view.motion ^= motion;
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
    let half = self.engine.g() as f32 / 2.0;
    let view = self.engine.view();
    view.centre = [half, half];
    view.zoom = 1.0;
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
    let g = self.engine.g() as f32;
    // Screen pixels per cell, and a point on screen in cells.
    let ppc = size[0].min(size[1]) / g * self.engine.looks().zoom;
    let centre = self.engine.looks().centre;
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
        let view = self.engine.view();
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
      let view = self.engine.view();
      view.centre[0] -= d.x;
      view.centre[1] -= d.y;
    }
    let view = self.engine.view();
    view.centre = view.centre.map(|c| c.rem_euclid(g));

    let painting = primary && response.is_pointer_button_down_on();
    match response.interact_pointer_pos().filter(|_| painting) {
      Some(pos) => {
        let here = to_world(pos);
        let from = self.last_paint.unwrap_or(here);
        let value = if shift { 0 } else { 255 };
        self.engine.stroke(from, here, self.brush, value);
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
    let view = self.engine.looks();
    let changed = self.engine.walls_dirty()
      || self
        .drawn
        .as_ref()
        .is_none_or(|d| d.view != view || d.size != pixels);
    let step = self.engine.moment();
    let due = self
      .drawn
      .as_ref()
      .is_none_or(|d| d.step != step && d.at.elapsed() >= MIN_WORLD_FRAME);
    if changed || due {
      self.engine.render(&target.view, pixels[0], pixels[1]);
      self.drawn = Some(Drawn {
        view,
        size: pixels,
        step,
        at: Instant::now(),
      });
    }
    let painter = ui.painter_at(rect);
    let uv =
      egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    painter.image(target.id, rect, uv, egui::Color32::WHITE);

    let stats = self.engine.stats();
    let hud = format!(
      "zoom={:.1}x  pop={:.0}  {:.1}/{:.0} steps/s  {:.0} fps  {}px{}{}",
      view.zoom,
      stats.pop,
      self.pace.sps,
      self.pace.target_sps,
      self.pace.fps,
      pixels[0].min(pixels[1]),
      self.engine.link(),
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
    let shape = self.engine.shape();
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
      let seed = self.engine.seed();
      if ui.button("restart").clicked() {
        self.engine.reset(seed);
        self.drawn = None;
      }
      if ui.button("next world").clicked() {
        self.engine.reset(seed.wrapping_add(1));
        self.drawn = None;
      }
    });
    ui.label(format!(
      "seed {}   step {}",
      self.engine.seed(),
      self.engine.step_count()
    ));
    let save = ui.button("save snapshot").on_hover_text(
      "writes the whole world to a file in the working directory of whoever \
       steps it, to start from again with --load; the nets make it large",
    );
    if save.clicked() {
      self.notice = Some(match &mut self.engine {
        Engine::Here(sim) => {
          let name = format!("brine-{}-{}.snap", sim.seed(), sim.step_count());
          let path = path::absolute(&name).unwrap_or_else(|_| name.into());
          match sim.save(&path) {
            Ok(()) => format!("saved {}", path.display()),
            Err(report) => format!("{report:#}"),
          }
        },
        Engine::There(watch) => {
          watch.save();
          "saving on the server".to_owned()
        },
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

    let s = self.engine.stats();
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
    let view = self.engine.view();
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
          *self.engine.params() = self.engine.defaults();
        }
        for (spec, value) in SPECS.iter().zip(&mut self.engine.params().0) {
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
  // A window that only watches needs no room for a world of its own.
  let shape = match args.watch {
    Some(_) => None,
    None => Some(args.shape()?),
  };
  let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
  setup.instance_descriptor.backends = wgpu::Backends::PRIMARY;
  setup.power_preference = wgpu::PowerPreference::HighPerformance;
  if let Some(index) = args.gpu {
    setup.native_adapter_selector = Some(Arc::new(move |adapters, _| {
      headless::pick(adapters.to_vec(), index)
        .map_err(|report| format!("{report:#}"))
    }));
  }
  setup.device_descriptor = Arc::new(move |adapter| {
    shape.map_or_else(
      || {
        wgpu::DeviceDescriptor {
          label: Some("brine"),
          required_limits: wgpu::Limits {
            max_texture_dimension_2d: 8192,
            ..wgpu::Limits::default()
          },
          ..Default::default()
        }
      },
      |shape| sim::device_descriptor(adapter, shape),
    )
  });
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
