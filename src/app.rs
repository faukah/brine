//! The window: the world as an image, a HUD over it, controls beside it.

use std::{
  path::PathBuf,
  sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
  },
  thread,
  time::{Duration, Instant},
};

use eframe::{egui, egui_wgpu, wgpu};
use misstep::{OptionExt as _, Report, Result};

use crate::{
  Args,
  params::{Params, SPECS},
  shot,
  sim::{self, Sim},
  walls::Layout,
};

/// Format of the offscreen texture the world is drawn to. egui expects
/// textures that are not sRGB-aware, and so do the shaders.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Never redraw faster than this; the simulation sets the pace beyond it.
const MIN_FRAME: Duration = Duration::from_millis(6);

const HELP: &str = "drag: paint wall\nshift+drag: erase\nright/middle drag: \
                    pan\nscroll: zoom\n\nspace: pause\nR: next world   \
                    shift+R: restart\nL: next layout   C: clear walls\nF: \
                    field glow   B: ink on paper\n[ ]: brush size\n, .: \
                    slower / faster\n0: reset view\nH: hide this panel";

/// The texture the world is drawn to, shown by egui as an image.
struct Target {
  size: [u32; 2],
  view: wgpu::TextureView,
  id:   egui::TextureId,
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

struct App {
  gpu:     egui_wgpu::RenderState,
  adapter: String,
  sim:     Sim,
  target:  Option<Target>,

  paused:      bool,
  /// Steps per second to aim for.
  target_sps:  f32,
  /// Milliseconds of simulation allowed per frame.
  budget_ms:   f32,
  /// Fractional steps owed.
  owed:        f32,
  /// Smoothed GPU milliseconds per step.
  step_ms:     f32,
  sps:         f32,
  fps:         f32,
  last_frame:  Instant,
  stats_steps: u32,

  layout:     usize,
  brush:      f32,
  /// Where the previous wall stroke ended, in cells.
  last_paint: Option<[f32; 2]>,
  /// Glow level to restore when the field view is toggled back on.
  glow:       f32,
  show_panel: bool,
  error:      Option<String>,
  smoke:      Option<Smoke>,
}

impl App {
  fn new(cc: &eframe::CreationContext<'_>, args: &Args) -> Result<Self> {
    let gpu = cc
      .wgpu_render_state
      .clone()
      .context("eframe did not start its wgpu renderer")?;
    sim::check_adapter(&gpu.adapter, args.n)?;
    let mut sim = Sim::new(
      &gpu.device,
      &gpu.queue,
      args.n,
      args.grid,
      args.seed,
      FORMAT,
    )?;
    args.apply(&mut sim)?;
    let layout = args
      .layout
      .as_deref()
      .and_then(Layout::parse)
      .and_then(|l| Layout::ALL.iter().position(|&a| a == l))
      .unwrap_or(0);
    let info = gpu.adapter.get_info();
    Ok(Self {
      adapter: format!("{} ({:?})", info.name, info.backend),
      glow: sim.view.field_gain,
      gpu,
      sim,
      target: None,
      paused: false,
      target_sps: 1000.0,
      budget_ms: 14.0,
      owed: 0.0,
      step_ms: 8.0,
      sps: 0.0,
      fps: 60.0,
      last_frame: Instant::now(),
      stats_steps: 0,
      layout,
      brush: 5.0,
      last_paint: None,
      show_panel: true,
      error: None,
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

  /// One line on how fast the window is running.
  fn rates(&self) -> String {
    format!(
      "{}: {:.0} steps/s  {:.0} fps  {:.2} ms/step  pop {:.0}  step {}{}",
      self.adapter,
      self.sps,
      self.fps,
      self.step_ms,
      self.sim.stats().pop,
      self.sim.step_count(),
      self
        .error
        .as_ref()
        .map_or_else(String::new, |e| format!("  ERROR {e}")),
    )
  }

  /// Runs as many steps as the budget allows and waits for the GPU, so the
  /// frame rate follows what the simulation costs.
  fn advance(&mut self, dt: f32) {
    let mut steps = 0_u32;
    if !self.paused {
      let most = (self.budget_ms / self.step_ms).clamp(1.0, 512.0);
      self.owed = self.target_sps.mul_add(dt, self.owed).min(most);
      steps = self.owed as u32;
      self.owed -= steps as f32;
      let started = Instant::now();
      let mut last = None;
      for _ in 0..steps {
        last = Some(self.sim.step());
      }
      if let Some(index) = last {
        let waited = self.sim.wait(index);
        self.note(waited);
        let each = started.elapsed().as_secs_f32() * 1000.0 / steps as f32;
        self.step_ms = (each - self.step_ms).mul_add(0.1, self.step_ms);
      }
    }
    self.sps = (steps as f32 / dt.max(1e-4) - self.sps).mul_add(0.05, self.sps);
    self.fps = (1.0 / dt.max(1e-4) - self.fps).mul_add(0.05, self.fps);

    // The counters are u32 sums over particles and steps: drain them often.
    self.stats_steps += steps;
    if self.stats_steps >= 16 {
      self.stats_steps = 0;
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
        Key::Num0,
        Key::OpenBracket,
        Key::CloseBracket,
        Key::Comma,
        Key::Period,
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
      zero,
      smaller,
      larger,
      slower,
      faster,
    ] = pressed;
    if space {
      self.paused = !self.paused;
    }
    if next {
      let seed = self.sim.seed().wrapping_add(u32::from(!shift));
      self.sim.reset(seed);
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
    if paper {
      self.sim.view.paper = !self.sim.view.paper;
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
      self.target_sps = (self.target_sps / 2.0).max(1.0);
    }
    if faster {
      self.target_sps = (self.target_sps * 2.0).min(4000.0);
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
    self.sim.render(&target.view, pixels[0], pixels[1]);
    let painter = ui.painter_at(rect);
    let uv =
      egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    painter.image(target.id, rect, uv, egui::Color32::WHITE);

    let stats = self.sim.stats();
    let hud = format!(
      "zoom={:.1}x  pop={:.0}  {:.1}/{:.0} steps/s  {:.0} fps  {}px{}",
      self.sim.view.zoom,
      stats.pop,
      self.sps,
      self.target_sps,
      self.fps,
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
    ui.small(format!(
      "{} particles, up to {} weights each ({} MiB), {}² × 16 field",
      self.sim.n(),
      sim::MAX_WEIGHTS,
      sim::weight_bytes(self.sim.n()) >> 20,
      self.sim.g(),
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
      }
      if ui.button("next world").clicked() {
        self.sim.reset(self.sim.seed().wrapping_add(1));
      }
    });
    ui.label(format!(
      "seed {}   step {}",
      self.sim.seed(),
      self.sim.step_count()
    ));
    ui.add(
      egui::Slider::new(&mut self.target_sps, 1.0..=4000.0)
        .logarithmic(true)
        .text("steps/s"),
    );
    ui.add(egui::Slider::new(&mut self.budget_ms, 2.0..=60.0).text("ms/frame"))
      .on_hover_text("simulation time per frame: more is faster but choppier");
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
      row("want to split", format!("{:.0}%", s.splitters * 100.0));
      row("writing", format!("{:.0}%", s.writers * 100.0));
      row("bonds each", format!("{:.2}", s.bonds));
      row("giving", format!("{:.0}%", s.givers * 100.0));
      row("biting", format!("{:.0}%", s.biters * 100.0));
      row("ms / step", format!("{:.2}", self.step_ms));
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
    if ui.button("reset view").clicked() {
      self.reset_view();
    }
    ui.separator();

    egui::CollapsingHeader::new("parameters")
      .default_open(true)
      .show(ui, |ui| {
        if ui.button("defaults").clicked() {
          self.sim.params = Params::default();
        }
        for (spec, value) in SPECS.iter().zip(&mut self.sim.params.0) {
          ui.add(
            egui::Slider::new(value, spec.min..=spec.max)
              .logarithmic(spec.log)
              .text(spec.name),
          )
          .on_hover_text(spec.help);
        }
      });
    ui.collapsing("help", |ui| ui.monospace(HELP));
  }
}

impl eframe::App for App {
  fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
    let spare = MIN_FRAME.saturating_sub(self.last_frame.elapsed());
    if !spare.is_zero() {
      thread::sleep(spare);
    }
    let now = Instant::now();
    let dt = (now - self.last_frame).as_secs_f32().min(0.1);
    self.last_frame = now;
    self.advance(dt);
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
  }
}

/// Opens the window and runs until it is closed.
pub fn run(args: Args) -> Result<()> {
  let n = args.n;
  let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
  setup.instance_descriptor.backends = wgpu::Backends::PRIMARY;
  setup.power_preference = wgpu::PowerPreference::HighPerformance;
  setup.device_descriptor =
    Arc::new(move |adapter| sim::device_descriptor(adapter, n));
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
