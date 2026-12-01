//! Walls: a host-side bitmap the shaders read as a texture.
//!
//! A wall cell kills whatever stands in it, blocks movement, and is
//! impermeable to the field.

use crate::rng::Rng;

/// Preset wall arrangements.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Layout {
  None,
  Border,
  /// The world cut into this many sealed compartments per side.
  Grid(u32),
  /// A perfect maze with this many cells per side.
  Maze(u32),
}

impl Layout {
  pub const ALL: [Self; 7] = [
    Self::None,
    Self::Border,
    Self::Grid(2),
    Self::Grid(3),
    Self::Grid(4),
    Self::Maze(6),
    Self::Maze(12),
  ];

  pub fn label(self) -> String {
    match self {
      Self::None => "none".to_owned(),
      Self::Border => "border".to_owned(),
      Self::Grid(n) => format!("grid{n}"),
      Self::Maze(n) => format!("maze{n}"),
    }
  }

  /// Parses `none`, `border`, `gridN` or `mazeN`.
  pub fn parse(name: &str) -> Option<Self> {
    let count = |prefix: &str| {
      name
        .strip_prefix(prefix)
        .and_then(|n| n.parse::<u32>().ok())
        .filter(|n| (1..=64).contains(n))
    };
    match name {
      "none" => Some(Self::None),
      "border" => Some(Self::Border),
      _ => {
        count("grid")
          .map(Self::Grid)
          .or_else(|| count("maze").map(Self::Maze))
      },
    }
  }
}

pub struct Walls {
  g:     i64,
  data:  Vec<u8>,
  dirty: bool,
}

impl Walls {
  pub fn new(g: u32) -> Self {
    Self {
      g:     i64::from(g),
      data:  vec![0; (g as usize) * (g as usize)],
      dirty: true,
    }
  }

  /// The bitmap, if it changed since the last call.
  /// Whether the walls changed since they were last handed to the GPU.
  pub const fn dirty(&self) -> bool {
    self.dirty
  }

  pub fn take_dirty(&mut self) -> Option<&[u8]> {
    core::mem::take(&mut self.dirty).then_some(self.data.as_slice())
  }

  /// The bitmap, a byte a cell.
  pub fn bytes(&self) -> &[u8] {
    &self.data
  }

  /// The bitmap, to be overwritten.
  pub fn bytes_mut(&mut self) -> &mut [u8] {
    self.dirty = true;
    &mut self.data
  }

  pub fn clear(&mut self) {
    self.data.fill(0);
    self.dirty = true;
  }

  fn put(&mut self, x: i64, y: i64, value: u8) {
    let (x, y) = (x.rem_euclid(self.g), y.rem_euclid(self.g));
    if let Some(cell) = usize::try_from(y * self.g + x)
      .ok()
      .and_then(|i| self.data.get_mut(i))
    {
      *cell = value;
    }
  }

  fn rect(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, value: u8) {
    for y in y0..y1 {
      for x in x0..x1 {
        self.put(x, y, value);
      }
    }
    self.dirty = true;
  }

  /// Paints (or with `value` 0, erases) a round-capped line of radius `r`.
  pub fn stroke(&mut self, from: [f32; 2], to: [f32; 2], r: f32, value: u8) {
    let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
    let len2 = dx.mul_add(dx, dy * dy);
    let lo = |a: f32, b: f32| (a.min(b) - r).floor() as i64;
    let hi = |a: f32, b: f32| (a.max(b) + r).ceil() as i64;
    for y in lo(from[1], to[1])..=hi(from[1], to[1]) {
      for x in lo(from[0], to[0])..=hi(from[0], to[0]) {
        let (px, py) = (x as f32 - from[0], y as f32 - from[1]);
        let t = if len2 > 0.0 {
          (px.mul_add(dx, py * dy) / len2).clamp(0.0, 1.0)
        } else {
          0.0
        };
        let (ex, ey) = (f32::mul_add(t, -dx, px), f32::mul_add(t, -dy, py));
        if ex.mul_add(ex, ey * ey) <= r * r {
          self.put(x, y, value);
        }
      }
    }
    self.dirty = true;
  }

  /// Replaces all walls with a preset.
  pub fn layout(&mut self, layout: Layout, seed: u32) {
    self.clear();
    match layout {
      Layout::None => {},
      Layout::Border => self.grid(1),
      Layout::Grid(n) => self.grid(n),
      Layout::Maze(m) => self.maze(m, seed),
    }
  }

  fn thickness(&self) -> i64 {
    (self.g >> 8).max(3)
  }

  fn grid(&mut self, n: u32) {
    let (g, t) = (self.g, self.thickness());
    for i in 0..i64::from(n) {
      let c = (i as f64 * g as f64 / f64::from(n)).round() as i64;
      self.rect(c - t, 0, c + t, g, 255);
      self.rect(0, c - t, g, c + t, 255);
    }
  }

  /// Depth-first carve: closed grid first, then one gap per tree edge.
  fn maze(&mut self, m: u32, seed: u32) {
    self.grid(m);
    let t = self.thickness();
    let m = i64::from(m);
    let cs = self.g as f64 / m as f64;
    let gap = cs * 0.2;
    let at = |v: f64| v.round() as i64;
    let mut rng = Rng::new(seed.wrapping_add(m as u32));
    let mut seen = vec![false; (m * m) as usize];
    let mut stack = vec![(0_i64, 0_i64)];
    seen[0] = true;
    while let Some(&(x, y)) = stack.last() {
      let open: Vec<(i64, i64)> = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        .into_iter()
        .map(|(dx, dy)| (x + dx, y + dy))
        .filter(|&(nx, ny)| {
          nx >= 0
            && ny >= 0
            && nx < m
            && ny < m
            && !seen[(ny * m + nx) as usize]
        })
        .collect();
      if open.is_empty() {
        stack.pop();
        continue;
      }
      let (nx, ny) =
        open[((rng.next() * open.len() as f64) as usize).min(open.len() - 1)];
      seen[(ny * m + nx) as usize] = true;
      stack.push((nx, ny));
      if nx == x {
        let wy = at(y.max(ny) as f64 * cs);
        let mid = (x as f64 + 0.5) * cs;
        self.rect(at(mid - gap), wy - t, at(mid + gap), wy + t, 0);
      } else {
        let wx = at(x.max(nx) as f64 * cs);
        let mid = (y as f64 + 0.5) * cs;
        self.rect(wx - t, at(mid - gap), wx + t, at(mid + gap), 0);
      }
    }
  }
}
