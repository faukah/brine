//! What a server and a window watching it say to each other.
//!
//! The window sends [`Ask`]s, each a kind and six words. The server sends
//! messages of a length, a kind and that many bytes: a [`Hello`] first, then
//! frames and notes. Numbers go in the byte order of the machine, so both
//! ends have to be little-endian, and both have to be the same build of
//! brine: the parameters are told apart by their place in the list.
//!
//! A frame holds the particles inside the rectangle of cells its watcher
//! looks at, sorted by cell. Which cells hold any is a bit a cell, how many
//! each of those holds is a byte, and a particle is then four bytes: where
//! in its cell it is, in 256ths, and its colour in 16 bits. A million of
//! them on a 768 grid come to 4.6 MB.

use std::io::{self, Read, Write};

use bytemuck::{Pod, Zeroable};
use misstep::{OptionExt as _, Result, bail, ensure};

use crate::{
  params::Params,
  sim::{Packed, Shape, Stats},
};

/// Counts up whenever what is said here changes.
const VERSION: u32 = 1;
/// The line that turns a connection to the control socket into one of these.
pub const WATCH: &str = "watch";
/// A count this high has the real one in the four bytes after it.
const MANY: u8 = u8::MAX;
/// No message is longer than this; a longer one is not a message.
const LONGEST: u32 = 1 << 30;

const HELLO: u32 = 0;
const FRAME: u32 = 1;
const NOTE: u32 = 2;
/// What a frame holds besides particles.
const GROUND: u32 = 1;
const WALLS: u32 = 2;

/// A rectangle of cells, which may reach around the edge of the world.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct Rect {
  pub x: u32,
  pub y: u32,
  pub w: u32,
  pub h: u32,
}

impl Rect {
  /// The whole of a world `grid` cells wide.
  pub const fn all(grid: u32) -> Self {
    Self {
      x: 0,
      y: 0,
      w: grid,
      h: grid,
    }
  }

  /// The same, made to lie in a world `grid` cells wide.
  const fn fit(self, grid: u32) -> Self {
    Self {
      x: self.x % grid,
      y: self.y % grid,
      w: if self.w > grid { grid } else { self.w },
      h: if self.h > grid { grid } else { self.h },
    }
  }

  const fn cells(self) -> usize {
    self.w as usize * self.h as usize
  }

  /// Which of its cells the cell at `x`, `y` is, row by row, if any.
  const fn index(self, x: u32, y: u32, grid: u32) -> Option<usize> {
    let rx = wrap(x + grid - self.x, grid);
    let ry = wrap(y + grid - self.y, grid);
    if rx < self.w && ry < self.h {
      Some(ry as usize * self.w as usize + rx as usize)
    } else {
      None
    }
  }

  /// The cell of the world that its cell `index` is.
  const fn cell(self, index: usize, grid: u32) -> [u32; 2] {
    let rx = (index % self.w as usize) as u32;
    let ry = (index / self.w as usize) as u32;
    [wrap(self.x + rx, grid), wrap(self.y + ry, grid)]
  }
}

/// A coordinate less than twice `grid`, around the edge of the world. The
/// frames of a large world are a few million of these, and dividing is slow.
const fn wrap(at: u32, grid: u32) -> u32 {
  if at >= grid { at - grid } else { at }
}

/// What a watcher wants to see, and how.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Look {
  pub rect:   Rect,
  /// How strongly the field glows.
  pub gain:   f32,
  /// Whether particles are coloured by movement; 0 or 1.
  pub motion: u32,
}

impl Look {
  pub const fn fit(self, grid: u32) -> Self {
    Self {
      rect: self.rect.fit(grid),
      ..self
    }
  }
}

/// How the world stands.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Status {
  /// How many of this watcher's asks the server had acted on.
  pub seen:   u32,
  pub step:   u32,
  pub seed:   u32,
  /// 0 or 1.
  pub paused: u32,
  /// Counts up whenever the walls change.
  pub walls:  u32,
  /// Steps a second, as they are taken and as they are aimed for.
  pub sps:    f32,
  pub target: f32,
  pub stats:  Stats,
  pub params: Params,
}

/// What a server says first.
pub struct Hello {
  pub shape:    Shape,
  pub defaults: Params,
  pub status:   Status,
  /// The GPU the world is stepped on.
  pub adapter:  String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Greeting {
  version:  u32,
  shape:    Shape,
  defaults: Params,
  status:   Status,
}

/// What a frame starts with.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Head {
  status: Status,
  rect:   Rect,
  /// Particles in the frame.
  balls:  u32,
  /// Whether the ground and the walls follow them.
  parts:  u32,
  /// Bytes the counts of the cells take.
  counts: u32,
}

/// A frame as a window takes it in.
pub struct Shown {
  pub status: Status,
  pub rect:   Rect,
  /// The particles as `far.wgsl` reads them.
  pub recs:   Vec<[u32; 2]>,
  /// The glow of each cell of `rect`, row by row: red, green, blue.
  pub ground: Option<Vec<u8>>,
  /// The walls of the whole world, a bit a cell.
  pub walls:  Option<Vec<u8>>,
}

/// What a server says.
pub enum Tell {
  Hello(Hello),
  Frame(Shown),
  /// What came of something asked for, in words.
  Note(String),
}

/// What a window asks of the server.
#[derive(Clone, Copy)]
pub enum Ask {
  Look(Look),
  /// Sets the parameter at this place in the list.
  Set {
    slot:  u32,
    value: f32,
  },
  Pace {
    paused: bool,
    target: f32,
  },
  /// Starts a fresh world from this seed.
  Reset(u32),
  /// Paints a stroke of wall, or with `value` 0 of no wall.
  Stroke {
    from:  [f32; 2],
    to:    [f32; 2],
    r:     f32,
    value: u8,
  },
  /// Lays out the walls as the layout at this place in the list.
  Layout {
    index: u32,
    seed:  u32,
  },
  Clear,
  /// Saves the world where the server runs.
  Save,
}

impl Ask {
  pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
    let f = f32::to_bits;
    let words: [u32; 7] = match *self {
      Self::Look(look) => {
        let Rect { x, y, w, h } = look.rect;
        [0, x, y, w, h, f(look.gain), look.motion]
      },
      Self::Set { slot, value } => [1, slot, f(value), 0, 0, 0, 0],
      Self::Pace { paused, target } => {
        [2, u32::from(paused), f(target), 0, 0, 0, 0]
      },
      Self::Reset(seed) => [3, seed, 0, 0, 0, 0, 0],
      Self::Stroke { from, to, r, value } => {
        [
          4,
          f(from[0]),
          f(from[1]),
          f(to[0]),
          f(to[1]),
          f(r),
          value.into(),
        ]
      },
      Self::Layout { index, seed } => [5, index, seed, 0, 0, 0, 0],
      Self::Clear => [6, 0, 0, 0, 0, 0, 0],
      Self::Save => [7, 0, 0, 0, 0, 0, 0],
    };
    out.write_all(bytemuck::bytes_of(&words))?;
    out.flush()
  }

  pub fn read(input: &mut impl Read) -> Result<Self> {
    let mut words = [0_u32; 7];
    input.read_exact(bytemuck::bytes_of_mut(&mut words))?;
    let [kind, rest @ ..] = words;
    let real = |at: usize| f32::from_bits(rest[at]);
    Ok(match kind {
      0 => {
        Self::Look(Look {
          rect:   Rect {
            x: rest[0],
            y: rest[1],
            w: rest[2],
            h: rest[3],
          },
          gain:   real(4),
          motion: rest[5],
        })
      },
      1 => {
        Self::Set {
          slot:  rest[0],
          value: real(1),
        }
      },
      2 => {
        Self::Pace {
          paused: rest[0] != 0,
          target: real(1),
        }
      },
      3 => Self::Reset(rest[0]),
      4 => {
        Self::Stroke {
          from:  [real(0), real(1)],
          to:    [real(2), real(3)],
          r:     real(4),
          value: rest[5] as u8,
        }
      },
      5 => {
        Self::Layout {
          index: rest[0],
          seed:  rest[1],
        }
      },
      6 => Self::Clear,
      7 => Self::Save,
      _ => bail!("the window asks for something unknown: {kind}"),
    })
  }
}

/// A message of this kind that holds `parts`, ready to send.
fn message(kind: u32, parts: &[&[u8]]) -> Vec<u8> {
  let length: usize = parts.iter().map(|part| part.len()).sum();
  let mut out = Vec::with_capacity(8 + length);
  out.extend((length as u32).to_ne_bytes());
  out.extend(kind.to_ne_bytes());
  for part in parts {
    out.extend(*part);
  }
  out
}

/// The message a server starts with.
pub fn hello(hello: &Hello) -> Vec<u8> {
  let greeting = Greeting {
    version:  VERSION,
    shape:    hello.shape,
    defaults: hello.defaults,
    status:   hello.status,
  };
  message(HELLO, &[
    bytemuck::bytes_of(&greeting),
    hello.adapter.as_bytes(),
  ])
}

/// The message that tells a window something in words.
pub fn note(text: &str) -> Vec<u8> {
  message(NOTE, &[text.as_bytes()])
}

/// Walls, a byte a cell, as a bit a cell.
pub fn bits(walls: &[u8]) -> Vec<u8> {
  walls
    .chunks(8)
    .map(|cells| {
      (0..)
        .zip(cells)
        .fold(0, |byte, (bit, &cell)| byte | (u8::from(cell != 0) << bit))
    })
    .collect()
}

/// The reverse of [`bits`], into `walls`.
pub fn unbits(bits: &[u8], walls: &mut [u8]) {
  for (cells, &byte) in walls.chunks_mut(8).zip(bits) {
    for (bit, cell) in (0..).zip(cells) {
      *cell = if byte >> bit & 1 == 0 { 0 } else { 255 };
    }
  }
}

/// The cell a packed particle is in, if somebody is there.
const fn cell_of(rec: [u32; 2]) -> Option<[u32; 2]> {
  if rec[1] >> 31 == 0 {
    None
  } else {
    Some([(rec[0] & 0xF_FFFF) >> 8, (rec[1] & 0xF_FFFF) >> 8])
  }
}

/// The frame message for a watcher that looks at `rect` of a world `grid`
/// cells wide: the particles of `packed` in there, its ground if it has one
/// and `ground` asks for it, and `walls` as [`bits`] makes them.
pub fn frame(
  mut status: Status,
  rect: Rect,
  grid: u32,
  packed: &Packed,
  ground: bool,
  walls: Option<&[u8]>,
) -> Vec<u8> {
  status.step = packed.step;
  let place =
    |rec: [u32; 2]| cell_of(rec).and_then(|[x, y]| rect.index(x, y, grid));
  // How many each cell holds, then where the first of each goes.
  let mut counts = vec![0_u32; rect.cells()];
  let places: Vec<Option<usize>> =
    packed.recs.iter().map(|&rec| place(rec)).collect();
  for &index in places.iter().flatten() {
    counts[index] += 1;
  }
  let mut held = vec![0_u8; counts.len().div_ceil(8)];
  let mut tally = Vec::new();
  let mut balls = 0_u32;
  let mut next: Vec<u32> = Vec::with_capacity(counts.len());
  for (index, &count) in counts.iter().enumerate() {
    next.push(balls);
    balls += count;
    if count == 0 {
      continue;
    }
    held[index / 8] |= 1 << (index % 8);
    match u8::try_from(count) {
      Ok(few) if few < MANY => tally.push(few),
      _ => {
        tally.push(MANY);
        tally.extend(count.to_ne_bytes());
      },
    }
  }
  let mut recs = vec![[0_u8; 4]; balls as usize];
  for (&rec, &index) in packed.recs.iter().zip(&places) {
    if let Some(index) = index {
      let rgb = (rec[0] >> 20) | (((rec[1] >> 20) & 0xF) << 12);
      recs[next[index] as usize] =
        [rec[0] as u8, rec[1] as u8, rgb as u8, (rgb >> 8) as u8];
      next[index] += 1;
    }
  }
  let glow: Option<Vec<u8>> =
    packed.ground.as_ref().filter(|_| ground).map(|cells| {
      (0..rect.cells())
        .flat_map(|index| {
          let [x, y] = rect.cell(index, grid);
          let glow =
            cells[y as usize * grid as usize + x as usize].to_ne_bytes();
          [glow[0], glow[1], glow[2]]
        })
        .collect()
    });
  let head = Head {
    status,
    rect,
    balls,
    parts: if glow.is_some() { GROUND } else { 0 }
      | if walls.is_some() { WALLS } else { 0 },
    counts: tally.len() as u32,
  };
  message(FRAME, &[
    bytemuck::bytes_of(&head),
    &held,
    &tally,
    bytemuck::cast_slice(&recs),
    glow.as_deref().unwrap_or_default(),
    walls.unwrap_or_default(),
  ])
}

/// Bytes still to be read of a message.
struct Rest<'a>(&'a [u8]);

impl<'a> Rest<'a> {
  fn take(&mut self, length: usize) -> Result<&'a [u8]> {
    let (taken, rest) = self
      .0
      .split_at_checked(length)
      .context("the server's message ends too soon")?;
    self.0 = rest;
    Ok(taken)
  }

  fn pod<T: Pod>(&mut self) -> Result<T> {
    Ok(bytemuck::pod_read_unaligned(self.take(size_of::<T>())?))
  }
}

/// Reads the next message of a server whose world is `grid` cells wide;
/// before its [`Hello`] that is not known and does not matter.
pub fn read(input: &mut impl Read, grid: u32) -> Result<Tell> {
  let mut start = [0_u32; 2];
  input.read_exact(bytemuck::bytes_of_mut(&mut start))?;
  let [length, kind] = start;
  ensure!(length <= LONGEST, "what answers is not a brine server");
  let mut bytes = vec![0; length as usize];
  input.read_exact(&mut bytes)?;
  let mut rest = Rest(&bytes);
  match kind {
    HELLO => {
      let greeting: Greeting = rest.pod()?;
      ensure!(
        greeting.version == VERSION,
        "the server speaks version {} of this and the window version \
         {VERSION}: they have to be the same build",
        greeting.version
      );
      Ok(Tell::Hello(Hello {
        shape:    greeting.shape,
        defaults: greeting.defaults,
        status:   greeting.status,
        adapter:  String::from_utf8_lossy(rest.0).into_owned(),
      }))
    },
    NOTE => Ok(Tell::Note(String::from_utf8_lossy(rest.0).into_owned())),
    FRAME => shown(&mut rest, grid).map(Tell::Frame),
    _ => bail!("the server says something unknown: {kind}"),
  }
}

/// Takes a frame apart.
fn shown(rest: &mut Rest<'_>, grid: u32) -> Result<Shown> {
  let head: Head = rest.pod()?;
  let rect = head.rect;
  ensure!(
    grid > 0 && rect == rect.fit(grid) && rect.w > 0,
    "the frame shows cells the world does not have"
  );
  let held = rest.take(rect.cells().div_ceil(8))?;
  let mut tally = Rest(rest.take(head.counts as usize)?);
  let mut packed = Rest(rest.take(head.balls as usize * 4)?);
  let mut recs = Vec::with_capacity(head.balls as usize);
  for index in 0..rect.cells() {
    if held[index / 8] >> (index % 8) & 1 == 0 {
      continue;
    }
    let count = match tally.pod::<u8>()? {
      MANY => tally.pod::<u32>()?,
      few => few.into(),
    };
    let [x, y] = rect.cell(index, grid);
    for _ in 0..count {
      let [sx, sy, low, high]: [u8; 4] = packed.pod()?;
      let rgb = u32::from(low) | (u32::from(high) << 8);
      recs.push([
        (x << 8) | u32::from(sx) | ((rgb & 0xFFF) << 20),
        (y << 8) | u32::from(sy) | ((rgb >> 12) << 20) | (1 << 31),
      ]);
    }
  }
  let ground = if head.parts & GROUND == 0 {
    None
  } else {
    Some(rest.take(rect.cells() * 3)?.to_vec())
  };
  let walls = if head.parts & WALLS == 0 {
    None
  } else {
    let cells = grid as usize * grid as usize;
    Some(rest.take(cells.div_ceil(8))?.to_vec())
  };
  Ok(Shown {
    status: head.status,
    rect,
    recs,
    ground,
    walls,
  })
}
