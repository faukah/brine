//! Run without a window, for windows elsewhere: step the world for as long
//! as the process lives, answer the control socket, and send whoever
//! watches what they need to draw the world themselves.
//!
//! A watcher gets a frame when the one before has left for it, or on a quick
//! line is leaving, and the world or its view of it has changed since. So a
//! slow line gets fewer frames and holds nothing up.

use std::{
  collections::VecDeque,
  io::{BufReader, Write as _},
  mem,
  net::Shutdown,
  os::unix::net::UnixStream,
  path::{self, Path},
  sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, Ordering},
    mpsc,
  },
  thread,
  time::{Duration, Instant},
};

use eframe::wgpu;
use misstep::{Result, bail};

use crate::{
  Args,
  control::{self, Request},
  headless::{self, Gpu},
  shot,
  sim::{Packed, Sim},
  walls::Layout,
  wire::{self, Ask, Hello, Look, Rect, Status},
};

const COMMANDS: &str = "\
stats                    numbers of the last few steps
shot <path> [size] [<x> <y> <zoom>]
                         write a square frame: the whole world, or a place
get [name...]            values of tunables
set <name>=<value>...    change tunables
save <path>              save the world to a snapshot
load <path>              replace the world with a snapshot of the same size
pause | resume           stop stepping, or go on";

/// Seconds of steps to have queued on the GPU: enough that it never idles,
/// little enough that what is asked of the world takes hold at once and a
/// frame that is packed behind them is not long in coming.
const AHEAD: f32 = 0.02;
/// Never pack the world up more often than this.
const FRAME: Duration = Duration::from_millis(33);
/// The ground changes slowly: a watcher gets it with every so many frames.
const GROUND_EVERY: u32 = 8;
/// A line on which a frame leaves in fewer milliseconds than this is quick:
/// the next frame is packed while one still leaves.
const QUICK: u32 = 50;

/// How the thread that writes to a watcher is getting on.
#[derive(Default)]
struct Outbox {
  /// Frames handed to it that it has not begun on.
  waiting: AtomicU32,
  /// Whether one is leaving.
  leaving: AtomicBool,
  /// Milliseconds the last one took to leave.
  took:    AtomicU32,
}

impl Outbox {
  /// Whether another frame may be packed for it: none waits, and if one is
  /// leaving, the next will not grow old waiting for it.
  fn ready(&self) -> bool {
    self.waiting.load(Ordering::Acquire) == 0
      && (!self.leaving.load(Ordering::Acquire)
        || self.took.load(Ordering::Acquire) < QUICK)
  }
}

/// Something to send to a watcher.
enum Job {
  /// A message as it is.
  Ready(Vec<u8>),
  /// A frame still to be put together.
  Frame(Box<Frame>),
}

/// What goes into a frame for one watcher.
struct Frame {
  packed: Arc<Packed>,
  status: Status,
  rect:   Rect,
  grid:   u32,
  ground: bool,
  walls:  Option<Arc<[u8]>>,
}

/// A window somewhere that draws this world.
struct Watcher {
  asks:    mpsc::Receiver<Ask>,
  jobs:    mpsc::Sender<Job>,
  outbox:  Arc<Outbox>,
  /// How many of its asks have been acted on.
  seen:    u32,
  look:    Look,
  /// Whether the packing under way is for it too.
  waiting: bool,
  /// Whether its view of the world changed since its last frame.
  stale:   bool,
  /// The step and the world its last frame showed.
  shown:   Option<(u32, u32)>,
  /// The walls it has, as the server counts them.
  walls:   Option<u32>,
  /// Frames it got since one with the ground.
  bare:    u32,
  gone:    bool,
}

impl Watcher {
  /// Greets whoever is at the other end of `stream` and starts the two
  /// threads that read its asks and write its frames.
  fn new(stream: UnixStream, hello: &Hello) -> Result<Self> {
    let grid = hello.shape.grid;
    let (asked, asks) = mpsc::channel();
    let (jobs, todo) = mpsc::channel();
    let outbox = Arc::new(Outbox::default());
    let input = stream.try_clone()?;
    thread::spawn(move || {
      let mut input = BufReader::new(input);
      while let Ok(ask) = Ask::read(&mut input) {
        if asked.send(ask).is_err() {
          break;
        }
      }
    });
    let leaves = Arc::clone(&outbox);
    thread::spawn(move || {
      let mut out = stream;
      for job in todo {
        let bytes = match job {
          Job::Ready(bytes) => bytes,
          Job::Frame(frame) => {
            leaves.leaving.store(true, Ordering::Release);
            leaves.waiting.fetch_sub(1, Ordering::AcqRel);
            let Frame {
              packed,
              status,
              rect,
              grid,
              ground,
              walls,
            } = *frame;
            wire::frame(status, rect, grid, &packed, ground, walls.as_deref())
          },
        };
        let began = Instant::now();
        if out.write_all(&bytes).is_err() {
          break;
        }
        if leaves.leaving.swap(false, Ordering::AcqRel) {
          let took = began.elapsed().as_millis() as u32;
          leaves.took.store(took, Ordering::Release);
        }
      }
      // Hanging up ends the thread that reads, and with it the watcher.
      drop(out.shutdown(Shutdown::Both));
    });
    let watcher = Self {
      asks,
      jobs,
      outbox,
      seen: 0,
      look: Look {
        rect:   Rect::all(grid),
        gain:   0.0,
        motion: 0,
      },
      waiting: false,
      stale: true,
      shown: None,
      walls: None,
      bare: GROUND_EVERY,
      gone: false,
    };
    watcher.send(Job::Ready(wire::hello(hello)));
    Ok(watcher)
  }

  fn send(&self, job: Job) {
    // If its threads are gone, so is it soon.
    drop(self.jobs.send(job));
  }
}

/// The world and everybody who has to do with it.
struct Host {
  device:   wgpu::Device,
  queue:    wgpu::Queue,
  sim:      Sim,
  adapter:  String,
  incoming: mpsc::Receiver<Request>,
  watchers: Vec<Watcher>,

  paused:    bool,
  /// Steps a second to aim for, and as they were last counted.
  target:    f32,
  sps:       f32,
  /// Fractional steps owed.
  owed:      f32,
  last:      Instant,
  /// Steps the GPU has yet to finish, oldest first.
  queued:    VecDeque<wgpu::SubmissionIndex>,
  /// Since when steps are being counted, and how many finished since.
  lap:       (Instant, u32),
  /// Steps since the counters were last asked for.
  uncounted: u32,

  /// Counts the worlds there have been: up with every restart and load.
  world:   u32,
  /// Counts up whenever the walls change, and the walls as bits for a count.
  walls:   u32,
  bits:    Option<(u32, Arc<[u8]>)>,
  /// When the world was last packed up, and which world that was.
  packed:  (Instant, u32),
  /// What to wait for to have the packing under way, and how many steps the
  /// GPU has to finish before it gets to it.
  packing: Option<(wgpu::SubmissionIndex, usize)>,
}

impl Host {
  fn status(&self, seen: u32) -> Status {
    Status {
      seen,
      step: self.sim.step_count(),
      seed: self.sim.seed(),
      paused: u32::from(self.paused),
      walls: self.walls,
      sps: self.sps,
      target: self.target,
      stats: self.sim.stats(),
      params: self.sim.params,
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
          "step {}  {}  {:.0} steps/s{}  {} watching",
          self.sim.step_count(),
          self.sim.stats().line(),
          self.sps,
          if self.paused { "  paused" } else { "" },
          self.watchers.len(),
        ))
      },
      ["shot", path, place @ ..] => {
        let (device, sim) = (&self.device, &mut self.sim);
        shot::command(device, &self.queue, sim, Path::new(path), place)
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
          // Whatever comes of it, the world and its walls may be others now.
          self.world += 1;
          self.walls += 1;
        }
        control::tune(&mut self.sim, &words)
          .unwrap_or_else(|| bail!("unknown command {line:?}; help lists them"))
      },
    }
  }

  /// Does what a watcher asks.
  fn act(&mut self, ask: Ask, watcher: &mut Watcher) {
    match ask {
      Ask::Look(look) => {
        watcher.look = look.fit(self.sim.g());
        watcher.stale = true;
        watcher.bare = GROUND_EVERY;
      },
      Ask::Set { slot, value } => {
        if let Some(param) = self.sim.params.0.get_mut(slot as usize) {
          *param = value;
        }
      },
      Ask::Pace { paused, target } => {
        self.paused = paused;
        self.target = target.clamp(1.0, 4000.0);
      },
      Ask::Reset(seed) => {
        self.sim.reset(seed);
        self.world += 1;
      },
      Ask::Stroke { from, to, r, value } => {
        self.sim.walls.stroke(from, to, r, value);
        self.walls += 1;
      },
      Ask::Layout { index, seed } => {
        let layout = Layout::ALL[index as usize % Layout::ALL.len()];
        self.sim.walls.layout(layout, seed);
        self.walls += 1;
      },
      Ask::Clear => {
        self.sim.walls.clear();
        self.walls += 1;
      },
      Ask::Save => {
        let name =
          format!("brine-{}-{}.snap", self.sim.seed(), self.sim.step_count());
        let path = path::absolute(&name).unwrap_or_else(|_| name.into());
        let text = match self.sim.save(&path) {
          Ok(()) => format!("saved on the server as {}", path.display()),
          Err(report) => format!("{report:#}"),
        };
        watcher.send(Job::Ready(wire::note(&text)));
      },
    }
  }

  /// Takes in what came over the socket and from the watchers.
  fn hear(&mut self) {
    let requests: Vec<Request> = self.incoming.try_iter().collect();
    for request in requests {
      match request {
        Request::Line { line, answer } => {
          let text = self
            .obey(&line)
            .unwrap_or_else(|report| format!("error: {report:#}"));
          // Whoever asked may have hung up since.
          drop(answer.send(text));
        },
        Request::Watch(stream) => {
          let hello = Hello {
            shape:    self.sim.shape(),
            defaults: self.sim.defaults,
            status:   self.status(0),
            adapter:  self.adapter.clone(),
          };
          match Watcher::new(stream, &hello) {
            Ok(watcher) => self.watchers.push(watcher),
            Err(report) => eprintln!("{report:#}"),
          }
        },
      }
    }
    let mut watchers = mem::take(&mut self.watchers);
    for watcher in &mut watchers {
      loop {
        match watcher.asks.try_recv() {
          Ok(ask) => {
            self.act(ask, watcher);
            watcher.seen += 1;
          },
          Err(mpsc::TryRecvError::Empty) => break,
          Err(mpsc::TryRecvError::Disconnected) => {
            watcher.gone = true;
            break;
          },
        }
      }
    }
    watchers.retain(|watcher| !watcher.gone);
    self.watchers = watchers;
  }

  /// Steps to have queued on the GPU at most.
  fn ahead(&self) -> usize {
    ((AHEAD * self.sps).ceil() as usize).clamp(2, 16)
  }

  /// Queues the steps that are due. Returns whether there were any.
  fn step(&mut self) -> Result<bool> {
    let now = Instant::now();
    let dt = (now - self.last).as_secs_f32();
    self.last = now;
    let mut stepped = false;
    if self.paused {
      self.owed = 0.0;
    } else {
      self.owed = self
        .target
        .mul_add(dt.min(0.1), self.owed)
        .min(self.ahead() as f32);
      while self.owed >= 1.0 && self.queued.len() < self.ahead() {
        self.queued.push_back(self.sim.step());
        self.owed -= 1.0;
        self.uncounted += 1;
        stepped = true;
      }
    }
    // The counters are u32 sums over particles and steps: drain them often.
    if self.uncounted >= 16 {
      self.uncounted = 0;
      self.sim.request_stats();
    }
    self.sim.poll_stats()?;
    Ok(stepped)
  }

  /// The walls as a bit a cell, as they are now.
  fn bits(&mut self) -> Arc<[u8]> {
    match &self.bits {
      Some((walls, bits)) if *walls == self.walls => Arc::clone(bits),
      _ => {
        let bits: Arc<[u8]> = wire::bits(self.sim.walls.bytes()).into();
        self.bits = Some((self.walls, Arc::clone(&bits)));
        bits
      },
    }
  }

  /// Hands a packed world to the watchers it was packed for, and has the
  /// next one packed if somebody is ready for it.
  fn show(&mut self) -> Result<()> {
    if let Some(packed) = self.sim.packed()? {
      self.packing = None;
      let packed = Arc::new(packed);
      let world = self.packed.1;
      let mut watchers = mem::take(&mut self.watchers);
      for watcher in watchers.iter_mut().filter(|w| w.waiting) {
        watcher.waiting = false;
        watcher.shown = Some((packed.step, world));
        let ground = packed.ground.is_some() && watcher.look.gain > 0.0;
        watcher.bare = if ground { 0 } else { watcher.bare + 1 };
        let walls = (watcher.walls != Some(self.walls)).then(|| self.bits());
        watcher.walls = Some(self.walls);
        watcher.outbox.waiting.fetch_add(1, Ordering::AcqRel);
        watcher.send(Job::Frame(Box::new(Frame {
          packed: Arc::clone(&packed),
          status: self.status(watcher.seen),
          rect: watcher.look.rect,
          grid: self.sim.g(),
          ground,
          walls,
        })));
      }
      self.watchers = watchers;
    }
    if self.sim.packing() || self.packed.0.elapsed() < FRAME {
      return Ok(());
    }
    let now = Some((self.sim.step_count(), self.world));
    let mut look = None;
    let mut ground = false;
    for watcher in &mut self.watchers {
      let behind = watcher.stale
        || watcher.shown != now
        || watcher.walls != Some(self.walls);
      if behind && watcher.outbox.ready() {
        watcher.waiting = true;
        watcher.stale = false;
        ground |= watcher.look.gain > 0.0 && watcher.bare >= GROUND_EVERY;
        look.get_or_insert(watcher.look);
      }
    }
    // Watchers that ask for different looks all get that of the first.
    if let Some(look) = look {
      let index = self.sim.pack(look.gain, look.motion != 0, ground);
      self.packing = index.map(|index| (index, self.queued.len()));
      self.packed = (Instant::now(), self.world);
    }
    Ok(())
  }

  /// Takes note that the GPU has finished the oldest step it had.
  fn finish(&mut self) {
    self.queued.pop_front();
    self.lap.1 += 1;
    if let Some((_, before)) = &mut self.packing {
      *before = before.saturating_sub(1);
    }
  }

  /// One round: listen, show, step, and wait for the GPU or for time to
  /// pass.
  fn turn(&mut self) -> Result<()> {
    self.hear();
    let pending = self.sim.pending()? as usize;
    while self.queued.len() > pending {
      self.finish();
    }
    // Shown before more steps are queued, so that the packing waits behind
    // as few as can be.
    self.show()?;
    let stepped = self.step()?;
    if let Some((packing, 0)) = &self.packing {
      // The packing is what the GPU gets done next: a frame waits for it.
      self.sim.wait(packing.clone())?;
    } else if self.queued.len() >= self.ahead() {
      if let Some(oldest) = self.queued.front() {
        self.sim.wait(oldest.clone())?;
        self.finish();
      }
    } else if !stepped {
      thread::sleep(Duration::from_millis(1));
    }
    let lap = self.lap.0.elapsed();
    if lap >= Duration::from_millis(500) {
      self.sps = self.lap.1 as f32 / lap.as_secs_f32();
      self.lap = (Instant::now(), 0);
    }
    Ok(())
  }
}

/// Steps the world asked for until the process is killed.
pub fn run(args: &Args) -> Result<()> {
  let Gpu {
    device,
    queue,
    name,
    sim,
  } = headless::open(args)?;
  let socket = args.socket();
  let incoming = control::listen(&socket, || {})?;
  println!("serving on {}", socket.display());
  let now = Instant::now();
  let mut host = Host {
    device,
    queue,
    sim,
    adapter: name,
    incoming,
    watchers: Vec::new(),
    paused: false,
    target: 1000.0,
    sps: 0.0,
    owed: 0.0,
    last: now,
    queued: VecDeque::new(),
    lap: (now, 0),
    uncounted: 0,
    world: 0,
    walls: 0,
    bits: None,
    packed: (now, 0),
    packing: None,
  };
  loop {
    host.turn()?;
  }
}
