//! A socket through which another process talks to a running world: asks it
//! for frames, numbers and snapshots, moves its view and sets its tunables,
//! or watches it from then on.
//!
//! One line in, one answer out, as often as wanted. Whoever owns the
//! simulation answers on its own thread, between frames or steps. The line
//! [`wire::WATCH`] ends that: the connection then speaks as `wire` says.

use std::{
  env,
  fs::{self, File},
  io::{self, BufRead, BufReader, Read, Write},
  net::Shutdown,
  os::{
    fd::AsFd as _,
    unix::net::{UnixListener, UnixStream},
  },
  path::{Path, PathBuf},
  process::{Child, Command, Stdio},
  sync::{Arc, mpsc},
  thread,
};

use misstep::{OptionExt as _, Result, ResultExt as _, ensure};

use crate::{params::SPECS, sim::Sim, wire};

/// What somebody who connected wants.
pub enum Request {
  /// An answer to this line.
  Line {
    line:   String,
    answer: mpsc::Sender<String>,
  },
  /// To watch the world from now on, over this connection.
  Watch(UnixStream),
}

/// Where a world listens unless told otherwise.
pub fn default_path() -> PathBuf {
  env::var_os("XDG_RUNTIME_DIR")
    .map_or_else(env::temp_dir, PathBuf::from)
    .join("brine.sock")
}

/// Starts listening on `path`, taking it over from whoever listened there
/// before. What comes in is handed on as [`Request`]s, and `wake` is called
/// so that whoever answers gets to it.
pub fn listen(
  path: &Path,
  wake: impl Fn() + Send + Sync + 'static,
) -> Result<mpsc::Receiver<Request>> {
  // A socket left behind by a world that is gone would refuse the bind.
  if let Err(error) = fs::remove_file(path)
    && error.kind() != io::ErrorKind::NotFound
  {
    Err::<(), _>(error)
      .with_context(|| format!("clearing {}", path.display()))?;
  }
  let listener = UnixListener::bind(path)
    .with_context(|| format!("listening on {}", path.display()))?;
  let (requests, incoming) = mpsc::channel();
  let wake = Arc::new(wake);
  thread::spawn(move || {
    for stream in listener.incoming().flatten() {
      let requests = requests.clone();
      let wake = Arc::clone(&wake);
      thread::spawn(move || serve(stream, &requests, &*wake));
    }
  });
  Ok(incoming)
}

/// Passes on each line of one connection and writes back its answer, until
/// either end hangs up or the connection is handed on to be watched over.
fn serve(
  stream: UnixStream,
  requests: &mpsc::Sender<Request>,
  wake: &dyn Fn(),
) {
  let Ok(mut out) = stream.try_clone() else {
    return;
  };
  let mut input = BufReader::new(stream);
  loop {
    let mut line = String::new();
    if !input.read_line(&mut line).is_ok_and(|read| read > 0) {
      return;
    }
    let line = line.trim_end();
    if line == wire::WATCH {
      // A watcher says nothing more until it is greeted, so nothing of
      // its is left behind in the reader.
      drop(requests.send(Request::Watch(input.into_inner())));
      wake();
      return;
    }
    let (answer, answered) = mpsc::channel();
    let request = Request::Line {
      line: line.to_owned(),
      answer,
    };
    if requests.send(request).is_err() {
      return;
    }
    wake();
    let Ok(text) = answered.recv() else {
      return;
    };
    if writeln!(out, "{text}").is_err() {
      return;
    }
  }
}

/// Sends `line` to the world listening on `path` and returns its answer.
pub fn ask(path: &Path, line: &str) -> Result<String> {
  let mut stream = UnixStream::connect(path)
    .with_context(|| format!("nothing listens on {}", path.display()))?;
  writeln!(stream, "{line}")?;
  stream.shutdown(Shutdown::Write)?;
  let mut answer = String::new();
  stream.read_to_string(&mut answer)?;
  Ok(answer.trim_end().to_owned())
}

/// Does what a line asks of a simulation whoever owns it, and says what
/// came of it; `None` if the line asks for something else.
pub fn tune(sim: &mut Sim, words: &[&str]) -> Option<Result<String>> {
  Some(match words {
    ["get", names @ ..] => {
      let wanted = SPECS
        .iter()
        .zip(&sim.params.0)
        .filter(|(spec, _)| names.is_empty() || names.contains(&spec.name))
        .map(|(spec, value)| format!("{}={value}", spec.name));
      Ok(wanted.collect::<Vec<_>>().join("\n"))
    },
    ["set", pairs @ ..] if !pairs.is_empty() => {
      pairs
        .iter()
        .try_for_each(|pair| {
          let (name, value) = pair
            .split_once('=')
            .with_context(|| format!("set wants name=value, got {pair:?}"))?;
          ensure!(
            sim.params.set(name, value.parse()?),
            "unknown parameter {name:?}"
          );
          Ok(())
        })
        .map(|()| "ok".to_owned())
    },
    ["save", path] => {
      sim.save(Path::new(path)).map(|()| format!("saved {path}"))
    },
    ["load", path] => {
      sim.load(Path::new(path)).map(|()| format!("loaded {path}"))
    },
    _ => return None,
  })
}

/// A connection to a server: what it says, and where to say things to it.
pub struct Line {
  pub input:  Box<dyn Read + Send>,
  pub output: Box<dyn Write + Send>,
  /// The ssh that carries it, if one does: gone when this is.
  pub ssh:    Option<Carrier>,
}

/// A process that carries a connection, and is killed when dropped.
pub struct Carrier(Child);

impl Drop for Carrier {
  fn drop(&mut self) {
    // It may be gone already, and then there is nothing to do.
    drop(self.0.kill());
    drop(self.0.wait());
  }
}

/// Connects to the server at `target`: the path of its socket if that has a
/// slash in it, else a machine for ssh to reach, where `remote` is how brine
/// is called and `socket` where the server listens, if not at the usual
/// place.
pub fn reach(
  target: &str,
  remote: &str,
  socket: Option<&Path>,
) -> Result<Line> {
  if target.contains('/') {
    let stream = UnixStream::connect(target)
      .with_context(|| format!("nothing listens on {target}"))?;
    return Ok(Line {
      input:  Box::new(stream.try_clone()?),
      output: Box::new(stream),
      ssh:    None,
    });
  }
  let at = socket.map_or_else(String::new, |path| {
    format!(" --socket '{}'", path.display())
  });
  let mut ssh = Command::new("ssh")
    .args(["-T", target, &format!("{remote} --pipe{at}")])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .spawn()
    .context("starting ssh")?;
  let input = ssh.stdout.take().context("ssh has no output")?;
  let output = ssh.stdin.take().context("ssh has no input")?;
  Ok(Line {
    input:  Box::new(input),
    output: Box::new(output),
    ssh:    Some(Carrier(ssh)),
  })
}

/// Joins standard input and output to the socket at `path` until either
/// side closes: what [`reach`] runs on the far machine.
pub fn pipe(path: &Path) -> Result<()> {
  let mut stream = UnixStream::connect(path)
    .with_context(|| format!("nothing listens on {}", path.display()))?;
  let mut to = stream.try_clone()?;
  thread::spawn(move || {
    // Whichever way it ends, the server is told that nothing more comes.
    drop(io::copy(&mut io::stdin().lock(), &mut to));
    drop(to.shutdown(Shutdown::Both));
  });
  // Not through `io::stdout`, which holds a part back until a line ends.
  let mut out = File::from(io::stdout().as_fd().try_clone_to_owned()?);
  io::copy(&mut stream, &mut out)?;
  Ok(())
}
