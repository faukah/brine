//! A socket through which another process talks to a running window: asks
//! it for frames, numbers and snapshots, moves its view and sets its
//! tunables.
//!
//! One line in, one answer out, then the connection closes. The window
//! answers between frames, on the thread that owns the simulation.

use std::{
  env,
  fs,
  io::{self, BufRead, BufReader, Read, Write},
  net::Shutdown,
  os::unix::net::{UnixListener, UnixStream},
  path::{Path, PathBuf},
  sync::mpsc,
  thread,
};

use misstep::{Result, ResultExt as _};

/// A line somebody sent, and where its answer goes.
pub struct Request {
  pub line:   String,
  pub answer: mpsc::Sender<String>,
}

/// Where a window listens unless told otherwise.
pub fn default_path() -> PathBuf {
  env::var_os("XDG_RUNTIME_DIR")
    .map_or_else(env::temp_dir, PathBuf::from)
    .join("brine.sock")
}

/// Starts listening on `path`, taking it over from whoever listened there
/// before. Every line that comes in is handed on as a [`Request`], and
/// `wake` is called so that the window gets to it.
pub fn listen(
  path: &Path,
  wake: impl Fn() + Send + 'static,
) -> Result<mpsc::Receiver<Request>> {
  // A socket left behind by a window that is gone would refuse the bind.
  if let Err(error) = fs::remove_file(path)
    && error.kind() != io::ErrorKind::NotFound
  {
    Err::<(), _>(error)
      .with_context(|| format!("clearing {}", path.display()))?;
  }
  let listener = UnixListener::bind(path)
    .with_context(|| format!("listening on {}", path.display()))?;
  let (requests, incoming) = mpsc::channel();
  thread::spawn(move || {
    for stream in listener.incoming().flatten() {
      serve(stream, &requests, &wake);
    }
  });
  Ok(incoming)
}

/// Passes on each line of one connection and writes back its answer, until
/// either end hangs up.
fn serve(
  stream: UnixStream,
  requests: &mpsc::Sender<Request>,
  wake: &impl Fn(),
) {
  let Ok(mut out) = stream.try_clone() else {
    return;
  };
  for line in BufReader::new(stream).lines().map_while(Result::ok) {
    let (answer, answered) = mpsc::channel();
    if requests.send(Request { line, answer }).is_err() {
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

/// Sends `line` to the window listening on `path` and returns its answer.
pub fn ask(path: &Path, line: &str) -> Result<String> {
  let mut stream = UnixStream::connect(path)
    .with_context(|| format!("no window listens on {}", path.display()))?;
  writeln!(stream, "{line}")?;
  stream.shutdown(Shutdown::Write)?;
  let mut answer = String::new();
  stream.read_to_string(&mut answer)?;
  Ok(answer.trim_end().to_owned())
}
