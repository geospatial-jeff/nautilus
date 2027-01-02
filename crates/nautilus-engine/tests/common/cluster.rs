//! Other processes for a test: worker daemons on threads of the test process, and a web server that a test can hold
//! back.
//!
//! The daemons are whole ones, as `nautilus worker` starts them, with their own listeners on this machine. Only the
//! process is shared, so everything that a daemon reads by a path is the same file that the caller reads. A test in
//! which a run must last until the test has acted reads from the [`Server`].

use std::collections::BTreeMap;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use nautilus_core::Result;
use nautilus_engine::{Cluster, Daemon, Options, Security, serve};

/// Daemons on this machine, each on a thread. Dropping them stops them.
pub struct Daemons {
    running: Vec<Running>,
    security: Security,
}

struct Running {
    /// Where callers dial it.
    port: u16,
    stop: Arc<AtomicBool>,
    /// `None` once it was waited for.
    serving: Option<JoinHandle<Result<()>>>,
}

impl Daemons {
    /// This many daemons with two threads each and no secret.
    pub fn start(count: usize) -> Daemons {
        Daemons::with(&vec![Options { threads: Some(2), ..Options::default() }; count], Security::default())
    }

    /// One daemon per entry of `options`, in the order of a roster.
    pub fn with(options: &[Options], security: Security) -> Daemons {
        let start = |options: &Options| {
            let (tell, told) = channel();
            let stop = Arc::new(AtomicBool::new(false));
            let daemon = Daemon {
                listen: ("127.0.0.1".into(), 0),
                bind: "127.0.0.1".into(),
                data_port: 0,
                advertise: "127.0.0.1".into(),
                options: options.clone(),
                security: security.clone(),
                on_bound: Some(Box::new(move |port| {
                    let _ = tell.send(port);
                })),
            };
            let stopped = stop.clone();
            let serving = std::thread::spawn(move || serve(daemon, &mut || stopped.load(SeqCst)));
            // A daemon that cannot listen returns, and with it the sender of the port is dropped.
            let Ok(port) = told.recv() else { panic!("a daemon did not start: {:?}", serving.join()) };
            Running { port, stop, serving: Some(serving) }
        };
        Daemons { running: options.iter().map(start).collect(), security }
    }

    /// Where a caller dials the daemons.
    pub fn roster(&self) -> Vec<(String, u16)> {
        self.running.iter().map(|daemon| ("127.0.0.1".to_string(), daemon.port)).collect()
    }

    /// All daemons as the other processes of a run, with nothing recorded of them yet.
    pub fn cluster(&self) -> Cluster {
        Cluster { daemons: self.roster(), security: self.security.clone(), figures: Arc::default() }
    }

    /// Tells a daemon to stop and returns at once.
    pub fn stop_later(&self, worker: usize) {
        self.running[worker].stop.store(true, SeqCst);
    }

    /// Stops a daemon and returns what `serve` returned. A daemon that was stopped before returns nothing.
    pub fn stop(&mut self, worker: usize) -> Option<Result<()>> {
        self.stop_later(worker);
        self.running[worker].serving.take().map(|serving| serving.join().expect("a daemon panicked"))
    }
}

impl Drop for Daemons {
    fn drop(&mut self) {
        (0..self.running.len()).for_each(|worker| self.stop_later(worker));
        for daemon in &mut self.running {
            // A test that has failed already must not fail again here.
            let _ = daemon.serving.take().map(JoinHandle::join);
        }
    }
}

/// A web server on this machine for files in memory, which answers requests for ranges as an object store does.
///
/// A request that begins at the first byte of a file is a *header request*: a planner asks for the header of a file, and
/// for nothing else of it. Every other request reads cells. The server tells the two apart so that a test can let every
/// process plan and still decide when the run reads ([`Server::hold`]), and can count both. The version of a file, its
/// `ETag`, is made of its bytes.
pub struct Server {
    port: u16,
    served: Arc<Served>,
}

#[derive(Default)]
struct Served {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
    header_requests: AtomicU64,
    cell_requests: AtomicU64,
    /// How long a request for a file that is there waits.
    delay: Mutex<Duration>,
    /// Whether requests that read cells wait.
    is_held: Mutex<bool>,
    released: Condvar,
    /// How many wait now.
    waiting: AtomicU64,
}

impl Server {
    pub fn start() -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let served = Arc::new(Served::default());
        let answering = served.clone();
        std::thread::spawn(move || {
            for connection in listener.incoming().flatten() {
                let served = answering.clone();
                // A client that has gone away is no fault.
                std::thread::spawn(move || drop(answer(connection, &served)));
            }
        });
        Server { port, served }
    }

    /// Serves a file, in place of the one of that name, and returns its address.
    pub fn put(&self, name: &str, bytes: Vec<u8>) -> String {
        self.served.files.lock().unwrap().insert(name.to_string(), bytes);
        format!("http://127.0.0.1:{}/{name}", self.port)
    }

    /// From now on the server says that there is no such file.
    pub fn remove(&self, name: &str) {
        self.served.files.lock().unwrap().remove(name).unwrap();
    }

    /// From now on the server says at once that a file is missing, and takes this long to answer for one that is there.
    pub fn delay(&self, delay: Duration) {
        *self.served.delay.lock().unwrap() = delay;
    }

    /// How many requests for headers and for cells have come since the last time.
    pub fn take_requests(&self) -> [u64; 2] {
        [&self.served.header_requests, &self.served.cell_requests].map(|count| count.swap(0, SeqCst))
    }

    /// From now on, requests that read cells are answered only after [`Server::release`].
    pub fn hold(&self) {
        *self.served.is_held.lock().unwrap() = true;
    }

    /// Answers the requests that were held, and holds none any more.
    pub fn release(&self) {
        *self.served.is_held.lock().unwrap() = false;
        self.served.released.notify_all();
    }

    /// How many requests are held now.
    pub fn held(&self) -> u64 {
        self.served.waiting.load(SeqCst)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // So that the threads of held requests end.
        self.release();
    }
}

/// Answers the requests of one connection until the client closes it.
fn answer(mut connection: TcpStream, served: &Served) -> std::io::Result<()> {
    let mut lines = BufReader::new(connection.try_clone()?).lines();
    loop {
        let head = lines.by_ref().map_while(|line| line.ok()).take_while(|line| !line.is_empty());
        let head: Vec<String> = head.collect();
        let Some(first) = head.first() else { return Ok(()) };
        let name = first.split(' ').nth(1).unwrap_or_default().trim_start_matches('/').to_string();
        let range = head.iter().find_map(|line| {
            let line = line.to_lowercase();
            let (from, to) = line.strip_prefix("range: bytes=")?.split_once('-')?;
            Some((from.parse::<usize>().ok()?, to.parse::<usize>().ok()? + 1))
        });
        let is_header = range.is_none_or(|(from, _)| from == 0);
        if !is_header {
            served.waiting.fetch_add(1, SeqCst);
            drop(served.released.wait_while(served.is_held.lock().unwrap(), |is_held| *is_held).unwrap());
            served.waiting.fetch_sub(1, SeqCst);
        }
        let count = if is_header { &served.header_requests } else { &served.cell_requests };
        count.fetch_add(1, SeqCst);
        let bytes = served.files.lock().unwrap().get(&name).cloned();
        if bytes.is_some() {
            let delay = *served.delay.lock().unwrap();
            std::thread::sleep(delay);
        }
        let (status, range) = match (&bytes, range) {
            (None, _) => (404, 0..0),
            (Some(bytes), Some((from, _))) if from >= bytes.len() => (416, 0..0),
            (Some(bytes), Some((from, to))) => (206, from..to.min(bytes.len())),
            (Some(bytes), None) => (200, 0..bytes.len()),
        };
        let Some(bytes) = bytes.filter(|_| status < 300) else {
            write!(connection, "HTTP/1.1 {status} No\r\nContent-Length: 0\r\n\r\n")?;
            continue;
        };
        // Only a part says where it lies in the whole. It has a byte, because it begins before the end.
        let place = match status {
            206 => format!("Content-Range: bytes {}-{}/{}\r\n", range.start, range.end - 1, bytes.len()),
            _ => String::new(),
        };
        let version = BuildHasherDefault::<DefaultHasher>::default().hash_one(&bytes);
        let head = format!("Content-Length: {}\r\nETag: \"{version:x}\"\r\n{place}", range.len());
        write!(connection, "HTTP/1.1 {status} OK\r\n{head}\r\n")?;
        connection.write_all(&bytes[range])?;
    }
}
