//! The caches of several processes over one server: what is requested of it, and by whom.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::ops::Range;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use bytes::Bytes;
use nautilus_cache::{Cache, Kept, Peers, SERVED_BYTES};
use nautilus_core::{Error, ErrorKind, Fetch, ReadRange, Result};
use nautilus_store::Store;

const CELL: u64 = 1 << 20;

/// Ranges with the names of their objects.
type Ranges = Vec<(String, Range<u64>)>;

/// Answers every range of every object with bytes that say where they are from.
struct Server {
    address: String,
    /// What was asked for.
    asked: Arc<Mutex<Ranges>>,
    version: Arc<Mutex<String>>,
}

/// The bytes of a range of an object that never ends.
fn bytes(name: &str, range: Range<u64>) -> Vec<u8> {
    let seed = name.bytes().fold(7u64, |seed, byte| seed * 31 + byte as u64);
    range.map(|at| (at / 1000 + seed) as u8).collect()
}

impl Server {
    fn start(delay: Duration) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let (asked, version) = (Arc::new(Mutex::new(vec![])), Arc::new(Mutex::new("1".to_string())));
        let (log, tag) = (asked.clone(), version.clone());
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let (log, tag) = (log.clone(), tag.clone());
                std::thread::spawn(move || answer(connection.unwrap(), &log, &tag, delay));
            }
        });
        Server { address, asked, version }
    }

    fn part(&self, name: &str, range: Range<u64>) -> ReadRange {
        ReadRange::part(format!("{}/{name}", self.address).into(), range)
    }

    /// What was asked for since the last call, in the order of names and places.
    fn asked(&self) -> Ranges {
        let mut asked = std::mem::take(&mut *self.asked.lock().unwrap());
        asked.sort_by_key(|(name, range)| (name.clone(), range.start));
        asked
    }
}

fn answer(mut to: TcpStream, log: &Mutex<Ranges>, tag: &Mutex<String>, delay: Duration) {
    let mut lines = BufReader::new(to.try_clone().unwrap()).lines();
    loop {
        let head: Vec<String> =
            lines.by_ref().map_while(|line| line.ok()).take_while(|line| !line.is_empty()).collect();
        let Some(first) = head.first() else { return };
        let name = first.split(' ').nth(1).unwrap().trim_start_matches('/').to_string();
        let range = head.iter().find_map(|line| line.to_lowercase().strip_prefix("range: bytes=").map(String::from));
        let range = range.unwrap();
        let (from, end) = range.split_once('-').unwrap();
        let range = from.parse().unwrap()..end.parse::<u64>().unwrap() + 1;
        std::thread::sleep(delay);
        log.lock().unwrap().push((name.clone(), range.clone()));
        if name.starts_with("no") {
            write!(to, "HTTP/1.1 403 No\r\nContent-Length: 0\r\n\r\n").unwrap();
            continue;
        }
        let (body, tag) = (bytes(&name, range.clone()), tag.lock().unwrap().clone());
        let place = format!("Content-Range: bytes {}-{}/{}", range.start, range.end - 1, u32::MAX);
        write!(to, "HTTP/1.1 206 OK\r\nContent-Length: {}\r\nETag: \"{tag}\"\r\n{place}\r\n\r\n", body.len()).unwrap();
        let _ = to.write_all(&body);
    }
}

type Posted = (usize, String, Bytes, Box<dyn Send>);

/// The way out of one process: the lines to all.
struct Lines {
    from: usize,
    to: Vec<Sender<Posted>>,
}

impl Peers for Lines {
    fn post(&self, process: usize, text: String, bytes: Bytes, held: Box<dyn Send>) -> Result<()> {
        self.to[process].send((self.from, text, bytes, held)).map_err(|_| Error::lost("gone"))
    }
}

/// The processes of a run, in one.
struct Run {
    caches: Vec<Cache>,
    /// By which the readers are told to end.
    to: Vec<Sender<Posted>>,
    readers: Vec<JoinHandle<()>>,
}

impl Drop for Run {
    fn drop(&mut self) {
        self.to.iter().for_each(|line| line.send((0, "end".into(), Bytes::new(), Box::new(()))).unwrap());
        self.readers.drain(..).for_each(|reader| reader.join().unwrap());
    }
}

impl Run {
    /// The processes keep what they read in `kept`. Those in `deaf` never answer.
    fn start(kept: &[Arc<Kept>], deaf: &[usize]) -> Run {
        let (to, lines): (Vec<_>, Vec<Receiver<Posted>>) = kept.iter().map(|_| channel()).unzip();
        let cache = |(from, from_kept): (usize, &Arc<Kept>)| {
            let peers = Lines { from, to: to.clone() };
            Cache::shared(Store::new(8), from_kept.clone(), from, kept.len(), Box::new(peers))
        };
        let caches: Vec<_> = kept.iter().enumerate().map(cache).collect();
        let read = |(process, line): (usize, Receiver<Posted>)| {
            let (cache, is_deaf) = (caches[process].clone(), deaf.contains(&process));
            std::thread::spawn(move || {
                for (from, text, bytes, held) in line {
                    drop(held);
                    if text == "end" {
                        return;
                    }
                    if !is_deaf {
                        cache.heard(from, &text, bytes).unwrap();
                    }
                }
            })
        };
        let readers = lines.into_iter().enumerate().map(read).collect();
        Run { caches, to, readers }
    }
}

fn kept(processes: usize, capacity: u64) -> Vec<Arc<Kept>> {
    (0..processes).map(|_| Arc::new(Kept::new(capacity))).collect()
}

/// Forty places in ten objects, far enough apart for a request each.
fn places(server: &Server) -> Vec<ReadRange> {
    let names = (0..10).map(|name| format!("{name}.tif"));
    names
        .flat_map(|name| (0..4).map(move |at| (name.clone(), at * 16 * CELL)))
        .map(|(name, at)| server.part(&name, at..at + 1000))
        .collect()
}

/// Gets chunks as a run does, each as a block of its own.
fn chunks(cache: &Cache, reads: &[ReadRange]) -> Vec<Bytes> {
    let (send, blocks) = channel();
    cache.start(reads, reads.len(), move |block| send.send(block.unwrap()).unwrap());
    let mut found: Vec<_> = blocks.iter().take(reads.len()).collect();
    found.sort_by_key(|(block, _)| *block);
    found.into_iter().flat_map(|(_, bytes)| bytes).collect()
}

fn is_right(reads: &[ReadRange], found: &[Bytes]) -> bool {
    reads.iter().zip(found).all(|(read, found)| {
        let name = read.object.rsplit('/').next().unwrap();
        found[..] == bytes(name, read.range.clone().unwrap())
    })
}

#[test]
fn what_all_ask_for_at_once_is_loaded_once() {
    let server = Server::start(Duration::from_millis(20));
    let run = Run::start(&kept(4, 1 << 30), &[]);
    let reads = places(&server);
    std::thread::scope(|threads| {
        for cache in run.caches.iter().chain(&run.caches) {
            let reads = &reads;
            threads.spawn(move || assert!(is_right(reads, &cache.read(reads).unwrap())));
        }
    });
    assert_eq!(server.asked().len(), reads.len());
}

/// The bytes of the first run have no version when they are asked for, those of the second do.
#[test]
fn a_later_run_finds_what_an_earlier_one_has_kept() {
    let server = Server::start(Duration::ZERO);
    let kept = kept(3, 1 << 30);
    let header = [server.part("1.tif", 0..100)];
    let tiles: Vec<_> = (1..20).map(|at| server.part("1.tif", at * 16 * CELL..at * 16 * CELL + 5000)).collect();
    for round in 0..3 {
        let run = Run::start(&kept, &[]);
        let cache = &run.caches[2];
        cache.read(&header).unwrap();
        // One that is told the version before it has read anything finds the header too.
        run.caches[0].learn(cache.versions());
        run.caches[0].read(&header).unwrap();
        assert!(is_right(&tiles, &chunks(cache, &tiles)));
        let asked = server.asked().len();
        assert_eq!(asked, if round == 0 { 20 } else { 1 }, "round {round}");
    }
    // Another version of the object is another object.
    *server.version.lock().unwrap() = "2".into();
    let run = Run::start(&kept, &[]);
    run.caches[2].read(&header).unwrap();
    chunks(&run.caches[2], &tiles);
    assert_eq!(server.asked().len(), 20);
}

/// So one process can ask for the headers of all files before the run is divided, and none reads them all.
#[test]
fn the_processes_divide_the_headers_among_them() {
    let server = Server::start(Duration::ZERO);
    let kept = kept(4, 1 << 30);
    let run = Run::start(&kept, &[]);
    let reads: Vec<_> = (0..100).map(|name| server.part(&format!("{name}.parquet"), 0..1000)).collect();
    // The second finds with the owners what they have read for the first.
    for cache in &run.caches[..2] {
        assert!(is_right(&reads, &cache.read(&reads).unwrap()));
    }
    assert_eq!(server.asked().len(), 100);
    for kept in &kept {
        let headers = kept.bytes() / 1000;
        assert!((5..=50).contains(&headers), "one process has read {headers} of 100");
    }
}

/// No other process answers, so a chunk that one was asked for would never come.
#[test]
fn a_process_reads_its_chunks_itself() {
    let server = Server::start(Duration::ZERO);
    let run = Run::start(&kept(3, 1 << 30), &[0, 1, 2]);
    let reads = places(&server);
    for cache in &run.caches {
        assert!(is_right(&reads, &chunks(cache, &reads)));
        assert_eq!(server.asked().len(), reads.len());
    }
}

#[test]
fn an_object_that_is_replaced_during_a_run_is_an_error() {
    let server = Server::start(Duration::ZERO);
    let run = Run::start(&kept(2, 1 << 30), &[]);
    // Both processes know the version, wherever the first read went.
    run.caches[0].read(&[server.part("a.tif", 0..100)]).unwrap();
    run.caches[1].learn(run.caches[0].versions());
    *server.version.lock().unwrap() = "2".into();
    for cache in &run.caches {
        let reads: Vec<_> = (1..5).map(|at| server.part("a.tif", at * 16 * CELL..at * 16 * CELL + 10)).collect();
        let error = cache.read(&reads).unwrap_err();
        assert!(error.message.ends_with("the object was replaced while it was read"), "{error}");
    }
}

#[test]
fn a_process_that_is_lost_is_done_without() {
    let server = Server::start(Duration::ZERO);
    let run = Run::start(&kept(3, 1 << 30), &[1]);
    // So many that every process owns some.
    let reads: Vec<_> = (0..60).map(|name| server.part(&format!("{name}.tif"), 0..1000)).collect();
    std::thread::scope(|threads| {
        let reading = threads.spawn(|| run.caches[0].read(&reads).unwrap());
        std::thread::sleep(Duration::from_millis(300));
        assert!(!reading.is_finished(), "process 1 owns some of it and does not answer");
        run.caches[0].lost(1);
        assert!(is_right(&reads, &reading.join().unwrap()));
    });
    // From now on nobody asks it.
    let more: Vec<_> =
        reads.iter().map(|read| ReadRange::part(read.object.clone(), 100 * CELL..100 * CELL + 9)).collect();
    assert!(is_right(&more, &run.caches[0].read(&more).unwrap()));
}

#[test]
fn an_error_of_the_store_is_that_of_who_asked() {
    let server = Server::start(Duration::ZERO);
    let run = Run::start(&kept(3, 1 << 30), &[]);
    for cache in &run.caches {
        let error = cache.read(&[server.part("no.tif", 0..10)]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Io);
        assert!(error.message.contains("403"), "{error}");
    }
}

/// What is asked for together counts as more bytes than a process serves at a time, and one ask alone does too.
#[test]
fn asks_beyond_the_room_wait_for_it() {
    let server = Server::start(Duration::ZERO);
    let run = Run::start(&kept(2, 0), &[]);
    let sizes = [SERVED_BYTES / 4, SERVED_BYTES * 2];
    // The room is counted by the size that a read declares, so few bytes are enough.
    let read = |at: usize| ReadRange { size: sizes[at / 2 % 2], ..server.part(&format!("{at}.tif"), 0..1000) };
    let reads: Vec<_> = (0..40).map(read).collect();
    std::thread::scope(|threads| {
        for read in &reads {
            let (cache, reads) = (&run.caches[0], std::slice::from_ref(read));
            threads.spawn(move || assert!(is_right(reads, &cache.read(reads).unwrap())));
        }
    });
    assert_eq!(server.asked().len(), reads.len());
}

#[test]
fn stop_ends_the_reads_and_close_drops_what_waits() {
    let server = Server::start(Duration::from_secs(60));
    let run = Run::start(&kept(3, 1 << 30), &[]);
    let reads = places(&server);
    std::thread::scope(|threads| {
        let reading = threads.spawn(|| run.caches[0].read(&reads).unwrap_err());
        std::thread::sleep(Duration::from_millis(100));
        run.caches[0].stop();
        assert_eq!(reading.join().unwrap().kind, ErrorKind::Cancelled);
    });
    assert_eq!(run.caches[0].read(&reads).unwrap_err().kind, ErrorKind::Cancelled);

    let held = Arc::new(());
    let callback = held.clone();
    run.caches[1].start(&reads, reads.len(), move |_| {
        let _ = &callback;
        panic!("nothing has come");
    });
    assert_eq!(Arc::strong_count(&held), 2);
    run.caches[1].close();
    assert_eq!(Arc::strong_count(&held), 1);
    assert_eq!(run.caches[1].read(&reads).unwrap_err().kind, ErrorKind::Cancelled);
}

#[test]
fn blocks_are_complete_with_the_last_of_their_reads() {
    let server = Server::start(Duration::ZERO);
    let run = Run::start(&kept(3, 1 << 30), &[]);
    let reads = places(&server);
    // The second time all of it is kept.
    for _ in 0..2 {
        let (send, blocks) = channel();
        run.caches[2].start(&reads, 10, move |block| send.send(block.unwrap()).unwrap());
        let mut found: Vec<_> = blocks.iter().collect();
        found.sort_by_key(|(block, _)| *block);
        assert_eq!(found.iter().map(|(block, _)| *block).collect::<Vec<_>>(), (0..10).collect::<Vec<_>>());
        assert!(is_right(&reads, &found.into_iter().flat_map(|(_, bytes)| bytes).collect::<Vec<_>>()));
    }
}
