use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpListener, TcpStream};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::time::{Duration, Instant};

use bytes::Bytes;
use nautilus_core::telemetry::{EventLog, StoreRecorder, Tier, Value};
use nautilus_core::{ReadRange, Result, lock};

use crate::client::{CLIENTS, Shared, digest, in_bucket, make_room};
use crate::coalesce::{join, requests};
use crate::dns::{AGAIN, Host, KEPT, Names};
use crate::remote::{ATTEMPTS, FIRST_WAIT, said};
use crate::{Loaded, Store};

impl Store {
    /// Reads local or remote ranges and waits for them.
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        if reads.iter().all(|read| Store::is_local(&read.object)) {
            return self.read_local(reads);
        }
        Ok(self.load(reads, &vec![None; reads.len()])?.into_iter().map(|loaded| loaded.bytes).collect())
    }

    fn load(&self, reads: &[ReadRange], versions: &[Option<Arc<str>>]) -> Result<Vec<Loaded>> {
        let mut found = vec![Loaded { bytes: Bytes::new(), version: None }; reads.len()];
        let read = self.remote.read(reads, versions, |read, loaded| found[read] = loaded);
        self.remote.to_wait()?.io()?.block_on(read)?;
        Ok(found)
    }
}

#[test]
fn neighbours_become_one_request() {
    let (a, b): (Arc<str>, Arc<str>) = ("http://h/a".into(), "http://h/b".into());
    let part = |object: &Arc<str>, range| ReadRange::part(object.clone(), range);
    let reads = [part(&a, 108..200), part(&b, 0..50), part(&a, 0..100), part(&a, 1_000_000..1_000_010)];
    let requests = join(&reads);
    assert_eq!(
        requests.iter().map(|r| r.range.clone().unwrap()).collect::<Vec<_>>(),
        [0..200, 1_000_000..1_000_010, 0..50]
    );
    assert_eq!(requests[0].answers, [2, 0]);
}

#[test]
fn an_absent_object_is_empty_only_if_it_was_asked_for_as_a_whole() {
    let store = Store::new(1);
    let object: Arc<str> = "/no/such/file".into();
    let whole = ReadRange { object: object.clone(), range: None, size: 10 };
    assert!(store.read(&[whole]).unwrap()[0].is_empty());
    assert!(store.read(&[ReadRange::part(object, 0..10)]).is_err());
}

#[test]
fn a_range_beyond_the_end_gives_the_bytes_there_are() {
    let store = Store::new(1);
    let object: Arc<str> = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml").into();
    let all = std::fs::read(&*object).unwrap();
    let part = |range| ReadRange::part(object.clone(), range);
    let found = store.read(&[part(0..1 << 20), part(5..9), part(1 << 20..1 << 21)]).unwrap();
    assert_eq!((&found[0][..], &found[1][..], &found[2][..]), (&all[..], &all[5..9], &[][..]));
}

/// Serves a body of 100,000 bytes on 127.0.0.1. `fault` says what is wrong with the answer to the request of this
/// number, counted from 0.
struct Server {
    address: String,
    requests: Arc<AtomicU64>,
    /// How many connections it has accepted.
    connections: Arc<AtomicU64>,
}

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// This status in place of the bytes.
    Status(u16),
    /// Closes the connection in the middle of the body.
    Cut,
    /// Sends the head of the answer and half of the body, and then nothing.
    Stall,
    /// Accepts the request and never answers.
    Silence,
    /// Answers with the ETag of another object. All other answers have the same one.
    Replaced,
}

fn body() -> Vec<u8> {
    (0..100_000u32).map(|at| (at * 7 % 251) as u8).collect()
}

impl Server {
    fn start(fault: impl Fn(u64) -> Fault + Send + Sync + 'static) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}/data/x.bin", listener.local_addr().unwrap());
        let (requests, fault) = (Arc::new(AtomicU64::new(0)), Arc::new(fault));
        let connections = Arc::new(AtomicU64::new(0));
        let (counted, accepted) = (requests.clone(), connections.clone());
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                accepted.fetch_add(1, Relaxed);
                let (counted, fault) = (counted.clone(), fault.clone());
                std::thread::spawn(move || serve(connection.unwrap(), &counted, &*fault));
            }
        });
        Server { address, requests, connections }
    }

    /// The address of the body under a name in place of 127.0.0.1, for a store whose [`Names`] know that name.
    fn named(&self, host: &str) -> Arc<str> {
        self.address.replace("127.0.0.1", host).into()
    }

    fn part(&self, range: Range<u64>) -> ReadRange {
        ReadRange::part((*self.address).into(), range)
    }
}

fn serve(connection: TcpStream, requests: &AtomicU64, fault: &dyn Fn(u64) -> Fault) {
    let mut lines = BufReader::new(connection.try_clone().unwrap()).lines();
    let mut connection = connection;
    let all = body();
    loop {
        let head: Vec<String> =
            lines.by_ref().map_while(|line| line.ok()).take_while(|line| !line.is_empty()).collect();
        if head.is_empty() {
            return;
        }
        let range = head.iter().find_map(|line| line.to_lowercase().strip_prefix("range: bytes=").map(String::from));
        let (status, range) = match range {
            Some(range) => {
                let (from, to) = range.split_once('-').unwrap();
                (206, from.parse().unwrap()..all.len().min(to.parse::<usize>().unwrap() + 1))
            }
            None => (200, 0..all.len()),
        };
        let fault = fault(requests.fetch_add(1, Relaxed));
        let refused = match fault {
            Fault::Status(status) => Some(status),
            _ => (range.start >= all.len()).then_some(416),
        };
        if let Some(status) = refused {
            write!(connection, "HTTP/1.1 {status} No\r\nContent-Length: 0\r\n\r\n").unwrap();
            continue;
        }
        let wait = || std::thread::sleep(Duration::from_secs(60));
        if fault == Fault::Silence {
            wait();
        }
        let place = format!("Content-Range: bytes {}-{}/{}\r\n", range.start, range.end - 1, all.len());
        let version = if fault == Fault::Replaced { "new" } else { "old" };
        let head = format!("Content-Length: {}\r\nETag: \"{version}\"\r\n{place}", range.len());
        write!(connection, "HTTP/1.1 {status} OK\r\n{head}\r\n").unwrap();
        let sent = if matches!(fault, Fault::Cut | Fault::Stall) { range.len() / 2 } else { range.len() };
        let _ = connection.write_all(&all[range][..sent]);
        match fault {
            Fault::Cut => return,
            Fault::Stall => wait(),
            _ => {}
        }
    }
}

const SHORT: Duration = Duration::from_millis(200);

#[test]
fn a_failure_that_can_pass_is_repaired_by_another_attempt() {
    let faults = [Fault::Status(503), Fault::Status(429), Fault::Cut, Fault::Stall, Fault::Silence];
    for (number, fault) in faults.into_iter().enumerate() {
        // The first two attempts fail, and the reads after them do not.
        let server = Server::start(move |request| if request < 2 { fault } else { Fault::None });
        let log = Arc::new(EventLog::new(Tier::CountersPlusEvents, 10));
        let recorder = Arc::new(StoreRecorder::new(log.clone()));
        let store = Store::with_waits(4, SHORT, FIRST_WAIT, Some(recorder.clone()));
        let reads = [server.part(0..50_000), server.part(50_010..100_000)];
        let found = store.read(&reads).unwrap();
        assert_eq!((&found[0][..], &found[1][..]), (&body()[..50_000], &body()[50_010..]), "fault {number}");
        let StoreRecorder { requests, repeated, failed, bytes_read, .. } = &*recorder;
        let counted = [requests, repeated, failed, bytes_read].map(|counter| counter.value());
        assert_eq!(counted, [3, 2, 2, 100_000], "fault {number}");
        assert_eq!(recorder.request_micros.data().unwrap().count, 3);
        assert_eq!(recorder.in_flight.data().map(|level| (level.last, level.max)), Some((0, 1)));
        let (events, _) = log.events();
        assert_eq!(events.len(), 2);
        assert_eq!((events[1].name, &events[1].fields[1].1), ("request.repeated", &Value::Number(3)));
        // An object read as a whole takes the same way.
        let whole = ReadRange { object: (*server.address).into(), range: None, size: 100_000 };
        assert_eq!(store.read(&[whole]).unwrap()[0], body());
    }
}

#[test]
fn a_read_is_there_before_the_rest_of_its_request() {
    // The answer stops in the middle. The first attempt after that brings the rest.
    let server = Server::start(|request| if request == 0 { Fault::Stall } else { Fault::None });
    let store = Store::with_waits(1, Duration::from_secs(1), FIRST_WAIT, None);
    // The third has no bytes, and the last ends beyond the object.
    let ranges = [60_000..100_000, 0..40_000, 5..5, 40_000..60_000, 100_000..200_000];
    let reads = ranges.clone().map(|range| server.part(range)).to_vec();
    let (send, arrived) = std::sync::mpsc::channel();
    let start = Instant::now();
    let done = move |read: Result<(usize, Loaded)>| send.send((read.unwrap(), start.elapsed())).unwrap();
    store.start(reads, vec![None; 5], done).unwrap();
    let found: Vec<_> = arrived.iter().collect();
    assert_eq!(found.iter().map(|((read, _), _)| *read).collect::<Vec<_>>(), [2, 1, 3, 0, 4]);
    assert!(found[1].1 < Duration::from_millis(900) && found[2].1 >= Duration::from_secs(1), "{found:?}");
    for ((read, loaded), _) in &found {
        let range = ranges[*read].clone();
        assert_eq!(loaded.bytes[..], body()[range.start as usize..range.end.min(100_000) as usize]);
    }
    assert_eq!(server.requests.load(Relaxed), 2);
}

#[test]
fn two_versions_of_an_object_are_never_joined() {
    let server = Server::start(|request| if request == 0 { Fault::Cut } else { Fault::Replaced });
    let store = Store::with_waits(1, SHORT, FIRST_WAIT, None);
    let error = store.read(&[server.part(0..100_000)]).unwrap_err();
    assert!(error.message.ends_with("the object was replaced while it was read"), "{error}");
    // One that is read as a whole begins again, so all of it is of the new version.
    let server = Server::start(|request| if request == 0 { Fault::Cut } else { Fault::Replaced });
    let whole = ReadRange { object: (*server.address).into(), range: None, size: 100_000 };
    assert_eq!(store.read(&[whole]).unwrap()[0], body());
}

#[test]
fn a_read_says_its_version_and_refuses_another() {
    let server = Server::start(|request| if request == 0 { Fault::None } else { Fault::Replaced });
    let store = Store::new(1);
    let reads = [server.part(0..10)];
    let first = store.load(&reads, &[None]).unwrap().remove(0);
    assert_eq!(first.version.as_deref(), Some("old"));
    let error = store.load(&reads, &[first.version]).unwrap_err();
    assert!(error.message.ends_with("the object was replaced while it was read"), "{error}");
    assert_eq!(store.load(&reads, &[Some("new".into())]).unwrap()[0].bytes, first.bytes);
}

#[test]
fn a_failure_that_cannot_pass_is_an_error_at_once() {
    for status in [400, 401, 403, 404, 501] {
        let server = Server::start(move |_| Fault::Status(status));
        let error = Store::new(1).read(&[server.part(0..10)]).unwrap_err();
        assert_eq!(error.kind, nautilus_core::ErrorKind::Io);
        assert!(error.message.starts_with(&server.address), "{error}");
        assert_eq!(server.requests.load(Relaxed), 1, "{status}");
    }
    let server = Server::start(|_| Fault::Status(404));
    let whole = ReadRange { object: (*server.address).into(), range: None, size: 1 };
    assert!(Store::new(1).read(&[whole]).unwrap()[0].is_empty());
}

#[test]
fn a_failure_that_stays_ends_after_the_last_attempt() {
    let server = Server::start(|_| Fault::Status(503));
    let store = Store::with_waits(1, SHORT, Duration::from_millis(1), None);
    let error = store.read(&[server.part(0..10)]).unwrap_err();
    assert!(error.message.contains("503") && error.message.ends_with("(8 attempts)"), "{error}");
    assert_eq!(server.requests.load(Relaxed), ATTEMPTS as u64);
}

#[test]
fn stop_ends_the_reads_that_wait_and_those_that_come() {
    let server = Server::start(|_| Fault::Silence);
    let store = Store::new(1);
    // The second waits for the slot of the first.
    let reads = [server.part(0..10), server.part(50_000..50_010)];
    std::thread::scope(|threads| {
        let reading = threads.spawn(|| store.read(&reads).unwrap_err());
        while server.requests.load(Relaxed) == 0 {
            std::thread::yield_now();
        }
        let start = std::time::Instant::now();
        store.stop();
        assert_eq!(reading.join().unwrap().kind, nautilus_core::ErrorKind::Cancelled);
        assert!(start.elapsed() < Duration::from_secs(1));
    });
    assert_eq!(store.read(&reads).unwrap_err().kind, nautilus_core::ErrorKind::Cancelled);
    assert_eq!(server.requests.load(Relaxed), 1);
}

#[test]
fn a_range_of_a_remote_object_ends_with_the_object() {
    let server = Server::start(|_| Fault::None);
    let store = Store::new(1);
    let found = store.read(&[server.part(99_990..200_000), server.part(300_000..300_010), server.part(5..5)]).unwrap();
    assert_eq!((&found[0][..], found[1].len(), found[2].len()), (&body()[99_990..], 0, 0));
    assert_eq!(server.requests.load(Relaxed), 2);
}

#[test]
fn an_address_that_would_name_another_object_is_refused() {
    let whole = |object: &str| ReadRange { object: object.into(), range: None, size: 1 };
    for address in ["http://127.0.0.1:1/a.tif?key=1", "gs://bucket/a.tif"] {
        let error = Store::new(1).read(&[whole(address)]).unwrap_err();
        assert_eq!(error.kind, nautilus_core::ErrorKind::Unsupported, "{error}");
    }
}

#[test]
fn an_s3_address_is_a_bucket_and_a_name_in_it() {
    let parts = |address| in_bucket(address).map(|(bucket, key)| (bucket, key.to_string()));
    assert_eq!(parts("s3://trips/2024/01.parquet").unwrap(), ("trips", "2024/01.parquet".into()));
    // The name is taken as it is, so one that a listing gave names the same object again.
    assert_eq!(parts("s3://trips/a%20b?c#d").unwrap(), ("trips", "a%20b?c#d".into()));
    for bucket in ["s3://trips", "s3://trips/"] {
        assert_eq!(parts(bucket).unwrap(), ("trips", String::new()));
    }
    for address in ["s3://", "s3:///name", "s3://trips/a//b"] {
        assert_eq!(parts(address).unwrap_err().kind, nautilus_core::ErrorKind::Invalid, "{address}");
    }
}

#[test]
fn only_folders_and_buckets_can_be_listed() {
    let error = Store::new(1).list("http://h/folder").unwrap_err();
    assert_eq!(error.kind, nautilus_core::ErrorKind::Unsupported, "{error}");
    assert_eq!(Store::new(1).list("s3:///name").unwrap_err().kind, nautilus_core::ErrorKind::Invalid);
    // A stopped store does not ask a bucket.
    let store = Store::new(1);
    store.stop();
    assert_eq!(store.list("s3://bucket/folder").unwrap_err().kind, nautilus_core::ErrorKind::Cancelled);
}

#[test]
fn the_answer_of_a_bucket_is_told_without_its_body() {
    let body = "<Error><Code>SignatureDoesNotMatch</Code><Message>Check your key.</Message>\
                <CanonicalRequest>x-amz-security-token:SECRET</CanonicalRequest></Error>";
    assert_eq!(said("403 Forbidden", body), "403 Forbidden (SignatureDoesNotMatch: Check your key.)");
    assert_eq!(said("403 Forbidden", "<Error><Code>AccessDenied</Code></Error>"), "403 Forbidden (AccessDenied)");
    assert_eq!(said("502 Bad Gateway", "<html>a proxy that repeats SECRET</html>"), "502 Bad Gateway");
    assert_eq!(said("403 Forbidden", ""), "403 Forbidden");
}

#[test]
fn requests_are_counted_as_they_are_joined() {
    let remote = |range| ReadRange::part("http://h/a".into(), range);
    let local = ReadRange::part("/a".into(), 0..10);
    assert_eq!(requests(&[remote(0..10), local, remote(10..20), remote(1 << 20..1 << 21), remote(7..7)]), 2);
}

const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

/// Names that are asked from `ask`, which gets the number of the lookup, counted from 0, and may take its time.
fn names(
    again: Duration,
    ask: impl Fn(u64) -> std::io::Result<Vec<IpAddr>> + Send + Sync + 'static,
) -> (Names, Arc<AtomicU64>) {
    let asked = Arc::new(AtomicU64::new(0));
    let counted = asked.clone();
    (Names::asking(again, move |_| ask(counted.fetch_add(1, Relaxed))), asked)
}

/// Runs what a connection would, on a thread that is no io thread.
fn wait_for<T>(asking: impl Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap().block_on(asking)
}

/// A store that keeps what a process keeps in `shared`, so that a test has names and connections of its own.
fn store_in(shared: &Arc<Shared>, recorder: Option<Arc<StoreRecorder>>) -> Store {
    let store = Store::with_waits(4, SHORT, FIRST_WAIT, recorder);
    assert!(store.remote.shared.set(shared.clone()).is_ok());
    store
}

#[test]
fn connections_that_open_together_share_one_lookup() {
    let (names, asked) = names(AGAIN, |_| {
        std::thread::sleep(Duration::from_millis(100));
        Ok(vec![LOCAL, IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2))])
    });
    let together = (0..20).map(|_| names.clone().addresses("a.test".into(), None));
    for found in wait_for(futures::future::join_all(together)) {
        let mut found = found.unwrap();
        found.sort();
        assert_eq!(found, [LOCAL, IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2))]);
    }
    // And the connections that come while the answer is kept.
    assert_eq!(wait_for(names.clone().addresses("a.test".into(), None)).unwrap().len(), 2);
    assert_eq!(asked.load(Relaxed), 1);
    // Another name is another lookup.
    wait_for(names.clone().addresses("b.test".into(), None)).unwrap();
    assert_eq!(asked.load(Relaxed), 2);
}

#[test]
fn a_lookup_without_an_answer_gets_a_second_one() {
    let (names, asked) = names(Duration::from_millis(50), |number| {
        // The first is the one that lost a packet.
        std::thread::sleep(Duration::from_secs(if number == 0 { 3 } else { 0 }));
        Ok(vec![LOCAL])
    });
    let start = Instant::now();
    assert_eq!(wait_for(names.clone().addresses("a.test".into(), None)).unwrap(), [LOCAL]);
    assert!(start.elapsed() < Duration::from_secs(2), "{:?}", start.elapsed());
    assert_eq!(asked.load(Relaxed), 2);
}

#[test]
fn a_failed_lookup_is_told_and_not_kept() {
    let (names, asked) = names(AGAIN, |number| match number {
        0 => Err(std::io::Error::other("no such name")),
        1 => Ok(vec![]),
        _ => Ok(vec![LOCAL]),
    });
    let ask = || wait_for(names.clone().addresses("a.test".into(), None));
    assert_eq!(ask().unwrap_err().to_string(), "a.test: no such name");
    assert_eq!(ask().unwrap_err().to_string(), "a.test: the name has no address");
    assert_eq!(ask().unwrap(), [LOCAL]);
    assert_eq!(asked.load(Relaxed), 3);
}

#[test]
fn old_addresses_are_given_out_while_the_name_is_looked_up_again() {
    let other = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
    let (names, asked) = names(AGAIN, move |_| {
        std::thread::sleep(Duration::from_millis(200));
        Ok(vec![other])
    });
    let Some(came) = Instant::now().checked_sub(KEPT * 2) else { return };
    let old = Host::with_addresses(vec![LOCAL], came);
    lock(&names.0.known).insert("a.test".into(), old);
    let start = Instant::now();
    assert_eq!(wait_for(names.clone().addresses("a.test".into(), None)).unwrap(), [LOCAL]);
    assert!(start.elapsed() < Duration::from_millis(150), "{:?}", start.elapsed());
    // The lookup that this started brings the new ones.
    while wait_for(names.clone().addresses("a.test".into(), None)).unwrap() != [other] {
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(asked.load(Relaxed), 1);
}

#[test]
fn the_family_that_the_system_put_first_stays_first() {
    let v6 = |last| IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, last));
    let v4 = |last| IpAddr::V4(Ipv4Addr::new(10, 0, 0, last));
    let found = vec![v6(1), v4(1), v6(2), v4(2), v6(3)];
    let name = Host::with_addresses(found.clone(), Instant::now());
    for _ in 0..20 {
        let mut ordered = name.in_new_order();
        assert!(ordered[..3].iter().all(IpAddr::is_ipv6) && ordered[3..].iter().all(IpAddr::is_ipv4));
        ordered.sort();
        assert_eq!(ordered, {
            let mut all = found.clone();
            all.sort();
            all
        });
    }
}

#[test]
fn a_store_finds_the_names_and_the_connections_of_the_one_before() {
    let server = Server::start(|_| Fault::None);
    let (names, asked) = names(AGAIN, |_| Ok(vec![LOCAL]));
    let shared = Arc::new(Shared::new(names).unwrap());
    let object = server.named("store.test");
    let lookups = || {
        let recorder = Arc::new(StoreRecorder::new(Arc::new(EventLog::new(Tier::Counters, 0))));
        let store = store_in(&shared, Some(recorder.clone()));
        let far = ReadRange::part(object.clone(), 50_000..50_010);
        let found = store.read(&[ReadRange::part(object.clone(), 0..10), far]).unwrap();
        assert_eq!(found[1][..], body()[50_000..50_010]);
        // A connection is free for the next request shortly after its answer was read, on an io thread.
        std::thread::sleep(Duration::from_millis(100));
        let timed = recorder.lookup_micros.data().map_or(0, |lookups| lookups.count);
        (recorder.connections.value(), recorder.lookups.value(), timed)
    };
    // The two requests of the first store are open together: a connection each, and one lookup for both.
    assert_eq!(lookups(), (2, 1, 1));
    let opened = server.connections.load(Relaxed);
    assert_eq!([lookups(), lookups()], [(0, 0, 0), (0, 0, 0)]);
    assert_eq!((asked.load(Relaxed), server.requests.load(Relaxed)), (1, 6));
    assert_eq!((server.connections.load(Relaxed), opened), (2, 2));
}

#[test]
fn requests_that_wait_for_a_slot_open_no_connection_once_the_store_ends() {
    for stops in [true, false] {
        let server = Server::start(|_| Fault::Silence);
        let (names, _) = names(AGAIN, |_| Ok(vec![LOCAL]));
        let shared = Arc::new(Shared::new(names).unwrap());
        let recorder = Arc::new(StoreRecorder::new(Arc::new(EventLog::new(Tier::Counters, 0))));
        let store = store_in(&shared, Some(recorder.clone()));
        let object = server.named("store.test");
        let (ended, all) = std::sync::mpsc::channel();
        for _ in 0..50 {
            let ended = ended.clone();
            let read = vec![ReadRange::part(object.clone(), 0..10)];
            store
                .start(read, vec![None], move |answer| {
                    let _ = ended.send(answer.is_err());
                })
                .unwrap();
        }
        drop(ended);
        // Four have a slot each now, and the others wait for one.
        while server.requests.load(Relaxed) < 4 {
            std::thread::yield_now();
        }
        if stops {
            store.stop();
            assert_eq!(all.iter().filter(|failed| *failed).count(), 50);
        } else {
            drop(store);
            assert_eq!(all.iter().count(), 0);
        }
        assert_eq!(recorder.connections.value(), 4, "stops: {stops}");
    }
}

/// Says whether a callback was called and whether it is gone.
struct Callback(Arc<(AtomicBool, AtomicBool)>);

impl Drop for Callback {
    fn drop(&mut self) {
        self.0.1.store(true, SeqCst);
    }
}

#[test]
fn dropping_a_store_ends_its_requests_without_an_answer_and_waits_for_no_lookup() {
    let server = Server::start(|_| Fault::Silence);
    // A request that waits for its answer, and one that waits for the name of its server.
    let (names, asked) = names(AGAIN, |_| {
        std::thread::sleep(Duration::from_secs(3));
        Ok(vec![LOCAL])
    });
    let shared = Arc::new(Shared::new(names).unwrap());
    let objects: [(Arc<str>, &AtomicU64); 2] =
        [((*server.address).into(), &*server.requests), (server.named("store.test"), &*asked)];
    for (object, under_way) in objects {
        let store = store_in(&shared, None);
        let state = Arc::new((AtomicBool::new(false), AtomicBool::new(false)));
        let callback = Callback(state.clone());
        let done = move |_: Result<(usize, Loaded)>| {
            let Callback(state) = &callback;
            state.0.store(true, SeqCst);
        };
        store.start(vec![ReadRange::part(object, 0..10)], vec![None], done).unwrap();
        while under_way.load(Relaxed) == 0 {
            std::thread::yield_now();
        }
        let start = Instant::now();
        drop(store);
        assert!(start.elapsed() < Duration::from_millis(500), "{:?}", start.elapsed());
        assert_eq!((state.0.load(SeqCst), state.1.load(SeqCst)), (false, true));
    }
}

#[test]
fn a_store_is_not_read_on_a_thread_of_a_runtime() {
    let store = Store::new(1);
    let read = ReadRange::part("http://127.0.0.1:1/a".into(), 0..10);
    let error = wait_for(async { store.read(&[read]).unwrap_err() });
    assert_eq!(error.kind, nautilus_core::ErrorKind::Internal, "{error}");
    assert_eq!(
        wait_for(async { store.list("s3://bucket/folder").unwrap_err() }).kind,
        nautilus_core::ErrorKind::Internal
    );
}

#[test]
fn a_process_keeps_one_client_for_a_server() {
    let shared = Shared::new(Names::of_system()).unwrap();
    let first = shared.server("http://127.0.0.1:1").unwrap();
    assert!(Arc::ptr_eq(&first, &shared.server("http://127.0.0.1:1").unwrap()));
    assert!(!Arc::ptr_eq(&first, &shared.server("http://127.0.0.1:2").unwrap()));
}

#[test]
fn clients_that_nothing_uses_go_when_there_are_too_many() {
    let mut clients: HashMap<usize, Arc<usize>> = (0..CLIENTS - 1).map(|at| (at, Arc::new(at))).collect();
    let used = clients[&7].clone();
    make_room(&mut clients);
    assert_eq!(clients.len(), CLIENTS - 1);
    clients.insert(CLIENTS, Arc::new(0));
    make_room(&mut clients);
    assert_eq!(clients.values().collect::<Vec<_>>(), [&used]);
}

#[test]
fn a_client_is_made_anew_for_other_variables() {
    let of = |variables: &[(&str, &str)]| digest(variables.iter().map(|(name, value)| (name.into(), value.into())));
    let region = ("AWS_REGION", "us-east-2");
    let same = of(&[region, ("https_proxy", "http://proxy:3128"), ("HOME", "/root")]);
    assert_eq!(same, of(&[("HOME", "/home/a"), ("PATH", "/bin"), ("https_proxy", "http://proxy:3128"), region]));
    let others: [&[(&str, &str)]; 4] = [
        &[("AWS_REGION", "eu-west-1"), ("https_proxy", "http://proxy:3128")],
        &[region],
        &[region, ("https_proxy", "http://proxy:3128"), ("SSL_CERT_FILE", "/certs.pem")],
        &[region, ("https_proxy", "http://proxy:3128"), ("AWS_ENDPOINT_URL", "http://minio:9000")],
    ];
    assert!(others.iter().all(|other| of(other) != same));
}

#[test]
fn folders_are_named_without_files() {
    let store = Store::new(1);
    let here = env!("CARGO_MANIFEST_DIR");
    assert_eq!(store.folders(here).unwrap(), ["src"]);
    assert!(store.folders(&format!("{here}/src")).unwrap().is_empty());
    assert!(store.folders("/no/such/folder").is_err() && store.folders("http://h/a").is_err());
}

#[test]
fn store_writer_validates_schemes_and_supports_local_operations() {
    let store = Store::new(4);
    let writer = store.writer();

    assert!(writer.is_shared("s3://bucket/out.zarr"));
    assert!(!writer.is_shared("/tmp/out.zarr"));
    assert!(!writer.is_shared("file:///tmp/out.zarr"));

    assert!(writer.check_writable("s3://bucket/key.parquet").is_ok());
    assert!(writer.check_writable("/tmp/out.parquet").is_ok());
    assert!(writer.check_writable("file:///tmp/out.parquet").is_ok());
    assert!(writer.check_writable("s3://bucket").is_err());
    assert!(writer.check_writable("s3://bucket/").is_err());
    assert!(writer.check_writable("http://example.com/out.parquet").is_err());
    assert!(writer.check_writable("https://example.com/out.parquet").is_err());

    let dir = std::env::temp_dir().join(format!("nautilus-store-writer-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let target = dir.join("nested/object.bin");
    let uri = target.display().to_string();
    let prefix = format!("{}/", dir.join("nested").display());

    assert!(!writer.exists(&uri).unwrap());
    assert!(!writer.has_prefix(&prefix).unwrap());

    writer.put(&uri, Bytes::from_static(b"hello blob")).unwrap();
    assert!(writer.exists(&uri).unwrap());
    assert!(writer.has_prefix(&prefix).unwrap());
    assert_eq!(std::fs::read(&target).unwrap(), b"hello blob");

    let stream_target = dir.join("nested/stream.bin");
    let stream_uri = stream_target.display().to_string();
    let mut upload = writer.start_upload(&stream_uri).unwrap();
    std::io::Write::write_all(&mut *upload, b"streamed ").unwrap();
    std::io::Write::write_all(&mut *upload, b"content").unwrap();
    assert!(!writer.exists(&stream_uri).unwrap());
    assert_eq!(upload.finish().unwrap(), 16);
    assert_eq!(std::fs::read(&stream_target).unwrap(), b"streamed content");

    writer.delete(&uri).unwrap();
    assert!(!writer.exists(&uri).unwrap());
    writer.delete(&uri).unwrap(); // Deleting absent object succeeds.

    writer.delete_prefix(&prefix).unwrap();
    assert!(!writer.has_prefix(&prefix).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adaptive_concurrency_throttles_on_503_and_recovers() {
    // First two requests get HTTP 503 SlowDown; subsequent requests succeed.
    let server = Server::start(|request| if request < 2 { Fault::Status(503) } else { Fault::None });
    let recorder = Arc::new(StoreRecorder::new(Arc::new(EventLog::new(Tier::Counters, 0))));
    let store = Store::with_waits(8, SHORT, Duration::from_millis(5), Some(recorder.clone()));
    assert_eq!(store.current_concurrency_limit(), 8);

    // One request that hits 503 twice and then succeeds reduces the adaptive limit.
    let found = store.read(&[server.part(0..128)]).unwrap();
    assert_eq!(found[0][..], body()[0..128]);
    let throttled_limit = store.current_concurrency_limit();
    assert!(throttled_limit < 8, "expected limit < 8 after 503s, got {throttled_limit}");
    assert_eq!(recorder.capacity.value(), throttled_limit as u64);

    // Sustained clean requests recover the limit additively back toward 8.
    for i in 0..40u64 {
        let start = i * 64;
        let _ = store.read(&[server.part(start..start + 32)]).unwrap();
    }
    assert!(
        store.current_concurrency_limit() > throttled_limit,
        "expected limit to recover above {throttled_limit}, got {}",
        store.current_concurrency_limit()
    );
}

#[test]
fn local_file_modification_between_list_and_read_is_refused() {
    let dir = std::env::temp_dir().join(format!("nautilus-store-local-ver-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("data.bin");
    std::fs::write(&file, b"original-contents").unwrap();
    let path = file.display().to_string();

    let store = Store::new(4);
    let listed = store.list(&path).unwrap();
    assert_eq!(listed.len(), 1);
    let version = listed[0].version.clone();
    assert!(version.is_some(), "local list must populate size+mtime version");

    // Reading with the matching version succeeds.
    let read = ReadRange::part(path.as_str().into(), 0..8);
    let loaded = store.read_local_checked(std::slice::from_ref(&read), std::slice::from_ref(&version)).unwrap();
    assert_eq!(&loaded[0].bytes[..], b"original");

    // Modifying the file invalidates the recorded version and is refused.
    std::fs::write(&file, b"modified-contents-longer").unwrap();
    let err = store.read_local_checked(&[read], &[version]).unwrap_err();
    assert_eq!(err.kind, nautilus_core::ErrorKind::Io);
    assert!(err.message.contains("modified while it was read"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unversioned_http_object_replacement_is_detected_via_last_modified() {
    use std::io::Read;
    use std::sync::atomic::AtomicUsize;

    // Serve a file with NO ETag header, only Last-Modified; change Last-Modified on the second request.
    let listener = TcpListener::bind((LOCAL, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_bg = hits.clone();
    std::thread::spawn(move || {
        while let Ok((mut conn, _)) = listener.accept() {
            let n = hits_bg.fetch_add(1, Relaxed);
            let mut buf = [0u8; 4096];
            let _ = conn.read(&mut buf);
            let lm = if n == 0 { "Wed, 21 Oct 2015 07:28:00 GMT" } else { "Thu, 22 Oct 2015 07:28:00 GMT" };
            let payload = if n == 0 { b"abcdefghij" } else { b"0123456789" };
            let resp = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: 10\r\nContent-Range: bytes 0-9/10\r\nLast-Modified: {lm}\r\n\r\n"
            );
            let _ = conn.write_all(resp.as_bytes());
            let _ = conn.write_all(payload);
        }
    });

    let store = Store::with_waits(2, SHORT, FIRST_WAIT, None);
    let url: Arc<str> = format!("http://127.0.0.1:{port}/noetag.bin").into();
    let first = store.load(&[ReadRange::part(url.clone(), 0..10)], &[None]).unwrap();
    assert!(first[0].version.is_some(), "expected Last-Modified fallback version");
    let err = store.load(&[ReadRange::part(url, 0..10)], &[first[0].version.clone()]).unwrap_err();
    assert!(err.message.contains("replaced while it was read"), "{err}");
}

#[test]
fn extracts_s3_redirect_region_from_xml_responses() {
    use crate::remote::extract_redirect_region;

    let auth_err = "<Error><Code>AuthorizationHeaderMalformed</Code><Message>The authorization header is malformed; the region 'us-east-2' is wrong; expecting 'us-west-2'</Message><Region>us-west-2</Region></Error>";
    assert_eq!(extract_redirect_region(auth_err).as_deref(), Some("us-west-2"));

    let perm_redir =
        "<Error><Code>PermanentRedirect</Code><Endpoint>noaa-goes16.s3.us-east-1.amazonaws.com</Endpoint></Error>";
    assert_eq!(extract_redirect_region(perm_redir).as_deref(), Some("us-east-1"));

    let dash_redir =
        "<Error><Code>PermanentRedirect</Code><Endpoint>my-bucket.s3-eu-central-1.amazonaws.com</Endpoint></Error>";
    assert_eq!(extract_redirect_region(dash_redir).as_deref(), Some("eu-central-1"));

    let access_denied = "<Error><Code>AccessDenied</Code><Message>Access Denied</Message></Error>";
    assert_eq!(extract_redirect_region(access_denied), None);
}

#[test]
fn explicit_anonymous_bucket_config_sends_unsigned_requests() {
    use std::io::Read;

    let listener = TcpListener::bind((LOCAL, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let saw_auth = Arc::new(AtomicBool::new(false));
    let saw_auth_bg = saw_auth.clone();
    std::thread::spawn(move || {
        if let Ok((mut conn, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let n = conn.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            if req.lines().any(|l| l.to_ascii_lowercase().starts_with("authorization:")) {
                saw_auth_bg.store(true, SeqCst);
            }
            let resp = "HTTP/1.1 206 Partial Content\r\nContent-Length: 5\r\nContent-Range: bytes 0-4/5\r\nETag: \"v1\"\r\n\r\nhello";
            let _ = conn.write_all(resp.as_bytes());
        }
    });

    let store = Store::with_waits(2, SHORT, FIRST_WAIT, None);
    store.configure_bucket(
        "public-bucket",
        crate::BucketConfig {
            region: Some("us-east-1".into()),
            anonymous: true,
            endpoint: Some(format!("http://127.0.0.1:{port}")),
        },
    );
    let out = store.read(&[ReadRange::part("s3://public-bucket/obj.bin".into(), 0..5)]).unwrap();
    assert_eq!(&out[0][..], b"hello");
    assert!(!saw_auth.load(SeqCst), "anonymous bucket must not send Authorization header");
}
