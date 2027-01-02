//! A worker daemon: [`serve`] takes the jobs of calling processes, one at a time, and runs its part of each.
//!
//! Every connection of a caller gets a thread, which follows the messages of `protocol` to the end of the job: it
//! says what the daemon brings, connects to the other processes, plans its part of the job when the caller has divided
//! it, runs it, and sends its figures. What the cache has kept stays for the next job.
//!
//! What must not be broken here:
//!
//! - **One job at a time, and one thread at a time on the data listener.** The job that has the `Slot` is the only
//!   one that accepts the connections of other daemons, and it has stopped accepting when it gives the slot up. Two
//!   that accepted at once would take each other's connections and drop them as strangers.
//! - **The slot is taken with the job, and is free before the caller is told that the job is over or refused.** A
//!   caller that only asks what the daemon brings, as `explain` does, keeps no other caller out. A caller that has
//!   heard from every daemon may start its next run at once, and must find them free.
//! - **A job waits without a limit of time only for its caller,** and every such wait ends when the caller's
//!   connection ends or the daemon is told to stop. For another daemon it waits only as long as its caller does.
//! - **A thread that is watched (`Watch`) waits for nothing longer than `ABORT_GRACE` without a look.** The
//!   watchdog takes a longer silence for a job that does not come back, and ends the process.

mod mesh;
mod session;
mod watchdog;

use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

use nautilus_cache::Kept;
use nautilus_core::{Result, lock};
use nautilus_net::{Listener, Net, Security, must_have_secret};
use nautilus_runtime::Limits;

use crate::{LOOK, Options};

use session::converse;
use watchdog::{Over, Watch, end_the_process, watchdog};

/// A daemon: `nautilus worker`.
pub struct Daemon {
    /// Where the caller dials (`--listen`), as host and port. Port 0 is any free port.
    pub listen: (String, u16),
    /// The interface of the data listener (`--bind`), on which the other daemons of a run connect.
    pub bind: String,
    /// The port of the data listener (`--data-port`). Port 0 lets the OS pick any free port.
    pub data_port: u16,
    /// The host under which other daemons reach the data listener (`--advertise`).
    pub advertise: String,
    /// The threads and the memory of this process, for every job.
    pub options: Options,
    /// How the connections are protected. The callers and the other daemons must have the same.
    pub security: Security,
    /// Called once with the port that `listen` got, before the first caller is accepted.
    pub on_bound: Option<Box<dyn FnOnce(u16) + Send>>,
}

/// Serves jobs until `stop` returns true. `stop` is called on this thread a few times a second.
///
/// One job runs at a time, and a caller that comes meanwhile is told so and closed: its run fails with an error of
/// kind `Lost`. When `stop` returns true, a job that is under way is cancelled, its caller's run fails with an error
/// of kind `Lost`, and this returns when the job has ended.
///
/// An error of kind `Invalid` if `listen` or `bind` is more than the local machine and there is no secret, and the
/// error of the listener if an address cannot be bound.
///
/// A job that does not end within ten seconds of being told to stop ends the whole process with exit status 1.
pub fn serve(daemon: Daemon, stop: &mut dyn FnMut() -> bool) -> Result<()> {
    let Daemon { listen: (host, port), bind, data_port, advertise, options, security, on_bound } = daemon;
    must_have_secret(&host, &security)?;
    must_have_secret(&bind, &security)?;
    let auth = match (security.tls.is_some(), security.secret.is_some()) {
        (true, true) => "mtls+secret",
        (true, false) => "mtls",
        (false, true) => "secret",
        (false, false) => "none",
    };
    let limits = options.limits()?;
    let cache_bytes = options.cache_bytes(limits);
    let net = Arc::new(Net::new(security)?);
    let callers = net.listen(&host, port)?;
    let data = net.listen(&bind, data_port)?;
    let shared = Arc::new(Shared {
        net,
        data,
        advertise,
        limits,
        kept: Arc::new(Kept::new(cache_bytes)),
        stopping: AtomicBool::new(false),
        busy: AtomicBool::new(false),
        watches: Mutex::default(),
        is_over: AtomicBool::new(false),
    });
    let watchdog = {
        let shared = shared.clone();
        Builder::new().name("nautilus-watchdog".into()).spawn(move || watchdog(&shared, &end_the_process))?
    };
    tracing::info!(
        version = crate::protocol::VERSION,
        listen = %format!("{host}:{}", callers.port()),
        advertise = %shared.advertise,
        data_port = shared.data.port(),
        threads = limits.threads,
        memory_mb = limits.memory / 1_000_000,
        cache_mb = cache_bytes / 1_000_000,
        auth,
        "worker daemon started"
    );
    if let Some(on_bound) = on_bound {
        on_bound(callers.port());
    }

    let mut jobs: Vec<JoinHandle<()>> = vec![];
    let outcome = loop {
        if stop() {
            tracing::info!(active_jobs = jobs.len(), "shutdown signal received; draining worker daemon");
            break Ok(());
        }
        jobs.retain(|job| !job.is_finished());
        match callers.accept(LOOK) {
            Ok(None) => {}
            Ok(Some(caller)) => {
                let watch = Arc::new(Watch::default());
                let job = {
                    let (shared, watch) = (shared.clone(), watch.clone());
                    move || {
                        // Also if the thread panics: a watch that is never over would end the process.
                        let _over = Over(&watch);
                        converse(&shared, caller, &watch);
                    }
                };
                // A caller for which there is no thread is closed with the closure that is dropped.
                if let Ok(job) = Builder::new().name("nautilus-job".into()).spawn(job) {
                    jobs.push(job);
                    lock(&shared.watches).push(watch);
                }
            }
            Err(error) => {
                tracing::error!(error = %error, "control listener accept failed");
                break Err(error);
            }
        }
    };
    shared.stopping.store(true, SeqCst);
    lock(&shared.watches).iter().for_each(|watch| watch.watched());
    for job in jobs {
        // A job that panicked has ended too.
        let _ = job.join();
    }
    shared.is_over.store(true, SeqCst);
    watchdog.thread().unpark();
    let _ = watchdog.join();
    tracing::info!("worker daemon stopped");
    outcome
}

/// Whether a daemon accepts connections at this address: a plain TCP connect within `patience`, which says nothing
/// and is closed again. The daemon does not take it for a caller.
pub fn healthcheck(host: &str, port: u16, patience: Duration) -> bool {
    let (tell, told) = channel();
    let host = host.to_string();
    let connect = move || {
        let is_up = (host.as_str(), port)
            .to_socket_addrs()
            .is_ok_and(|mut addresses| addresses.any(|address| TcpStream::connect_timeout(&address, patience).is_ok()));
        // Nobody listens once the patience is over.
        let _ = tell.send(is_up);
    };
    // On a thread of its own, because nothing limits how long a name takes to resolve.
    let is_started = Builder::new().name("nautilus-healthcheck".into()).spawn(connect).is_ok();
    is_started && told.recv_timeout(patience).unwrap_or(false)
}

/// What the threads of a daemon share.
struct Shared {
    net: Arc<Net>,
    /// Where the other daemons of a run connect.
    data: Listener,
    /// The host under which they reach it.
    advertise: String,
    limits: Limits,
    /// What the cache keeps, from job to job.
    kept: Arc<Kept>,
    /// Set when the daemon was told to stop. Every wait of a job looks at it.
    stopping: AtomicBool,
    /// Whether a job has the daemon. See `Slot`.
    busy: AtomicBool,
    /// One per thread of a caller that has not ended.
    watches: Mutex<Vec<Arc<Watch>>>,
    /// Set when `serve` returns, for the watchdog.
    is_over: AtomicBool,
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;
    use std::time::Instant;

    use nautilus_core::telemetry::Tier;
    use nautilus_net::{Control, Links, LinksConfig};
    use nautilus_runtime::RecorderRegistry;

    use crate::connections::GLANCE;

    use super::session::{HEARTBEAT, heartbeat};
    use super::watchdog::{ABORT_GRACE, Flag, SetAtEnd, Slot, TICK, Watch};
    use super::*;

    /// Ticks of the watchdog in [`ABORT_GRACE`].
    const GRACE_TICKS: u128 = ABORT_GRACE.as_millis() / TICK.as_millis();

    #[test]
    fn a_thread_that_is_not_watched_is_never_wedged() {
        let watch = Watch::default();
        assert!((0..2 * GRACE_TICKS).all(|_| !watch.tick(TICK)));
    }

    #[test]
    fn a_watched_thread_that_does_not_look_is_wedged_after_the_grace() {
        let watch = Watch::default();
        watch.watched();
        // The first tick sees that it is watched now, and the grace counts from there.
        assert!((0..GRACE_TICKS).all(|_| !watch.tick(TICK)));
        assert!(watch.tick(TICK));
    }

    #[test]
    fn a_look_starts_the_grace_anew() {
        let watch = Watch::default();
        watch.watched();
        for _ in 0..3 {
            assert!((0..GRACE_TICKS).all(|_| !watch.tick(TICK)));
            watch.look();
        }
        assert!((0..GRACE_TICKS).all(|_| !watch.tick(TICK)));
        assert!(watch.tick(TICK));
    }

    #[test]
    fn a_slot_is_given_up_once() {
        let busy = AtomicBool::new(false);
        let first = Slot::take(&busy).unwrap();
        assert!(Slot::take(&busy).is_none());
        first.free();
        let second = Slot::take(&busy).unwrap();
        // The slot is the second job's now, and the end of the first must not give it away.
        drop(first);
        assert!(Slot::take(&busy).is_none());
        drop(second);
        assert!(Slot::take(&busy).is_some());
    }

    #[test]
    fn a_flag_is_waited_for_until_it_is_set() {
        let flag = Flag::default();
        assert!(!flag.wait(GLANCE));
        std::thread::scope(|scope| {
            scope.spawn(|| flag.set());
            assert!(flag.wait(Duration::from_secs(60)));
        });
        assert!(flag.wait(Duration::ZERO));
    }

    #[test]
    fn a_heartbeat_is_left_out_while_the_one_before_it_is_not_written() {
        let net = Arc::new(Net::new(Security::default()).unwrap());
        // The caller is a socket that reads nothing until this test tells it to.
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let connection = net.dial("127.0.0.1", port, Duration::from_secs(10)).unwrap();
        let (mut caller, _) = listener.accept().unwrap();
        let beats = Arc::new(AtomicU64::new(0));
        let made = beats.clone();
        let links = Links::start(
            &net,
            LinksConfig {
                process: 1,
                names: ["local", "worker-0@a"].map(String::from).to_vec(),
                connections: vec![Some(connection), None],
                room: 1 << 20,
                recorder: None,
                on_control: Box::new(|_, _| {}),
            },
        );
        // More bytes than the system takes for a socket that nobody reads, so the line stands still behind them.
        links.control(0, Control { text: String::new(), bytes: vec![0; 64 << 20].into() }).unwrap();

        let (registry, over) = (RecorderRegistry::new(Tier::Off, 0), Flag::default());
        std::thread::scope(|scope| {
            // Also when an assertion fails, so that the scope does not wait for the thread for ever.
            let _over = SetAtEnd(&over);
            scope.spawn(|| {
                heartbeat(&registry, "worker-0@a", &links, &over, || {
                    made.fetch_add(1, SeqCst);
                })
            });
            std::thread::sleep(6 * HEARTBEAT);
            assert_eq!(beats.load(SeqCst), 1, "the first beat is in line, and none is made behind it");

            // The caller reads from now on, and the beats go on. The wait is shorter than the silence that ends a
            // connection, because this caller writes nothing.
            std::thread::spawn(move || std::io::copy(&mut caller, &mut std::io::sink()));
            let start = Instant::now();
            while beats.load(SeqCst) < 3 && start.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(GLANCE);
            }
            links.shutdown(Duration::ZERO);
        });
        assert!(beats.load(SeqCst) >= 3, "{} beats", beats.load(SeqCst));
    }

    #[test]
    fn a_healthcheck_says_whether_something_listens() {
        // Bound and closed again, so that the port is free.
        let port = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap().local_addr().unwrap().port();
        let patience = Duration::from_secs(2);
        assert!(!healthcheck("127.0.0.1", port, patience));
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        assert!(healthcheck("127.0.0.1", listener.local_addr().unwrap().port(), patience));
    }
}
