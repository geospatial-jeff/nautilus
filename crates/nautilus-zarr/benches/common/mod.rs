//! Two programs that take turns in one process, compared by the thread time that each piece of the work takes.

use bytes::Bytes;
use nautilus_core::{ReadRange, Split};
use std::os::unix::fs::FileExt;

/// Turns per piece of the work.
const ROUNDS: usize = 15;

fn thread_seconds() -> f64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the call writes to `time` and nothing else.
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) }, 0);
    time.tv_sec as f64 + time.tv_nsec as f64 / 1e9
}

/// Runs both programs on each of `pieces`, in turns, and compares the shortest time that each took for it. The
/// shortest is the one that no other process and no slow core has disturbed. Ends the process with an error if ours
/// takes more than `allowed` times the time of the loop.
pub fn compare(
    pieces: usize,
    cells: usize,
    allowed: f64,
    mut ours: impl FnMut(usize),
    mut the_loop: impl FnMut(usize),
) {
    let mut best = vec![[f64::INFINITY; 2]; pieces];
    for round in 0..ROUNDS {
        for (piece, best) in best.iter_mut().enumerate() {
            for turn in [round % 2, 1 - round % 2] {
                let start = thread_seconds();
                if turn == 0 {
                    ours(piece)
                } else {
                    the_loop(piece)
                }
                best[turn] = best[turn].min(thread_seconds() - start);
            }
        }
    }
    let [ours, the_loop] = [0, 1].map(|turn| best.iter().map(|best| best[turn]).sum::<f64>());
    let per_cell = |seconds: f64| seconds * 1e9 / cells as f64;
    let ratio = ours / the_loop;
    println!(
        "thread ns per cell: decoder {:.3}, loop {:.3}; ratio {ratio:.3}, allowed {allowed}",
        per_cell(ours),
        per_cell(the_loop)
    );
    if ratio > allowed {
        std::process::exit(1);
    }
}

/// Reads the bytes of a split from local files as the store does.
pub fn fetch(split: &Split) -> Vec<Bytes> {
    let read = |read: &ReadRange| {
        let file = std::fs::File::open(&*read.object).unwrap();
        let range = read.range.clone().unwrap_or(0..file.metadata().unwrap().len());
        let mut bytes = vec![0; (range.end - range.start) as usize];
        file.read_exact_at(&mut bytes, range.start).unwrap();
        Bytes::from(bytes)
    };
    split.reads.iter().map(read).collect()
}
