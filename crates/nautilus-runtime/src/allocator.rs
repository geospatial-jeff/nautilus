//! The global allocator of a process that runs the engine.
//!
//! The memory limit is a promise about resident memory, and an allocator that keeps what is freed breaks it. Pixels are
//! allocated by one thread and freed by another, and mimalloc then holds such blocks until the first thread asks for
//! memory again. So it gets only blocks that are small together, those below 64 KiB. The others are mapped from the
//! operating system, and a freed one waits in [`KEPT`] for the next of its size, or goes back:
//!
//! - Between runs a few MB of blocks up to 1 MiB wait ([`KEPT_BYTES`]), and every other goes back at once.
//! - During a run a block of any size up to 64 MiB waits, as long as the mapped blocks and the waiting ones together
//!   stay within the bytes that the run's limit has for splits and state ([`keep_within`]). When a new block has to
//!   be mapped and they no longer do, waiting ones go back first.
//!
//! Mapped blocks are counted. Counting the small ones too would make all threads write to one counter all the time.

use std::alloc::{GlobalAlloc, Layout};
use std::ptr::null_mut;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicPtr, Ordering::*};

use mimalloc::MiMalloc;

const MAPPED: usize = 64 << 10;
/// A larger block waits only during a run.
const RETURNED: usize = 1 << 20;
/// A larger block never waits: few are freed in a run, and one would take the room of many others.
const LARGEST: usize = 64 << 20;
const PAGE: usize = 4096;

/// The most that waits between runs, and in a run whose limit leaves no room. It is resident and nobody has paid for
/// it, so it must be small beside any limit. With twice as much the Parquet job was no faster; with nothing it took
/// 1.6 times as long.
const KEPT_BYTES: i64 = 16 << 20;
/// There are four sizes between a power of two and the next.
const SIZES: usize = 41;
const SLOTS: usize = 128;
/// The most bytes of one size that wait, so that blocks of a size that is not asked for again fill no more than this
/// of the room.
const BYTES_PER_SIZE: usize = 64 << 20;

/// Freed blocks, per size. A slot is taken or filled by one atomic exchange, so no thread ever waits here.
static KEPT: [[AtomicPtr<u8>; SLOTS]; SIZES] = [const { [const { AtomicPtr::new(null_mut()) }; SLOTS] }; SIZES];
static WAITING: AtomicI64 = AtomicI64::new(0);

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

/// What [`LIVE`] and [`WAITING`] may be together during a run, or [`NO_RUN`].
static CEILING: AtomicI64 = AtomicI64::new(NO_RUN);
const NO_RUN: i64 = -1;
/// How many runs are under way, which only [`keep_within`] and the end of a run change.
static RUNS: Mutex<u32> = Mutex::new(0);

/// Declare it with `#[global_allocator]`; only a binary or `nautilus-py` can.
pub struct Allocator;

/// Bytes that are allocated now, in blocks of 64 KiB and more; 0 unless [`Allocator`] is the allocator of the process.
pub fn live() -> u64 {
    LIVE.load(Relaxed).max(0) as u64
}

/// The most of [`live`] since [`reset_peak`].
pub fn peak() -> u64 {
    PEAK.load(Relaxed).max(0) as u64
}

/// Starts a new measurement of [`peak`].
pub fn reset_peak() {
    PEAK.store(LIVE.load(Relaxed), Relaxed);
}

/// A run that lets freed blocks wait. When it is dropped they go back, down to what waits between runs.
pub struct Keeping(());

/// Lets freed blocks wait for the next of their size during the run that begins. `room` is what the memory limit of
/// the run has beside its fixed bytes, for splits and state: the blocks that are mapped from now on and those that
/// wait stay within it together.
///
/// If several runs are under way in one process, the smallest room counts for all of them until the last has ended.
pub fn keep_within(room: u64) -> Keeping {
    let ceiling = LIVE.load(Relaxed).max(0) + room.min(i64::MAX as u64 / 2) as i64;
    let mut runs = RUNS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let lowest = if *runs == 0 { ceiling } else { ceiling.min(CEILING.load(Relaxed)) };
    CEILING.store(lowest, Relaxed);
    *runs += 1;
    Keeping(())
}

impl Drop for Keeping {
    fn drop(&mut self) {
        let last = {
            let mut runs = RUNS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            *runs -= 1;
            let last = *runs == 0;
            if last {
                CEILING.store(NO_RUN, Relaxed);
            }
            last
        };
        if last {
            give_up(|size| size <= RETURNED && WAITING.load(Relaxed) <= KEPT_BYTES);
        }
    }
}

fn count(change: i64) {
    let live = LIVE.fetch_add(change, Relaxed) + change;
    if change > 0 {
        PEAK.fetch_max(live, Relaxed);
    }
}

fn is_mapped(layout: &Layout) -> bool {
    layout.size() >= MAPPED && layout.align() <= PAGE
}

/// The place in [`KEPT`] for blocks of `bytes`, and the size that all blocks there have. `None` for a block that
/// never waits.
fn size(bytes: usize) -> Option<(usize, usize)> {
    if bytes > LARGEST {
        return None;
    }
    let last = bytes - 1;
    let power = last.ilog2() as usize;
    let quarter = last >> (power - 2);
    // 64 KiB is the last of the sizes that begin above 32 KiB.
    Some(((power - 15) * 4 + quarter - 7, (quarter + 1) << (power - 2)))
}

/// The size of the blocks at a place of [`KEPT`].
fn size_at(place: usize) -> usize {
    let (power, quarter) = (place.div_ceil(4) + 15, (place + 3) % 4 + 4);
    (quarter + 1) << (power - 2)
}

/// The slots of [`KEPT`] that blocks of `size` may fill.
fn slots(place: usize, size: usize) -> &'static [AtomicPtr<u8>] {
    &KEPT[place][..(BYTES_PER_SIZE / size).clamp(1, SLOTS)]
}

/// Whether a freed block of `size` may wait, when `waiting` bytes would wait with it.
fn may_wait(size: usize, waiting: i64) -> bool {
    (size <= RETURNED && waiting <= KEPT_BYTES) || LIVE.load(Relaxed) + waiting <= CEILING.load(Relaxed)
}

/// Gives waiting blocks back to the operating system, the largest first, until `is_enough` says of the size it has
/// come to that no more of them need to go.
fn give_up(is_enough: impl Fn(usize) -> bool) {
    for place in (0..SIZES).rev() {
        let size = size_at(place);
        for slot in slots(place, size) {
            if is_enough(size) {
                break;
            }
            if !slot.load(Relaxed).is_null() {
                let block = slot.swap(null_mut(), Acquire);
                if !block.is_null() {
                    WAITING.fetch_sub(size as i64, Relaxed);
                    // SAFETY: `take` has mapped it with this size, and whoever takes it out of its slot owns it.
                    unsafe { libc::munmap(block.cast(), size) };
                }
            }
        }
    }
}

/// Before a block is mapped during a run: what waits goes back until the mapped blocks and the waiting ones fit
/// below the ceiling again. The new block is counted already.
fn make_room() {
    let ceiling = CEILING.load(Relaxed);
    let fits = || WAITING.load(Relaxed) <= KEPT_BYTES.max(ceiling - LIVE.load(Relaxed));
    if ceiling != NO_RUN && !fits() {
        give_up(|_| fits());
    }
}

/// A block for `bytes`, and whether all of it is zero.
fn take(bytes: usize) -> (*mut u8, bool) {
    let Some((place, size)) = size(bytes) else { return (map(bytes), true) };
    for slot in slots(place, size) {
        // The look before saves the exchange for empty slots.
        if !slot.load(Relaxed).is_null() {
            let block = slot.swap(null_mut(), Acquire);
            if !block.is_null() {
                WAITING.fetch_sub(size as i64, Relaxed);
                return (block, false);
            }
        }
    }
    make_room();
    (map(size), true)
}

/// # Safety
///
/// `block` is from [`take`] with the same `bytes`, and nobody uses it any more.
unsafe fn give_back(block: *mut u8, bytes: usize) {
    let kept = size(bytes);
    if let Some((place, size)) = kept {
        if may_wait(size, WAITING.fetch_add(size as i64, Relaxed) + size as i64) {
            for slot in slots(place, size) {
                if slot.load(Relaxed).is_null() && slot.compare_exchange(null_mut(), block, Release, Relaxed).is_ok() {
                    return;
                }
            }
        }
        WAITING.fetch_sub(size as i64, Relaxed);
    }
    // SAFETY: `take` has mapped it with this size.
    unsafe { libc::munmap(block.cast(), kept.map_or(bytes, |(_, size)| size)) };
}

fn map(bytes: usize) -> *mut u8 {
    let (access, kind) = (libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON);
    // SAFETY: a new anonymous mapping touches no memory that exists.
    let block = unsafe { libc::mmap(null_mut(), bytes, access, kind, -1, 0) };
    if block == libc::MAP_FAILED { null_mut() } else { block.cast() }
}

// SAFETY: a block is freed the way it was made, because both ways are chosen by its layout alone, which the caller
// must repeat.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if is_mapped(&layout) {
            let block = take(layout.size()).0;
            if !block.is_null() {
                count(layout.size() as i64);
            }
            return block;
        }
        // SAFETY: the caller's promises are passed on, here and below.
        unsafe { MiMalloc.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if is_mapped(&layout) {
            let (block, is_zero) = take(layout.size());
            if !block.is_null() {
                count(layout.size() as i64);
                if !is_zero {
                    // SAFETY: the block has at least this size.
                    unsafe { block.write_bytes(0, layout.size()) };
                }
            }
            return block;
        }
        unsafe { MiMalloc.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if is_mapped(&layout) {
            count(-(layout.size() as i64));
            return unsafe { give_back(block, layout.size()) };
        }
        unsafe { MiMalloc.dealloc(block, layout) }
    }
    unsafe fn realloc(&self, block: *mut u8, layout: Layout, bytes: usize) -> *mut u8 {
        // SAFETY: the caller promises that `bytes` with this alignment is a valid layout.
        let wanted = unsafe { Layout::from_size_align_unchecked(bytes, layout.align()) };
        match (is_mapped(&layout), is_mapped(&wanted)) {
            (false, false) => return unsafe { MiMalloc.realloc(block, layout, bytes) },
            // It has room, because all blocks of a place have the same size.
            (true, true) if size(bytes).is_some() && size(bytes) == size(layout.size()) => {
                count(bytes as i64 - layout.size() as i64);
                return block;
            }
            _ => {}
        }
        // SAFETY: the new block is separate, and both hold the bytes that are copied.
        unsafe {
            let new = self.alloc(wanted);
            if !new.is_null() {
                std::ptr::copy_nonoverlapping(block, new, layout.size().min(bytes));
                self.dealloc(block, layout);
            }
            new
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::memory::resident_bytes;

    /// The tests that allocate take turns, because all allocations go into the same counters.
    static TURN: Mutex<()> = Mutex::new(());

    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, 64).unwrap()
    }

    #[test]
    fn every_size_has_a_place_with_room() {
        let mut last = (0, 0);
        for bytes in (MAPPED..LARGEST).step_by(1000).chain([MAPPED, MAPPED + 1, RETURNED, LARGEST - 1, LARGEST]) {
            let (place, room) = size(bytes).unwrap();
            assert!(place < SIZES && room >= bytes && room <= bytes + bytes / 4 && room % PAGE == 0, "{bytes}: {room}");
            assert!(bytes < last.1 || (place, room) >= last, "{bytes}");
            assert_eq!(size_at(place), room);
            last = (place, room);
        }
        assert_eq!((size(MAPPED), size(LARGEST)), (Some((0, MAPPED)), Some((SIZES - 1, LARGEST))));
        assert_eq!(size(LARGEST + 1), None);
    }

    #[test]
    fn blocks_keep_their_bytes_are_counted_and_go_back() {
        let _turn = TURN.lock();
        let live = || LIVE.load(Relaxed);
        reset_peak();
        // SAFETY: every block is used within its size and freed once, with the layout that it has then.
        unsafe {
            // Over both borders and back.
            let mut size = 100;
            let mut block = Allocator.alloc(layout(size));
            (0..size).for_each(|at| *block.add(at) = at as u8);
            let sizes = [MAPPED - 1, MAPPED, 900_000, 910_000, RETURNED, 3 * RETURNED + 5, RETURNED - 1, 5000, 1 << 21];
            for new in sizes.into_iter().chain([100]) {
                block = Allocator.realloc(block, layout(size), new);
                assert!((0..size.min(new)).all(|at| *block.add(at) == at as u8), "from {size} to {new}");
                (0..new).for_each(|at| *block.add(at) = at as u8);
                size = new;
                assert_eq!(live(), if size >= MAPPED { size as i64 } else { 0 });
            }
            Allocator.dealloc(block, layout(size));
            // A block that grows is there twice while it is copied.
            assert!(peak() >= 3 * RETURNED as u64 + 5, "{}", peak());

            // A block that was used before and one that was not.
            for size in [900_000, 2 * RETURNED] {
                let zeros = Allocator.alloc_zeroed(layout(size));
                assert!((0..size).all(|at| *zeros.add(at) == 0));
                Allocator.dealloc(zeros, layout(size));
            }

            for size in [100_000, 500_000, RETURNED, 3 * RETURNED] {
                let (before, all) = (resident_bytes(), 200 << 20);
                let blocks: Vec<_> = (0..all / size).map(|_| Allocator.alloc(layout(size))).collect();
                blocks.iter().for_each(|block| block.write_bytes(1, size));
                assert!(resident_bytes() >= before + all as u64 / 10 * 8);
                // From another thread, as the engine does it.
                let blocks: Vec<_> = blocks.into_iter().map(|block| block as usize).collect();
                std::thread::spawn(move || {
                    blocks.iter().for_each(|block| Allocator.dealloc(*block as *mut u8, layout(size)))
                })
                .join()
                .unwrap();
                let most = before + KEPT_BYTES as u64 + (10 << 20);
                assert!(resident_bytes() <= most, "{size}: {} from {before}", resident_bytes());
                assert!(WAITING.load(Relaxed) <= KEPT_BYTES);
            }
        }
        assert_eq!(live(), 0);
    }

    /// Blocks of 4 MiB, which go back at once between runs.
    #[test]
    fn during_a_run_blocks_wait_as_far_as_its_limit_has_room() {
        let _turn = TURN.lock();
        let (size, room) = (4 << 20, 64_usize << 20);
        let fill = |count: usize| -> Vec<usize> {
            // SAFETY: every block is written within its size.
            let block = || unsafe {
                let block = Allocator.alloc(layout(size));
                block.write_bytes(1, size);
                block as usize
            };
            (0..count).map(|_| block()).collect()
        };
        // SAFETY: every block is freed once, with the layout that it was made with.
        let free = |blocks: Vec<usize>| unsafe {
            blocks.into_iter().for_each(|block| Allocator.dealloc(block as *mut u8, layout(size)));
        };
        let before = resident_bytes();
        let waiting = || WAITING.load(Relaxed);
        let kept = waiting();

        free(fill(8));
        assert_eq!(waiting(), kept, "a block of 4 MiB waited between runs");

        let keeping = keep_within(room as u64);
        // What is freed waits, and the next blocks of the size are the same ones.
        let mut first = fill(8);
        free(first.clone());
        assert_eq!(waiting(), kept + 8 * size as i64);
        let mut again = fill(8);
        first.sort();
        again.sort();
        assert_eq!((&again, waiting()), (&first, kept));
        free(again);
        // More than the room: what does not fit goes back, when it is freed or when the next block is mapped.
        free(fill(32));
        assert!(LIVE.load(Relaxed) + waiting() <= CEILING.load(Relaxed));
        let most = fill(14);
        assert!(waiting() <= KEPT_BYTES.max(CEILING.load(Relaxed) - LIVE.load(Relaxed)), "{}", waiting());
        assert!(resident_bytes() <= before + room as u64 + KEPT_BYTES as u64 + (10 << 20), "{}", resident_bytes());
        free(most);

        drop(keeping);
        assert!(waiting() <= KEPT_BYTES, "{} bytes wait after the run", waiting());
        assert!(resident_bytes() <= before + KEPT_BYTES as u64 + (10 << 20), "{} from {before}", resident_bytes());
        assert_eq!(CEILING.load(Relaxed), NO_RUN);
    }

    /// Two threads must never get the same block.
    #[test]
    fn a_block_has_one_owner() {
        let _turn = TURN.lock();
        let work = |thread: u8| {
            for round in 0..20_000 {
                let layout = layout(MAPPED + (round % 7) * 9000);
                // SAFETY: the block is used within its size and freed once.
                unsafe {
                    let block = Allocator.alloc(layout);
                    block.write(thread);
                    block.add(layout.size() - 1).write(thread);
                    std::hint::spin_loop();
                    assert_eq!((block.read(), block.add(layout.size() - 1).read()), (thread, thread));
                    Allocator.dealloc(block, layout);
                }
            }
        };
        std::thread::scope(|scope| (0..8).for_each(|thread| drop(scope.spawn(move || work(thread)))));
    }
}
