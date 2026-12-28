//! The global allocator of a process that runs the engine.
//!
//! The memory limit is a promise about resident memory, and an allocator that keeps what is freed breaks it. Pixels are
//! allocated by one thread and freed by another, and mimalloc then holds such blocks until the first thread asks for
//! memory again. So it gets only blocks that are small together, those below 64 KiB. The others are mapped from the
//! operating system:
//!
//! - From 1 MiB on, a block goes back as soon as it is freed. `DESIGN.md` has the measurements behind the number.
//! - Below that, a freed block waits in [`KEPT`] for the next one of its size, because the columns of a table need
//!   such blocks again at once. What exceeds [`KEPT_BYTES`] goes back.
//!
//! Mapped blocks are counted. Counting the small ones too would make all threads write to one counter all the time.

use std::alloc::{GlobalAlloc, Layout};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicI64, AtomicPtr, Ordering::*};

use mimalloc::MiMalloc;

const MAPPED: usize = 64 << 10;
const RETURNED: usize = 1 << 20;
const PAGE: usize = 4096;

/// The most that waits in [`KEPT`]. It is resident and nobody has paid for it, so it must be small beside any limit.
/// With twice as much the Parquet job was no faster; with nothing it took 1.6 times as long.
const KEPT_BYTES: i64 = 16 << 20;
/// There are four sizes between a power of two and the next.
const SIZES: usize = 17;
const SLOTS: usize = 64;

/// Freed blocks, per size. A slot is taken or filled by one atomic exchange, so no thread ever waits here.
static KEPT: [[AtomicPtr<u8>; SLOTS]; SIZES] = [const { [const { AtomicPtr::new(null_mut()) }; SLOTS] }; SIZES];
static WAITING: AtomicI64 = AtomicI64::new(0);

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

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

fn count(change: i64) {
    let live = LIVE.fetch_add(change, Relaxed) + change;
    if change > 0 {
        PEAK.fetch_max(live, Relaxed);
    }
}

fn is_mapped(layout: &Layout) -> bool {
    layout.size() >= MAPPED && layout.align() <= PAGE
}

/// The place in [`KEPT`] for blocks of `bytes`, and the size that all blocks there have. `None` if such a block goes
/// back when it is freed.
fn size(bytes: usize) -> Option<(usize, usize)> {
    if bytes >= RETURNED {
        return None;
    }
    let last = bytes - 1;
    let power = last.ilog2() as usize;
    let quarter = last >> (power - 2);
    // 64 KiB is the last of the sizes that begin above 32 KiB.
    Some(((power - 15) * 4 + quarter - 7, (quarter + 1) << (power - 2)))
}

/// A block for `bytes`, and whether all of it is zero.
fn take(bytes: usize) -> (*mut u8, bool) {
    let Some((place, size)) = size(bytes) else { return (map(bytes), true) };
    for slot in &KEPT[place] {
        // The look before saves the exchange for empty slots.
        if !slot.load(Relaxed).is_null() {
            let block = slot.swap(null_mut(), Acquire);
            if !block.is_null() {
                WAITING.fetch_sub(size as i64, Relaxed);
                return (block, false);
            }
        }
    }
    (map(size), true)
}

/// # Safety
///
/// `block` is from [`take`] with the same `bytes`, and nobody uses it any more.
unsafe fn give_back(block: *mut u8, bytes: usize) {
    let kept = size(bytes);
    if let Some((place, size)) = kept {
        if WAITING.fetch_add(size as i64, Relaxed) + size as i64 <= KEPT_BYTES {
            for slot in &KEPT[place] {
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
            count(layout.size() as i64);
            return take(layout.size()).0;
        }
        // SAFETY: the caller's promises are passed on, here and below.
        unsafe { MiMalloc.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if is_mapped(&layout) {
            count(layout.size() as i64);
            let (block, is_zero) = take(layout.size());
            if !is_zero {
                // SAFETY: the block has at least this size.
                unsafe { block.write_bytes(0, layout.size()) };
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
        for bytes in (MAPPED..RETURNED).step_by(1000).chain([MAPPED, MAPPED + 1, RETURNED - 1]) {
            let (place, room) = size(bytes).unwrap();
            assert!(place < SIZES && room >= bytes && room <= bytes + bytes / 4 && room % PAGE == 0, "{bytes}: {room}");
            assert!(bytes < last.1 || (place, room) >= last, "{bytes}");
            last = (place, room);
        }
        assert_eq!((size(MAPPED), size(RETURNED - 1)), (Some((0, MAPPED)), Some((SIZES - 1, RETURNED))));
        assert_eq!(size(RETURNED), None);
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

            for size in [100_000, 500_000, RETURNED] {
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
