//! The global allocator of a process that runs the engine.
//!
//! Blocks of 1 MiB and more come from the operating system and go back to it at once, so that what is freed is not
//! resident; the memory limit is a promise about resident memory. `DESIGN.md` has the measurements behind the number.
//! All others come from mimalloc.
//!
//! Blocks of 64 KiB and more are counted. Counting every small one would make all threads write to one counter.

use std::alloc::{GlobalAlloc, Layout};
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

use mimalloc::MiMalloc;

const MAPPED: usize = 1 << 20;
const COUNTED: usize = 64 << 10;
const PAGE: usize = 4096;

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

/// Declare it with `#[global_allocator]`; only a binary or `nautilus-py` can.
pub struct Allocator;

/// The most bytes that were allocated at one time since [`reset_peak`].
pub fn peak() -> u64 {
    PEAK.load(Relaxed).max(0) as u64
}

/// Starts a new measurement of [`peak`].
pub fn reset_peak() {
    PEAK.store(LIVE.load(Relaxed), Relaxed);
}

fn count(bytes: usize) {
    if bytes >= COUNTED {
        PEAK.fetch_max(LIVE.fetch_add(bytes as i64, Relaxed) + bytes as i64, Relaxed);
    }
}

fn is_mapped(layout: &Layout) -> bool {
    layout.size() >= MAPPED && layout.align() <= PAGE
}

fn map(bytes: usize) -> *mut u8 {
    let (access, kind) = (libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON);
    // SAFETY: a new anonymous mapping touches no memory that exists.
    let block = unsafe { libc::mmap(std::ptr::null_mut(), bytes, access, kind, -1, 0) };
    if block == libc::MAP_FAILED { std::ptr::null_mut() } else { block.cast() }
}

// SAFETY: a block is freed the way it was made, because both ways are chosen by its layout alone, which the caller
// must repeat. `realloc` is the default: allocate, copy, free.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller's promises are passed on.
        if is_mapped(&layout) { map(layout.size()) } else { unsafe { MiMalloc.alloc(layout) } }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: as above. A new mapping is zero.
        if is_mapped(&layout) { map(layout.size()) } else { unsafe { MiMalloc.alloc_zeroed(layout) } }
    }
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if layout.size() >= COUNTED {
            LIVE.fetch_sub(layout.size() as i64, Relaxed);
        }
        if is_mapped(&layout) {
            // SAFETY: `map` made it with this size.
            unsafe { libc::munmap(block.cast(), layout.size()) };
        } else {
            // SAFETY: mimalloc made it with this layout.
            unsafe { MiMalloc.dealloc(block, layout) }
        }
    }
    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller promises that `size` with this alignment is a valid layout.
        let wanted = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        if !is_mapped(&layout) && !is_mapped(&wanted) {
            if layout.size() >= COUNTED {
                LIVE.fetch_sub(layout.size() as i64, Relaxed);
            }
            count(size);
            // SAFETY: mimalloc made it and makes the new one.
            return unsafe { MiMalloc.realloc(block, layout, size) };
        }
        // SAFETY: the new block is separate, and both hold the bytes that are copied.
        unsafe {
            let new = self.alloc(wanted);
            if !new.is_null() {
                std::ptr::copy_nonoverlapping(block, new, layout.size().min(size));
                self.dealloc(block, layout);
            }
            new
        }
    }
}
