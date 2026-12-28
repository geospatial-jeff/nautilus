//! What the operating system says about this process and this machine.

/// Bytes of this process that are in memory now. This is what the limit has to leave room for before a run starts:
/// the Python interpreter, its libraries and whatever the user holds.
pub fn resident_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: the call fills in a struct of the version it is asked for.
        unsafe {
            let mut usage: libc::rusage_info_v4 = std::mem::zeroed();
            let to = (&raw mut usage).cast();
            if libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, to) == 0 {
                return usage.ri_resident_size.max(usage.ri_phys_footprint);
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(text) = std::fs::read_to_string("/proc/self/statm")
        && let Some(pages) = text.split(' ').nth(1).and_then(|n| n.parse::<u64>().ok())
    {
        return pages * page_bytes();
    }
    peak_resident_bytes()
}

/// The largest resident size of this process so far, as the operating system has recorded it.
///
/// macOS records too much when many threads map and unmap memory: a program that never had more than 64 MB mapped got
/// a peak of 65 to 160 MB, the more the busier the machine was. It can also be a few percent below the
/// largest sample of [`resident_bytes`]. Samples in turn can miss a short peak, so a limit is kept only if both say so.
pub fn peak_resident_bytes() -> u64 {
    // SAFETY: `getrusage` fills in the struct.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        usage
    };
    // macOS counts bytes, Linux KiB.
    usage.ru_maxrss as u64 * if cfg!(target_os = "macos") { 1 } else { 1024 }
}

/// Memory of the machine, for the limit of a run that sets none.
pub fn machine_bytes() -> u64 {
    // SAFETY: `sysconf` only reads.
    unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) as u64 * page_bytes() }
}

fn page_bytes() -> u64 {
    // SAFETY: `sysconf` only reads.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
}
