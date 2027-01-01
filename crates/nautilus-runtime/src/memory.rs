//! What the operating system says about this process and this machine.

fn rusage() -> Option<libc::rusage> {
    // SAFETY: `getrusage` fills in the struct on success.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        (libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0).then_some(usage)
    }
}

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
        return pages.saturating_mul(page_bytes());
    }
    peak_resident_bytes()
}

/// The largest resident size of this process so far, as the operating system has recorded it.
///
/// macOS records too much when many threads map and unmap memory: a program that never had more than 64 MB mapped got
/// a peak of 65 to 160 MB, the more the busier the machine was. It can also be a few percent below the
/// largest sample of [`resident_bytes`]. Samples in turn can miss a short peak, so a limit is kept only if both say so.
pub fn peak_resident_bytes() -> u64 {
    let Some(usage) = rusage() else { return 0 };
    let rss = u64::try_from(usage.ru_maxrss).unwrap_or(0);
    // macOS counts bytes, Linux KiB.
    rss.saturating_mul(if cfg!(target_os = "macos") { 1 } else { 1024 })
}

/// What this process has used of the CPU so far, in microseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cpu {
    /// CPU time of all its threads in its own code.
    pub user: u64,
    /// CPU time of all its threads in the kernel, which worked for them: reading sockets and files, mapping memory.
    pub kernel: u64,
    /// How long the threads of its container were kept from running because the container had used up its CPU
    /// limit. `None` where nothing counts this: outside Linux, without a container, and in a container whose
    /// control group is of version 1.
    pub throttled: Option<u64>,
}

/// See [`Cpu`]. A run takes the difference of two readings.
pub fn cpu() -> Cpu {
    let Some(usage) = rusage() else { return Cpu::default() };
    let micros = |time: libc::timeval| {
        let secs = u64::try_from(time.tv_sec).unwrap_or(0);
        let usec = u64::try_from(time.tv_usec).unwrap_or(0);
        secs.saturating_mul(1_000_000).saturating_add(usec)
    };
    Cpu { user: micros(usage.ru_utime), kernel: micros(usage.ru_stime), throttled: throttled_micros() }
}

fn throttled_micros() -> Option<u64> {
    // A container sees its own control group at this path. On a machine without one the file is that of the whole
    // machine, which has no such line.
    #[cfg(target_os = "linux")]
    if let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/cpu.stat") {
        return text.lines().find_map(|line| line.strip_prefix("throttled_usec ")?.trim().parse().ok());
    }
    None
}

/// Memory of the machine, for the limit of a run that sets none.
pub fn machine_bytes() -> u64 {
    // SAFETY: `sysconf` only reads.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    u64::try_from(pages).unwrap_or(0).saturating_mul(page_bytes())
}

fn page_bytes() -> u64 {
    // SAFETY: `sysconf` only reads.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(size).unwrap_or(4096)
}
