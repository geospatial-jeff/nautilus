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

/// Memory available to this process, for the limit of a run that sets none.
///
/// On Linux inside a container, returns the smaller of the host RAM and the cgroup v2 (`memory.max`) or cgroup v1
/// (`memory.limit_in_bytes`) limit so processes without an explicit `--memory` flag do not OOM against host RAM.
pub fn machine_bytes() -> u64 {
    let host = host_bytes();
    #[cfg(target_os = "linux")]
    if let Some(limit) = linux_cgroup_memory_limit(host) {
        return limit.min(host);
    }
    host
}

fn host_bytes() -> u64 {
    // SAFETY: `sysconf` only reads.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    u64::try_from(pages).unwrap_or(0).saturating_mul(page_bytes())
}

fn page_bytes() -> u64 {
    // SAFETY: `sysconf` only reads.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(size).unwrap_or(4096)
}

/// Parses a cgroup v2 `memory.max` file: numeric bytes, or `None` for `"max"` / empty / zero.
#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_v2_max(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    trimmed.parse::<u64>().ok().filter(|&n| n > 0)
}

/// Parses a cgroup v1 `memory.limit_in_bytes` file, ignoring unlimited kernel sentinels (`>= host` or `>= 1 << 60`).
#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_v1_limit(text: &str, host: u64) -> Option<u64> {
    let value = text.trim().parse::<u64>().ok().filter(|&n| n > 0)?;
    // Linux cgroup v1 uses PAGE_COUNTER_MAX (~9.2e18, or near i64::MAX) when no limit is set.
    const UNLIMITED_THRESHOLD: u64 = 1 << 60;
    if value >= UNLIMITED_THRESHOLD || (host > 0 && value >= host) {
        return None;
    }
    Some(value)
}

/// Extracts the cgroup v2 relative path from `/proc/self/cgroup` (line starting with `0::`).
#[cfg(any(target_os = "linux", test))]
fn parse_proc_cgroup_v2_path(proc_cgroup: &str) -> Option<&str> {
    proc_cgroup.lines().find_map(|line| {
        let path = line.strip_prefix("0::")?.trim();
        let rel = path.trim_start_matches('/');
        (!rel.is_empty()).then_some(rel)
    })
}

/// Extracts the cgroup v1 `memory` controller relative path from `/proc/self/cgroup`.
#[cfg(any(target_os = "linux", test))]
fn parse_proc_cgroup_v1_memory_path(proc_cgroup: &str) -> Option<&str> {
    proc_cgroup.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let _id = parts.next()?;
        let controllers = parts.next()?;
        let path = parts.next()?.trim();
        if controllers.split(',').any(|c| c == "memory") {
            let rel = path.trim_start_matches('/');
            (!rel.is_empty()).then_some(rel)
        } else {
            None
        }
    })
}

/// Reads the tightest container memory limit from Linux cgroup v2 or v1, if any.
#[cfg(target_os = "linux")]
fn linux_cgroup_memory_limit(host: u64) -> Option<u64> {
    fn consider(best: &mut Option<u64>, limit: Option<u64>) {
        if let Some(v) = limit {
            *best = Some(best.map_or(v, |cur| cur.min(v)));
        }
    }

    let proc_cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let mut best: Option<u64> = None;

    // cgroup v2: check container root `/sys/fs/cgroup/memory.max` and walk any subpath in `/proc/self/cgroup`.
    if let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") {
        consider(&mut best, parse_cgroup_v2_max(&text));
    }
    if let Some(rel) = parse_proc_cgroup_v2_path(&proc_cgroup) {
        let mut cur = std::path::PathBuf::from("/sys/fs/cgroup").join(rel);
        while cur.starts_with("/sys/fs/cgroup") {
            if let Ok(text) = std::fs::read_to_string(cur.join("memory.max")) {
                consider(&mut best, parse_cgroup_v2_max(&text));
            }
            if !cur.pop() || cur == std::path::Path::new("/sys/fs/cgroup") {
                break;
            }
        }
    }
    if best.is_some() {
        return best;
    }

    // cgroup v1 fallback: check `/sys/fs/cgroup/memory/memory.limit_in_bytes` and any memory controller subpath.
    if let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes") {
        consider(&mut best, parse_cgroup_v1_limit(&text, host));
    }
    if let Some(rel) = parse_proc_cgroup_v1_memory_path(&proc_cgroup) {
        let mut cur = std::path::PathBuf::from("/sys/fs/cgroup/memory").join(rel);
        while cur.starts_with("/sys/fs/cgroup/memory") {
            if let Ok(text) = std::fs::read_to_string(cur.join("memory.limit_in_bytes")) {
                consider(&mut best, parse_cgroup_v1_limit(&text, host));
            }
            if !cur.pop() || cur == std::path::Path::new("/sys/fs/cgroup/memory") {
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cgroup_v2_memory_max() {
        assert_eq!(parse_cgroup_v2_max("2147483648\n"), Some(2_147_483_648));
        assert_eq!(parse_cgroup_v2_max("max\n"), None);
        assert_eq!(parse_cgroup_v2_max("0\n"), None);
        assert_eq!(parse_cgroup_v2_max(""), None);
    }

    #[test]
    fn parses_cgroup_v1_limit_and_ignores_unlimited_sentinels() {
        let host = 16 * (1 << 30);
        assert_eq!(parse_cgroup_v1_limit("2147483648\n", host), Some(2_147_483_648));
        assert_eq!(parse_cgroup_v1_limit("9223372036854771712\n", host), None);
        assert_eq!(parse_cgroup_v1_limit(&format!("{host}\n"), host), None);
        assert_eq!(parse_cgroup_v1_limit("0", host), None);
    }

    #[test]
    fn parses_proc_self_cgroup_paths() {
        assert_eq!(parse_proc_cgroup_v2_path("0::/\n"), None);
        assert_eq!(
            parse_proc_cgroup_v2_path("0::/kubepods.slice/kubepods-burstable.slice/pod123.scope\n"),
            Some("kubepods.slice/kubepods-burstable.slice/pod123.scope")
        );
        let v1 = "12:cpuset:/\n8:memory:/kubepods/burstable/pod123\n4:cpu,cpuacct:/kubepods\n";
        assert_eq!(parse_proc_cgroup_v1_memory_path(v1), Some("kubepods/burstable/pod123"));
        assert_eq!(parse_proc_cgroup_v1_memory_path("0::/\n"), None);
    }
}
