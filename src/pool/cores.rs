//! # How many cores, and which are the faster ones
//!
//! A computation limited by memory wants one thread on each physical core, and where a CPU mixes fast cores with
//! efficiency ones, on each fast core only: the slower cores hold it back. So the pool's default thread count
//! ([`super::default_threads`]) needs to know both, and asks here.
//!
//! | system | physical cores | the faster ones |
//! |---|---|---|
//! | macOS | not asked (Apple silicon has one thread a core) | `sysctl hw.perflevel<N>.physicalcpu`: every level but the last |
//! | Linux | `/sys/devices/system/cpu/cpu<N>/topology` | Intel's hybrid chips by `/sys/devices/cpu_core`; ARM's by the cores' `cpu_capacity` |
//! | others | not known | not known |
//!
//! "Not known" leaves the pool its own rule. On Linux the files describe the whole machine, so they are trusted only
//! when the process may use all of it (a container or an affinity mask that allows fewer CPUs says nothing of which
//! cores those are).

use std::collections::BTreeSet;
use std::path::Path;

/// The cores of the CPU's faster kinds, where the system tells its kinds apart, or `None` where it does not (or
/// has one kind only, on Linux).
///
/// On macOS, Apple silicon lists its cores by performance level, the fastest first (`sysctl hw.nperflevels`,
/// `hw.perflevel<N>.physicalcpu`), and the last level is the efficiency cores: an M6 has 2 super and 4 performance
/// cores beside 6 efficiency ones, an M1 4 beside 4. The answer is the sum of every level but the last
/// (`faster_cores`). `None` on a Mac that reports no levels (Intel).
///
/// On Linux (`linux`, below): the performance cores of an Intel hybrid chip, or the cores above the lowest capacity of an
/// ARM chip with cores of several capacities.
///
/// Measured 2026-12-02 on an M6 (CPU only, Llama-3.2-1B Q4_K_M): generation 149 tokens/s on 6 threads, 146 on 8,
/// 134 on 12.
// Measured with llama.cpp f6d944f6d's llama-bench.
pub fn performance_cores() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        let levels = sysctl_u32("hw.nperflevels")? as usize;
        let counts: Option<Vec<usize>> =
            (0..levels).map(|l| sysctl_u32(&format!("hw.perflevel{l}.physicalcpu")).map(|n| n as usize)).collect();
        faster_cores(&counts?)
    }
    #[cfg(target_os = "linux")]
    {
        linux(Path::new("/sys/devices"), allowed_cpus()).and_then(|cores| cores.faster)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    None
}

/// The physical cores of the machine, where the system says (Linux), or `None`.
pub fn physical_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        linux(Path::new("/sys/devices"), allowed_cpus()).map(|cores| cores.physical)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// How many CPUs this process may run on.
#[cfg(target_os = "linux")]
fn allowed_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// What Linux says of the machine's cores.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
struct LinuxCores {
    /// Physical cores among the CPUs that are online.
    physical: usize,
    /// Of those, the cores of the faster kinds, where there are kinds.
    faster: Option<usize>,
}

/// The cores Linux describes under `devices` (`/sys/devices`), for a process allowed `allowed` CPUs; `None` if the
/// files are not there or not as expected, or the process may not use every CPU that is online.
///
/// - A physical core is a distinct pair of `topology/physical_package_id` and `topology/core_id` among the online
///   CPUs (`system/cpu/online`): two hardware threads of a core share both.
/// - An Intel hybrid chip registers its two kinds as devices of their own: `cpu_core/cpus` lists the CPUs of the
///   performance cores and `cpu_atom/cpus` those of the efficiency cores. The faster cores are the physical cores
///   among the first list.
/// - An ARM chip with cores of several kinds gives each CPU a `cpu_capacity` (1024 for the fastest). As on macOS,
///   every kind but the slowest counts: the cores whose capacity is above the lowest. One capacity, or none given,
///   is one kind.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn linux(devices: &Path, allowed: usize) -> Option<LinuxCores> {
    let read = |path: &str| std::fs::read_to_string(devices.join(path)).ok();
    let number = |path: String| read(&path)?.trim().parse::<i64>().ok();
    let online = cpu_list(&read("system/cpu/online")?)?;
    if online.is_empty() || online.len() != allowed {
        return None;
    }
    // Each online CPU's core, as (package, core).
    let mut core_of = Vec::with_capacity(online.len());
    for &cpu in &online {
        let package = number(format!("system/cpu/cpu{cpu}/topology/physical_package_id"))?;
        let core = number(format!("system/cpu/cpu{cpu}/topology/core_id"))?;
        core_of.push((cpu, (package, core)));
    }
    let cores_among = |keep: &dyn Fn(usize) -> bool| -> usize {
        core_of.iter().filter(|(cpu, _)| keep(*cpu)).map(|&(_, core)| core).collect::<BTreeSet<_>>().len()
    };
    let physical = cores_among(&|_| true);
    let hybrid = read("cpu_core/cpus").zip(read("cpu_atom/cpus"));
    let faster = if let Some((performance, _)) = hybrid {
        let performance: BTreeSet<usize> = cpu_list(&performance)?.into_iter().collect();
        Some(cores_among(&|cpu| performance.contains(&cpu)))
    } else {
        let capacities: Option<Vec<(usize, i64)>> =
            online.iter().map(|&cpu| Some((cpu, number(format!("system/cpu/cpu{cpu}/cpu_capacity"))?))).collect();
        capacities.and_then(|capacities| {
            let lowest = capacities.iter().map(|&(_, c)| c).min()?;
            let above: BTreeSet<usize> = capacities.iter().filter(|&&(_, c)| c > lowest).map(|&(cpu, _)| cpu).collect();
            (!above.is_empty()).then(|| cores_among(&|cpu| above.contains(&cpu)))
        })
    };
    Some(LinuxCores { physical, faster: faster.filter(|&n| n > 0 && n < physical) })
}

/// The CPUs of a list as Linux writes one (`0-3,8,10-11`), or `None` if it is not one.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|part| !part.is_empty()) {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let (first, last) = (first.trim().parse::<usize>().ok()?, last.trim().parse::<usize>().ok()?);
        if last < first || last - first > 4096 {
            return None;
        }
        cpus.extend(first..=last);
    }
    Some(cpus)
}

/// The sum of every performance level's cores but the last level's (the efficiency cores), given each level's
/// count, the fastest first; all of them where there is one level only. `None` for no levels, or a sum of 0.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
fn faster_cores(levels: &[usize]) -> Option<usize> {
    let faster = match levels {
        [] => return None,
        [only] => *only,
        [faster @ .., _efficiency] => faster.iter().sum(),
    };
    (faster > 0).then_some(faster)
}

/// An unsigned 32-bit `sysctl` value by name (macOS), or `None` where there is none of that name and size.
#[cfg(target_os = "macos")]
fn sysctl_u32(name: &str) -> Option<u32> {
    let name = std::ffi::CString::new(name).ok()?;
    let mut value: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    // SAFETY: `name` is a NUL-terminated string; `value` is `size` writable bytes, and `size` tells the call so (it
    // writes at most that many and sets `size` to what it wrote); no new value is set (null, 0).
    let status = unsafe {
        libc::sysctlbyname(name.as_ptr(), std::ptr::from_mut(&mut value).cast(), &mut size, std::ptr::null_mut(), 0)
    };
    (status == 0 && size == std::mem::size_of::<u32>()).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every performance level but the last counts: the efficiency cores are left out.
    #[test]
    fn the_faster_cores_are_every_level_but_the_last() {
        // An M6: 2 super, 4 performance, 6 efficiency. An M1: 4 and 4. One level only: all of it.
        assert_eq!(faster_cores(&[2, 4, 6]), Some(6));
        assert_eq!(faster_cores(&[4, 4]), Some(4));
        assert_eq!(faster_cores(&[8]), Some(8));
        assert_eq!(faster_cores(&[]), None);
        assert_eq!(faster_cores(&[0, 4]), None);
        // On this system: a count where it tells its cores apart, and never 0.
        assert_ne!(performance_cores(), Some(0));
    }

    /// A made-up `/sys/devices`: `cpus` gives each online CPU its (package, core) and, where given, its capacity;
    /// `hybrid` the lists of `cpu_core/cpus` and `cpu_atom/cpus`.
    fn sysfs(name: &str, cpus: &[(i64, i64, Option<i64>)], hybrid: Option<(&str, &str)>) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tensmath-cores-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let write = |path: String, text: String| {
            let path = dir.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        write("system/cpu/online".into(), format!("0-{}\n", cpus.len() - 1));
        for (cpu, &(package, core, capacity)) in cpus.iter().enumerate() {
            write(format!("system/cpu/cpu{cpu}/topology/physical_package_id"), format!("{package}\n"));
            write(format!("system/cpu/cpu{cpu}/topology/core_id"), format!("{core}\n"));
            if let Some(capacity) = capacity {
                write(format!("system/cpu/cpu{cpu}/cpu_capacity"), format!("{capacity}\n"));
            }
        }
        if let Some((core, atom)) = hybrid {
            write("cpu_core/cpus".into(), format!("{core}\n"));
            write("cpu_atom/cpus".into(), format!("{atom}\n"));
        }
        dir
    }

    #[test]
    fn linux_counts_physical_cores_and_the_faster_kinds() {
        let cores = |name: &str, cpus: &[(i64, i64, Option<i64>)], hybrid, allowed| {
            let dir = sysfs(name, cpus, hybrid);
            let found = linux(&dir, allowed);
            let _ = std::fs::remove_dir_all(&dir);
            found
        };
        // An i7-10700K: 8 cores of two threads each (CPU n and n + 8 share a core), one kind.
        let smt: Vec<_> = (0..16).map(|cpu| (0, cpu % 8, None)).collect();
        assert_eq!(cores("smt", &smt, None, 16), Some(LinuxCores { physical: 8, faster: None }));
        // The same in a container allowed 4 CPUs: the files say nothing of which.
        assert_eq!(cores("limited", &smt, None, 4), None);
        // An Intel hybrid chip, 8 performance cores of two threads (CPUs 0-15) and 8 efficiency cores (16-23).
        let hybrid: Vec<_> = (0..24).map(|cpu| (0, if cpu < 16 { cpu / 2 } else { cpu - 8 }, None)).collect();
        assert_eq!(
            cores("hybrid", &hybrid, Some(("0-15", "16-23")), 24),
            Some(LinuxCores { physical: 16, faster: Some(8) })
        );
        // ARM, one thread a core: 4 big and 4 little cores; then 1 prime, 3 big and 4 little; then 8 alike, with and
        // without capacities.
        let two: Vec<_> = (0..8).map(|cpu| (0, cpu, Some(if cpu < 4 { 512 } else { 1024 }))).collect();
        assert_eq!(cores("two", &two, None, 8), Some(LinuxCores { physical: 8, faster: Some(4) }));
        let three: Vec<_> =
            (0..8).map(|cpu| (0, cpu, Some([430, 430, 430, 430, 880, 880, 880, 1024][cpu as usize]))).collect();
        assert_eq!(cores("three", &three, None, 8), Some(LinuxCores { physical: 8, faster: Some(4) }));
        let alike: Vec<_> = (0..8).map(|cpu| (0, cpu, Some(1024))).collect();
        assert_eq!(cores("alike", &alike, None, 8), Some(LinuxCores { physical: 8, faster: None }));
        let plain: Vec<_> = (0..8).map(|cpu| (0, cpu, None)).collect();
        assert_eq!(cores("plain", &plain, None, 8), Some(LinuxCores { physical: 8, faster: None }));
        // Two packages whose cores share their numbers are different cores.
        let two_sockets: Vec<_> = (0..8).map(|cpu| (cpu / 4, cpu % 4, None)).collect();
        assert_eq!(cores("sockets", &two_sockets, None, 8), Some(LinuxCores { physical: 8, faster: None }));
        // No such files.
        assert_eq!(linux(Path::new("/nonexistent-tensmath"), 8), None);
    }

    #[test]
    fn cpu_lists_are_read_as_linux_writes_them() {
        assert_eq!(cpu_list("0-3,8,10-11\n"), Some(vec![0, 1, 2, 3, 8, 10, 11]));
        assert_eq!(cpu_list("5"), Some(vec![5]));
        assert_eq!(cpu_list(""), Some(vec![]));
        assert_eq!(cpu_list("3-1"), None);
        assert_eq!(cpu_list("a-b"), None);
    }
}
