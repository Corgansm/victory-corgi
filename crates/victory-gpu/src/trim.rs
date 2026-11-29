//! The driver's shader cache, out of our working set (the plan's MM3: ask
//! Windows to drop pages that are only read now and then).
//!
//! NVIDIA's driver maps its shader cache files for this program into our
//! process (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph`: a 16 GB and a 4 GB file
//! here) and reads them while it makes the device. That left 9 GB of them
//! resident in our working set for the run (`xfer\vmfiles.ps1`, run
//! 20261129-003747: 6.25 GB of the 16 GB file, 2.75 GB of the 4 GB one),
//! with 1.7 GB of the PC's 32 GB available and the title's own pages being
//! paged out instead.
//!
//! The pages are the file's and unchanged (the 16 GB file was last written
//! two days before), so they can leave our working set at no cost: they go
//! to the standby list, count as available, and come back with a soft
//! fault if the driver reads one again (from the disk only if Windows gave
//! the page to someone else meanwhile). Nothing about their contents
//! changes. `VirtualUnlock` on pages that were never locked takes them out
//! of the working set, which is what is asked here.
//!
//! A thread of its own looks for those mappings a while after the device
//! is made, and again every so often (the driver may map more), and takes
//! them out in 64 MiB steps (a call over gigabytes holds up other threads'
//! memory calls for its length). `VICTORY_TRIM_DRIVER_CACHE=0`: off.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery, VirtualUnlock};
use windows_sys::Win32::System::ProcessStatus::{K32GetMappedFileNameW, K32QueryWorkingSetEx};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Our own allocations lie at or above 1 TiB; the title's below.
const HOST: usize = 1 << 40;
const STEP: usize = 64 << 20;

fn on() -> bool {
    std::env::var_os("VICTORY_TRIM_DRIVER_CACHE").is_none_or(|v| v != "0")
}

/// Bytes of the cache's mappings found, and taken out of the working set
/// at the last pass (sampled: one page per 64 KiB was resident before).
static MAPPED: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicU64 = AtomicU64::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);

/// With diagnostics, every third pass: the title memory of the textures it
/// placed there, with a host copy now and without one: textures, bytes
/// (overlaps counted once), and bytes in our working set through the
/// title's own view (sampled). What step MM3's release of texture sources
/// would act on.
#[cfg(feature = "diagnostics")]
static TEXTURES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Starts the thread, once; the host device was just made.
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory driver cache trim".into()).spawn(|| {
            // The driver reads its cache while the device is made and while
            // the first pipelines are; the first pass waits for that.
            std::thread::sleep(std::time::Duration::from_secs(60));
            let mut found: Vec<(usize, usize)> = Vec::new();
            let mut pass = 0u64;
            loop {
                if pass % 6 == 0 {
                    found = mappings();
                    MAPPED.store(found.iter().map(|r| r.1 as u64).sum(), Relaxed);
                }
                #[cfg(feature = "diagnostics")]
                if pass % 3 == 0 {
                    measure_textures();
                }
                let mut trimmed = 0u64;
                for &(base, size) in &found {
                    trimmed += trim(base, size);
                }
                TRIMMED.store(trimmed, Relaxed);
                PASSES.fetch_add(1, Relaxed);
                if pass == 0 {
                    tracing::info!(
                        regions = found.len(),
                        mapped_mb = MAPPED.load(Relaxed) >> 20,
                        trimmed_mb = trimmed >> 20,
                        "the driver's shader cache taken out of our working set (VICTORY_TRIM_DRIVER_CACHE)"
                    );
                }
                pass += 1;
                std::thread::sleep(std::time::Duration::from_secs(10));
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(%e, "no thread to trim the driver's shader cache");
        }
    });
}

/// The line for the log, every few seconds: the cache's mappings, what the
/// last pass took out of the working set (it came back since), and the
/// PC's memory available.
#[cfg(feature = "diagnostics")]
pub(crate) fn line() {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    if !on() {
        return;
    }
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    tracing::info!(
        "the driver's shader cache (VICTORY_TRIM_DRIVER_CACHE): {} MB mapped into us, {} MB of it back in our working set at the last pass, {} passes; the PC has {} MB available",
        MAPPED.load(Relaxed) >> 20,
        TRIMMED.load(Relaxed) >> 20,
        PASSES.load(Relaxed),
        m.ullAvailPhys >> 20
    );
    let t = TEXTURES.each_ref().map(|a| a.load(Relaxed));
    tracing::info!(
        "the title's placed textures in its memory (MM3): with a host copy {} textures, {} MB, {} MB of it in our working set; without one {} textures, {} MB, {} MB in it",
        t[0],
        t[1] >> 20,
        t[2] >> 20,
        t[3],
        t[4] >> 20,
        t[5] >> 20
    );
}

/// See [`TEXTURES`].
#[cfg(feature = "diagnostics")]
fn measure_textures() {
    let spans = crate::resource::placed_spans();
    for (k, copied) in [(0, true), (3, false)] {
        let mut these: Vec<(u64, u64)> = spans.iter().filter(|s| s.2 == copied && s.1 != 0).map(|s| (s.0, s.0 + s.1)).collect();
        let count = these.len() as u64;
        these.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (a, b) in these {
            match merged.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        let bytes: u64 = merged.iter().map(|m| m.1 - m.0).sum();
        let resident: u64 = merged.iter().map(|&(a, b)| resident_weighted(a as usize, b as usize)).sum();
        TEXTURES[k].store(count, Relaxed);
        TEXTURES[k + 1].store(bytes, Relaxed);
        TEXTURES[k + 2].store(resident, Relaxed);
    }
}

/// Bytes of `[from, to)` in our working set: one page asked per 64 KiB,
/// each standing for the bytes up to the next one asked.
#[cfg(feature = "diagnostics")]
fn resident_weighted(from: usize, to: usize) -> u64 {
    const SAMPLE: usize = 64 << 10;
    let mut asked: Vec<[usize; 2]> = (from..to).step_by(SAMPLE).map(|a| [a, 0]).collect();
    if asked.is_empty() {
        return 0;
    }
    // SAFETY: our own process; `asked` holds that many entries of two
    // words each, as the call fills them in.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32) } != 0;
    if !ok {
        return 0;
    }
    asked.iter().filter(|a| a[1] & 1 != 0).map(|a| (to - a[0]).min(SAMPLE) as u64).sum()
}

/// The regions of our address space that map the driver's shader cache
/// files: base and bytes, committed only.
fn mappings() -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    let mut at = HOST;
    let mut name = vec![0u16; 1024];
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let (base, size) = (info.BaseAddress as usize, info.RegionSize);
        if size == 0 {
            break;
        }
        if info.State == MEM_COMMIT && info.Type == MEM_MAPPED {
            // SAFETY: our own process; a buffer of the length given.
            let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), base as *const _, name.as_mut_ptr(), name.len() as u32) };
            if n != 0 && is_driver_cache(&String::from_utf16_lossy(&name[..n as usize])) {
                found.push((base, size));
            }
        }
        match base.checked_add(size) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    found
}

/// Whether a mapped file is the driver's shader cache.
fn is_driver_cache(path: &str) -> bool {
    let path = path.to_ascii_lowercase();
    path.contains("\\nvidia\\dxcache\\") && path.ends_with(".nvph")
}

/// Takes `[base, base + size)` out of our working set in steps; returns
/// the bytes that were resident before (one page asked per 64 KiB).
fn trim(base: usize, size: usize) -> u64 {
    let mut resident = 0u64;
    let mut at = base;
    let end = base + size;
    while at < end {
        let n = STEP.min(end - at);
        resident += resident_of(at, n);
        // The region may have been unmapped since it was found: a pass
        // over memory that is not there fails and does nothing.
        // SAFETY: only the working set changes, not the memory.
        unsafe { VirtualUnlock(at as *const _, n) };
        at += n;
        std::thread::yield_now();
    }
    resident
}

/// Bytes of `[at, at + len)` in our working set, one page asked per 64 KiB.
fn resident_of(at: usize, len: usize) -> u64 {
    const SAMPLE: usize = 64 << 10;
    let mut asked: Vec<[usize; 2]> = (0..len.div_ceil(SAMPLE)).map(|i| [at + i * SAMPLE, 0]).collect();
    // SAFETY: our own process; `asked` holds that many entries of two
    // words each, as the call fills them in.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32) } != 0;
    if !ok {
        return 0;
    }
    asked.iter().filter(|a| a[1] & 1 != 0).count() as u64 * SAMPLE as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_driver_cache_is_told_apart() {
        assert!(is_driver_cache(r"\Device\HarddiskVolume7\Users\Corgan\AppData\Local\NVIDIA\DXCache\fc52a9ddd953f4b6.nvph"));
        assert!(!is_driver_cache(r"\Device\HarddiskVolume2\victory-data\cache-highram\pipelines\host-pipelines.bin"));
        assert!(!is_driver_cache(r"\Device\HarddiskVolume7\Users\Corgan\AppData\Local\D3DSCache\8f20dd577a76e07b\x.dxcache-shm"));
    }
}
