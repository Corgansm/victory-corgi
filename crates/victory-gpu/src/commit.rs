//! A word at the start when the PC may not be able to commit what the game will ask for.
//!
//! Windows gives memory out of *commit*: RAM plus page file, less what is in use. The game's
//! process commits about 25 GB on the Series S profile and 33 to 40 GB on Series X
//! (docs/memory.md), most of it while the world loads. Where less than that is left, the load
//! stands still with RAM to spare, and the game closes. Three logs of 1 December 2026 (issue 38)
//! ended so: 313 to 980 MB of commit left and 8 to 9.5 GB of RAM free, on a PC of 32 GB with a
//! page file of under 10 GB. All the log said of it was a line about texture prefetch, and the
//! report read "Failed". Handing memory back does not help there: that gives back RAM, and the
//! commit stays.
//!
//! Since the title's watchdog stands down (1 December), a PC out of commit no longer stood
//! still and closed after half a minute: the first allocation that failed ended the game at
//! once, the layer's ("memory allocation of 53520 bytes failed", then 0xC0000409), the display
//! driver's (a stack overflow, or "device removed") or the title's (its own breakpoint,
//! 0x80000003: issue 42, a laptop of 32 GB). So the room is asked for at the start, before
//! the title has a device ([`make_room`]): a page file that Windows manages grows then. And
//! where the title's own memory is refused all the same, it is asked again for a while, said
//! once in words a launcher can read ("left to commit"), and said again when that ends
//! ([`wait_for_commit`]).
//!
//! (Ported from VIctory-Neo 8c3749a and 58882c5, 1 December 2026; Neo's diagnostics-allocator hook
//! `again` is left out: this tree has no counting allocator to call it.)
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const GIB: u64 = 1 << 30;
/// Commit to have left at the start, by profile: what the process was measured to take
/// (docs/memory.md) and some for what else grows meanwhile.
const WANTED_S: u64 = 32 * GIB;
const WANTED_X: u64 = 40 * GIB;

/// What to say on a PC with `available` bytes of commit left, of a limit of `limit`, and `ram`
/// bytes of RAM, when the game should have `wanted`: nothing while it has them.
pub fn warning(available: u64, limit: u64, ram: u64, wanted: u64) -> Option<String> {
    if available >= wanted {
        return None;
    }
    let gb = |bytes: u64| bytes as f64 / GIB as f64;
    Some(format!(
        "Windows can give the game {:.0} GB more (RAM {:.0} GB + page file {:.0} GB, less what is in use now); \
         the game takes up to {:.0} GB as the world loads. If it stands still there and then closes, this is why: \
         make the page file larger (Settings > System > About > Advanced system settings > Performance > Advanced > \
         Virtual memory: \"System managed size\" on a drive with 40 GB free, or a custom size of 32768 MB or more) \
         and close what else is open",
        gb(available),
        gb(ram),
        gb(limit.saturating_sub(ram)),
        gb(wanted),
    ))
}

/// [`warning`] for this PC and the console profile in use, said in the log too. Once, at the
/// start, before the title has committed anything to speak of.
pub fn said() -> Option<String> {
    keep_log_file();
    let wanted = if crate::console::current() == crate::console::Console::SeriesS { WANTED_S } else { WANTED_X };
    let grown = make_room(wanted);
    let (available, limit, ram) = status()?;
    if let Some((before, after)) = grown
        && after >= wanted
    {
        let gb = |bytes: u64| bytes as f64 / GIB as f64;
        return Some(format!(
            "Windows had {:.0} GB left to commit for the game and has {:.0} GB now: its page file grew to make room for \
             what the world's load takes (VICTORY_PAGEFILE_GROW=0: not asked for)",
            gb(before),
            gb(after)
        ));
    }
    let line = warning(available, limit, ram, wanted)?;
    // ("left to commit": the words a launcher reading the log takes for this, VILauncher's
    // `log-commit-memory`, whose advice is the page file's.)
    tracing::warn!(
        target: "victory_gpu::memory",
        available_commit_mb = available >> 20,
        commit_limit_mb = limit >> 20,
        ram_mb = ram >> 20,
        wanted_mb = wanted >> 20,
        "little left to commit for the game: {line}"
    );
    Some(line)
}

/// Room made at the start, before the title runs, where the PC has less commit left than the
/// game will take: memory committed, not touched, in steps of 512 MB until enough is held
/// (or nothing more comes for five seconds, or a minute has gone), then let go. A page file
/// that Windows manages grows when commit asked for runs past its limit, and stays grown
/// until Windows restarts; so the world's load then finds the room, where before it ran into
/// the limit and what was refused right then ended the game (the layer's allocations, the
/// title's, or the display driver's: "device removed"). A page file of a fixed size does not
/// grow, and nothing comes of it but the warning. No RAM is taken: committed pages that are
/// never touched are only promised. `VICTORY_PAGEFILE_GROW=0`: not done.
///
/// The commit left before and after, in bytes, when it did anything.
pub fn make_room(wanted: u64) -> Option<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    if std::env::var_os("VICTORY_PAGEFILE_GROW").is_some_and(|v| v == "0") {
        return None;
    }
    let (before, _, _) = status()?;
    if before >= wanted {
        return None;
    }
    const STEP: usize = 512 << 20;
    let began = std::time::Instant::now();
    let mut last = began;
    let mut held: Vec<usize> = Vec::new();
    loop {
        let left = status().map_or(0, |s| s.0);
        let would_have = left.saturating_add((held.len() * STEP) as u64);
        if would_have >= wanted || last.elapsed() > std::time::Duration::from_secs(5) || began.elapsed() > std::time::Duration::from_secs(60) {
            break;
        }
        // SAFETY: a new private allocation of ours, never touched, freed below.
        let at = unsafe { VirtualAlloc(std::ptr::null(), STEP, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if at.is_null() {
            std::thread::sleep(EVERY);
        } else {
            held.push(at as usize);
            last = std::time::Instant::now();
        }
    }
    for at in held {
        // SAFETY: an allocation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
    let after = status().map_or(before, |s| s.0);
    tracing::info!(
        target: "victory_gpu::memory",
        before_mb = before >> 20,
        after_mb = after >> 20,
        wanted_mb = wanted >> 20,
        ms = began.elapsed().as_millis() as u64,
        "room to commit made at the start: Windows asked for what the game will take (VICTORY_PAGEFILE_GROW=0: not)"
    );
    Some((before, after))
}

/// Commit left to this process, the commit limit, and RAM, in bytes: the PC's, or the
/// process's own where a job holds it to less (`JOB_OBJECT_LIMIT_PROCESS_MEMORY`, which the
/// PC's figures do not show).
fn status() -> Option<(u64, u64, u64)> {
    // SAFETY: the API fills a structure of ours whose length is set.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return None;
    }
    let (mut available, mut limit) = (status.ullAvailPageFile, status.ullTotalPageFile);
    if let Some((cap, used)) = job_cap() {
        available = available.min(cap.saturating_sub(used));
        limit = limit.min(cap);
    }
    Some((available, limit, status.ullTotalPhys))
}

/// The limit a job puts on this process's commit, and what it has committed, in bytes.
fn job_cap() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::JobObjects::{
        JOB_OBJECT_LIMIT_PROCESS_MEMORY, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        QueryInformationJobObject,
    };
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: structures of ours with their sizes; a null job is this process's job.
    unsafe {
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        let asked = QueryInformationJobObject(
            std::ptr::null_mut(),
            JobObjectExtendedLimitInformation,
            (&raw mut info).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            std::ptr::null_mut(),
        );
        if asked == 0 || info.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_PROCESS_MEMORY == 0 {
            return None;
        }
        let mut counters: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        counters.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut counters).cast(), counters.cb) == 0 {
            return None;
        }
        Some((info.ProcessMemoryLimit as u64, counters.PrivateUsage as u64))
    }
}

/// How long an allocation that found no commit left tries again, and how often.
const WAIT: std::time::Duration = std::time::Duration::from_secs(20);
const EVERY: std::time::Duration = std::time::Duration::from_millis(100);
/// Commit left under which a refused allocation is taken for the PC's commit run out (beside
/// what it asked for): less than that, and anything may be refused next.
const SHORT: u64 = 512 << 20;

/// Whether an allocation of `size` bytes that was refused with `available` bytes of commit
/// left, of a limit of `limit`, is the commit run out (and not a size the limit could never
/// give, which waiting does not help).
pub fn short_of_commit(available: u64, limit: u64, size: u64) -> bool {
    size <= limit && available < size.saturating_add(SHORT)
}

/// The log file `victory play` names, opened while there is memory to open it with, so that
/// [`say`] can write to it when there is none.
static LOG: OnceLock<std::fs::File> = OnceLock::new();

fn keep_log_file() {
    if let Some(path) = std::env::var_os("VICTORY_LOG_FILE").filter(|p| !p.is_empty())
        && let Ok(file) = std::fs::OpenOptions::new().create(true).append(true).open(path)
    {
        let _ = LOG.set(file);
    }
}

/// A line of at most a few hundred bytes, made on the stack: nothing here may allocate.
struct Line {
    bytes: [u8; 768],
    len: usize,
}

impl std::fmt::Write for Line {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let room = self.bytes.len() - 1 - self.len;
        let n = text.len().min(room);
        self.bytes[self.len..self.len + n].copy_from_slice(&text.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// `text` as a line in the window and in the log file, without allocating.
fn say(text: std::fmt::Arguments) {
    use std::io::Write;
    let mut line = Line { bytes: [0; 768], len: 0 };
    let _ = line.write_fmt(text);
    line.bytes[line.len] = b'\n';
    let bytes = &line.bytes[..=line.len];
    let _ = std::io::stderr().write_all(bytes);
    if let Some(mut file) = LOG.get() {
        let _ = file.write_all(bytes);
    }
}

static TOLD: AtomicBool = AtomicBool::new(false);
static CAME_BACK: AtomicBool = AtomicBool::new(false);
static GAVE_UP: AtomicBool = AtomicBool::new(false);

/// After an allocation of `size` bytes was refused: when the PC's commit has run out, says
/// so once, and tries `again` every 100 ms for up to 20 s, while Windows may grow its page
/// file. True when `again` got the memory. Allocates nothing itself (an allocator calls it).
pub fn wait_for_commit(size: usize, mut again: impl FnMut() -> bool) -> bool {
    let (available, limit, ram) = status().unwrap_or((0, 0, 0));
    if !short_of_commit(available, limit, size as u64) {
        // Said too, once: what was left when a refusal was not the commit run out.
        if !TOLD.swap(true, Ordering::Relaxed) {
            say(format_args!(
                "VIctory: an allocation of {size} bytes was refused with {} MB left to commit of a limit of {} MB \
                 (RAM {} MB): not waited for",
                available >> 20,
                limit >> 20,
                ram >> 20
            ));
        }
        return false;
    }
    if !TOLD.swap(true, Ordering::Relaxed) {
        say(format_args!(
            "VIctory: Windows has no memory left to give the game: {} MB left to commit (RAM {} MB + page file {} MB, \
             nearly all in use) where {} bytes were asked for. Waiting up to {} s for Windows to grow the page file. If \
             the game closes now, this is why: make the page file larger (Settings > System > About > Advanced system \
             settings > Performance > Advanced > Virtual memory: \"System managed size\" on a drive with 40 GB free, or \
             a custom size of 32768 MB or more) and close what else is open",
            available >> 20,
            ram >> 20,
            limit.saturating_sub(ram) >> 20,
            size,
            WAIT.as_secs()
        ));
    }
    let began = std::time::Instant::now();
    while began.elapsed() < WAIT {
        std::thread::sleep(EVERY);
        if again() {
            if !CAME_BACK.swap(true, Ordering::Relaxed) {
                say(format_args!(
                    "VIctory: memory to commit came back after {} ms ({} MB left to commit now); the game goes on",
                    began.elapsed().as_millis(),
                    status().map_or(0, |s| s.0 >> 20)
                ));
            }
            return true;
        }
    }
    if !GAVE_UP.swap(true, Ordering::Relaxed) {
        say(format_args!(
            "VIctory: no memory to commit came back in {} s ({} MB left to commit): the game cannot go on (see the \
             line above about the page file)",
            WAIT.as_secs(),
            status().map_or(0, |s| s.0 >> 20)
        ));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pc_with_too_small_a_page_file_is_told_and_one_with_room_is_not() {
        // Issue 38's PC: 32 GB of RAM and a page file of under 10 GB, a third of it in use.
        let (ram, limit) = (32_443u64 << 20, 42_220u64 << 20);
        let line = warning(28 * GIB, limit, ram, WANTED_S).unwrap();
        assert!(line.contains("28 GB more") && line.contains("RAM 32 GB") && line.contains("page file 10 GB"), "{line}");
        assert!(line.contains("up to 32 GB") && line.contains("System managed size"), "{line}");
        // The same PC with a page file of 32 GB, and the test PC of 64 GB with one of 60.
        assert_eq!(warning(50 * GIB, 64 * GIB, ram, WANTED_S), None);
        assert_eq!(warning(100 * GIB, 124 * GIB, 64 * GIB, WANTED_X), None);
        // Series X asks for more.
        assert!(warning(36 * GIB, 64 * GIB, ram, WANTED_X).is_some());
        assert_eq!(warning(36 * GIB, 64 * GIB, ram, WANTED_S), None);
    }

    #[test]
    fn a_refusal_is_the_commit_run_out_only_when_little_is_left() {
        // The 16 GB cap's refusal: 53,520 bytes with a few MB of the process's limit left.
        assert!(short_of_commit(3 << 20, 16 * GIB, 53_520));
        // Plenty left: a refusal for some other reason, not waited for.
        assert!(!short_of_commit(20 * GIB, 64 * GIB, 1 << 20));
        // A size the limit could never give: not waited for either.
        assert!(!short_of_commit(1 << 20, 64 * GIB, 65 * GIB));
        // Just over the margin beside the size, and at it.
        assert!(!short_of_commit(SHORT + (2 << 20), 64 * GIB, 1 << 20));
        assert!(short_of_commit(SHORT, 64 * GIB, 1 << 20));
    }

    #[test]
    fn a_line_made_on_the_stack_is_cut_not_overrun() {
        use std::fmt::Write as _;
        let mut line = Line { bytes: [0; 768], len: 0 };
        let long = "x".repeat(2_000);
        let _ = line.write_fmt(format_args!("{long}"));
        assert_eq!(line.len, 767, "room is kept for the newline");
        let mut short = Line { bytes: [0; 768], len: 0 };
        let _ = short.write_fmt(format_args!("{} MB left to commit", 42));
        assert_eq!(&short.bytes[..short.len], b"42 MB left to commit");
    }
}
