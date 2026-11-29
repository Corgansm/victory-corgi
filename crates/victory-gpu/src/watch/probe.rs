//! The read share (the plan's step MM0, for MM2): of the title memory a
//! landing put new bytes into, how much the title reads before the card
//! writes it again. `VICTORY_READ_SHARE=<folder>`, diagnostics builds.
//!
//! Create a file named `go` in the folder. From the next 5-second line on,
//! for `VICTORY_READ_SHARE_FRAMES` frames (300), each 4 KiB page a landing
//! put new bytes into (one in `VICTORY_READ_SHARE_SAMPLE`, 4, picked by its
//! address) is made inaccessible at every address the title sees it, right
//! after the landing. The bytes are in already: a touch only faults here,
//! is counted by who touched it (the title's image, our own program, another
//! module) and how (read or write), and gives the page back as it was. A
//! touch of our own code is counted and the page armed again at the next
//! landing, so that the title's touches after ours are seen too (in the
//! first runs our refreshes touched 83% of the pages first). A page the
//! title did not touch is counted when a landing puts new bytes into it
//! again, or after [`EXPIRE`] frames. Then everything is given back, the
//! result goes to the log and to `result.txt` in the folder, and `go` is
//! removed.
//!
//! With the guards of [`super`] (read-only views, 64 KiB at a time) the
//! pages are kept in step so: they are armed under the guards' lock and only
//! where the guards leave memory alone (the kernel writing it, the runtime
//! changing a mapping); every change the guards make to a block's protection
//! gives its armed pages back first ([`layer_protects`]), or a 64 KiB change
//! would overwrite the page and a later give-back undo the guard; so does a
//! write of ours through the kernel ([`super::writing`],
//! [`super::kernel_writing`]), which never faults into a handler; a page the
//! runtime maps, unmaps or frees is forgotten, not given back ([`forget`]).
//! The handler goes ahead of the guards' own, so a copy of ours that reads
//! an armed page is counted and goes on, instead of failing as a copy into
//! memory that is not there.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

const KPAGE: usize = 4096;

/// Frames an armed page waits for a touch.
const EXPIRE: u64 = 8;

fn folder() -> Option<&'static std::path::Path> {
    static FOLDER: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    FOLDER.get_or_init(|| std::env::var_os("VICTORY_READ_SHARE").map(std::path::PathBuf::from)).as_deref()
}

fn frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_READ_SHARE_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(300))
}

fn sample() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_READ_SHARE_SAMPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(4).max(1))
}

/// Pages are being armed.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Some page is armed: the hooks look no further while it is not.
static ANY: AtomicBool = AtomicBool::new(false);
/// A probe has run in this process: the handler looks at access faults from
/// its start on (see [`on_fault`] on faults that race with a give-back).
static SESSION: AtomicBool = AtomicBool::new(false);

/// What became of an armed page.
#[derive(Clone, Copy)]
enum End {
    /// The title touched it first: by its read or write, and the frames
    /// since its landing (0, 1, more).
    Title { write: bool, late: usize },
    /// Code of another module (a driver, the system). (A touch of ours
    /// ends nothing: the page is armed again.)
    Other,
    /// The frames ran out (a landing that puts new bytes into it again is
    /// counted in [`arm_landed`], and the page stays armed).
    Expired,
    /// The guards changed its block's protection, or we wrote it through the
    /// kernel; the runtime mapped, unmapped or freed it; the end of the run.
    Protected,
    Forgotten,
    Finished,
}

#[derive(Default)]
struct Tally {
    armed: u64,
    /// Of the title's touches, those after one of ours.
    title_after_ours: u64,
    /// Touches of our own (a page may have several), and pages so touched.
    ours_touches: u64,
    /// Pages untouched by the title that our code had touched, at their end.
    ours_then_none: u64,
    /// Gives-back for a change of the guards or a write through the kernel
    /// (armed again after).
    reguarded: u64,
    /// Read, write; by frames since landing.
    title: [[u64; 3]; 2],
    layer: u64,
    other: u64,
    again: u64,
    expired: u64,
    protected: u64,
    forgotten: u64,
    finished: u64,
    /// Pages left out: the guards leave them alone, or their protection is
    /// not one of ours to change, or a view could not be changed.
    skipped: u64,
    /// Views armed.
    views: u64,
    /// The title's touches by the image they came from (allocation base).
    by_base: HashMap<usize, u64>,
    /// Our own first touches by the code that made them and its first three
    /// callers.
    sites: HashMap<[usize; 4], u64>,
}

/// An armed page, by an address the title sees it at.
struct Armed {
    /// The page as landed: all its views share it.
    group: usize,
    old: u32,
}

/// A page as landed, with all its views.
struct Group {
    views: Vec<usize>,
    /// The frame it was (last) landed in.
    frame: u64,
    /// Our code touched it since: its views are open, to be armed again.
    ours: bool,
}

#[derive(Default)]
struct State {
    armed: BTreeMap<usize, Armed>,
    groups: HashMap<usize, Group>,
    /// Groups our code touched, armed again at the next landing.
    rearm: Vec<usize>,
    from: u64,
    tally: Tally,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static QUEUE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// On the 5-second line: starts when `go` is there.
pub(crate) fn poll() {
    let Some(folder) = folder() else {
        return;
    };
    if ACTIVE.load(Ordering::Acquire) {
        let s = state();
        if let Some(s) = s.as_ref() {
            tracing::info!(
                "read share (VICTORY_READ_SHARE): frame {} of {}, {} pages armed now, {} so far, {} touched by the title",
                crate::frame::current().saturating_sub(s.from),
                frames(),
                s.groups.len(),
                s.tally.armed,
                s.tally.title.iter().flatten().sum::<u64>()
            );
        }
        return;
    }
    if !folder.join("go").exists() {
        return;
    }
    // Ahead of the guards' handler (which then is in already).
    super::install();
    install();
    SESSION.store(true, Ordering::Release);
    *state() = Some(State { from: crate::frame::current(), ..State::default() });
    ACTIVE.store(true, Ordering::Release);
    tracing::info!(
        "read share (VICTORY_READ_SHARE): started at frame {}, for {} frames, one page in {}",
        crate::frame::current(),
        frames(),
        sample()
    );
}

/// The landing under way put new bytes into these 4 KiB pages (any thread).
pub(crate) fn landed(pages: &[usize]) {
    if !ACTIVE.load(Ordering::Relaxed) || pages.is_empty() {
        return;
    }
    let n = sample();
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    q.extend(pages.iter().copied().filter(|&p| {
        let mixed = ((p / KPAGE) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
        mixed % n == 0
    }));
}

/// The landing's merges are done: its pages are armed (on the relay's
/// thread, before the title is told).
pub(crate) fn arm_landed() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut pages = std::mem::take(&mut *QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
    pages.sort_unstable();
    pages.dedup();
    let now = crate::frame::current();
    // The guards' lock first, as every change of theirs holds it.
    let g = super::guards();
    let mut s = state();
    let Some(s) = s.as_mut() else {
        return;
    };
    // Pages our code touched since: armed again, as they were.
    for page in std::mem::take(&mut s.rearm) {
        let Some(group) = s.groups.get(&page) else {
            continue;
        };
        let views = group.views.clone();
        let mut done: Vec<(usize, u32)> = Vec::with_capacity(views.len());
        let ok = !g.left_alone(page / super::BLOCK) && views.iter().all(|&v| no_access(v).map(|old| done.push((v, old))).is_some());
        if !ok {
            for &(v, old) in done.iter().rev() {
                give_back(v, old);
            }
            end(s, page, End::Protected);
            continue;
        }
        for (v, old) in done {
            s.armed.insert(v, Armed { group: page, old });
        }
    }
    for page in pages {
        if let Some(group) = s.groups.get_mut(&page) {
            // Not touched by the title since its last landing.
            group.frame = now;
            s.tally.again += 1;
            continue;
        }
        if g.left_alone(page / super::BLOCK) {
            s.tally.skipped += 1;
            continue;
        }
        let mut views = vec![page];
        for (block, others) in super::elsewhere(page, KPAGE) {
            views.extend(others.into_iter().map(|other| other + (page - block)));
        }
        let mut done: Vec<(usize, u32)> = Vec::with_capacity(views.len());
        let mut ok = true;
        for &v in &views {
            match no_access(v) {
                Some(old) => done.push((v, old)),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            for &(v, old) in done.iter().rev() {
                give_back(v, old);
            }
            s.tally.skipped += 1;
            continue;
        }
        s.tally.armed += 1;
        s.tally.views += done.len() as u64;
        for &(v, old) in &done {
            s.armed.insert(v, Armed { group: page, old });
        }
        s.groups.insert(page, Group { views, frame: now, ours: false });
    }
    drop(g);
    // Those that waited too long.
    let expired: Vec<usize> = s.groups.iter().filter(|(_, g)| now.saturating_sub(g.frame) > EXPIRE).map(|(&p, _)| p).collect();
    for page in expired {
        end(s, page, End::Expired);
    }
    ANY.store(!s.armed.is_empty(), Ordering::Release);
    if now.saturating_sub(s.from) >= frames() {
        finish(s);
    }
}

/// The guards are about to change the protection of `[start, end)`
/// (`again`), or we to write it through the kernel: its armed pages are
/// given back first. After a change of the guards they are armed again at
/// the next landing, over what the guards made of them (in the third run 91%
/// of the pages ended here, the refresh guarding their block again before
/// the title had come). Before a write through the kernel they end: armed
/// again before that write, they would make it fail.
pub(crate) fn layer_protects(start: usize, end_at: usize, again: bool) {
    if !ANY.load(Ordering::Acquire) {
        return;
    }
    let mut s = state();
    let Some(s) = s.as_mut() else {
        return;
    };
    let groups: Vec<usize> = s.armed.range(start & !(KPAGE - 1)..end_at).map(|(_, a)| a.group).collect();
    for group in groups {
        if !again {
            end(s, group, End::Protected);
            continue;
        }
        let Some(g) = s.groups.get(&group) else {
            continue;
        };
        for v in g.views.clone() {
            if let Some(a) = s.armed.remove(&v) {
                give_back(v, a.old);
            }
        }
        s.tally.reguarded += 1;
        if !s.rearm.contains(&group) {
            s.rearm.push(group);
        }
    }
    ANY.store(!s.armed.is_empty(), Ordering::Release);
}

/// The runtime maps, unmaps, frees or commits `[start, start + len)`: its
/// armed pages are let go. One still committed and inaccessible is still
/// ours, and gets its protection back: a commit of memory committed already
/// keeps the protection, and a call made before the change finds the old
/// mapping (the fourth run crashed on a page forgotten as it was). Any other
/// is a new mapping, the runtime's, and left as it is.
pub(crate) fn forget(start: usize, len: usize) {
    if !ANY.load(Ordering::Acquire) {
        return;
    }
    let mut s = state();
    let Some(s) = s.as_mut() else {
        return;
    };
    let end_at = start.saturating_add(len);
    let here: Vec<(usize, usize)> = s.armed.range(start & !(KPAGE - 1)..end_at).map(|(&v, a)| (v, a.group)).collect();
    for (v, group) in here {
        if let Some(a) = s.armed.remove(&v)
            && still_ours(v)
        {
            give_back(v, a.old);
        }
        if let Some(g) = s.groups.get_mut(&group) {
            g.views.retain(|&x| x != v);
        }
        end(s, group, End::Forgotten);
    }
    // Those open after a touch of ours, to be armed again: not there.
    let open: Vec<usize> = s
        .rearm
        .iter()
        .copied()
        .filter(|p| s.groups.get(p).is_some_and(|g| g.views.iter().any(|&v| v + KPAGE > start && v < end_at)))
        .collect();
    for group in open {
        if let Some(g) = s.groups.get_mut(&group) {
            g.views.retain(|&v| !(v + KPAGE > start && v < end_at));
        }
        end(s, group, End::Forgotten);
    }
    ANY.store(!s.armed.is_empty(), Ordering::Release);
}

/// Gives back every view of `group` still armed, and counts how it ended.
fn end(s: &mut State, group: usize, how: End) {
    let Some(g) = s.groups.remove(&group) else {
        return;
    };
    for v in g.views {
        if let Some(a) = s.armed.remove(&v) {
            give_back(v, a.old);
        }
    }
    s.rearm.retain(|&p| p != group);
    let t = &mut s.tally;
    if g.ours && !matches!(how, End::Title { .. }) {
        t.ours_then_none += 1;
    }
    match how {
        End::Title { write, late } => {
            t.title[usize::from(write)][late.min(2)] += 1;
            t.title_after_ours += u64::from(g.ours);
        }
        End::Other => t.other += 1,
        End::Expired => t.expired += 1,
        End::Protected => t.protected += 1,
        End::Forgotten => t.forgotten += 1,
        End::Finished => t.finished += 1,
    }
}

fn finish(s: &mut State) {
    ACTIVE.store(false, Ordering::Release);
    let groups: Vec<usize> = s.groups.keys().copied().collect();
    for g in groups {
        end(s, g, End::Finished);
    }
    s.rearm.clear();
    ANY.store(false, Ordering::Release);
    let t = &s.tally;
    let title: u64 = t.title.iter().flatten().sum();
    let decided = title + t.again + t.expired;
    let share = if decided > 0 { 100.0 * title as f64 / decided as f64 } else { 0.0 };
    let mut bases: Vec<(usize, u64)> = t.by_base.iter().map(|(&b, &n)| (b, n)).collect();
    bases.sort_by_key(|b| std::cmp::Reverse(b.1));
    let bases: Vec<String> = bases.iter().take(4).map(|&(b, n)| format!("{} {n}", module_name(b))).collect();
    let mut sites: Vec<([usize; 4], u64)> = t.sites.iter().map(|(&a, &n)| (a, n)).collect();
    sites.sort_by_key(|s| std::cmp::Reverse(s.1));
    sites.truncate(8);
    let names = crate::timeline::names(&sites.iter().flat_map(|s| s.0).collect::<Vec<_>>());
    let sites: Vec<String> = sites
        .iter()
        .zip(names.chunks(4))
        .map(|(&(chain, n), names)| {
            let named: Vec<&str> = chain.iter().zip(names).filter(|(a, _)| **a != 0).map(|(_, name)| name.as_str()).collect();
            format!("{n} {}", named.join(" < "))
        })
        .collect();
    let text = format!(
        "read share over {} frames, one page in {}: {} pages of 4 KiB armed ({} views); the title touched {title} first \
         (reads {} in the frame of the landing, {} the next, {} later; writes {} / {} / {}); \
         {} of them after our own code had touched the page; untouched by the title until the card wrote them again {}, \
         for {EXPIRE} frames {}; of those decided the title read or wrote {share:.1}%. Our own code touched {} pages ({} touches), \
         {} of them then left alone by the title; given back for the guards or the kernel {} times. Not decided: another module {}, \
         could not be armed again {}, the runtime remapped {}, \
         armed at the end {}; left out {}. The title's touches came from: {}. Our own touches, by where: {}",
        frames(),
        sample(),
        t.armed,
        t.views,
        t.title[0][0],
        t.title[0][1],
        t.title[0][2],
        t.title[1][0],
        t.title[1][1],
        t.title[1][2],
        t.title_after_ours,
        t.again,
        t.expired,
        t.layer,
        t.ours_touches,
        t.ours_then_none,
        t.reguarded,
        t.other,
        t.protected,
        t.forgotten,
        t.finished,
        t.skipped,
        bases.join(", "),
        sites.join("; ")
    );
    tracing::info!("{text}");
    if let Some(folder) = folder() {
        let _ = std::fs::write(folder.join("result.txt"), &text);
        let _ = std::fs::remove_file(folder.join("go"));
    }
}

/// Makes the page at `v` inaccessible; its protection before, if it was one
/// of the two the title's buffers have.
fn no_access(v: usize) -> Option<u32> {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    // SAFETY: title memory; only its protection changes, and it is given
    // back below if it is not ours to change.
    if unsafe { VirtualProtect(v as *const _, KPAGE, PAGE_NOACCESS, &mut old) } == 0 {
        return None;
    }
    if matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        Some(old)
    } else {
        give_back(v, old);
        None
    }
}

/// The return addresses of the frames above `context`'s, as many as `out`
/// holds (0 past the last): as the crash reporter walks, without a lock or an
/// allocation, and ending where the stack would be read outside its limits.
pub(crate) fn callers(context: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, out: &mut [usize]) {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER};
    use windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits;
    // `RtlVirtualUnwind` stores the context 16 bytes at a time.
    #[repr(C, align(16))]
    struct Aligned(windows_sys::Win32::System::Diagnostics::Debug::CONTEXT);
    let (mut low, mut high) = (0usize, 0usize);
    // SAFETY: two out values of this thread's.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let mut aligned = Aligned(*context);
    let c = &mut aligned.0;
    for slot in out.iter_mut() {
        let rsp = c.Rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image = 0;
        // SAFETY: a plain lookup.
        let entry = unsafe { RtlLookupFunctionEntry(c.Rip, &mut image, std::ptr::null_mut()) };
        if entry.is_null() {
            // A leaf (the copy is one): the return address is on top.
            // SAFETY: inside this thread's stack (checked above).
            c.Rip = unsafe { (rsp as *const u64).read() };
            c.Rsp += 8;
        } else {
            let (mut data, mut frame) = (std::ptr::null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe { RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, c.Rip, entry, c, &mut data, &mut frame, std::ptr::null_mut()) };
        }
        if c.Rip == 0 {
            break;
        }
        *slot = c.Rip as usize;
    }
}

/// Whether the page at `v` is committed and inaccessible: as we left it.
fn still_ours(v: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(v as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_NOACCESS
}

/// Whether the page at `page` can be read (or written) now.
fn accessible(page: usize, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != MEM_COMMIT {
        return false;
    }
    if info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
        return false;
    }
    let base = info.Protect & 0xff;
    if write {
        matches!(base, PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
    } else {
        matches!(base, PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
    }
}

fn give_back(v: usize, old: u32) {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut was = 0;
    // SAFETY: a page we made inaccessible: as it was.
    unsafe { VirtualProtect(v as *const _, KPAGE, old, &mut was) };
}

/// The image that `rip` lies in: its allocation base (0: none).
fn base_of(rip: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(rip as *const _, &mut info, size_of_val(&info)) } == 0 {
        return 0;
    }
    info.AllocationBase as usize
}

/// Our own program's allocation base.
fn ours() -> usize {
    static OURS: OnceLock<usize> = OnceLock::new();
    *OURS.get_or_init(|| {
        // SAFETY: the module handle of the program.
        unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as usize }
    })
}

fn module_name(base: usize) -> String {
    let mut name = [0u16; 260];
    // SAFETY: a buffer of its length.
    let n = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW(base as _, name.as_mut_ptr(), name.len() as u32) };
    if n == 0 {
        return format!("{base:#x} (no module)");
    }
    let path = String::from_utf16_lossy(&name[..n as usize]);
    path.rsplit(['\\', '/']).next().unwrap_or(&path).to_owned()
}

/// Whether the title's image is the module at `base`: it is loaded as a
/// library named `victory-image-...` (crash lines name it so).
fn title_image(base: usize) -> bool {
    static KNOWN: Mutex<Vec<(usize, bool)>> = Mutex::new(Vec::new());
    if let Some(&(_, is)) = KNOWN.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|k| k.0 == base) {
        return is;
    }
    let is = module_name(base).starts_with("victory-image");
    KNOWN.lock().unwrap_or_else(|e| e.into_inner()).push((base, is));
    is
}

fn install() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler touches only the probe's state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
}

unsafe extern "system" fn on_fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH};
    if !SESSION.load(Ordering::Acquire) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1];
    let write = r.ExceptionInformation[0] == 1;
    let page = at & !(KPAGE - 1);
    let mut s = state();
    let armed = s.as_ref().and_then(|st| st.armed.get(&page)).map(|a| a.group);
    let Some(group) = armed else {
        drop(s);
        // The page was given back after this access faulted and before the
        // lock was ours: another thread touched the same page or another
        // view of it, or it expired. The access goes again; a fault that is
        // not ours faults again and goes on to the guards' handler. (Passed
        // on at once, the first run crashed in the title's copy: two of its
        // threads read pages of one group at once.)
        return if accessible(page, write) { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH };
    };
    let Some(st) = s.as_mut() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let rip = r.ExceptionAddress as usize;
    let mut base = base_of(rip);
    let mut site = rip;
    if base != 0 && base != ours() && !title_image(base) {
        // A system module's code (the title copies through the C runtime's
        // memcpy, which sets up no frame): who called it.
        // SAFETY: the faulting thread's context, and its own stack.
        let ret = unsafe { ((*(*info).ContextRecord).Rsp as *const usize).read_unaligned() };
        let caller = base_of(ret);
        if caller == ours() || (caller != 0 && title_image(caller)) {
            base = caller;
            site = ret;
        }
    }
    if base == ours() {
        let mut chain = [site, 0, 0, 0];
        // SAFETY: the faulting thread's own context.
        callers(unsafe { &*(*info).ContextRecord }, &mut chain[1..]);
        let sites = &mut st.tally.sites;
        if sites.len() < 4096 || sites.contains_key(&chain) {
            *sites.entry(chain).or_default() += 1;
        }
        // Open, counted, and armed again at the next landing: the title's
        // touch may come after ours.
        st.tally.ours_touches += 1;
        if let Some(g) = st.groups.get_mut(&group) {
            if !g.ours {
                g.ours = true;
                st.tally.layer += 1;
            }
            for &v in &g.views {
                if let Some(a) = st.armed.remove(&v) {
                    give_back(v, a.old);
                }
            }
            st.rearm.push(group);
        }
        ANY.store(!st.armed.is_empty(), Ordering::Release);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    let how = if base != 0 && !title_image(base) {
        End::Other
    } else {
        *st.tally.by_base.entry(base).or_default() += 1;
        let late = st.groups.get(&group).map_or(0, |g| crate::frame::current().saturating_sub(g.frame) as usize);
        End::Title { write, late }
    };
    end(st, group, how);
    ANY.store(!st.armed.is_empty(), Ordering::Release);
    EXCEPTION_CONTINUE_EXECUTION
}
