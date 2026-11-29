//! Who makes guarded title memory writable (`VICTORY_PROTECT_HOOK=1`,
//! diagnostics builds).
//!
//! The descriptor heap check (`VICTORY_HEAP_SYNC_CHECK`) found blocks the
//! guards hold read-only and clean whose bytes changed with no fault, and
//! whose pages were read-write at the title's address (run
//! 20261129-044903: 863 in 2.5 minutes, the working set's protection 0x4).
//! Not one of ours: the guards change protection only through
//! `crate::lazy::protect`, which says so here ([`Ours`]). So every way to
//! make memory writable in this process is watched where all of them end,
//! the system calls in ntdll: a change of protection, a commit, a view
//! mapped. One that gives write access to a block the guards hold
//! ([`super::PROTECTED`]), from any thread and any module (the title's, the
//! driver's, the runtime's, ours outside the guards), is noted with its
//! callers and logged at the next heap check ([`report`]).
//!
//! Each hooked stub starts with `mov r10, rcx; mov eax, <number>` and ends
//! its system call within its first 32 bytes; those bytes are copied whole
//! (their jumps are relative to themselves, the one address they read is
//! absolute) and called as the real function. A stub not shaped so is left
//! alone, with a warning.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::BLOCK;

/// Protections that let a write through.
const WRITABLE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
const MEM_COMMIT: u32 = 0x1000;
/// The pseudo handle of this process.
const SELF: isize = -1;
/// The stub bytes copied.
const STUB: usize = 32;
/// Events kept between two reports.
const KEPT: usize = 64;
/// Callers kept of each.
const CALLERS: usize = 12;

thread_local! {
    /// Above 0 while the guards change a protection on this thread.
    static OURS: Cell<u32> = const { Cell::new(0) };
}

/// Held while the guards change a protection: what is done meanwhile on the
/// thread is theirs, and they know of it.
pub(crate) struct Ours(());

impl Ours {
    pub(crate) fn new() -> Ours {
        OURS.with(|o| o.set(o.get() + 1));
        Ours(())
    }
}

impl Drop for Ours {
    fn drop(&mut self) {
        OURS.with(|o| o.set(o.get().saturating_sub(1)));
    }
}

#[derive(Clone, Copy)]
struct Event {
    /// Which call ([`NAMES`]).
    what: usize,
    at: usize,
    len: usize,
    prot: u32,
    frame: u64,
    callers: [usize; CALLERS],
}

impl Event {
    const NONE: Event = Event { what: 0, at: 0, len: 0, prot: 0, frame: 0, callers: [0; CALLERS] };
}

const NAMES: [&str; 5] =
    ["NtProtectVirtualMemory", "NtAllocateVirtualMemory", "NtAllocateVirtualMemoryEx", "NtMapViewOfSection", "NtMapViewOfSectionEx"];

/// The copies of the real stubs, by [`NAMES`].
static REAL: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
/// Calls found giving write access to guarded blocks, by [`NAMES`].
static FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static EVENTS: Mutex<([Event; KEPT], usize)> = Mutex::new(([Event::NONE; KEPT], 0));

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PROTECT_HOOK").is_some_and(|v| v == "1"))
}

/// The last write access the guards gave each block of the watched ranges
/// (by block number modulo [`SLOTS`]).
#[derive(Clone, Copy)]
struct Last {
    block: usize,
    frame: u64,
    prot: u32,
    /// The block's [`super::CLEANED`] count then (`u64::MAX`: not had).
    cleaned: u64,
    callers: [usize; CALLERS],
}

const SLOTS: usize = 4096;
static LAST: Mutex<[Last; SLOTS]> =
    Mutex::new([Last { block: usize::MAX, frame: 0, prot: 0, cleaned: 0, callers: [0; CALLERS] }; SLOTS]);
/// Reports so far, and blocks found writable while held clean.
static REPORTS: AtomicU64 = AtomicU64::new(0);
static UNSOUND: AtomicU64 = AtomicU64::new(0);

/// Ranges whatever gives write access to is noted, guarded or not (the
/// descriptor heaps the check reads, [`watch_range`]).
static RANGES: [[AtomicUsize; 2]; 4] = [const { [const { AtomicUsize::new(0) }; 2] }; 4];

/// Notes from now on what gives write access to `[start, end)`, guarded by
/// us or not (up to four ranges; another is left out).
pub(crate) fn watch_range(start: usize, end: usize) {
    if !on() {
        return;
    }
    for r in &RANGES {
        if r[0].load(Relaxed) == start && r[1].load(Relaxed) == end {
            return;
        }
    }
    for r in &RANGES {
        if r[1].load(Relaxed) == 0 {
            r[0].store(start, Relaxed);
            r[1].store(end, Relaxed);
            return;
        }
    }
}

/// Notes a call that gave `[at, at + len)` protection `prot`, if that lets
/// a write into a block the guards hold. No allocation, no lock waited for:
/// it runs inside whatever called the system.
fn found(what: usize, at: usize, len: usize, prot: u32) {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    if len == 0 || prot & WRITABLE == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let end = at.saturating_add(len);
    let watched = RANGES.iter().any(|r| {
        let (from, to) = (r[0].load(Relaxed), r[1].load(Relaxed));
        from < end && at < to
    });
    if !watched && !super::PROTECTED.any(first, last) {
        return;
    }
    // Only now this thread's own storage: a thread being started commits
    // memory for it before it is there (run 20261129-045849 hung at the
    // first threads started, asking it in every commit), and none of that
    // is title memory.
    let ours = OURS.with(Cell::get) != 0;
    if ours && !watched {
        return;
    }
    let mut callers = [0usize; CALLERS];
    // SAFETY: room for `CALLERS` frames; skips this function.
    unsafe { RtlCaptureStackBackTrace(1, CALLERS as u32, callers.as_mut_ptr().cast(), std::ptr::null_mut()) };
    if ours {
        // The guards' own, under their lock: kept by block, the last of
        // each, for a block found writable later while they hold it clean.
        let gen_of = |block: usize| super::CLEANED.try_lock().ok().map_or(u64::MAX, |c| c.get(&block).copied().unwrap_or(0));
        let frame = crate::frame::current();
        for block in first..last {
            let cleaned = gen_of(block);
            if let Ok(mut l) = LAST.try_lock() {
                l[block % SLOTS] = Last { block, frame, prot, cleaned, callers };
            }
        }
        return;
    }
    FOUND[what].fetch_add(1, Relaxed);
    if let Ok(mut e) = EVENTS.try_lock()
        && e.1 < KEPT
    {
        let n = e.1;
        e.0[n] = Event { what, at, len, prot, frame: crate::frame::current(), callers };
        e.1 += 1;
    }
}

/// # Safety
/// The function the slot was filled with, of this signature.
unsafe fn real<F: Copy>(slot: usize) -> F {
    let at = REAL[slot].load(Relaxed);
    // SAFETY: the caller's; a function pointer is pointer sized.
    unsafe { std::mem::transmute_copy::<usize, F>(&at) }
}

type Protect = unsafe extern "system" fn(isize, *mut usize, *mut usize, u32, *mut u32) -> i32;
type Allocate = unsafe extern "system" fn(isize, *mut usize, usize, *mut usize, u32, u32) -> i32;
type AllocateEx = unsafe extern "system" fn(isize, *mut usize, *mut usize, u32, u32, *mut c_void, u32) -> i32;
type Map = unsafe extern "system" fn(isize, isize, *mut usize, usize, usize, *mut i64, *mut usize, u32, u32, u32) -> i32;
type MapEx = unsafe extern "system" fn(isize, isize, *mut usize, *mut i64, *mut usize, u32, u32, *mut c_void, u32) -> i32;

/// The range a call says it did, read after it (rounded to pages).
///
/// # Safety
/// The call's own out pointers.
unsafe fn done(status: i32, process: isize, base: *mut usize, size: *mut usize) -> Option<(usize, usize)> {
    if status < 0 || process != SELF || base.is_null() || size.is_null() {
        return None;
    }
    // SAFETY: the caller's.
    Some(unsafe { (*base, *size) })
}

unsafe extern "system" fn protect(process: isize, base: *mut usize, size: *mut usize, new: u32, old: *mut u32) -> i32 {
    // SAFETY: the real function, with the caller's arguments.
    let status = unsafe { real::<Protect>(0)(process, base, size, new, old) };
    // SAFETY: its out pointers.
    if let Some((at, len)) = unsafe { done(status, process, base, size) } {
        found(0, at, len, new);
    }
    status
}

unsafe extern "system" fn allocate(process: isize, base: *mut usize, zero: usize, size: *mut usize, kind: u32, prot: u32) -> i32 {
    // SAFETY: as above.
    let status = unsafe { real::<Allocate>(1)(process, base, zero, size, kind, prot) };
    if kind & MEM_COMMIT != 0
        // SAFETY: as above.
        && let Some((at, len)) = unsafe { done(status, process, base, size) }
    {
        found(1, at, len, prot);
    }
    status
}

unsafe extern "system" fn allocate_ex(
    process: isize,
    base: *mut usize,
    size: *mut usize,
    kind: u32,
    prot: u32,
    parameters: *mut c_void,
    count: u32,
) -> i32 {
    // SAFETY: as above.
    let status = unsafe { real::<AllocateEx>(2)(process, base, size, kind, prot, parameters, count) };
    if kind & MEM_COMMIT != 0
        // SAFETY: as above.
        && let Some((at, len)) = unsafe { done(status, process, base, size) }
    {
        found(2, at, len, prot);
    }
    status
}

/// A writable view mapped in the process, seen by the hook.
#[derive(Clone, Copy)]
struct Mapped {
    section: isize,
    offset: u64,
    at: usize,
    len: usize,
    frame: u64,
    callers: [usize; 6],
}

impl Mapped {
    const NONE: Mapped = Mapped { section: 0, offset: 0, at: 0, len: 0, frame: 0, callers: [0; 6] };
}

/// The last views mapped from our own program (the runtime's: the title's
/// views, its windows, DirectStorage's), and those mapped from anywhere
/// else (the driver, the D3D12 runtime, a library), each kept round.
const MAPS: usize = 8192;
const OTHER_MAPS: usize = 1024;
static MAPS_OURS: Mutex<([Mapped; MAPS], usize)> = Mutex::new(([Mapped::NONE; MAPS], 0));
static MAPS_OTHER: Mutex<([Mapped; OTHER_MAPS], usize)> = Mutex::new(([Mapped::NONE; OTHER_MAPS], 0));
/// Our views of a MiB and more (the heaps' own, the sections' windows),
/// which the title's many one-page views would push out of [`MAPS_OURS`].
static MAPS_BIG: Mutex<([Mapped; OTHER_MAPS], usize)> = Mutex::new(([Mapped::NONE; OTHER_MAPS], 0));
static OTHER_MAPPED: AtomicU64 = AtomicU64::new(0);
/// Our program's image: `[start, end)`.
static EXE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Notes a writable view the call mapped. No allocation; no lock waited for.
fn mapped(section: isize, offset: *mut i64, at: usize, len: usize, prot: u32) {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    if len == 0 || prot & WRITABLE == 0 {
        return;
    }
    // SAFETY: the call's own in pointer, or null.
    let offset = if offset.is_null() { 0 } else { (unsafe { *offset }) as u64 };
    let mut callers = [0usize; 6];
    // SAFETY: room for six frames; skips this function and the hook.
    unsafe { RtlCaptureStackBackTrace(2, 6, callers.as_mut_ptr().cast(), std::ptr::null_mut()) };
    let (start, end) = (EXE[0].load(Relaxed), EXE[1].load(Relaxed));
    let ours = callers.iter().any(|&c| c >= start && c < end);
    let entry = Mapped { section, offset, at, len, frame: crate::frame::current(), callers };
    if ours && len >= 1 << 20 {
        if let Ok(mut r) = MAPS_BIG.try_lock() {
            let i = r.1 % OTHER_MAPS;
            r.0[i] = entry;
            r.1 += 1;
        }
    } else if ours {
        if let Ok(mut r) = MAPS_OURS.try_lock() {
            let i = r.1 % MAPS;
            r.0[i] = entry;
            r.1 += 1;
        }
    } else {
        OTHER_MAPPED.fetch_add(1, Relaxed);
        if let Ok(mut r) = MAPS_OTHER.try_lock() {
            let i = r.1 % OTHER_MAPS;
            r.0[i] = entry;
            r.1 += 1;
        }
    }
}

/// For the descriptor heap check: the last write access the guards gave the
/// block at `at` (frame, protection, how often it was noted clean then and
/// now, callers), if the hook saw one.
pub(crate) fn last_opened(at: usize) -> String {
    if !on() {
        return String::new();
    }
    let block = at / BLOCK;
    let last = LAST.lock().unwrap_or_else(|e| e.into_inner())[block % SLOTS];
    if last.block != block {
        return "none seen".to_owned();
    }
    let now = super::CLEANED.lock().unwrap_or_else(|e| e.into_inner()).get(&block).copied().unwrap_or(0);
    let callers: Vec<String> = last.callers.iter().take_while(|&&c| c != 0).take(8).map(|&c| module_offset(c)).collect();
    format!(
        "frame {} protection {:#x}, noted clean {} times then and {now} now, by {}",
        last.frame,
        last.prot,
        last.cleaned,
        callers.join(" < ")
    )
}

/// For the descriptor heap check: every address the hook saw a writable
/// view of the same section page as `at` mapped at (the same handle, or one
/// of the same section), and by whom, of the views kept.
pub(crate) fn mappings_of(at: usize) -> String {
    use windows_sys::Win32::Foundation::CompareObjectHandles;
    if !on() {
        return String::new();
    }
    let Some((section, page)) = crate::inplace::section_at(at) else {
        return "no view recorded at it".to_owned();
    };
    let same = |h: isize| {
        // SAFETY: handle values only compared; a closed one compares false.
        h == section as isize || unsafe { CompareObjectHandles(h as _, section as _) } != 0
    };
    let mut found: Vec<String> = Vec::new();
    let mut look = |entries: &[Mapped], ours: bool| {
        for e in entries {
            if e.len == 0 || page < e.offset || page >= e.offset + e.len as u64 || !same(e.section) {
                continue;
            }
            let address = e.at + (page - e.offset) as usize;
            let who = if ours {
                "ours".to_owned()
            } else {
                e.callers.iter().take_while(|&&c| c != 0).take(3).map(|&c| module_offset(c)).collect::<Vec<_>>().join(" < ")
            };
            let line = format!("{address:#x} (view {:#x}+{:#x}, frame {}, {who})", e.at, e.len, e.frame);
            if !found.contains(&line) {
                found.push(line);
            }
        }
    };
    {
        let r = MAPS_OURS.lock().unwrap_or_else(|e| e.into_inner());
        let n = r.1.min(MAPS);
        look(&r.0[..n], true);
    }
    {
        let r = MAPS_BIG.lock().unwrap_or_else(|e| e.into_inner());
        let n = r.1.min(OTHER_MAPS);
        look(&r.0[..n], true);
    }
    {
        let r = MAPS_OTHER.lock().unwrap_or_else(|e| e.into_inner());
        let n = r.1.min(OTHER_MAPS);
        look(&r.0[..n], false);
    }
    found.truncate(12);
    format!(
        "section {section:#x} page {page:#x}: {} writable views seen of it: {}; writable views mapped by others so far {}",
        found.len(),
        found.join(", "),
        OTHER_MAPPED.load(Relaxed)
    )
}

unsafe extern "system" fn map(
    section: isize,
    process: isize,
    base: *mut usize,
    zero: usize,
    commit: usize,
    offset: *mut i64,
    size: *mut usize,
    inherit: u32,
    kind: u32,
    prot: u32,
) -> i32 {
    // SAFETY: as above.
    let status = unsafe { real::<Map>(3)(section, process, base, zero, commit, offset, size, inherit, kind, prot) };
    // SAFETY: as above.
    if let Some((at, len)) = unsafe { done(status, process, base, size) } {
        mapped(section, offset, at, len, prot);
        found(3, at, len, prot);
    }
    status
}

unsafe extern "system" fn map_ex(
    section: isize,
    process: isize,
    base: *mut usize,
    offset: *mut i64,
    size: *mut usize,
    kind: u32,
    prot: u32,
    parameters: *mut c_void,
    count: u32,
) -> i32 {
    // SAFETY: as above.
    let status = unsafe { real::<MapEx>(4)(section, process, base, offset, size, kind, prot, parameters, count) };
    // SAFETY: as above.
    if let Some((at, len)) = unsafe { done(status, process, base, size) } {
        mapped(section, offset, at, len, prot);
        found(4, at, len, prot);
    }
    status
}

/// Hooks the five stubs, once, if `VICTORY_PROTECT_HOOK=1`.
pub(crate) fn install() {
    static DONE: OnceLock<()> = OnceLock::new();
    if !on() {
        return;
    }
    DONE.get_or_init(|| {
        // Our program's image, by its header, for telling our views from
        // others' without a lookup in the hook.
        // SAFETY: our own image's DOS and PE headers.
        unsafe {
            let base = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as usize;
            if base != 0 {
                let pe = ((base + 0x3c) as *const u32).read_unaligned() as usize;
                let size = ((base + pe + 24 + 56) as *const u32).read_unaligned() as usize;
                EXE[0].store(base, Relaxed);
                EXE[1].store(base + size, Relaxed);
            }
        }
        let hooks: [usize; 5] = [
            protect as *const () as usize,
            allocate as *const () as usize,
            allocate_ex as *const () as usize,
            map as *const () as usize,
            map_ex as *const () as usize,
        ];
        let mut put = Vec::new();
        for (slot, (&name, &hook)) in NAMES.iter().zip(&hooks).enumerate() {
            // SAFETY: ntdll's own exports, patched once at their starts.
            match unsafe { hook_one(slot, name, hook) } {
                Ok(()) => put.push(name),
                Err(why) => tracing::warn!(name, why, "VICTORY_PROTECT_HOOK: not hooked"),
            }
        }
        tracing::info!(hooked = ?put, "VICTORY_PROTECT_HOOK: what gives write access to guarded title memory is noted");
    });
}

/// # Safety
/// `name` is an ntdll system-call stub that nothing else patches.
unsafe fn hook_one(slot: usize, name: &str, hook: usize) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a module every process has.
    let ntdll = unsafe { GetModuleHandleA(c"ntdll.dll".as_ptr().cast()) };
    if ntdll.is_null() {
        return Err("no ntdll");
    }
    let c_name = std::ffi::CString::new(name).map_err(|_| "a name")?;
    // SAFETY: a plain lookup.
    let Some(stub) = (unsafe { GetProcAddress(ntdll, c_name.as_ptr().cast()) }) else {
        return Err("not exported");
    };
    let stub = stub as usize as *mut u8;
    let mut bytes = [0u8; STUB];
    // SAFETY: ntdll's code, mapped and readable.
    unsafe { std::ptr::copy_nonoverlapping(stub, bytes.as_mut_ptr(), STUB) };
    // mov r10, rcx; mov eax, imm32 ... syscall; ret
    if bytes[..4] != [0x4c, 0x8b, 0xd1, 0xb8] || !bytes.windows(3).any(|w| w == [0x0f, 0x05, 0xc3]) {
        return Err("not a plain system-call stub");
    }
    // SAFETY: a fresh page of our own for the copy.
    let copy = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    if copy.is_null() {
        return Err("no page for the copy");
    }
    let mut old = 0;
    // SAFETY: the page just made; then the stub's own bytes, its protection
    // given back after the write.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), copy, STUB);
        if VirtualProtect(copy.cast(), 4096, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err("the copy not made executable");
        }
        REAL[slot].store(copy as usize, Relaxed);
        if VirtualProtect(stub.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err("the stub not made writable");
        }
        // mov rax, imm64; jmp rax
        let mut patch = [0u8; 12];
        patch[..2].copy_from_slice(&[0x48, 0xb8]);
        patch[2..10].copy_from_slice(&(hook as u64).to_le_bytes());
        patch[10..].copy_from_slice(&[0xff, 0xe0]);
        std::ptr::copy_nonoverlapping(patch.as_ptr(), stub, patch.len());
        VirtualProtect(stub.cast(), 16, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), stub.cast(), 16);
    }
    Ok(())
}

/// Logs what was noted since the last report (at most [`KEPT`] calls, with
/// their callers as module+offset), and the counts so far.
pub(crate) fn report() {
    if !on() {
        return;
    }
    let (events, n) = {
        let mut e = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        let taken = (e.0, e.1);
        e.1 = 0;
        taken
    };
    for event in &events[..n] {
        let callers: Vec<String> = event.callers.iter().take_while(|&&c| c != 0).map(|&c| module_offset(c)).collect();
        tracing::warn!(
            call = NAMES[event.what],
            at = format_args!("{:#x}", event.at),
            len = format_args!("{:#x}", event.len),
            prot = format_args!("{:#x}", event.prot),
            frame = event.frame,
            ?callers,
            "VICTORY_PROTECT_HOOK: write access given to title memory the guards hold read-only"
        );
    }
    if n > 0 {
        let counts: Vec<String> = NAMES.iter().zip(&FOUND).map(|(n, c)| format!("{n} {}", c.load(Relaxed))).collect();
        tracing::info!(?counts, "VICTORY_PROTECT_HOOK: calls so far giving write access to guarded blocks");
    }
    if REPORTS.fetch_add(1, Relaxed) % 10 == 0 {
        unsound();
    }
}

/// The blocks of the watched ranges the guards hold read-only and clean
/// whose memory is writable now, with the last write access the guards
/// gave each: who opened it, and whether it was noted clean since.
fn unsound() {
    let mut logged = 0;
    for r in &RANGES {
        let (from, to) = (r[0].load(Relaxed), r[1].load(Relaxed));
        if to == 0 {
            continue;
        }
        for block in from / BLOCK..to.div_ceil(BLOCK) {
            let (protected, clean, _, prot) = super::block_state(block * BLOCK);
            if !(protected && clean && prot & WRITABLE != 0) {
                continue;
            }
            let n = UNSOUND.fetch_add(1, Relaxed) + 1;
            if logged >= 8 {
                continue;
            }
            logged += 1;
            let last = LAST.lock().unwrap_or_else(|e| e.into_inner())[block % SLOTS];
            let now = super::CLEANED.lock().unwrap_or_else(|e| e.into_inner()).get(&block).copied().unwrap_or(0);
            let (opened, callers) = if last.block == block {
                (
                    format!("frame {} (now {}), protection {:#x}, noted clean {} times then, {} now", last.frame, crate::frame::current(), last.prot, last.cleaned, now),
                    last.callers.iter().take_while(|&&c| c != 0).map(|&c| module_offset(c)).collect::<Vec<_>>(),
                )
            } else {
                (format!("never by the guards that we saw; noted clean {now} times"), Vec::new())
            };
            tracing::warn!(
                n,
                block = format_args!("{:#x}", block * BLOCK),
                prot = format_args!("{prot:#x}"),
                opened,
                ?callers,
                "VICTORY_PROTECT_HOOK: a block the guards hold read-only and clean is writable"
            );
        }
    }
}

/// `module+offset` of a code address (or the address).
fn module_offset(at: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: a lookup of the module holding the address, no reference kept.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            at as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return format!("{at:#x}");
    }
    let mut name = [0u16; 260];
    // SAFETY: room for 260 characters.
    let len = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&name[..len]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or("?").to_string();
    format!("{file}+{:#x}", at - module as usize)
}

#[cfg(test)]
mod tests {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_BASIC_INFORMATION, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE,
        SEC_COMMIT, SEC_RESERVE, VirtualAlloc, VirtualProtect, VirtualQuery, MEM_COMMIT,
    };
    use windows_sys::Win32::System::ProcessStatus::{K32EmptyWorkingSet, K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const LEN: usize = 64 << 10;

    /// (VirtualQuery's protection, the working set's: valid, protection).
    fn protections(at: usize) -> (u32, (bool, u32)) {
        // SAFETY: plain data filled in by the queries.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            let mut q: PSAPI_WORKING_SET_EX_INFORMATION = std::mem::zeroed();
            q.VirtualAddress = at as *mut _;
            K32QueryWorkingSetEx(GetCurrentProcess(), (&raw mut q).cast(), size_of_val(&q) as u32);
            let a = q.VirtualAttributes.Flags as u64;
            (info.Protect, (a & 1 != 0, (a >> 4 & 0x7ff) as u32))
        }
    }

    /// A view of a section made read-only stays so when its pages leave the
    /// working set and come back, whether the pages were there when it was
    /// made read-only or not, and whatever other view of them is written.
    #[test]
    fn read_only_views_stay_so_through_a_trim() {
        for reserve in [false, true] {
            for written_before in [true, false] {
                // SAFETY: a section and two views of our own, which stay.
                let (a, b) = unsafe {
                    let section = CreateFileMappingW(
                        INVALID_HANDLE_VALUE,
                        std::ptr::null(),
                        PAGE_READWRITE | if reserve { SEC_RESERVE } else { SEC_COMMIT },
                        0,
                        LEN as u32,
                        std::ptr::null(),
                    );
                    assert!(!section.is_null());
                    let a = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as usize;
                    let b = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as usize;
                    if reserve {
                        assert!(!VirtualAlloc(a as *const _, LEN, MEM_COMMIT, PAGE_READWRITE).is_null());
                    }
                    (a, b)
                };
                // SAFETY: the views.
                unsafe {
                    if written_before {
                        std::ptr::write_bytes(a as *mut u8, 1, LEN);
                    }
                    let mut old = 0;
                    assert_ne!(VirtualProtect(a as *const _, LEN, PAGE_READONLY, &mut old), 0);
                    // The other view written: the pages are in, through it.
                    std::ptr::write_bytes(b as *mut u8, 2, LEN);
                    K32EmptyWorkingSet(GetCurrentProcess());
                    std::ptr::write_bytes(b as *mut u8, 3, LEN);
                    for page in (0..LEN).step_by(4096) {
                        // Back in by a read.
                        let x = std::ptr::read_volatile((a + page) as *const u8);
                        assert_eq!(x, 3);
                        let (query, (valid, ws)) = protections(a + page);
                        assert_eq!(query, PAGE_READONLY, "{reserve} {written_before} {page:#x}: the query");
                        if valid {
                            assert_eq!(ws, PAGE_READONLY, "{reserve} {written_before} {page:#x}: the working set");
                        }
                    }
                }
            }
        }
    }
}

/// What an asking of the write watch costs on this PC, by the range asked
/// and the pages found written (`cargo test ... write_watch_costs --
/// --ignored --nocapture`).
#[cfg(test)]
mod write_watch_costs {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    #[ignore]
    fn write_watch_costs() {
        const GB: usize = 1 << 30;
        // SAFETY: memory of our own, freed at the end.
        let base = unsafe { VirtualAlloc(std::ptr::null(), GB, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // Touched once, so every page is there.
        // SAFETY: the allocation.
        unsafe { std::ptr::write_bytes(base as *mut u8, 1, GB) };
        let mut found = vec![0usize; GB / 4096];
        let ask = |len: usize, found: &mut Vec<usize>| {
            let (mut count, mut granularity) = (found.len(), 0u32);
            let started = std::time::Instant::now();
            // SAFETY: the buffer holds `count` entries.
            let failed = unsafe { GetWriteWatch(1, base as *const _, len, found.as_mut_ptr().cast(), &mut count, &mut granularity) } != 0;
            assert!(!failed);
            (started.elapsed().as_secs_f64() * 1e6, count)
        };
        ask(GB, &mut found);
        for len in [64 << 10, 2 << 20, 64 << 20, 256 << 20, GB] {
            for written in [0usize, 16, 256, 4096] {
                let pages = len / 4096;
                let n = written.min(pages);
                let mut times = Vec::new();
                for _ in 0..20 {
                    for k in 0..n {
                        // SAFETY: inside the allocation; spread over the range.
                        unsafe { ((base + k * (pages / n.max(1)) * 4096) as *mut u8).write_volatile(2) };
                    }
                    let (us, count) = ask(len, &mut found);
                    assert_eq!(count, n);
                    times.push(us);
                }
                times.sort_by(f64::total_cmp);
                println!("range {:>5} MiB, {n:>5} pages written: median {:>8.1} us, {:>6.3} us a page written", len >> 20, times[10], if n > 0 { times[10] / n as f64 } else { 0.0 });
            }
        }
        // SAFETY: ours.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }
}
