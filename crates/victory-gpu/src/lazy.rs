//! What shaders wrote, put into title memory only when something touches it
//! (the plan's MM2), behind `VICTORY_LAZY=1`; off, nothing here runs.
//!
//! At a landing ([`land`]) a 4 KiB page of title memory whose bytes the card
//! changed is not merged. The card's new bytes go into the copy's bytes
//! (`held`, as the merge puts them there too), a mask records which bytes of
//! the page they are, and every view of the page is made inaccessible. The
//! page is then card newer: the copy holds what title memory should.
//!
//! Whatever touches the page next is served first ([`serve`]): the masked
//! bytes go from the copy into the page through our own view of it, which no
//! guard covers (`crate::inplace::beside_page`), and the views get back the
//! protection the guards want. That is byte for byte what the merge at the
//! landing would have put there (`crate::safecopy::merge`: every byte the
//! card changed against `held`); bytes the card did not change are left as
//! they are. A later landing over a page still card newer adds its bytes to
//! the same mask: the copy then holds the newest.
//!
//! Who touches it:
//! - the title, and our own copies (`crate::safecopy`): the access faults,
//!   and the handler installed here, ahead of the guards' own, serves the
//!   page and lets the access run again ([`on_fault`]);
//! - our own reads and writes of title memory that ask first
//!   (`crate::host::copy_mapped`, its reads, `crate::watch::writing`):
//!   [`serve_range`];
//! - the kernel, which never faults into a handler: [`kernel_begin`] serves
//!   the range and keeps landings from leaving pages there until
//!   [`kernel_end`];
//! - the runtime changing a mapping (`crate::watch::title_memory_*`), and a
//!   copy going away ([`forget_copy`]): served first.
//!
//! The guards' own protection changes go around such pages ([`protect`]).
//!
//! Which pages: any the card made newer, but one the title touched lately
//! is merged at landings for a while (`VICTORY_LAZY_EAGER` frames, 120),
//! and once the title has touched more than `VICTORY_LAZY_BUDGET` pages in a
//! frame (256), no new page is left until the next. Only pages with a view
//! of ours (title memory a section shows) can be left; the title's private
//! memory is merged at landings as before.
//!
//! A page left by one copy that another lands over is handed to the new
//! one ([`hand_over`]); a landing that finds the mapping lock taken lands
//! into the pages its copy left but leaves none new ([`land_busy`]). Either
//! way the views keep no access: no protection call.
//!
//! Locks: the table's stripes ([`PAGES`], [`VIEWS_AT`]) are taken after
//! `crate::watch`'s guards and the runtime's mapping lock, never before
//! them, and nothing that holds one touches title memory but through our
//! own view.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect};

const KPAGE: usize = 4096;
const BLOCK: usize = 64 << 10;
/// Views of one page past which it is not left.
const VIEWS: usize = 8;
const WORDS: usize = KPAGE / 64;

/// Whether `VICTORY_LAZY=1` asks for it (and the copies that take faults are
/// there, which the layer's own reads need).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_LAZY").is_some_and(|v| v == "1");
        if on && !crate::safecopy::on() {
            tracing::warn!("VICTORY_LAZY: off, as the copies that take faults are");
            return false;
        }
        if on {
            tracing::info!(budget = budget(), eager = eager_frames(), "VICTORY_LAZY: what shaders wrote is put in when touched");
        }
        on
    })
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Pages the title may touch in a frame before no new one is left.
fn budget() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_LAZY_BUDGET", 256))
}

/// Frames a page the title touched is merged at landings.
fn eager_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_LAZY_EAGER", 120))
}

/// Why a page was served.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Why {
    /// The title's access faulted.
    Title = 0,
    /// One of our copies faulted.
    Own,
    /// Our own read or write asked first.
    Ours,
    /// The kernel is about to write it.
    Kernel,
    /// The runtime changes its mapping.
    Change,
    /// Its copy goes away.
    Forget,
    /// Another copy lands there now, and the page is merged.
    Other,
    /// A landing merges it now (one that could not leave it again).
    Merged,
    /// A copy whose bytes are not its own (no page is left for it) lands
    /// there.
    Unheld,
    /// A landing merges it now as the mapping lock was not to be had at
    /// once.
    Busy,
}

const WHYS: usize = 10;

/// Counts since the last line: pages left new, pages landed into again,
/// pages served by why, bytes served, protection calls, pages the budget or
/// the eager list kept from being left, mismatches found by the check.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Stats {
    left: AtomicU64,
    again: AtomicU64,
    served: [AtomicU64; WHYS],
    bytes: AtomicU64,
    calls: AtomicU64,
    hot: AtomicU64,
    eager: AtomicU64,
    refused: AtomicU64,
    wrong: AtomicU64,
    checked: AtomicU64,
    retried: AtomicU64,
    drift: AtomicU64,
    beside: AtomicU64,
    /// Pages another copy landed over, handed to it ([`hand_over`]).
    handed: AtomicU64,
    /// Landings that found the mapping lock taken; differing pages no view
    /// of ours was found for.
    busy: AtomicU64,
    unseen: AtomicU64,
    /// Pages landed into again by landings that found the mapping lock taken.
    kept_busy: AtomicU64,
    /// The table's lock: times it was found taken, nanoseconds waited.
    waits: AtomicU64,
    waited: AtomicU64,
    /// Landings: nanoseconds in `land`, and with the lock held.
    land_ns: AtomicU64,
    held_ns: AtomicU64,
}

static STATS: Stats = Stats {
    left: AtomicU64::new(0),
    again: AtomicU64::new(0),
    served: [const { AtomicU64::new(0) }; WHYS],
    bytes: AtomicU64::new(0),
    calls: AtomicU64::new(0),
    hot: AtomicU64::new(0),
    eager: AtomicU64::new(0),
    refused: AtomicU64::new(0),
    wrong: AtomicU64::new(0),
    checked: AtomicU64::new(0),
    retried: AtomicU64::new(0),
    drift: AtomicU64::new(0),
    beside: AtomicU64::new(0),
    handed: AtomicU64::new(0),
    busy: AtomicU64::new(0),
    unseen: AtomicU64::new(0),
    kept_busy: AtomicU64::new(0),
    waits: AtomicU64::new(0),
    waited: AtomicU64::new(0),
    land_ns: AtomicU64::new(0),
    held_ns: AtomicU64::new(0),
};

/// With the check: where our own code wrote a page left through our own
/// view (which it may not: the masked bytes then go in over its write):
/// the instruction and its callers, the first few.
#[cfg(feature = "diagnostics")]
static BESIDE: Mutex<Vec<[usize; 6]>> = Mutex::new(Vec::new());

/// Frames presented, and the title's faults in this one.
static FRAME: AtomicU64 = AtomicU64::new(0);
static TOUCHED: AtomicU64 = AtomicU64::new(0);
/// Pages left now.
static COUNT: AtomicUsize = AtomicUsize::new(0);

/// A frame was presented.
pub(crate) fn frame() {
    FRAME.fetch_add(1, Relaxed);
    TOUCHED.store(0, Relaxed);
}

/// One page left card newer.
struct Entry {
    /// The page at each address the title sees it at (0: no more). The
    /// protection each is to get back lies with it in [`VIEWS_AT`].
    views: [usize; VIEWS],
    /// Where in the copy's bytes the page's first byte would be (only
    /// masked bytes, which the copy has, are read).
    held: usize,
    /// The copy (`crate::shadow::Shadow`), for [`forget_copy`].
    copy: usize,
    /// The bytes the card made newer.
    mask: Box<[u64; WORDS]>,
    /// With the check: the whole page as it should read once served.
    #[cfg(feature = "diagnostics")]
    expect: Option<Box<[u8; KPAGE]>>,
    /// With the check: the frame it was left in.
    #[cfg(feature = "diagnostics")]
    born: u64,
}

/// The table is cut into stripes, each with its own lock: one lock for all
/// of it was found taken some 200 times a frame, 16 to 27 ms waited on all
/// threads (run 20261128-230832), by four landing threads, the guards'
/// protection calls and the fault handler. Pages by our own view's 64 KiB
/// block ([`PAGES`]), the title's views of them by the view's 64 KiB block
/// ([`VIEWS_AT`]). Locks are taken in this order and never back: the
/// kernel's ranges ([`KERNEL`], read), page stripes (in stripe order), view
/// stripes (in stripe order), then [`EAGER`] or [`BY_COPY`] alone.
const STRIPES: usize = 64;

fn stripe(block: usize) -> usize {
    (block.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) & (STRIPES - 1)
}

/// Pages left, by our own view's address of the page.
struct Pages {
    entries: BTreeMap<usize, Entry>,
}

static PAGES: [Mutex<Pages>; STRIPES] = [const { Mutex::new(Pages { entries: BTreeMap::new() }) }; STRIPES];

/// The title's views of pages left: our page, and the protection the view
/// gets back when served (what it had, then what the guards last asked for
/// it, [`protect`]; read off the guards' state at the serve instead, a
/// guard taken off between their call and their note of it left the page
/// read-only while they took it for open: run 20261128-200310). And the
/// pages left in each 64 KiB block of views ([`MARKS`]).
struct Views {
    views: BTreeMap<usize, (usize, u32)>,
    blocks: BTreeMap<usize, u32>,
}

static VIEWS_AT: [Mutex<Views>; STRIPES] =
    [const { Mutex::new(Views { views: BTreeMap::new(), blocks: BTreeMap::new() }) }; STRIPES];

/// Copy, our page.
static BY_COPY: Mutex<BTreeSet<(usize, usize)>> = Mutex::new(BTreeSet::new());
/// A page the title touched, by our own view of it (one page the title
/// sees at two addresses is one page here: keyed by the address it was
/// touched at, a copy landing at the other left it again, and the next
/// landing at the first served it back, some 110 pages a frame, run
/// 20261128-234154): the frame until which it is merged.
static EAGER: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());
/// Ranges the kernel writes now.
static KERNEL: std::sync::RwLock<Vec<(usize, usize)>> = std::sync::RwLock::new(Vec::new());

/// Blocks of title views with a page left: looked at without a lock.
static MARKS: crate::watch::Bits = crate::watch::Bits::new();

/// View pages served lately: a fault that came before the serve runs again.
static SERVED: [AtomicUsize; 64] = [const { AtomicUsize::new(0) }; 64];
static SERVED_NEXT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Locks of the table this thread holds: a fault of its own is not served.
    static IN: Cell<u32> = const { Cell::new(0) };
}

struct Locked<T: 'static>(MutexGuard<'static, T>);

impl<T> std::ops::Deref for Locked<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for Locked<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T> Drop for Locked<T> {
    fn drop(&mut self) {
        IN.with(|i| i.set(i.get().saturating_sub(1)));
    }
}

fn lock<T>(m: &'static Mutex<T>) -> Locked<T> {
    let t = match m.try_lock() {
        Ok(t) => t,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let t = m.lock().unwrap_or_else(|e| e.into_inner());
            STATS.waits.fetch_add(1, Relaxed);
            STATS.waited.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
            t
        }
    };
    IN.with(|i| i.set(i.get() + 1));
    Locked(t)
}

/// Stripes of one kind, locked in stripe order.
struct Stripes<T: 'static>(Vec<(usize, Locked<T>)>);

impl<T> Stripes<T> {
    fn of(all: &'static [Mutex<T>; STRIPES], blocks: impl IntoIterator<Item = usize>) -> Stripes<T> {
        let mut s: Vec<usize> = blocks.into_iter().map(stripe).collect();
        s.sort_unstable();
        s.dedup();
        Stripes(s.into_iter().map(|i| (i, lock(&all[i]))).collect())
    }

    /// The stripe of `block`, which must be among those locked.
    fn at(&mut self, block: usize) -> &mut T {
        let i = stripe(block);
        let at = self.0.iter().position(|s| s.0 == i).expect("a stripe locked");
        &mut self.0[at].1
    }
}

/// Whether a page may be left in `[at, at + len)`.
fn marked(at: usize, len: usize) -> bool {
    COUNT.load(Relaxed) != 0 && len != 0 && MARKS.any(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK))
}

/// Our page of the title's view page `view`, if it is left.
fn our_of(view: usize) -> Option<usize> {
    lock(&VIEWS_AT[stripe(view / BLOCK)]).views.get(&view).map(|v| v.0)
}

/// Copies `mask`'s bytes from `from` to `to` (4 KiB each); returns how many.
///
/// # Safety
/// Both are a page's bytes, readable and writable as needed.
unsafe fn put_masked(from: usize, to: usize, mask: &[u64; WORDS]) -> u64 {
    let mut bytes = 0u64;
    for (w, &m) in mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        bytes += u64::from(m.count_ones());
        let at = w * 64;
        // SAFETY: the caller's.
        unsafe {
            if m == u64::MAX {
                std::ptr::copy_nonoverlapping((from + at) as *const u8, (to + at) as *mut u8, 64);
            } else {
                let mut m = m;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    *((to + at + b) as *mut u8) = *((from + at + b) as *const u8);
                    m &= m - 1;
                }
            }
        }
    }
    bytes
}

/// Puts the masked bytes of the page left at our view `our` into title
/// memory through our view (the views stay as they are); returns how many.
fn put_in(e: &Entry, our: usize, why: Why) -> u64 {
    // With the check our own view of a page left is read-only (who writes
    // through it is caught, `on_fault`): writable again for the serve.
    #[cfg(feature = "diagnostics")]
    if e.expect.is_some() {
        let mut old = 0;
        // SAFETY: our own view of the page; only its protection changes.
        unsafe { VirtualProtect(our as *const _, KPAGE, PAGE_READWRITE, &mut old) };
    }
    // SAFETY: masked bytes are of the copy's, which lives until it is
    // forgotten here ([`forget_copy`]); `our` is our own view of the page,
    // mapped while the page is left (a mapping change serves it first).
    let bytes = unsafe { put_masked(e.held, our, &e.mask) };
    // Looked at before access goes back: after it, the title's own writes
    // would count as wrong (run 20261128-201918).
    #[cfg(feature = "diagnostics")]
    if let Some(expect) = &e.expect {
        STATS.checked.fetch_add(1, Relaxed);
        // SAFETY: our own view of the page, as above.
        let now = unsafe { std::slice::from_raw_parts(our as *const u8, KPAGE) };
        if now != &expect[..] {
            let n = STATS.wrong.fetch_add(1, Relaxed) + 1;
            if n <= 20 {
                let first = now.iter().zip(expect.iter()).position(|(a, b)| a != b).unwrap_or(0);
                let bytes = now.iter().zip(expect.iter()).filter(|(a, b)| a != b).count();
                let end = (first + 8).min(KPAGE);
                tracing::warn!(
                    n,
                    page = format_args!("{:#x}", e.views[0]),
                    first,
                    bytes,
                    masked = (e.mask[first / 64] >> (first % 64)) & 1 == 1,
                    ?why,
                    frames = FRAME.load(Relaxed).saturating_sub(e.born),
                    expected = ?&expect[first..end],
                    found = ?&now[first..end],
                    "VICTORY_LAZY check: a page served does not read as merged"
                );
            }
        }
    }
    STATS.served[why as usize].fetch_add(1, Relaxed);
    STATS.bytes.fetch_add(bytes, Relaxed);
    bytes
}

/// Another copy lands over the page left at our view `our`: what the old
/// one holds goes in through our view, and the page stays left, now the new
/// copy's, with nothing masked yet (as served and left again, but no view's
/// protection changes: two calls a view saved, run 20261128-232425's 120
/// pages a frame). `pages` is its stripe, locked.
fn hand_over(pages: &mut Pages, our: usize, held: usize, copy: usize) {
    let Some(e) = pages.entries.get_mut(&our) else {
        return;
    };
    put_in(e, our, Why::Other);
    #[cfg(feature = "diagnostics")]
    if let Some(expect) = &mut e.expect {
        // What the page reads as now (as the serve found it, or the check
        // said not).
        // SAFETY: our own view of the page.
        unsafe { std::ptr::copy_nonoverlapping(our as *const u8, expect.as_mut_ptr(), KPAGE) };
        let mut old = 0;
        // SAFETY: our own view of the page; only its protection changes.
        unsafe { VirtualProtect(our as *const _, KPAGE, PAGE_READONLY, &mut old) };
    }
    let was = e.copy;
    e.held = held;
    e.copy = copy;
    e.mask.fill(0);
    if was != copy {
        let mut by = lock(&BY_COPY);
        by.remove(&(was, our));
        by.insert((copy, our));
    }
    STATS.handed.fetch_add(1, Relaxed);
}

/// Puts the page left at our view `our` into title memory and gives its
/// views back; `pages` is its stripe, locked.
fn serve(pages: &mut Pages, our: usize, why: Why) {
    let Some(e) = pages.entries.remove(&our) else {
        return;
    };
    put_in(&e, our, why);
    {
        let mut vs = Stripes::of(&VIEWS_AT, e.views.iter().filter(|&&v| v != 0).map(|&v| v / BLOCK));
        for &v in e.views.iter().filter(|&&v| v != 0) {
            let s = vs.at(v / BLOCK);
            let want = s.views.remove(&v).map_or(PAGE_READWRITE, |w| w.1);
            let mut old = 0;
            // SAFETY: a page of a title view we made inaccessible; only its
            // protection changes.
            unsafe { VirtualProtect(v as *const _, KPAGE, want, &mut old) };
            STATS.calls.fetch_add(1, Relaxed);
            if let Some(n) = s.blocks.get_mut(&(v / BLOCK)) {
                *n -= 1;
                if *n == 0 {
                    s.blocks.remove(&(v / BLOCK));
                    MARKS.clear(v / BLOCK);
                }
            }
            let i = SERVED_NEXT.fetch_add(1, Relaxed) % SERVED.len();
            SERVED[i].store(v, Relaxed);
        }
    }
    lock(&BY_COPY).remove(&(e.copy, our));
    COUNT.fetch_sub(1, Relaxed);
}

/// Serves the page left at our view `our`, if it is.
fn serve_our(our: usize, why: Why) {
    let mut pages = lock(&PAGES[stripe(our / BLOCK)]);
    serve(&mut pages, our, why);
}

/// Serves the page left that the title sees at `view`, if there is one;
/// returns our view of it.
fn serve_view(view: usize, why: Why) -> Option<usize> {
    let our = our_of(view)?;
    let mut pages = lock(&PAGES[stripe(our / BLOCK)]);
    if !pages.entries.get(&our).is_some_and(|e| e.views.contains(&view)) {
        return None;
    }
    serve(&mut pages, our, why);
    Some(our)
}

/// Serves every page left in `[at, at + len)` of title memory.
pub(crate) fn serve_range(at: usize, len: usize, why: Why) {
    if !marked(at, len) {
        return;
    }
    let (start, end) = (at & !(KPAGE - 1), at.saturating_add(len));
    let mut ours: Vec<usize> = Vec::new();
    for block in start / BLOCK..end.div_ceil(BLOCK) {
        if !MARKS.any(block, block + 1) {
            continue;
        }
        let v = lock(&VIEWS_AT[stripe(block)]);
        let (from, to) = (start.max(block * BLOCK), end.min((block + 1) * BLOCK));
        ours.extend(v.views.range(from..to).map(|(_, w)| w.0));
    }
    ours.sort_unstable();
    ours.dedup();
    for our in ours {
        serve_our(our, why);
    }
}

/// A new view of physical bytes our own view shows at `[our, our + len)`
/// was mapped: what is left there goes in (the new view does not keep it
/// out; written through it, a page left changed under the mask: run
/// 20261128-201918's "written while left").
pub(crate) fn serve_ours(our: usize, len: usize) {
    if COUNT.load(Relaxed) == 0 || len == 0 {
        return;
    }
    let (start, end) = (our & !(KPAGE - 1), our.saturating_add(len));
    for block in start / BLOCK..end.div_ceil(BLOCK) {
        let mut pages = lock(&PAGES[stripe(block)]);
        let (from, to) = (start.max(block * BLOCK), end.min((block + 1) * BLOCK));
        let ours: Vec<usize> = pages.entries.range(from..to).map(|(&o, _)| o).collect();
        for our in ours {
            serve(&mut pages, our, Why::Change);
        }
    }
}

/// The kernel is about to write `[at, at + len)`: what is left there is
/// served, and nothing is left there until [`kernel_end`].
pub(crate) fn kernel_begin(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    KERNEL.write().unwrap_or_else(|e| e.into_inner()).push((at, at.saturating_add(len)));
    serve_range(at, len, Why::Kernel);
}

/// The kernel's write [`kernel_begin`] told of is done.
pub(crate) fn kernel_end(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let mut kernel = KERNEL.write().unwrap_or_else(|e| e.into_inner());
    let r = (at, at.saturating_add(len));
    if let Some(i) = kernel.iter().position(|&k| k == r) {
        kernel.swap_remove(i);
    }
}

/// Title memory `[at, at + len)` is about to be written through a view of
/// our own (DirectStorage's page windows), which no guard covers: what is
/// left there goes in first, and nothing is left there until what this
/// returns is dropped, when the bytes are there. (Not served before, the
/// card's older bytes went in over the new ones when the page was touched.)
pub fn putting(at: usize, len: usize) -> Putting {
    #[cfg(feature = "diagnostics")]
    crate::watch::unseen::note(at, len, 4);
    kernel_begin(at, len);
    Putting(at, len)
}

/// See [`putting`].
pub struct Putting(usize, usize);

impl Drop for Putting {
    fn drop(&mut self) {
        kernel_end(self.0, self.1);
    }
}

/// The copy at `copy` goes away: what it holds of pages left goes in first.
pub(crate) fn forget_copy(copy: usize) {
    if COUNT.load(Relaxed) == 0 {
        return;
    }
    let ours: Vec<usize> = lock(&BY_COPY).range((copy, 0)..(copy + 1, 0)).map(|&(_, o)| o).collect();
    for our in ours {
        let mut pages = lock(&PAGES[stripe(our / BLOCK)]);
        if pages.entries.get(&our).is_some_and(|e| e.copy == copy) {
            serve(&mut pages, our, Why::Forget);
        }
    }
}

/// `VirtualProtect` for the guards (`crate::watch`): the same, around the
/// pages left, which keep no access and get `prot` when served. `old` is
/// the first page's not left (or read-write, if all are).
///
/// # Safety
/// `VirtualProtect`'s.
///
/// Under the locks of the range's view stripes whenever pages may be left:
/// a landing leaving a page of the range between a look without it and the
/// call would have its page made accessible again while card newer.
pub(crate) unsafe fn protect(at: usize, len: usize, prot: u32, old: &mut u32) -> i32 {
    // The guards' own change, which they know of.
    #[cfg(feature = "diagnostics")]
    let _ours = crate::watch::protecthook::Ours::new();
    if !on() || len == 0 {
        // SAFETY: the caller's.
        return unsafe { VirtualProtect(at as *const _, len, prot, old) };
    }
    let end = at + len;
    let mut vs = Stripes::of(&VIEWS_AT, at / BLOCK..end.div_ceil(BLOCK));
    let mut left: Vec<usize> = Vec::new();
    for block in at / BLOCK..end.div_ceil(BLOCK) {
        if !MARKS.any(block, block + 1) {
            continue;
        }
        let s = vs.at(block);
        let (from, to) = ((at & !(KPAGE - 1)).max(block * BLOCK), end.min((block + 1) * BLOCK));
        for (&v, w) in s.views.range_mut(from..to) {
            w.1 = prot;
            left.push(v);
        }
    }
    if left.is_empty() {
        // SAFETY: the caller's.
        return unsafe { VirtualProtect(at as *const _, len, prot, old) };
    }
    let mut first = None;
    let mut from = at;
    for v in left.into_iter().chain(std::iter::once(end)) {
        let to = v.max(from).min(end);
        if to > from {
            let mut o = 0;
            // SAFETY: the caller's, for a part of it.
            let done = unsafe { VirtualProtect(from as *const _, to - from, prot, &mut o) };
            first.get_or_insert((done, o));
        }
        from = from.max(v + KPAGE);
    }
    drop(vs);
    match first {
        Some((done, o)) => {
            *old = o;
            done
        }
        None => {
            *old = PAGE_READWRITE;
            1
        }
    }
}

/// Bytes of `now` that differ from `held`'s are marked in `mask` from bit
/// `offset` on; returns how many.
///
/// # Safety
/// `now` and `held` are `n` bytes each, `offset + n <= 4096`.
unsafe fn new_bytes(now: *const u8, held: *const u8, n: usize, mask: &mut [u64; WORDS], offset: usize) -> u64 {
    let mut new = 0;
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: the caller's.
        let x = unsafe { now.add(i).cast::<u64>().read_unaligned() ^ held.add(i).cast::<u64>().read_unaligned() };
        if x != 0 {
            let b = byte_bits(x);
            new += u64::from(b.count_ones());
            let o = offset + i;
            let (w, sh) = (o / 64, o % 64);
            mask[w] |= b << sh;
            if sh > 56 {
                mask[w + 1] |= b >> (64 - sh);
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: the caller's.
        if unsafe { *now.add(i) != *held.add(i) } {
            let o = offset + i;
            mask[o / 64] |= 1 << (o % 64);
            new += 1;
        }
        i += 1;
    }
    new
}

/// Bit k set for each byte k of `x` that is not zero.
fn byte_bits(x: u64) -> u64 {
    let t = (x & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F);
    let high = (t | x) & 0x8080_8080_8080_8080;
    (high >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56
}

/// The parts' bytes of `now` within the page at `page` go into `held`
/// (masked or not: where not new they are the same).
///
/// # Safety
/// `now` and `held` hold the parts, from `title` on.
unsafe fn take_parts(title: usize, now: *const u8, held: *mut u8, parts: &[(usize, usize)], page: usize) {
    for &(from, to) in parts {
        let (a, b) = ((title + from).max(page), (title + to).min(page + KPAGE));
        if a < b {
            // SAFETY: the caller's.
            unsafe { std::ptr::copy_nonoverlapping(now.add(a - title), held.add(a - title), b - a) };
        }
    }
}

/// [`new_bytes`], and the new bytes go into `held` (as at a landing).
///
/// # Safety
/// [`new_bytes`]'s, `held` writable.
#[cfg(test)]
unsafe fn take_new(now: *const u8, held: *mut u8, n: usize, mask: &mut [u64; WORDS], offset: usize) -> u64 {
    let mut fresh = [0u64; WORDS];
    // SAFETY: the caller's.
    let new = unsafe { new_bytes(now, held, n, &mut fresh, offset) };
    // SAFETY: the caller's: masked bytes lie in the `n` from `offset`.
    unsafe { put_masked((now as usize).wrapping_sub(offset), (held as usize).wrapping_sub(offset), &fresh) };
    for (m, w) in mask.iter_mut().zip(fresh) {
        *m |= w;
    }
    new
}

/// Of a piece landing (`crate::land::piece_at`'s arguments), the pages
/// `differing` marks (4 KiB pages from `base` on) that are left card newer
/// instead of merged; their marks are cleared. Pages left by another copy
/// that are to be merged now are served first. Returns how many are left.
///
/// # Safety
/// `crate::land::piece_at`'s.
pub(crate) unsafe fn land(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    differing: &mut [bool],
    base: usize,
    copy: usize,
) -> u64 {
    if !on() || !differing.iter().any(|&d| d) {
        return 0;
    }
    let began = std::time::Instant::now();
    // SAFETY: the caller's.
    let left = unsafe { land_timed(title, now, held, parts, differing, base, copy) };
    STATS.land_ns.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    left
}

/// [`land`] itself.
///
/// # Safety
/// [`land`]'s.
#[allow(clippy::too_many_arguments)]
unsafe fn land_timed(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    differing: &mut [bool],
    base: usize,
    copy: usize,
) -> u64 {
    install();
    // The views stay as they are until all is done.
    let Some(_reading) = crate::watch::title_memory_reading_now() else {
        STATS.busy.fetch_add(1, Relaxed);
        // SAFETY: the caller's.
        unsafe { land_busy(title, now, held, parts, differing, base, copy) };
        return 0;
    };
    // The 64 KiB blocks the piece lies in (two at most): our view's address
    // and the title's views.
    let mut blocks: [(usize, Option<(usize, [usize; VIEWS])>); 2] = [(usize::MAX, None); 2];
    let first_block = (base * KPAGE) / BLOCK;
    for (i, slot) in blocks.iter_mut().enumerate() {
        let block = first_block + i;
        let shown = crate::inplace::beside_page(block * BLOCK).filter(|(_, shown)| shown.contains(&(block * BLOCK)));
        *slot = (block, shown);
    }
    let our_of_page = |page: usize| -> Option<(usize, [usize; VIEWS])> {
        let (_, Some((ours, shown))) = blocks.iter().find(|b| b.0 == page / BLOCK)? else {
            return None;
        };
        Some((ours + page % BLOCK, *shown))
    };
    // The card's new bytes of each differing page, found before any lock
    // is taken (`held` is the copy's alone while it lands).
    let mut news = [[0u64; WORDS]; BLOCK / KPAGE + 1];
    for &(from, to) in parts {
        let mut at = from;
        while at < to {
            let n = (KPAGE - (title + at) % KPAGE).min(to - at);
            let page = (title + at) & !(KPAGE - 1);
            let i = page / KPAGE - base;
            if let (Some(true), Some(m)) = (differing.get(i), news.get_mut(i)) {
                // SAFETY: the caller's: `now` and `held` hold the part.
                unsafe { new_bytes(now.add(at), held.add(at), n, m, title + at - page) };
            }
            at += n;
        }
    }
    let frame = FRAME.load(Relaxed);
    let hot = TOUCHED.load(Relaxed) > budget();
    // While landing, the kernel's ranges stay as they are: a kernel write
    // begun waits for it, and its serve comes after.
    let kernel = KERNEL.read().unwrap_or_else(|e| e.into_inner());
    let mut pages = Stripes::of(&PAGES, blocks.iter().filter_map(|b| b.1.map(|(ours, _)| ours / BLOCK)));
    let locked = std::time::Instant::now();
    // Which pages, and how: 1 landed into again, 2 new.
    let mut how = [0u8; BLOCK / KPAGE + 1];
    let mut fresh: Vec<usize> = Vec::new();
    for (i, d) in differing.iter().enumerate() {
        if !*d {
            continue;
        }
        let page = (base + i) * KPAGE;
        let Some((our, _)) = our_of_page(page) else {
            STATS.unseen.fetch_add(1, Relaxed);
            continue;
        };
        let in_kernel = kernel.iter().any(|&(a, b)| a < page + KPAGE && page < b);
        let eager = || lock(&EAGER).get(&our).is_some_and(|&until| until > frame);
        let p = pages.at(our / BLOCK);
        if let Some(e) = p.entries.get(&our) {
            if !in_kernel && e.copy == copy {
                how[i] = 1;
                continue;
            }
            if !in_kernel && !hot && !eager() {
                hand_over(p, our, (held as usize).wrapping_add(page.wrapping_sub(title)), copy);
                how[i] = 1;
                continue;
            }
            serve(p, our, Why::Other);
        }
        if in_kernel {
            STATS.refused.fetch_add(1, Relaxed);
            continue;
        }
        if hot {
            STATS.hot.fetch_add(1, Relaxed);
            continue;
        }
        if eager() {
            STATS.eager.fetch_add(1, Relaxed);
            continue;
        }
        how[i] = 2;
        fresh.push(i);
    }
    drop(kernel);
    // New pages lose access at every view, a run of them in one call a
    // view, and are entered, under the locks of their views' stripes: the
    // guards' protection calls see them left or not at all.
    let mut left = 0;
    if !fresh.is_empty() {
        let mut vs = Stripes::of(
            &VIEWS_AT,
            blocks.iter().filter_map(|b| b.1).flat_map(|(_, shown)| shown.into_iter().filter(|&v| v != 0).map(|v| v / BLOCK)),
        );
        let mut marked_now: Vec<usize> = Vec::new();
        let mut k = 0;
        while k < fresh.len() {
            let mut j = k + 1;
            let block = (base + fresh[k]) * KPAGE / BLOCK;
            while j < fresh.len() && fresh[j] == fresh[j - 1] + 1 && (base + fresh[j]) * KPAGE / BLOCK == block {
                j += 1;
            }
            let Some((_, shown)) = our_of_page(block * BLOCK) else {
                k = j;
                continue;
            };
            let offset = (base + fresh[k]) * KPAGE % BLOCK;
            let bytes = (j - k) * KPAGE;
            // Marked before access goes: a fault on them looks here first.
            for &view in shown.iter().filter(|&&v| v != 0) {
                MARKS.set(view / BLOCK);
                marked_now.push(view / BLOCK);
            }
            let mut done: Vec<(usize, u32)> = Vec::new();
            let mut ok = true;
            for &view in shown.iter().filter(|&&v| v != 0) {
                let mut old = 0;
                // SAFETY: title view memory; only its protection changes.
                let set = unsafe { VirtualProtect((view + offset) as *const _, bytes, PAGE_NOACCESS, &mut old) } != 0;
                STATS.calls.fetch_add(1, Relaxed);
                if !set {
                    ok = false;
                    break;
                }
                done.push((view, old));
                if !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                for &(view, old) in &done {
                    let mut o = 0;
                    // SAFETY: as above, back as it was.
                    unsafe { VirtualProtect((view + offset) as *const _, bytes, old, &mut o) };
                }
                for &i in &fresh[k..j] {
                    how[i] = 0;
                }
                STATS.refused.fetch_add((j - k) as u64, Relaxed);
                k = j;
                continue;
            }
            for &i in &fresh[k..j] {
                let page = (base + i) * KPAGE;
                let Some((our, _)) = our_of_page(page) else {
                    how[i] = 0;
                    continue;
                };
                let mut views = [0; VIEWS];
                let mut m = 0;
                for &view in shown.iter().filter(|&&v| v != 0) {
                    let v = view + page % BLOCK;
                    views[m] = v;
                    m += 1;
                    let want = done.iter().find(|d| d.0 == view).map_or(PAGE_READWRITE, |d| d.1);
                    let s = vs.at(v / BLOCK);
                    s.views.insert(v, (our, want));
                    *s.blocks.entry(v / BLOCK).or_insert(0) += 1;
                }
                // Title view 0 first: the page as the title sees it at `title`.
                if let Some(p) = views[..m].iter().position(|&v| v == page) {
                    views.swap(0, p);
                }
                let e = Entry {
                    views,
                    held: (held as usize).wrapping_add(page.wrapping_sub(title)),
                    copy,
                    mask: Box::new([0; WORDS]),
                    #[cfg(feature = "diagnostics")]
                    expect: crate::model::check::on().then(|| {
                        let mut b = Box::new([0u8; KPAGE]);
                        // SAFETY: our own view of the page.
                        unsafe { std::ptr::copy_nonoverlapping(our as *const u8, b.as_mut_ptr(), KPAGE) };
                        b
                    }),
                    #[cfg(feature = "diagnostics")]
                    born: frame,
                };
                #[cfg(feature = "diagnostics")]
                if e.expect.is_some() {
                    let mut old = 0;
                    // SAFETY: our own view of the page; only its protection changes.
                    unsafe { VirtualProtect(our as *const _, KPAGE, PAGE_READONLY, &mut old) };
                }
                lock(&BY_COPY).insert((copy, our));
                pages.at(our / BLOCK).entries.insert(our, e);
                COUNT.fetch_add(1, Relaxed);
                STATS.left.fetch_add(1, Relaxed);
                how[i] = 1;
                left += 1;
            }
            k = j;
        }
        // Marks of blocks where nothing came to be left.
        marked_now.sort_unstable();
        marked_now.dedup();
        for block in marked_now {
            if !vs.at(block).blocks.contains_key(&block) {
                MARKS.clear(block);
            }
        }
    }
    for (i, &h) in how.iter().enumerate() {
        if h == 1 && i < differing.len() {
            differing[i] = false;
            if !fresh.contains(&i) {
                STATS.again.fetch_add(1, Relaxed);
            }
        }
    }
    // With the check: a page landed into again still reads as it did when
    // left (nothing wrote it while left), but for its masked bytes.
    #[cfg(feature = "diagnostics")]
    for (i, &h) in how.iter().enumerate() {
        if h != 1 || fresh.contains(&i) {
            continue;
        }
        let page = (base + i) * KPAGE;
        let Some((our, _)) = our_of_page(page) else {
            continue;
        };
        let Some(e) = pages.at(our / BLOCK).entries.get_mut(&our) else {
            continue;
        };
        let Some(expect) = &mut e.expect else {
            continue;
        };
        // SAFETY: our own view of the page.
        let seen = unsafe { std::slice::from_raw_parts(our as *const u8, KPAGE) };
        let masked = |b: usize| (e.mask[b / 64] >> (b % 64)) & 1 == 1;
        let differ: Vec<usize> = (0..KPAGE).filter(|&b| !masked(b) && seen[b] != expect[b]).collect();
        if let Some(&first) = differ.first() {
            let n = STATS.drift.fetch_add(1, Relaxed) + 1;
            if n <= 12 {
                let end = (first + 8).min(KPAGE);
                tracing::warn!(
                    n,
                    page = format_args!("{:#x}", e.views[0]),
                    views = e.views.iter().filter(|&&v| v != 0).count(),
                    first,
                    bytes = differ.len(),
                    frames = frame.saturating_sub(e.born),
                    expected = ?&expect[first..end],
                    found = ?&seen[first..end],
                    "VICTORY_LAZY check: a page left was written while left"
                );
            }
            for b in differ {
                expect[b] = seen[b];
            }
        }
    }
    // The new bytes of the pages now left go into the copy and the masks.
    for (i, &h) in how.iter().enumerate() {
        let Some(new) = news.get(i) else {
            continue;
        };
        if h != 1 || new.iter().all(|&w| w == 0) {
            continue;
        }
        let page = (base + i) * KPAGE;
        let Some((our, _)) = our_of_page(page) else {
            continue;
        };
        let Some(e) = pages.at(our / BLOCK).entries.get_mut(&our) else {
            continue;
        };
        // SAFETY: the caller's: `now` and `held` hold the parts.
        unsafe { take_parts(title, now, held, parts, page) };
        for (m, &w) in e.mask.iter_mut().zip(new.iter()) {
            *m |= w;
        }
        #[cfg(feature = "diagnostics")]
        if let Some(expect) = &mut e.expect {
            // SAFETY: as above.
            unsafe { put_masked(e.held, expect.as_mut_ptr() as usize, new) };
        }
    }
    drop(pages);
    STATS.held_ns.fetch_add(locked.elapsed().as_nanos() as u64, Relaxed);
    // Pages merged now that were left (by this copy, where they could not
    // be left again): in first, or the merge would go in through our own
    // view under them and the serve, later, put older bytes over it (run
    // 20261128-223527: 430,765 such writes caught in four minutes, all
    // `land::piece` from `Shadow::land_card`).
    serve_merged(base, differing, Why::Merged);
    #[cfg(feature = "diagnostics")]
    if crate::model::check::on() && how.contains(&1) {
        crate::model::check::merged(title);
    }
    left
}

/// [`land`] when the mapping lock is not to be had at once (some 35
/// landings a frame, run 20261128-235712): no page is left new, as our
/// view of a page may not be looked up, but pages this copy left are found
/// through the views of them we know (a mapping change serves what it
/// changes first) and landed into again; the rest of those left are served
/// and merged now.
///
/// # Safety
/// [`land`]'s.
#[allow(clippy::too_many_arguments)]
unsafe fn land_busy(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    differing: &mut [bool],
    base: usize,
    copy: usize,
) {
    if COUNT.load(Relaxed) == 0 {
        return;
    }
    let kernel = KERNEL.read().unwrap_or_else(|e| e.into_inner());
    for i in 0..differing.len() {
        if !differing[i] {
            continue;
        }
        let page = (base + i) * KPAGE;
        if !MARKS.any(page / BLOCK, page / BLOCK + 1) || kernel.iter().any(|&(a, b)| a < page + KPAGE && page < b) {
            continue;
        }
        let Some(our) = our_of(page) else {
            continue;
        };
        let mut pages = lock(&PAGES[stripe(our / BLOCK)]);
        let Some(e) = pages.entries.get_mut(&our) else {
            continue;
        };
        if e.copy != copy || !e.views.contains(&page) {
            continue;
        }
        let mut new = [0u64; WORDS];
        for &(from, to) in parts {
            let (a, b) = ((title + from).max(page), (title + to).min(page + KPAGE));
            if a < b {
                // SAFETY: the caller's: `now` and `held` hold the part.
                unsafe { new_bytes(now.add(a - title), held.add(a - title), b - a, &mut new, a - page) };
            }
        }
        // SAFETY: as above.
        unsafe { take_parts(title, now, held, parts, page) };
        for (m, &w) in e.mask.iter_mut().zip(new.iter()) {
            *m |= w;
        }
        #[cfg(feature = "diagnostics")]
        if let Some(expect) = &mut e.expect {
            // SAFETY: as above.
            unsafe { put_masked(e.held, expect.as_mut_ptr() as usize, &new) };
        }
        differing[i] = false;
        STATS.again.fetch_add(1, Relaxed);
        STATS.kept_busy.fetch_add(1, Relaxed);
    }
    drop(kernel);
    serve_merged(base, differing, Why::Busy);
    #[cfg(feature = "diagnostics")]
    if crate::model::check::on() {
        crate::model::check::merged(title);
    }
}

/// Serves the pages left among those `differing` marks (4 KiB pages from
/// `base` on), which a landing merges now.
fn serve_merged(base: usize, differing: &[bool], why: Why) {
    if COUNT.load(Relaxed) == 0 {
        return;
    }
    for (i, _) in differing.iter().enumerate().filter(|(_, d)| **d) {
        let page = (base + i) * KPAGE;
        if MARKS.any(page / BLOCK, page / BLOCK + 1) {
            serve_view(page, why);
        }
    }
}

/// The fault handler, ahead of the guards' own: an access to a page left is
/// served and runs again.
fn install() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // Theirs first, so that this one, added after it as first, is
        // asked first.
        crate::watch::install();
        // SAFETY: the handler touches only the table and protections.
        unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    });
}

unsafe extern "system" fn on_fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH};
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 || r.ExceptionInformation[0] > 1 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1];
    let write = r.ExceptionInformation[0] == 1;
    let page = at & !(KPAGE - 1);
    if IN.with(Cell::get) != 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // (Not `marked`: a landing marks blocks before it counts the pages.)
    if MARKS.any(at / BLOCK, at / BLOCK + 1) {
        let own = crate::safecopy::failing_exit(r.ExceptionAddress as usize).is_some();
        if let Some(our) = serve_view(page, if own { Why::Own } else { Why::Title }) {
            if !own {
                TOUCHED.fetch_add(1, Relaxed);
                let frame = FRAME.load(Relaxed);
                let mut eager = lock(&EAGER);
                if eager.len() >= 1 << 16 {
                    eager.retain(|_, u| *u > frame);
                }
                eager.insert(our, frame + eager_frames());
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    // With the check: a write through our own view of a page left.
    #[cfg(feature = "diagnostics")]
    if write && crate::model::check::on() && COUNT.load(Relaxed) != 0 {
        let mut pages = lock(&PAGES[stripe(page / BLOCK)]);
        if pages.entries.contains_key(&page) {
            let n = STATS.beside.fetch_add(1, Relaxed);
            if n < 12 {
                let mut stack = [0usize; 6];
                stack[0] = r.ExceptionAddress as usize;
                // SAFETY: the context the system passes.
                crate::watch::probe::callers(unsafe { &*(*info).ContextRecord }, &mut stack[1..]);
                BESIDE.lock().unwrap_or_else(|e| e.into_inner()).push(stack);
            }
            serve(&mut pages, page, Why::Other);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    // Served by another thread after this access faulted: it goes again (a
    // write to a read-only block then goes on to the guards).
    if SERVED.iter().any(|s| s.load(Relaxed) == page) {
        let prot = protection(page);
        let fine = match prot {
            Some(PAGE_READWRITE) => true,
            Some(PAGE_READONLY) => !write,
            _ => false,
        };
        if fine {
            STATS.retried.fetch_add(1, Relaxed);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// The protection of committed memory at `at`.
fn protection(at: usize) -> Option<u32> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    (n != 0 && info.State == MEM_COMMIT).then_some(info.Protect)
}

/// The line for the log, every few seconds, per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let f = frames.max(1.0);
    let take = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / f;
    let served: Vec<f64> = STATS.served.iter().map(take).collect();
    let (left, again, bytes, calls) = (take(&STATS.left), take(&STATS.again), take(&STATS.bytes), take(&STATS.calls));
    let (hot, eager, refused, retried) = (take(&STATS.hot), take(&STATS.eager), take(&STATS.refused), take(&STATS.retried));
    let (wrong, checked, drift) = (STATS.wrong.load(Relaxed), STATS.checked.load(Relaxed), STATS.drift.load(Relaxed));
    let beside = STATS.beside.load(Relaxed);
    let handed = take(&STATS.handed);
    let (busy, unseen, kept_busy) = (take(&STATS.busy), take(&STATS.unseen), take(&STATS.kept_busy));
    let (waits, waited) = (take(&STATS.waits), take(&STATS.waited) / 1e6);
    let (land_ms, held_ms) = (take(&STATS.land_ns) / 1e6, take(&STATS.held_ns) / 1e6);
    tracing::info!(
        "lazy (VICTORY_LAZY) costs per frame: landing {land_ms:.2} ms on all threads, {held_ms:.2} of it with its page stripes locked; the table's locks found taken {waits:.0} times, {waited:.2} ms waited"
    );
    let stacks: Vec<[usize; 6]> = std::mem::take(&mut *BESIDE.lock().unwrap_or_else(|e| e.into_inner()));
    for stack in stacks {
        let at: Vec<usize> = stack.iter().copied().filter(|&a| a != 0).collect();
        tracing::warn!("VICTORY_LAZY check: our own code wrote a page left through our own view: {}", crate::timeline::names(&at).join(" < "));
    }
    let held = COUNT.load(Relaxed);
    let eager_now = EAGER.try_lock().map(|t| t.len()).unwrap_or(0);
    tracing::info!(
        "lazy (VICTORY_LAZY) per frame: {left:.0} pages left new, {again:.0} landed into again; served {:.1} title, {:.1} own copies, {:.1} ours asked, {:.1} kernel, {:.1} mapping, {:.1} copy gone, {:.1} other copy, {handed:.1} handed to it, {:.1} merged now, {:.1} unheld copy, {:.1} mapping busy ({busy:.1} landings, {kept_busy:.1} pages landed into again) ({:.2} MB); {unseen:.1} pages unseen; {calls:.0} protection calls; kept from it {hot:.1} hot, {eager:.1} eager, {refused:.1} refused; {retried:.1} retried. Now {held} pages left, {eager_now} eager. Check: {wrong} wrong of {checked}, {drift} written while left, {beside} written through our own view",
        served[0],
        served[1],
        served[2],
        served[3],
        served[4],
        served[5],
        served[6],
        served[7],
        served[8],
        served[9],
        bytes / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_bytes_go_into_held_and_the_mask() {
        let mut held = [7u8; 100];
        let mut now = held;
        now[3] = 1;
        now[40] = 9;
        now[99] = 2;
        let mut mask = [0u64; WORDS];
        // SAFETY: 100 bytes each, offset 200 + 100 < 4096.
        let n = unsafe { take_new(now.as_ptr(), held.as_mut_ptr(), 100, &mut mask, 200) };
        assert_eq!(n, 3);
        assert_eq!(held, now);
        let set: Vec<usize> = (0..KPAGE).filter(|&b| (mask[b / 64] >> (b % 64)) & 1 == 1).collect();
        assert_eq!(set, vec![203, 240, 299]);
        // Again: nothing new; the mask stays.
        // SAFETY: as above.
        assert_eq!(unsafe { take_new(now.as_ptr(), held.as_mut_ptr(), 100, &mut mask, 200) }, 0);
        // The card puts a byte back: it is new against held, and marked.
        now[3] = 7;
        // SAFETY: as above.
        assert_eq!(unsafe { take_new(now.as_ptr(), held.as_mut_ptr(), 100, &mut mask, 200) }, 1);
        assert_eq!(held[3], 7);
    }

    #[test]
    fn new_bytes_marks_each_byte_that_differs() {
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..200 {
            let n = 1 + (next() % 300) as usize;
            let offset = (next() % (KPAGE as u64 - n as u64)) as usize;
            let held: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let now: Vec<u8> = held.iter().map(|&b| if next() % 3 == 0 { b.wrapping_add(1 + (next() % 255) as u8) } else { b }).collect();
            let mut mask = [0u64; WORDS];
            // SAFETY: `n` bytes each, `offset + n < 4096`.
            let new = unsafe { new_bytes(now.as_ptr(), held.as_ptr(), n, &mut mask, offset) };
            let want: Vec<usize> = (0..n).filter(|&i| now[i] != held[i]).map(|i| offset + i).collect();
            let got: Vec<usize> = (0..KPAGE).filter(|&b| (mask[b / 64] >> (b % 64)) & 1 == 1).collect();
            assert_eq!(got, want);
            assert_eq!(new as usize, want.len());
        }
    }

    #[test]
    fn serving_puts_what_a_merge_would() {
        // Two landings over one page left, then served into a page the card
        // never saw: as the merge at each landing would have left it.
        let mut title = [5u8; 64];
        title[10] = 0xee; // the title's own byte, the card's never
        let mut merged = title;
        let mut held = [5u8; 64];
        let mut mask = [0u64; WORDS];
        for now in [[6u8; 64], {
            let mut n = [6u8; 64];
            n[20] = 5;
            n
        }] {
            // The merge: bytes of now that differ from held go to title.
            let mut h = held;
            for i in 0..64 {
                if now[i] != h[i] && i != 10 {
                    merged[i] = now[i];
                    h[i] = now[i];
                }
            }
            let mut now = now;
            now[10] = held[10];
            // SAFETY: 64 bytes each.
            unsafe { take_new(now.as_ptr(), held.as_mut_ptr(), 64, &mut mask, 0) };
        }
        for i in 0..64 {
            if (mask[0] >> i) & 1 == 1 {
                title[i] = held[i];
            }
        }
        assert_eq!(title, merged);
    }
}
