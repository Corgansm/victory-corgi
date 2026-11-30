//! Diagnostics: the card's time in the title's lists pass by pass
//! (`VICTORY_PASS_TIMES=<seconds>`). From that long after the first list on,
//! for [`FRAMES`] frames, a timestamp goes into each title list where it
//! starts, at each of its syncs and barrier groups, and where it closes.
//! The time between two stamps of one host list is a segment, named by the
//! pipelines (their shaders' stages and hashes) bound in it. Then one line:
//! the costliest names, in milliseconds of the card's a frame.
//!
//! With `VICTORY_PASS_FINE=1` the title's dispatches (compute, mesh and
//! indirect) get a stamp just before and just after them too, so a
//! dispatch's own time is its own segment ("alone: ..."), and what its
//! stretch holds besides (binding, our own copies, the waits) is the
//! segment before it.
//!
//! The title's shipping build marks no passes of its own (no events on its
//! lists), and RenderDoc's per-event times were not to be trusted on a
//! capture of the world (2026-11-29): this times the title's own work as it
//! runs, overlap and all.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// The title's kind of list for its compute queue.
const COMPUTE: u32 = 2;
/// Frames timed.
const FRAMES: u64 = 10;
/// Stamps for the window (10 frames of some 900 syncs and 200 lists, and
/// with [`fine`] two for each of some 2,000 dispatches).
const MOST: usize = 1 << 18;

struct Pool {
    heap: ID3D12QueryHeap,
    buffer: ID3D12Resource,
    back: usize,
}
// SAFETY: free-threaded objects, and a mapping only read.
unsafe impl Send for Pool {}
// SAFETY: as above.
unsafe impl Sync for Pool {}

/// What a stamp ends: the host list it is in, and the pipelines bound
/// since the stamp before it in that list.
struct Stamp {
    at: usize,
    list: usize,
    named: Vec<String>,
    /// A list's first stamp: it ends nothing.
    start: bool,
}

struct Window {
    began: Option<u64>,
    done: bool,
    stamps: Vec<Stamp>,
    /// By host list: the pipelines bound since its last stamp.
    bound: Option<HashMap<usize, Vec<String>>>,
    /// By host list: the title's kind of list (2, its compute queue's).
    kinds: Option<HashMap<usize, u32>>,
    /// By host list: its stamps not yet copied out of the heap. They are
    /// copied where it closes: a copy between two dispatches makes the card
    /// drain, which a stamp alone does not, and with [`fine`] that was most
    /// of the time measured (173 ms a frame of segments, 2026-11-29).
    pending: Option<HashMap<usize, Vec<u32>>>,
    /// With [`every`]: when the next window may open (seconds since the start).
    next_at: Option<f64>,
}

static POOL: OnceLock<Option<Pool>> = OnceLock::new();
static NEXT: AtomicUsize = AtomicUsize::new(0);
static WINDOW: Mutex<Window> = Mutex::new(Window { began: None, done: false, stamps: Vec::new(), bound: None, kinds: None, pending: None, next_at: None });

fn at() -> Option<f64> {
    static AT: OnceLock<Option<f64>> = OnceLock::new();
    *AT.get_or_init(|| std::env::var("VICTORY_PASS_TIMES").ok()?.trim().parse().ok())
}

fn since_start() -> f64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

/// `VICTORY_PASS_EVERY=<seconds>`: a window again that long after each
/// report, so one run of ordinary play gives many (0 or unset: one).
fn every() -> Option<f64> {
    static EVERY: OnceLock<Option<f64>> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("VICTORY_PASS_EVERY").ok()?.trim().parse().ok().filter(|&s: &f64| s > 0.0))
}

/// Whether the window is open now (it opens, and closes, here).
fn open() -> bool {
    let Some(at) = at() else {
        return false;
    };
    if since_start() < at {
        return false;
    }
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if window.done || window.next_at.is_some_and(|next| since_start() < next) {
        return false;
    }
    let frame = crate::frame::current();
    let began = *window.began.get_or_insert(frame);
    if frame >= began + FRAMES {
        window.done = true;
        drop(window);
        std::thread::spawn(report);
        return false;
    }
    true
}

fn pool() -> Option<&'static Pool> {
    POOL.get_or_init(|| {
        let host = crate::host::host()?;
        let (buffer, back) = host.shared_buffer(8 * MOST as u64)?;
        // SAFETY: plain object creation; a fresh mapping of that size.
        unsafe {
            std::ptr::write_bytes(back, 0, 8 * MOST);
            let mut heap: Option<ID3D12QueryHeap> = None;
            host.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: MOST as u32, NodeMask: 0 },
                    &mut heap,
                )
                .ok()?;
            tracing::info!("VICTORY_PASS_TIMES: the card's times in the title's lists, {FRAMES} frames from now");
            Some(Pool { heap: heap?, buffer, back: back as usize })
        }
    })
    .as_ref()
}

/// The title bound `pipeline` in the list whose host side is `list`.
pub(crate) fn bound(list: usize, pipeline: crate::object::This) {
    if pipeline.is_null() || !open() {
        return;
    }
    let name = crate::pipeline::describe(pipeline);
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let named = window.bound.get_or_insert_with(HashMap::new).entry(list).or_default();
    if !named.contains(&name) {
        named.push(name);
    }
}

/// A stamp into `list` (open, recording), the host side `key`: the end of
/// one segment and the start of the next.
pub(crate) fn stamp(list: &ID3D12GraphicsCommandList, key: usize) {
    put(list, key, false, None);
}

/// The first stamp of `list` (the host side `key`), where its recording
/// starts.
pub(crate) fn start(list: &ID3D12GraphicsCommandList, key: usize) {
    put(list, key, true, None);
}

/// Whether each dispatch is timed alone (`VICTORY_PASS_FINE=1`).
fn fine() -> bool {
    static FINE: OnceLock<bool> = OnceLock::new();
    *FINE.get_or_init(|| std::env::var("VICTORY_PASS_FINE").is_ok_and(|v| v.trim() == "1"))
}

/// Just before a dispatch of the title's into `list`: the end of what its
/// stretch held before it, named "before: " and the pipelines bound.
pub(crate) fn before_dispatch(list: &ID3D12GraphicsCommandList, key: usize) {
    if fine() {
        put(list, key, false, Some(&|named: Vec<String>| {
            let mut named = named;
            named.sort();
            format!("before: {}", if named.is_empty() { "(none bound)".to_string() } else { named.join(" + ") })
        }));
    }
}

/// Just after a dispatch of the title's (`what`, its kind) with `pipeline`
/// bound: the dispatch alone.
pub(crate) fn after_dispatch(list: &ID3D12GraphicsCommandList, key: usize, what: &str, pipeline: crate::object::This) {
    if fine() {
        put(list, key, false, Some(&|_| format!("alone: {what} {}", crate::pipeline::describe(pipeline))));
    }
}

/// Just after one of the title's other operations (`what`): it alone.
pub(crate) fn after_op(list: &ID3D12GraphicsCommandList, key: usize, what: &str) {
    if fine() {
        put(list, key, false, Some(&|_| format!("alone: {what}")));
    }
}

/// A stamp; `name`, where given, names the segment it ends from the
/// pipelines bound in it.
fn put(list: &ID3D12GraphicsCommandList, key: usize, start: bool, name: Option<&dyn Fn(Vec<String>) -> String>) {
    if !open() {
        return;
    }
    let Some(pool) = pool() else {
        return;
    };
    let at = NEXT.fetch_add(1, Ordering::Relaxed);
    if at >= MOST {
        return;
    }
    // SAFETY: an open list; the index is in the heap.
    unsafe { list.EndQuery(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, at as u32) };
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    window.pending.get_or_insert_with(HashMap::new).entry(key).or_default().push(at as u32);
    let mut named = window.bound.as_mut().and_then(|b| b.remove(&key)).unwrap_or_default();
    if let Some(name) = name {
        named = vec![name(named)];
    }
    window.stamps.push(Stamp { at, list: key, named, start });
}

/// `list` (the host side `key`) closes: its last stamp, then the copies of
/// its stamps out of the heap, runs of consecutive ones a copy each.
pub(crate) fn close(list: &ID3D12GraphicsCommandList, key: usize) {
    put(list, key, false, None);
    let Some(Some(pool)) = POOL.get() else {
        return;
    };
    let Some(mut at) = WINDOW.lock().unwrap_or_else(|e| e.into_inner()).pending.as_mut().and_then(|p| p.remove(&key)) else {
        return;
    };
    at.sort_unstable();
    let mut i = 0;
    while i < at.len() {
        let mut j = i + 1;
        while j < at.len() && at[j] == at[j - 1] + 1 {
            j += 1;
        }
        // SAFETY: an open list; the indices are in the heap, the offsets in the buffer.
        unsafe {
            list.ResolveQueryData(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, at[i], (j - i) as u32, &pool.buffer, u64::from(at[i]) * 8);
        }
        i = j;
    }
}

/// The list `key`, of the title's `kind`, starts again: what was bound
/// before is not its.
pub(crate) fn restarted(key: usize, kind: u32) {
    if !open() {
        return;
    }
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    window.kinds.get_or_insert_with(HashMap::new).insert(key, kind);
    if let Some(b) = window.bound.as_mut() {
        b.remove(&key);
    }
}

/// Spans joined where they meet or cross, in order.
fn merged(mut spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The length of joined spans.
fn measure(spans: &[(u64, u64)]) -> u64 {
    spans.iter().map(|(a, b)| b - a).sum()
}

/// The length two sets of joined spans have in common.
fn overlap(x: &[(u64, u64)], y: &[(u64, u64)]) -> u64 {
    let (mut i, mut j, mut sum) = (0, 0, 0);
    while i < x.len() && j < y.len() {
        let (a, b) = (x[i].0.max(y[j].0), x[i].1.min(y[j].1));
        if a < b {
            sum += b - a;
        }
        if x[i].1 < y[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    sum
}

/// Once the card has run the window's lists: the line.
fn report() {
    std::thread::sleep(std::time::Duration::from_secs(3));
    let (Some(Some(pool)), Some(host)) = (POOL.get(), crate::host::host()) else {
        return;
    };
    let frequency = host.timestamp_frequency() as f64;
    if frequency == 0.0 {
        return;
    }
    let window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the mapping holds `MOST` tick counts the card wrote.
    let back = unsafe { std::slice::from_raw_parts(pool.back as *const u64, MOST) };
    let mut last: HashMap<usize, u64> = HashMap::new();
    let mut by: HashMap<String, (f64, usize)> = HashMap::new();
    let (mut total, mut lost, mut computed) = (0.0f64, 0usize, 0.0f64);
    // The segments as spans of the card's clock: the waits for values, and
    // all the others.
    let (mut waits, mut others): (Vec<(u64, u64)>, Vec<(u64, u64)>) = (Vec::new(), Vec::new());
    for s in &window.stamps {
        let t = back[s.at];
        if t == 0 {
            lost += 1;
            continue;
        }
        if !s.start
            && let Some(&before) = last.get(&s.list)
            && t >= before
        {
            let ms = (t - before) as f64 / frequency * 1e3;
            // A segment longer than a frame spans a reuse of the list.
            if ms < 100.0 {
                let mut named = s.named.clone();
                named.sort();
                let name = if named.is_empty() { "(no pipeline bound: copies, clears, our own, waits)".to_string() } else { named.join(" + ") };
                let compute = window.kinds.as_ref().and_then(|k| k.get(&s.list)) == Some(&COMPUTE);
                let name = if compute { format!("[compute queue] {name}") } else { name };
                if compute {
                    computed += ms;
                }
                if name.ends_with("alone: wait value") {
                    waits.push((before, t));
                } else {
                    others.push((before, t));
                }
                let e = by.entry(name).or_default();
                e.0 += ms;
                e.1 += 1;
                total += ms;
            }
        }
        last.insert(s.list, t);
    }
    let f = FRAMES as f64;
    // By kind: what each "alone" segment timed, the gaps before them, and
    // the stretches between syncs (draws, mostly).
    let mut kinds: HashMap<&str, (f64, usize)> = HashMap::new();
    for (name, (ms, n)) in &by {
        let name = name.strip_prefix("[compute queue] ").unwrap_or(name);
        let kind = if let Some(rest) = name.strip_prefix("alone: ") {
            ["indirect dispatch", "indirect mesh", "indirect draw", "indexed draw", "dispatch", "mesh", "draw"]
                .into_iter()
                .find(|k| rest.starts_with(&format!("{k} ")))
                .unwrap_or(rest)
        } else if name.starts_with("before: ") {
            "between them"
        } else if name.starts_with("(no pipeline") {
            "no pipeline bound"
        } else {
            "stretches with pipelines"
        };
        let e = kinds.entry(kind).or_default();
        e.0 += ms;
        e.1 += n;
    }
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    tracing::info!(
        "the card's time in the title's lists per frame, by kind (VICTORY_PASS_TIMES): {}",
        kinds.iter().map(|(k, (ms, n))| format!("{k} {:.2} ms in {:.0}", ms / f, *n as f64 / f)).collect::<Vec<_>>().join("; ")
    );
    let ms = |ticks: u64| ticks as f64 / frequency * 1e3 / f;
    let (waits, others) = (merged(waits), merged(others));
    let (first, end) = (
        waits.iter().chain(&others).map(|s| s.0).min().unwrap_or(0),
        waits.iter().chain(&others).map(|s| s.1).max().unwrap_or(0),
    );
    let (waited, busy) = (measure(&waits), measure(&others));
    let idle = waited - overlap(&waits, &others);
    tracing::info!(
        "the card's clock over the {FRAMES} frames, per frame: {:.2} ms from the first stamp to the last, {:.2} ms in the title's lists' segments but its waits for values, {:.2} ms in those waits, {:.2} ms of which no other segment ran in",
        ms(end - first),
        ms(busy),
        ms(waited),
        ms(idle),
    );
    let mut sorted: Vec<(String, (f64, usize))> = by.into_iter().collect();
    sorted.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let top: Vec<String> = sorted
        .iter()
        .take(40)
        .map(|(name, (ms, n))| format!("{:.2} ms in {:.0} ({})", ms / f, *n as f64 / f, name.chars().take(160).collect::<String>()))
        .collect();
    tracing::info!(
        "the card's time in the title's lists per frame, by the pipelines of each stretch between syncs (VICTORY_PASS_TIMES, {FRAMES} frames, {} stamps, {lost} not written): {:.2} ms in all, {:.2} of it in the compute queue's lists; the costliest: {}",
        window.stamps.len(),
        total / f,
        computed / f,
        top.join("; ")
    );
    // Every timed segment by itself, for comparing runs pipeline by
    // pipeline (ms a frame / segments a frame).
    tracing::info!(
        "passtime all: {}",
        sorted.iter().map(|(name, (ms, n))| format!("{name}={:.4}/{:.1}", ms / f, *n as f64 / f)).collect::<Vec<_>>().join("|")
    );
    drop(window);
    again();
}

/// With [`every`]: the window starts over that long from now.
fn again() {
    let Some(every) = every() else {
        return;
    };
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    window.began = None;
    window.stamps.clear();
    window.bound = None;
    window.kinds = None;
    window.pending = None;
    NEXT.store(0, Ordering::Relaxed);
    if let Some(Some(pool)) = POOL.get() {
        // SAFETY: a mapping of `MOST` tick counts of ours.
        unsafe { std::ptr::write_bytes(pool.back as *mut u64, 0, MOST) };
    }
    window.next_at = Some(since_start() + every);
    window.done = false;
}

#[cfg(test)]
mod tests {
    use super::{measure, merged, overlap};

    #[test]
    fn spans_join_and_overlap() {
        let x = merged(vec![(5, 9), (0, 2), (1, 3), (9, 10)]);
        assert_eq!(x, vec![(0, 3), (5, 10)]);
        assert_eq!(measure(&x), 8);
        let y = merged(vec![(2, 6), (8, 20)]);
        assert_eq!(overlap(&x, &y), 1 + 1 + 2);
        assert_eq!(overlap(&x, &[]), 0);
    }
}
