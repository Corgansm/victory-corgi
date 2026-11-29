//! Diagnostics: the card's time in the title's lists pass by pass
//! (`VICTORY_PASS_TIMES=<seconds>`). From that long after the first list on,
//! for [`FRAMES`] frames, a timestamp goes into each title list where it
//! starts, at each of its syncs and barrier groups, and where it closes.
//! The time between two stamps of one host list is a segment, named by the
//! pipelines (their shaders' stages and hashes) bound in it. Then one line:
//! the costliest names, in milliseconds of the card's a frame.
//!
//! The title's shipping build marks no passes of its own (no events on its
//! lists), and RenderDoc's per-event times were not to be trusted on a
//! capture of the world (2026-11-29): this times the title's own work as it
//! runs, overlap and all.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// Frames timed.
const FRAMES: u64 = 10;
/// Stamps for the window (10 frames of some 900 syncs and 200 lists).
const MOST: usize = 1 << 16;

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
}

static POOL: OnceLock<Option<Pool>> = OnceLock::new();
static NEXT: AtomicUsize = AtomicUsize::new(0);
static WINDOW: Mutex<Window> = Mutex::new(Window { began: None, done: false, stamps: Vec::new(), bound: None });

fn at() -> Option<f64> {
    static AT: OnceLock<Option<f64>> = OnceLock::new();
    *AT.get_or_init(|| std::env::var("VICTORY_PASS_TIMES").ok()?.trim().parse().ok())
}

fn since_start() -> f64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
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
    if window.done {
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
    put(list, key, false);
}

/// The first stamp of `list` (the host side `key`), where its recording
/// starts.
pub(crate) fn start(list: &ID3D12GraphicsCommandList, key: usize) {
    put(list, key, true);
}

fn put(list: &ID3D12GraphicsCommandList, key: usize, start: bool) {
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
    // SAFETY: an open list; the index is in the heap, the offset in the buffer.
    unsafe {
        list.EndQuery(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, at as u32);
        list.ResolveQueryData(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, at as u32, 1, &pool.buffer, (at * 8) as u64);
    }
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let named = window.bound.as_mut().and_then(|b| b.remove(&key)).unwrap_or_default();
    window.stamps.push(Stamp { at, list: key, named, start });
}

/// The list `key` starts again: what was bound before is not its.
pub(crate) fn restarted(key: usize) {
    if !open() {
        return;
    }
    if let Some(b) = WINDOW.lock().unwrap_or_else(|e| e.into_inner()).bound.as_mut() {
        b.remove(&key);
    }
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
    let (mut total, mut lost) = (0.0f64, 0usize);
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
                let e = by.entry(name).or_default();
                e.0 += ms;
                e.1 += 1;
                total += ms;
            }
        }
        last.insert(s.list, t);
    }
    let f = FRAMES as f64;
    let mut sorted: Vec<(String, (f64, usize))> = by.into_iter().collect();
    sorted.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let top: Vec<String> = sorted
        .iter()
        .take(24)
        .map(|(name, (ms, n))| format!("{:.2} ms in {:.0} ({})", ms / f, *n as f64 / f, name.chars().take(160).collect::<String>()))
        .collect();
    tracing::info!(
        "the card's time in the title's lists per frame, by the pipelines of each stretch between syncs (VICTORY_PASS_TIMES, {FRAMES} frames, {} stamps, {lost} not written): {:.2} ms in all; the costliest: {}",
        window.stamps.len(),
        total / f,
        top.join("; ")
    );
}
