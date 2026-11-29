//! Bytes of our buffers alive by where they lie, counted down when the
//! last reference to each goes: an object of ours the buffer holds as
//! private data says so, as `crate::pool`'s pieces do. "Made so far" said
//! how many were ever made, not what holds memory now.

use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::Location;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Where a buffer lies.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub(crate) enum Kind {
    /// Upload memory: the PC's, write-combined.
    Upload = 0,
    /// The PC's memory, write-back, that shaders may write.
    Shared,
    /// The card's own memory the CPU maps (the resizable BAR).
    CardMapped,
    /// Read-back memory: the PC's.
    Readback,
}

const KINDS: usize = 4;

/// Per kind: buffers alive, bytes alive.
static ALIVE: [[AtomicU64; 2]; KINDS] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; KINDS];

/// Per kind: buffers alive and bytes alive.
pub(crate) fn alive() -> [[u64; 2]; KINDS] {
    std::array::from_fn(|k| [ALIVE[k][0].load(Ordering::Relaxed), ALIVE[k][1].load(Ordering::Relaxed)])
}

/// By the place in our code that asked for them, and kind: buffers and
/// bytes alive.
type Places = HashMap<(&'static str, u32, usize), [u64; 2]>;
static BY_PLACE: Mutex<Option<Places>> = Mutex::new(None);

fn place(at: &'static Location<'static>, kind: usize, buffers: i64, bytes: i64) {
    let mut places = BY_PLACE.lock().unwrap_or_else(|e| e.into_inner());
    let entry = places.get_or_insert_with(HashMap::new).entry((at.file(), at.line(), kind)).or_insert([0, 0]);
    entry[0] = entry[0].saturating_add_signed(buffers);
    entry[1] = entry[1].saturating_add_signed(bytes);
}

/// The `n` places holding the most bytes alive: file, line, kind, buffers,
/// bytes.
pub(crate) fn biggest(n: usize) -> Vec<(&'static str, u32, Kind, u64, u64)> {
    const ORDER: [Kind; KINDS] = [Kind::Upload, Kind::Shared, Kind::CardMapped, Kind::Readback];
    let places = BY_PLACE.lock().unwrap_or_else(|e| e.into_inner());
    let mut all: Vec<_> = places
        .iter()
        .flat_map(|m| m.iter())
        .filter(|(_, v)| v[1] > 0)
        .map(|(&(file, line, kind), v)| (file, line, ORDER[kind], v[0], v[1]))
        .collect();
    all.sort_by(|a, b| b.4.cmp(&a.4));
    all.truncate(n);
    all
}

#[repr(C)]
struct Gone {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    kind: usize,
    bytes: u64,
    at: &'static Location<'static>,
}

struct Methods([*const (); 3]);
// SAFETY: plain function pointers.
unsafe impl Sync for Methods {}

static METHODS: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Gone>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Gone>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Gone>());
            ALIVE[gone.kind][0].fetch_sub(1, Ordering::Relaxed);
            ALIVE[gone.kind][1].fetch_sub(gone.bytes, Ordering::Relaxed);
            place(gone.at, gone.kind, -1, -(gone.bytes as i64));
        }
        left
    }
}

/// Counts `buffer` (`bytes`) alive as `kind` until its last reference goes,
/// with the place that asked for it (through `#[track_caller]`).
#[track_caller]
pub(crate) fn track(buffer: &ID3D12Resource, kind: Kind, bytes: u64) {
    const KEY: GUID = GUID::from_u128(0x2b8d4c71_93e5_4f0a_b6d2_5e1c7a90f344);
    let at = Location::caller();
    let made =
        Box::into_raw(Box::new(Gone { methods: &METHODS.0, references: AtomicU32::new(1), kind: kind as usize, bytes, at }));
    ALIVE[kind as usize][0].fetch_add(1, Ordering::Relaxed);
    ALIVE[kind as usize][1].fetch_add(bytes, Ordering::Relaxed);
    place(at, kind as usize, 1, bytes as i64);
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the buffer takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        // (Refused, the buffer holds no reference: ours, dropped here,
        // counts it down at once.)
        let _ = buffer.SetPrivateDataInterface(&KEY, &object);
    }
}
