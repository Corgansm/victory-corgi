//! Opt-in compatibility hooks for known title builds.
//!
//! LOCAL: copied from vitutu1/victory-perf crates/victory-loader/src/hooks.rs, which ported it from
//! ZigZagBoi1/ScarlettPort (`runtime/victory`, GPL-3.0-or-later).
//! Only per-build offsets and short byte signatures live here (asset policy:
//! nothing of the title itself). Every hook checks the build's hash and the
//! exact bytes it replaces, and does nothing otherwise.

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// First 16 hex digits of the BLAKE3 of the Series X 1.0.2.1 executable.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// The 1.0.2.1 executable's PE header: its link time stamp and
/// `SizeOfImage`. A copy patched in its code only (the low-spec build of it,
/// `scarlett_lowspec.py`) keeps both while its hash differs.
const BUILD_1_0_2_1_HEADER: (u32, u32) = (0x6af7_83d4, 0x0b06_d000);

/// Whether the image at `base` (whose file's BLAKE3 is `hash`) is the
/// 1.0.2.1 executable or a copy of it patched in its code. The hooks still
/// check every byte they replace, so a site the copy changed is skipped.
///
/// # Safety
/// `base` is a mapped image with its headers.
unsafe fn is_1_0_2_1(base: usize, hash: &blake3::Hash) -> bool {
    if hash.to_hex().starts_with(BUILD_1_0_2_1) {
        return true;
    }
    let at = base as *const u8;
    // SAFETY: the DOS and PE headers of the mapped image (the PE header
    // lies in its first page).
    let (signature, stamp, size) = unsafe {
        let pe = at.add(0x3c).cast::<u32>().read_unaligned() as usize;
        if pe > 0x1000 - 0x60 {
            return false;
        }
        (
            at.add(pe).cast::<u32>().read_unaligned(),
            at.add(pe + 8).cast::<u32>().read_unaligned(),
            at.add(pe + 24 + 56).cast::<u32>().read_unaligned(),
        )
    };
    let copy = signature == 0x4550 && (stamp, size) == BUILD_1_0_2_1_HEADER;
    if copy {
        tracing::info!("a patched copy of the 1.0.2.1 executable: its hooks are checked byte by byte");
    }
    copy
}

/// Environment variable that turns the watchdog hook on.
pub(crate) const NO_WATCHDOG_ENV: &str = "VICTORY_NO_WATCHDOG";

/// One code patch: `rva` must hold exactly `expect` before `new` is written.
struct Patch<'a> {
    what: &'static str,
    rva: usize,
    expect: &'a [u8],
    new: &'a [u8],
}

/// The title's watchdog thread ends the process on purpose when its main
/// thread has not advanced for about 30 one-second ticks. Two places do it:
/// the handler it calls (`mov dword ptr [0], imm32`) and, when the handler
/// returns or is unset, a fallback right after the call (`mov dword ptr [0],
/// 0; int3`). Jumping over the whole block returns the loop to its normal
/// path; the first patch makes the handler harmless if something else calls it.
const WATCHDOG: &[Patch<'static>] = &[
    Patch {
        what: "watchdog: skip the call and the fallback fault",
        rva: 0x2215c27,
        // mov rax, [rip + disp32] (the handler pointer)
        expect: &[0x48, 0x8B, 0x05, 0x1A, 0x07, 0xFA, 0x04],
        // jmp +0x18 (to the loop's normal continuation), then NOPs
        new: &[0xEB, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90],
    },
    Patch {
        what: "watchdog: handler's deliberate fault",
        rva: 0x23cf683,
        expect: &[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D],
        // an eleven-byte NOP
        new: &[0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0],
    },
];

/// Applies the watchdog patches whose bytes match. Returns how many applied.
///
/// # Safety
/// `base` is the mapped image whose original BLAKE3 is `hash`, and no title
/// code is running yet.
pub(crate) unsafe fn disarm_watchdog(base: usize, hash: &blake3::Hash) -> usize {
    // SAFETY: forwarded from this function's contract.
    if !unsafe { is_1_0_2_1(base, hash) } {
        return 0;
    }
    WATCHDOG
        .iter()
        // SAFETY: forwarded from this function's contract.
        .filter(|p| unsafe { apply(base, p) })
        .count()
}

/// Environment variable that pins the title's internal render scale
/// (`0.2..=1.0` of the output size). Testing lever, off by default.
pub(crate) const RENDER_SCALE_ENV: &str = "VICTORY_RENDER_SCALE";
/// Environment variable that makes the title use its own temporal upscaler
/// on every console profile (Series S otherwise picks FSR).
pub(crate) const OWN_UPSCALER_ENV: &str = "VICTORY_OWN_UPSCALER";
/// Environment variable that makes the title upscale with FidelityFX on every
/// console profile (Series X otherwise uses its own upscaler). Its upscale is
/// then one `ffxDispatch` call, which DLSS takes (`VICTORY_UPSCALE=dlss`,
/// victory-hle's `ffx.rs`). [`OWN_UPSCALER_ENV`] wins over it. From
/// ProjectLeonida/mandy's `LEONIDA_FSR_UPSCALER`.
pub(crate) const FIDELITYFX_ENV: &str = "VICTORY_FIDELITYFX";

/// A patch whose bytes are computed at load time.
struct OwnedPatch {
    what: &'static str,
    rva: usize,
    expect: Vec<u8>,
    new: Vec<u8>,
}

/// The upscaler choice: `mov eax, 6` (own upscaler) then `cmovne eax, ecx`
/// (FSR when the profile asks for it). NOPing the cmovne keeps 6.
const OWN_UPSCALER: Patch<'static> = Patch {
    what: "upscaler: always the title's own",
    rva: 0x7e9426,
    expect: &[0x0F, 0x45, 0xC1],
    new: &[0x0F, 0x1F, 0x00],
};

/// The upscaler choice again ([`OWN_UPSCALER`]), from two instructions
/// earlier: `test al, al` asks whether the console is a Series S (the device
/// type, 6), and only then does the `cmovne` take ecx, which is 7 (FidelityFX)
/// when the title has that upscaler and 6 without it. `or al, 1` gives every
/// console the Series S answer. Off Series S the FidelityFX upscaler renders at
/// scale 1.0 (its other load, [`FSR_LOAD_OTHER`]). From ProjectLeonida/mandy.
const FIDELITYFX: Patch<'static> = Patch {
    what: "upscaler: FidelityFX on every console",
    rva: 0x7e941f,
    expect: &[0x84, 0xC0, 0xB8, 0x06, 0, 0, 0, 0x0F, 0x45, 0xC1],
    new: &[0x0C, 0x01, 0xB8, 0x06, 0, 0, 0, 0x0F, 0x45, 0xC1],
};

/// The scale the FidelityFX upscaler loads on Series S, and where the constant is.
const FSR_SCALE_S: (f32, usize) = (2.0 / 3.0, 0x615d95c);
/// The scale it loads on the other consoles, and where the constant is.
const FSR_SCALE_OTHER: (f32, usize) = (1.0, 0x5fc6ed8);
/// The two loads, `vmovss xmm0, [rip + disp32]` (the next instruction at +8):
/// Series S, the other consoles.
const FSR_LOAD_S: usize = 0x28ef6b2;
const FSR_LOAD_OTHER: usize = 0x28ef6a8;

/// Read-only float constants of this build usable as the FSR scale:
/// value, RVA. The two its loads read untouched are among them.
const FSR_SCALES: [(f32, usize); 8] = [
    (0.5, 0x5fc6edc),
    (0.4, 0x5fc6f90),
    (1.0 / 3.0, 0x615a240),
    (0.75, 0x6159b04),
    FSR_SCALE_S,
    FSR_SCALE_OTHER,
    (0.6, 0x615a220),
    (0.58, 0x61671d4),
];

/// How near a scale asked for must be to one of [`FSR_SCALES`] to take it.
const FSR_SCALE_NEAR: f32 = 5e-3;

/// Environment variable that also points the FidelityFX upscaler's
/// maximum-size vtable slot at its scaled-size function
/// (`VICTORY_FSR_MAX_SCALED=1`; off by default). Leonida found that with that
/// slot patched, Series X through FidelityFX below scale 1.0 draws only the
/// interface over a black world; left off, the requested scale renders lit.
pub(crate) const FSR_MAX_SCALED_ENV: &str = "VICTORY_FSR_MAX_SCALED";

/// The render-scale patches for `scale`, with the image at `base`:
/// - the own upscaler's minimum scale (an immediate, 2/3 by default) set to
///   `scale` and its maximum made equal to the minimum (`vmaxss` → `vmovss`),
///   so the scale is fixed;
/// - FSR's scale (a load of 2/3 on Series S, another of 1.0 on the other
///   consoles) pointed at a constant equal to `scale`, when this build has one,
///   and its maximum size made the scaled size (vtable slot 11 → slot 10's
///   function) only when `max_scaled` is set.
fn render_scale_patches(base: usize, scale: f32, fsr: bool, max_scaled: bool) -> Vec<OwnedPatch> {
    let mut patches = vec![
        OwnedPatch {
            what: "render scale: own upscaler minimum",
            rva: 0x28f1e7e,
            expect: vec![0xAB, 0xAA, 0x2A, 0x3F],
            new: scale.to_le_bytes().to_vec(),
        },
        OwnedPatch {
            what: "render scale: own upscaler maximum = minimum",
            rva: 0x28f1e87,
            expect: vec![0xC5, 0xFA, 0x5F, 0x86, 0x90, 0, 0, 0],
            new: vec![0xC5, 0xFA, 0x10, 0x86, 0x90, 0, 0, 0],
        },
    ];
    if !fsr {
        return patches;
    }
    // Within half a hundredth: the live menus write the scale with two
    // decimals (2/3 as 0.67), and the constants are two hundredths apart or
    // more (0.58, 0.6). A run at 0.67 that missed 2/3 rendered Series X at 1.0
    // through FidelityFX, and the title's render-target pool stopped it at its
    // breakpoint (+0x2219650, run 20261202-030828).
    match FSR_SCALES.iter().find(|(v, _)| (v - scale).abs() < FSR_SCALE_NEAR) {
        Some(&(_, constant)) => {
            // vmovss xmm0, [rip + disp32]; the next instruction is at +8.
            let load = |at: usize, constant: usize| {
                let disp = (constant as i64 - (at as i64 + 8)) as i32;
                [&[0xC5, 0xFA, 0x10, 0x05][..], &disp.to_le_bytes()].concat()
            };
            for (what, at, stock) in [
                ("render scale: FSR scale", FSR_LOAD_S, FSR_SCALE_S.1),
                ("render scale: FSR scale off Series S", FSR_LOAD_OTHER, FSR_SCALE_OTHER.1),
            ] {
                // A load that reads this scale already stays as it is.
                if constant != stock {
                    patches.push(OwnedPatch { what, rva: at, expect: load(at, stock), new: load(at, constant) });
                }
            }
            if max_scaled {
                patches.push(OwnedPatch {
                    what: "render scale: FSR maximum = scaled size",
                    rva: 0x6300ba8,
                    expect: ((base + 0x28ef6f0) as u64).to_le_bytes().to_vec(),
                    new: ((base + 0x28ef680) as u64).to_le_bytes().to_vec(),
                });
            }
        }
        None => tracing::warn!(
            scale,
            "no FSR constant for this scale (1/3, 0.4, 0.5, 0.58, 0.6, 2/3, 0.75, 1); FSR keeps its own (use {OWN_UPSCALER_ENV}=1)"
        ),
    }
    patches
}

/// The smallest render scale the title starts with: 0.39 of 1920x1080 is the
/// low-spec copy's own 748x421. At 0.2 (384x216) the title read through a null
/// pointer just past the loading screen (run 20261126-201251, its code at
/// +0x28e3ef1) and its own crash reporter ran; sizes between are untested. A
/// smaller scale asked for is raised to this.
pub(crate) const LEAST_RENDER_SCALE: f32 = 0.39;

/// The scale `VICTORY_RENDER_SCALE` asks for, if valid (from 0.2), raised to
/// [`LEAST_RENDER_SCALE`].
fn parse_scale(text: &str) -> Option<f32> {
    let v: f32 = text.trim().parse().ok()?;
    (0.2..=1.0).contains(&v).then_some(v.max(LEAST_RENDER_SCALE))
}

/// Applies the resolution levers asked for in the environment
/// ([`RENDER_SCALE_ENV`], [`OWN_UPSCALER_ENV`], [`FIDELITYFX_ENV`]). Returns how many applied.
///
/// # Safety
/// As `disarm_watchdog`.
pub(crate) unsafe fn resolution_levers(base: usize, hash: &blake3::Hash) -> usize {
    // The live menus' render scale (`VICTORY_LIVE_FILE`) comes before the
    // variable: the title works its render size out once, as it starts, so
    // the menus set it for the next start.
    let scale = live_file_scale().map(|v| v.to_string()).or_else(|| std::env::var(RENDER_SCALE_ENV).ok());
    let own = std::env::var_os(OWN_UPSCALER_ENV).is_some_and(|v| v != "0");
    let fidelityfx = std::env::var_os(FIDELITYFX_ENV).is_some_and(|v| v == "1");
    if scale.is_none() && !own && !fidelityfx {
        return 0;
    }
    // Every image the loader maps comes here (the title's DLLs too); only
    // the 1.0.2.1 executable has the patched places.
    // SAFETY: forwarded from this function's contract.
    if !unsafe { is_1_0_2_1(base, hash) } {
        tracing::debug!("resolution levers: not the 1.0.2.1 executable; nothing patched");
        return 0;
    }
    let mut applied = 0;
    if own {
        if fidelityfx {
            tracing::warn!("{OWN_UPSCALER_ENV} and {FIDELITYFX_ENV} are both set: the title's own upscaler it is");
        }
        // SAFETY: forwarded from this function's contract.
        applied += usize::from(unsafe { apply(base, &OWN_UPSCALER) });
    } else if fidelityfx {
        // SAFETY: forwarded from this function's contract.
        applied += usize::from(unsafe { apply(base, &FIDELITYFX) });
    }
    if let Some(text) = scale {
        match parse_scale(&text) {
            Some(scale) => {
                // With the own upscaler forced, FSR is left as it is.
                // The low-spec copy's own upscaler gives a fixed height
                // whatever the scale: it is given one that keeps the scale.
                if own {
                    // SAFETY: forwarded from this function's contract.
                    applied += usize::from(unsafe { scaled_render_size(base) });
                }
                let max_scaled = std::env::var_os(FSR_MAX_SCALED_ENV).is_some_and(|v| v == "1");
                for p in render_scale_patches(base, scale, !own, max_scaled) {
                    let p = Patch {
                        what: p.what,
                        rva: p.rva,
                        expect: &p.expect,
                        new: &p.new,
                    };
                    // SAFETY: forwarded from this function's contract.
                    applied += usize::from(unsafe { apply(base, &p) });
                }
            }
            None => tracing::warn!(text, "{RENDER_SCALE_ENV} wants a number in 0.2..=1.0"),
        }
    }
    applied
}

/// The start of the low-spec copy's render size for the title's own
/// upscaler (`scarlett_lowspec.py`, at RVA `0x7e9440`: `mov r10d, [rsp+0x28];
/// test r10d, r10d; jz`), a fixed height whatever the scale, and the room it
/// has (to the function after it).
const LOWSPEC_RENDER_SIZE: [u8; 9] = [0x44, 0x8B, 0x54, 0x24, 0x28, 0x45, 0x85, 0xD2, 0x74];
const RENDER_SIZE_RVA: usize = 0x7e_9440;
const RENDER_SIZE_ROOM: usize = 0x4d;

/// Ours in its place, as the title's own does without its clamp: the output
/// size (`r9d`, `[rsp+0x28]`) times the upscaler's scale (`[rcx+0x90]`),
/// the width even, into `[rdx]` and `[r8]`.
const SCALED_RENDER_SIZE: [u8; 44] = [
    0xC5, 0xFA, 0x10, 0x81, 0x90, 0x00, 0x00, 0x00, // vmovss xmm0, [rcx+0x90]
    0xC4, 0xC1, 0x72, 0x2A, 0xC9, // vcvtsi2ss xmm1, xmm1, r9d
    0xC5, 0xF2, 0x59, 0xC8, // vmulss xmm1, xmm1, xmm0
    0xC5, 0xFA, 0x2C, 0xC1, // vcvttss2si eax, xmm1
    0x83, 0xE0, 0xFE, // and eax, -2
    0x89, 0x02, // mov [rdx], eax
    0xC5, 0xF2, 0x2A, 0x4C, 0x24, 0x28, // vcvtsi2ss xmm1, xmm1, [rsp+0x28]
    0xC5, 0xF2, 0x59, 0xC8, // vmulss xmm1, xmm1, xmm0
    0xC5, 0xFA, 0x2C, 0xC1, // vcvttss2si eax, xmm1
    0x41, 0x89, 0x00, // mov [r8], eax
    0xC3, // ret
];

/// On the low-spec copy, [`SCALED_RENDER_SIZE`] over its fixed height
/// (padded with `int3`). False on any other image.
///
/// # Safety
/// As `disarm_watchdog`.
unsafe fn scaled_render_size(base: usize) -> bool {
    let at = (base + RENDER_SIZE_RVA) as *const u8;
    // SAFETY: inside the mapped .text of the 1.0.2.1 executable.
    let head = unsafe { std::slice::from_raw_parts(at, LOWSPEC_RENDER_SIZE.len()) };
    if head != LOWSPEC_RENDER_SIZE {
        return false;
    }
    // SAFETY: as above.
    let expect = unsafe { std::slice::from_raw_parts(at, RENDER_SIZE_ROOM) }.to_vec();
    let mut new = SCALED_RENDER_SIZE.to_vec();
    new.resize(RENDER_SIZE_ROOM, 0xCC);
    let p = Patch { what: "render scale: the low-spec copy's render size keeps the scale", rva: RENDER_SIZE_RVA, expect: &expect, new: &new };
    // SAFETY: forwarded from this function's contract.
    unsafe { apply(base, &p) }
}

/// `VICTORY_RENDER_SCALE=` in the live file (`VICTORY_LIVE_FILE`), as the
/// menus left it, if valid.
fn live_file_scale() -> Option<f32> {
    let file = std::env::var_os("VICTORY_LIVE_FILE").filter(|v| !v.is_empty())?;
    read_scale(std::path::Path::new(&file)).filter(|v| (0.2..=1.0).contains(v)).map(|v| v.max(LEAST_RENDER_SCALE))
}

/// The title's sizes: the size function (RVA `0x1de4030`) asks its upscaler
/// for the render size, which it keeps in [`RENDER`], from the output size
/// it keeps in [`OUTPUT`]; the render targets are made at [`LARGEST`].
const OUTPUT: [usize; 2] = [0x8fd_c560, 0x91a_c9fc];
const RENDER: [usize; 2] = [0x99f_ecf8, 0x99f_ecfc];
const LARGEST: [usize; 2] = [0x8fd_c558, 0x8fd_c55c];

/// For the live menus (`VICTORY_LIVE_FILE`, victory-gpu's `live`): a thread
/// of ours writes `<file>.render` with the title's render, output and largest
/// sizes whenever they change. (The render size itself is set as the title
/// starts, [`resolution_levers`]: the title makes its tile grids and targets
/// for it once, and a size changed while it runs breaks its pictures.)
/// Returns whether it started.
///
/// # Safety
/// As `disarm_watchdog`; the image stays mapped while the process runs.
pub(crate) unsafe fn live_render_scale(base: usize, hash: &blake3::Hash) -> bool {
    let Some(file) = std::env::var_os("VICTORY_LIVE_FILE").filter(|v| !v.is_empty()) else {
        return false;
    };
    // SAFETY: forwarded from this function's contract.
    if !unsafe { is_1_0_2_1(base, hash) } {
        return false;
    }
    let file = std::path::PathBuf::from(file);
    forget_last_render(&file);
    std::thread::Builder::new().name("victory-live-render-size".into()).spawn(move || render_size_loop(base, &file)).is_ok()
}

/// A `u32` of the title's memory at `rva`.
///
/// # Safety
/// `base` is the 1.0.2.1 executable, mapped; `rva` one of its globals.
unsafe fn word(base: usize, rva: usize) -> u32 {
    // SAFETY: forwarded; an aligned global of the image.
    unsafe { std::ptr::read_volatile((base + rva) as *const u32) }
}

/// `<file>.render`.
fn render_file_of(file: &std::path::Path) -> std::path::PathBuf {
    let mut render_file = file.to_path_buf().into_os_string();
    render_file.push(".render");
    std::path::PathBuf::from(render_file)
}

/// Takes away the sizes the last run wrote (`<file>.render`) before this run
/// writes its own. The live menus take the scale those sizes make as the
/// slider's start and write it into the file, for the next start: read from
/// the last run's sizes, a run that crashed at 3840x2160 (run
/// 20261202-042508) set 1.0 for the run after the next one, which rendered
/// Series X at 1.0 through FidelityFX and stopped at the title's
/// render-target pool breakpoint (+0x2219650, run 20261202-042956).
fn forget_last_render(file: &std::path::Path) {
    let render_file = render_file_of(file);
    match std::fs::remove_file(&render_file) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::warn!(error = %e, file = %render_file.display(), "the last run's render sizes could not be taken away"),
    }
}

fn render_size_loop(base: usize, file: &std::path::Path) {
    let render_file = render_file_of(file);
    let mut said = [0u32; 6];
    loop {
        std::thread::sleep(std::time::Duration::from_millis(500));
        // SAFETY: globals of the mapped 1.0.2.1 executable.
        let sizes = unsafe {
            [
                word(base, RENDER[0]),
                word(base, RENDER[1]),
                word(base, OUTPUT[0]),
                word(base, OUTPUT[1]),
                word(base, LARGEST[0]),
                word(base, LARGEST[1]),
            ]
        };
        if sizes.iter().all(|&v| v > 0) && sizes != said {
            said = sizes;
            let text = sizes.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
            let _ = std::fs::write(&render_file, text);
        }
    }
}

/// `VICTORY_RENDER_SCALE=` in the live file.
fn read_scale(file: &std::path::Path) -> Option<f32> {
    let text = std::fs::read_to_string(file).ok()?;
    text.lines()
        .filter_map(|l| l.split_once('='))
        .find(|(name, _)| name.trim() == "VICTORY_RENDER_SCALE")
        .and_then(|(_, v)| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

/// # Safety
/// See `disarm_watchdog`.
unsafe fn apply(base: usize, p: &Patch<'_>) -> bool {
    let at = (base + p.rva) as *mut u8;
    // SAFETY: the offset is inside the mapped .text of this exact build.
    let now = unsafe { std::slice::from_raw_parts(at, p.expect.len()) };
    if now != p.expect || p.new.len() != p.expect.len() {
        tracing::warn!(what = p.what, "hook skipped: the bytes are not the expected ones");
        return false;
    }
    let mut old = 0;
    // SAFETY: changing the protection of those bytes only, restored below.
    if unsafe { VirtualProtect(at as _, p.new.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return false;
    }
    // SAFETY: writable now; the bytes are the ones checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(p.new.as_ptr(), at, p.new.len());
        VirtualProtect(at as _, p.new.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, p.new.len());
    }
    tracing::info!(what = p.what, "hook applied");
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_outside_the_floor_are_refused() {
        assert_eq!(parse_scale("0.5"), Some(0.5));
        assert_eq!(parse_scale(" 1 "), Some(1.0));
        assert_eq!(parse_scale("0.1"), None);
        assert_eq!(parse_scale("1.5"), None);
        assert_eq!(parse_scale("half"), None);
    }

    #[test]
    fn half_scale_patches_both_upscalers() {
        let base = 0x7ff0_0000_0000;
        let p = render_scale_patches(base, 0.5, true, true);
        assert_eq!(p.iter().map(|p| p.rva).collect::<Vec<_>>(), [0x28f1e7e, 0x28f1e87, FSR_LOAD_S, FSR_LOAD_OTHER, 0x6300ba8]);
        assert_eq!(p[0].new, 0.5f32.to_le_bytes());
        // The FSR load now reads 0.5 at 0x5fc6edc: disp from the next instruction.
        assert_eq!(p[2].new, [0xC5, 0xFA, 0x10, 0x05, 0x22, 0x78, 0x6D, 0x03]);
        assert_eq!(p[4].new, ((base + 0x28ef680) as u64).to_le_bytes());
        assert!(p.iter().all(|p| p.new.len() == p.expect.len()));
        // Without the opt-in, FidelityFX's maximum size stays the title's.
        assert_eq!(render_scale_patches(base, 0.5, true, false).len(), 4);
    }

    #[test]
    fn two_thirds_moves_only_the_load_off_series_s() {
        // Series S loads 2/3 already: only the other consoles' load (1.0) is pointed at it.
        let p = render_scale_patches(0, 2.0 / 3.0, true, false);
        assert_eq!(p.iter().map(|p| p.rva).collect::<Vec<_>>(), [0x28f1e7e, 0x28f1e87, FSR_LOAD_OTHER]);
        let disp = (FSR_SCALE_S.1 as i64 - (FSR_LOAD_OTHER as i64 + 8)) as i32;
        assert_eq!(p[2].new[4..], disp.to_le_bytes());
        // And 1.0 only the Series S load.
        let p = render_scale_patches(0, 1.0, true, false);
        assert_eq!(p.iter().map(|p| p.rva).collect::<Vec<_>>(), [0x28f1e7e, 0x28f1e87, FSR_LOAD_S]);
    }

    #[test]
    fn the_menus_two_decimals_find_their_constant() {
        // 0.67 (the live menus' 2/3) is FidelityFX's 2/3: only the other consoles' load changes.
        let p = render_scale_patches(0, 0.67, true, false);
        assert_eq!(p.iter().map(|p| p.rva).collect::<Vec<_>>(), [0x28f1e7e, 0x28f1e87, FSR_LOAD_OTHER]);
        // 0.33 is 1/3; 0.58 and 0.6 stay apart.
        assert_eq!(render_scale_patches(0, 0.33, true, false).len(), 4);
        for (i, a) in FSR_SCALES.iter().enumerate() {
            for b in &FSR_SCALES[i + 1..] {
                assert!((a.0 - b.0).abs() > 2.0 * FSR_SCALE_NEAR, "{} and {}", a.0, b.0);
            }
        }
    }

    #[test]
    fn odd_scales_patch_only_the_own_upscaler() {
        assert_eq!(render_scale_patches(0, 0.55, true, false).len(), 2);
        assert_eq!(render_scale_patches(0, 0.5, false, false).len(), 2);
    }

    /// The last run's sizes go before this run writes its own: the live
    /// menus would take their scale as this run's.
    #[test]
    fn the_last_runs_render_sizes_are_taken_away() {
        let dir = std::env::temp_dir().join(format!("victory-live-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("live-settings.txt");
        let render = render_file_of(&file);
        assert_eq!(render, dir.join("live-settings.txt.render"));
        std::fs::write(&render, "3840 2160 3840 2160 3840 2160").unwrap();
        forget_last_render(&file);
        assert!(!render.exists());
        // Nothing there: nothing to do.
        forget_last_render(&file);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fidelityfx_everywhere_is_the_series_s_answer() {
        // `test al, al` becomes `or al, 1`; the rest is the same bytes, and ends where the own upscaler's patch is.
        assert_eq!(FIDELITYFX.expect[..2], [0x84, 0xC0]);
        assert_eq!(FIDELITYFX.new[..2], [0x0C, 0x01]);
        assert_eq!(FIDELITYFX.expect[2..], FIDELITYFX.new[2..]);
        assert_eq!(FIDELITYFX.rva + 7, OWN_UPSCALER.rva);
        assert_eq!(FIDELITYFX.expect[7..], *OWN_UPSCALER.expect);
    }
}

