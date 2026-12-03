//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ambient;
// The title's ray-tracing structures as flat lists, for host (DXR) structures: not used yet.
#[allow(dead_code)]
mod bvh_flat;
// The title's geometry descriptions for the console's structure builder,
// decoded (the native builder, plan #2): not used by the runtime yet.
#[allow(dead_code)]
mod records;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
// One frame captured with RenderDoc, `VICTORY_RENDERDOC=<renderdoc.dll>` (from NVIctory).
#[cfg(all(windows, feature = "diagnostics"))]
mod renderdoc;
// NVIDIA DLSS Super Resolution for the title's FidelityFX upscale (`VICTORY_UPSCALE=dlss`, from ProjectLeonida/mandy).
#[cfg(all(windows, feature = "dlss"))]
mod dlss;
// The in-game debugger, `VICTORY_DEBUGGER=<folder>` (from victory-corgi).
#[cfg(all(windows, feature = "diagnostics"))]
mod debugger;
pub mod console;
// LOCAL (port of fxceless #1189): Series S interface plane laid over the game (VICTORY_COMPOSE=1).
#[cfg(windows)]
mod compose;
#[cfg(windows)]
pub mod commit;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
// Our own blocks from a heap for each thread (VICTORY_OWN_HEAPS).
#[cfg(all(windows, feature = "diagnostics"))]
mod heaps;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) mod passtime;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod land;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
pub mod resource;
pub mod root;
// The title's calls into its ray-tracing structure builder (`VICTORY_BVH_HOOK`).
pub mod rtas;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
// Which side holds each shared page's newest bytes (the plan's Part I; step MM1:
// the table and its test, told nothing yet).
mod model;
mod lazy;
#[cfg(windows)]
mod trim;
mod alive;
#[cfg(test)]
mod memprobe;
pub use lazy::{Putting, putting as title_memory_putting};
// Settings changed while the title runs, and their menus (VICTORY_LIVE_FILE).
#[cfg(windows)]
mod live;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
pub mod signature;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use inplace::{
    title_memory_driver_allocate, title_memory_driver_decommit, title_memory_driver_holds, title_memory_driver_release,
};
#[cfg(all(windows, feature = "diagnostics"))]
pub use inplace::set_shown_query;
#[cfg(windows)]
pub use shadow::title_memory_gpu_read_only;
#[cfg(windows)]
pub use watch::{
    kernel_writing, title_memory_allocated, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_splitting, title_memory_unmapping, title_memory_written,
    writing as kernel_will_write,
};
