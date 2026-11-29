//! What host objects cost in the PC's memory on this driver, measured
//! (ignored tests; run with
//! `cargo test -p victory-gpu --lib -- --ignored --nocapture memprobe`).
//! Run 20261128-212749 held about 1,900 host lists alive, each with an
//! allocator and most with a prelude's allocator and list too; private
//! bytes grew 5.2 GB while 13,771 were made.

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;

fn private_and_working() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.PagefileUsage as u64, c.WorkingSetSize as u64)
}

fn device() -> ID3D12Device {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain creation on the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("a device");
    device.expect("a device")
}

/// Pairs of an allocator and a list, each list recording `commands` small
/// commands and closed; then the allocators reset; then all let go.
fn lists(device: &ID3D12Device, pairs: usize, commands: usize) {
    let mb = |v: i64| v as f64 / (1 << 20) as f64;
    let (p0, w0) = private_and_working();
    let mut made = Vec::with_capacity(pairs);
    for _ in 0..pairs {
        // SAFETY: plain object creation and recording.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            for i in 0..commands {
                list.IASetPrimitiveTopology(if i % 2 == 0 { D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST } else { D3D_PRIMITIVE_TOPOLOGY_POINTLIST });
                list.OMSetStencilRef(i as u32);
            }
            list.Close().unwrap();
            made.push((allocator, list));
        }
    }
    let (p1, w1) = private_and_working();
    for (allocator, _) in &made {
        // SAFETY: nothing of theirs was submitted.
        unsafe { allocator.Reset().unwrap() };
    }
    let (p2, w2) = private_and_working();
    drop(made);
    let (p3, w3) = private_and_working();
    println!(
        "memprobe: {pairs} allocator+list pairs, {commands} commands each: made +{:.1} MB private (+{:.1} MB working), {:.0} KiB a pair; \
         after the allocators' reset {:+.1} MB private; after letting go {:+.1} MB private ({:+.1} MB working) from the start",
        mb(p1 as i64 - p0 as i64),
        mb(w1 as i64 - w0 as i64),
        (p1 as i64 - p0 as i64) as f64 / 1024.0 / pairs as f64,
        mb(p2 as i64 - p0 as i64),
        mb(p3 as i64 - p0 as i64),
        mb(w3 as i64 - w0 as i64),
    );
    let _ = w2;
}

/// `n` allocators alone, or `n` lists sharing one allocator.
fn apart(device: &ID3D12Device, n: usize) {
    let mb = |v: i64| v as f64 / (1 << 20) as f64;
    let (p0, _) = private_and_working();
    // SAFETY: plain object creation.
    let allocators: Vec<ID3D12CommandAllocator> =
        (0..n).map(|_| unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap()).collect();
    let (p1, _) = private_and_working();
    let one = &allocators[0];
    let lists: Vec<ID3D12GraphicsCommandList> = (0..n)
        .map(|_| {
            // SAFETY: plain object creation; each list is closed before the next is made on the same allocator.
            unsafe {
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, one, None).unwrap();
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.Close().unwrap();
                list
            }
        })
        .collect();
    let (p2, _) = private_and_working();
    println!(
        "memprobe: {n} allocators alone +{:.1} MB ({:.0} KiB each); {n} lists on one allocator +{:.1} MB ({:.0} KiB each)",
        mb(p1 as i64 - p0 as i64),
        (p1 as i64 - p0 as i64) as f64 / 1024.0 / n as f64,
        mb(p2 as i64 - p1 as i64),
        (p2 as i64 - p1 as i64) as f64 / 1024.0 / n as f64,
    );
    drop(lists);
    drop(allocators);
}

#[test]
#[ignore = "measures the driver"]
fn memprobe_apart() {
    let device = device();
    apart(&device, 8);
    apart(&device, 1000);
}

#[test]
#[ignore = "measures the driver"]
fn memprobe_lists() {
    let device = device();
    // Warm up the driver's own first allocations.
    lists(&device, 8, 10);
    for (pairs, commands) in [(500, 0), (500, 100), (500, 5_000), (500, 50_000), (2000, 100)] {
        lists(&device, pairs, commands);
    }
}

/// `n` committed buffers of `size` in the card's memory, then `n` 2D
/// textures of 256 by 256, then `n` placed buffers in one heap: PC memory
/// each.
fn resources(device: &ID3D12Device, n: usize, size: u64) {
    let (_, p0) = private_and_working();
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let buffer = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let buffers: Vec<ID3D12Resource> = (0..n)
        .map(|_| {
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
            r.unwrap()
        })
        .collect();
    let (_, p1) = private_and_working();
    let texture = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let textures: Vec<ID3D12Resource> = (0..n)
        .map(|_| {
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &texture, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
            r.unwrap()
        })
        .collect();
    let (_, p2) = private_and_working();
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: n as u64 * size.max(65536),
        Properties: heap,
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut big: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateHeap(&heap_desc, &mut big) }.unwrap();
    let big = big.unwrap();
    let placed: Vec<ID3D12Resource> = (0..n)
        .map(|i| {
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: plain creation inside the heap.
            unsafe { device.CreatePlacedResource(&big, i as u64 * size.max(65536), &buffer, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
            r.unwrap()
        })
        .collect();
    let (_, p3) = private_and_working();
    let kib = |a: u64, b: u64| (b as i64 - a as i64) as f64 / 1024.0 / n as f64;
    println!(
        "memprobe: {n} committed buffers of {size} bytes {:.1} KiB each; {n} committed textures 256x256 {:.1} KiB each; {n} placed buffers {:.1} KiB each (working set)",
        kib(p0, p1),
        kib(p1, p2),
        kib(p2, p3)
    );
    drop((buffers, textures, placed, big));
}

#[test]
#[ignore = "measures the driver"]
fn memprobe_resources() {
    let device = device();
    resources(&device, 8, 65536);
    resources(&device, 2000, 65536);
    resources(&device, 2000, 4 << 20);
}

/// `n` distinct compute pipelines (a constant differs in each, so that the
/// driver keeps each): the PC's memory each.
#[test]
#[ignore = "measures the driver"]
fn memprobe_pipelines() {
    let device = device();
    let n = 300;
    let code = |i: usize| -> Vec<u8> {
        let source = format!(
            "#define RS \"RootConstants(num32BitConstants=1, b0), UAV(u0)\"\n\
             cbuffer C : register(b0) {{ uint k; }};\n\
             RWByteAddressBuffer o : register(u0);\n\
             [RootSignature(RS)] [numthreads(64, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) {{ uint v = id.x * {i}u + k; [loop] for (uint j = 0; j < 8; ++j) v = v * 1664525u + {i}u; o.Store(4 * id.x, v); }}\n"
        );
        crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("compiled")
    };
    let make = |code: &Vec<u8>| -> ID3D12PipelineState {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        // SAFETY: plain creation; the root signature is the shader's own.
        unsafe { device.CreateComputePipelineState(&desc) }.expect("a pipeline")
    };
    let codes: Vec<Vec<u8>> = (0..n + 4).map(code).collect();
    let warm: Vec<ID3D12PipelineState> = codes[n..].iter().map(make).collect();
    let (_, w0) = private_and_working();
    let made: Vec<ID3D12PipelineState> = codes[..n].iter().map(make).collect();
    let (_, w1) = private_and_working();
    println!(
        "memprobe: {n} compute pipelines +{:.1} MB working set, {:.0} KiB each",
        (w1 as i64 - w0 as i64) as f64 / (1 << 20) as f64,
        (w1 as i64 - w0 as i64) as f64 / 1024.0 / n as f64
    );
    drop((warm, made));
}

/// How long the device takes to make, without and then with the
/// device-removed data the play set turns on (`VICTORY_D3D12_DRED=light`):
/// the title's startup watchdog ends the run when its main thread is held
/// 30 s, and the host device took 5 to 27 s to make in the runs of
/// 2026-11-28 evening.
#[test]
#[ignore = "measures the driver"]
fn memprobe_device_time() {
    let started = std::time::Instant::now();
    drop(device());
    let plain = started.elapsed();
    // SAFETY: plain debug-interface calls before a device is made.
    unsafe {
        let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
        if D3D12GetDebugInterface(&mut dred).is_ok()
            && let Some(dred) = dred
        {
            dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        }
    }
    let started = std::time::Instant::now();
    drop(device());
    let dred = started.elapsed();
    let started = std::time::Instant::now();
    drop(device());
    let again = started.elapsed();
    println!("memprobe: device made in {plain:?} plain, {dred:?} with device-removed data on, {again:?} once more");
}
