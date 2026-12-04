//! A research probe: `expf::expf` against the system's expf (glibc) and the GPU's `expf_rn`
//! (WGSL, f64) on every f32 input. Prints the mismatches (at most 20 of each) and their counts.
//!
//! Usage: expf_check [cpu|gpu|both]

use open_sbsar::expf;
use std::sync::atomic::{AtomicU64, Ordering};

const CHUNK: u64 = 1 << 24;

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn cpu() {
    let bad = AtomicU64::new(0);
    let t = std::time::Instant::now();
    std::thread::scope(|s| {
        for th in 0..12u64 {
            let bad = &bad;
            s.spawn(move || {
                let mut i = th;
                while i < (1u64 << 32) / CHUNK {
                    for b in i * CHUNK..(i + 1) * CHUNK {
                        let x = f32::from_bits(b as u32);
                        let (a, c) = (expf::expf(x), std::hint::black_box(x).exp());
                        if !same(a, c) && bad.fetch_add(1, Ordering::Relaxed) < 20 {
                            println!("CPU mismatch: x {x:e} ({b:#010x}): port {a:e} ({:#010x}), libm {c:e} ({:#010x})", a.to_bits(), c.to_bits());
                        }
                    }
                    i += 12;
                }
            });
        }
    });
    println!("CPU: port vs libm on 2^32 inputs: {} mismatches ({:.1} s)", bad.load(Ordering::Relaxed), t.elapsed().as_secs_f64());
}

fn gpu() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("no Vulkan adapter");
    println!("adapter {}: SHADER_F64 {}", adapter.get_info().name, adapter.features().contains(wgpu::Features::SHADER_F64));
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("expf"),
        required_features: wgpu::Features::SHADER_F64,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("device");
    let source = format!(
        "{}\n@group(0) @binding(0) var<storage,read_write> out: array<u32>;
struct P {{ base: u32 }}
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y*65536u + id.x;
    out[i] = bitcast<u32>(expf_rn(bitcast<f32>(p.base + i)));
}}",
        expf::wgsl()
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("expf"), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("expf"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: CHUNK * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let read = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: CHUNK * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let uni = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: uni.as_entire_binding() },
        ],
    });
    let t = std::time::Instant::now();
    let mut bad = 0u64;
    for chunk in 0..(1u64 << 32) / CHUNK {
        let base = (chunk * CHUNK) as u32;
        queue.write_buffer(&uni, 0, bytemuck::cast_slice(&[base, 0, 0, 0]));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(256, (CHUNK / 65536) as u32, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, CHUNK * 4);
        queue.submit([enc.finish()]);
        let slice = read.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        {
            let data = slice.get_mapped_range().expect("mapped");
            let got: &[u32] = bytemuck::cast_slice(&data);
            let n = std::thread::scope(|s| {
                let hs: Vec<_> = got
                    .chunks(got.len() / 12 + 1)
                    .enumerate()
                    .map(|(k, part)| {
                        s.spawn(move || {
                            let mut v = vec![];
                            for (j, &g) in part.iter().enumerate() {
                                let b = base + (k * (got.len() / 12 + 1) + j) as u32;
                                let want = expf::expf(f32::from_bits(b));
                                if !same(f32::from_bits(g), want) {
                                    v.push((b, g, want.to_bits()));
                                }
                            }
                            v
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect::<Vec<_>>()
            });
            for &(b, g, w) in &n {
                if bad < 20 {
                    println!("GPU mismatch: x {:e} ({b:#010x}): GPU {:e} ({g:#010x}), CPU {:e} ({w:#010x})", f32::from_bits(b), f32::from_bits(g), f32::from_bits(w));
                }
                bad += 1;
            }
        }
        read.unmap();
    }
    println!("GPU: expf_rn vs port on 2^32 inputs: {bad} mismatches ({:.1} s)", t.elapsed().as_secs_f64());
}

fn main() {
    let what = std::env::args().nth(1).unwrap_or_else(|| "both".into());
    // the Gaussian's constant term, as the compiler folds it and as computed
    println!("(-11.1f32).exp() folded {:#010x}, expf(-11.1) {:#010x}", (-11.1f32).exp().to_bits(), expf::expf(std::hint::black_box(-11.1)).to_bits());
    if what != "gpu" {
        cpu();
    }
    if what != "cpu" {
        gpu();
    }
}
