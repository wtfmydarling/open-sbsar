//! Hybrid Vulkan backend with resident graph buffers and explicit CPU boundaries.
//!
//! Device memory: buffers are created under a budget (the Vulkan memory budget of the device,
//! or SDRT_GPU_BUDGET). When a buffer would not fit, resident images whose next reader is
//! furthest away are copied to host memory (`spill`, every byte) and their buffers freed; a pass
//! that reads one uploads the same bytes again (`ensure_resident`). Results do not change.
//!
//! Compact storage: a node's result is packed into its own format once computed (gray 8-bit one
//! byte per pixel, gray 16-bit two, ...; gpu_pack.wgsl) and decoded in place by kernels when
//! read (gpu_prelude.wgsl `load_a` / `load_b`): the same bits, a fraction of the memory.
use crate::image::Image;
use std::{collections::HashMap, sync::Arc};
use wgpu::util::DeviceExt;
struct Resident {
    /// None while spilled to `host`
    buffer: Option<Arc<wgpu::Buffer>>,
    /// the buffer's bytes while it is not on the device
    host: Option<Vec<u8>>,
    w: usize,
    h: usize,
    color: bool,
    /// 0: RGBA f32, else the packed layout (gpu_pack.wgsl kind)
    packed: u32,
}

/// Images from this many pixels up are packed (smaller ones cost a pass for little memory).
const PACK_MIN_PIXELS: usize = 1 << 16;

/// The packed layout of an image stored with this colour flag and format (prelude `store`):
/// 1 gray 8-bit, 2 gray 16-bit, 3 gray f32 (16f, 32f), 4 colour 8-bit, 5 colour 16-bit; 0 none
/// (colour 16f / 32f keep RGBA f32).
fn packing(color: bool, format: u32) -> u32 {
    match (color, format) {
        (false, 0) => 1,
        (false, 1) => 2,
        (false, _) => 3,
        (true, 0) => 4,
        (true, 1) => 5,
        _ => 0,
    }
}

/// Bytes of a packed image of `count` pixels (a multiple of 16 for vec4<u32> bindings).
fn packed_bytes(kind: u32, count: usize) -> u64 {
    let c = count as u64;
    let b = match kind {
        1 => c.div_ceil(4) * 4,
        2 => c.div_ceil(2) * 4,
        3 | 4 => c * 4,
        _ => c * 8,
    };
    b.next_multiple_of(16).max(16)
}

fn resident_bytes(im: &Resident) -> u64 {
    if im.packed != 0 { packed_bytes(im.packed, im.w * im.h) } else { (im.w * im.h * 16) as u64 }
}

/// A packed image's pixels on the host: the values the prelude's load functions build (q/(2^n-1) correctly
/// rounded, as the prelude's unorm_float).
fn unpack_host(kind: u32, count: usize, raw: &[u8]) -> Vec<[f32; 4]> {
    let words = bytemuck::pod_collect_to_vec::<u8, u32>(raw);
    let g = |v: f32| [v, v, v, 1.0];
    (0..count)
        .map(|k| match kind {
            1 => g(((words[k >> 2] >> (8 * (k & 3))) & 255) as f32 / 255.0),
            2 => g(((words[k >> 1] >> (16 * (k & 1))) & 65535) as f32 / 65535.0),
            3 => g(f32::from_bits(words[k])),
            4 => {
                let w = words[k];
                [0, 8, 16, 24].map(|s| ((w >> s) & 255) as f32 / 255.0)
            }
            _ => {
                let (a, b) = (words[2 * k], words[2 * k + 1]);
                [a & 65535, a >> 16, b & 65535, b >> 16].map(|q| q as f32 / 65535.0)
            }
        })
        .collect()
}

/// Where a pass reads `input_a` / `input_b` (bindings 1 and 2) from.
#[derive(Clone, Copy, Debug)]
pub enum Src {
    /// a one-texel dummy buffer
    None,
    /// a resident graph image
    Node(usize),
    /// the output of an earlier pass of the same chain
    Pass(usize),
}

/// One pass of a kernel chain (see `Gpu::dispatch_passes`): its Config words, output size,
/// colour flag and storage format (the prelude's `store` quantizes to them), and its inputs.
pub struct Pass {
    pub config: [u32; 40],
    pub w: usize,
    pub h: usize,
    pub color: bool,
    pub format: u32,
    pub a: Src,
    pub b: Src,
}

/// The transformation kernel (gpu_xf.wgsl): `header.x` selects sample / permute / halve /
/// upsample.
pub const XF: (&str, &str) = ("transformation", include_str!("gpu_xf.wgsl"));
pub const ATOMIC: (&str, &str) = ("atomic", concat!(include_str!("gpu_sample.wgsl"), include_str!("gpu_atomic.wgsl")));

/// Upper bound of the bytes of released image buffers kept for reuse.
const POOL_BYTES: u64 = 512 << 20;
/// Bytes of new buffers recorded before the work is submitted and waited for: buffers released
/// meanwhile are only freed or reused after a submission, so a long batch of large passes (64
/// passes of 4096² or 8192² images) would otherwise hold every intermediate at once.
const FLUSH_BYTES: u64 = 1 << 30;
/// Bytes of released buffers that trigger a submission (`settle`).
const PENDING_BYTES: u64 = 256 << 20;
/// Buffers from this size up are checked against the device memory budget.
const BUDGET_MIN_BYTES: u64 = 16 << 20;
/// Device memory left free under the Vulkan budget (driver allocations, other applications).
const BUDGET_MARGIN: u64 = 768 << 20;

/// How much device memory buffers may take.
enum Budget {
    /// VK_EXT_memory_budget of the device-local heaps, less BUDGET_MARGIN
    Vulkan,
    /// bytes allocated by this device (SDRT_GPU_BUDGET, MiB)
    Fixed(u64),
    /// not known (another backend): no spilling
    None,
}

/// The prelude's read of a packed PP input (gpu_prelude.wgsl, image_pixel).
const PACKED_READ: &str = "fn image_pixel(slot:u32,k:u32)->vec4<f32> {\n    var kind=config.kinds.x;\n    var v:vec4<u32>;\n    if config.options.z!=0u {let m=input_b[slot*2u+1u];kind=m.y;v=input_a[m.x+unpack_word_index(kind,k)];}\n    else if slot==0u {v=input_a[unpack_word_index(kind,k)];}\n    else {kind=config.kinds.y;v=input_b[unpack_word_index(kind,k)];}\n    if kind==0u {return bitcast<vec4<f32>>(v);}\n    return unpack_pixel(kind,k,v);\n}";

/// A PP shader reading its `m` distinct inputs from bindings 4.. instead of one packed buffer
/// (options.z 2; the descriptors' second word then holds the binding's index and packing kind).
/// Only the address of a texel changes: sampling, filtering and storage are the same code.
fn separate_inputs_source(source: &str, m: usize) -> Result<String, String> {
    if !source.contains(PACKED_READ) {
        return Err("PP shader without the prelude's packed input read".into());
    }
    let read = "fn image_pixel(slot:u32,k:u32)->vec4<f32> {\n    let m=input_b[slot*2u+1u];\n    return separate_pixel(m.x,m.y,k);\n}";
    let mut s = source.replacen(PACKED_READ, read, 1);
    for j in 0..m {
        s += &format!("@group(0) @binding({}) var<storage, read> pp_image_{j}: array<vec4<u32>>;\n", 4 + j);
    }
    s += "fn separate_pixel(j:u32,kind:u32,k:u32)->vec4<f32> {\n    let idx=unpack_word_index(kind,k);\n    var v=vec4<u32>(0u);\n    switch j {\n";
    for j in 0..m {
        s += &format!("        case {j}u: {{v=pp_image_{j}[idx];}}\n");
    }
    s += "        default: {return vec4<f32>(0.0);}\n    }\n    if kind==0u {return bitcast<vec4<f32>>(v);}\n    return unpack_pixel(kind,k,v);\n}\n";
    Ok(s)
}

/// The FX-Map kernel's default table-backed texel read (`gpu_fxmap.wgsl`).
const FX_FETCH: &str = "fn fx_fetch(d:vec4<u32>,x:i32,y:i32)->vec4<f32> {\n    if x<0 || y<0 || x>=i32(d.y) || y>=i32(d.z) {return vec4<f32>(0.0);}\n    return bitcast<vec4<f32>>(input_b[d.x+u32(y)*d.y+u32(x)]);\n}";

/// An FX-Map shader reading pattern images from `m` bound buffers (`bindings 4..4+m`: resident
/// level-0 inputs and packed GPU mip buffers), addressed per image descriptor (`d.x` = vec4 base,
/// `(d.w >> 12) & 15` = packing kind, `d.w >> 16` = 1-based buffer index, 0 = `input_b`).
fn fxmap_buffers_source(source: &str, m: usize) -> Result<String, String> {
    if !source.contains(FX_FETCH) {
        return Err("FX-Map shader without fx_fetch".into());
    }
    let mut repl = String::new();
    for j in 0..m {
        repl += &format!("@group(0) @binding({}) var<storage, read> fx_buf_{j}: array<vec4<u32>>;\n", 4 + j);
    }
    repl += "fn fx_fetch(d:vec4<u32>,x:i32,y:i32)->vec4<f32> {\n\
        \x20   if x<0 || y<0 || x>=i32(d.y) || y>=i32(d.z) {return vec4<f32>(0.0);}\n\
        \x20   let k=u32(y)*d.y+u32(x);\n\
        \x20   let kind=(d.w>>12u)&15u;\n\
        \x20   let idx=d.x+unpack_word_index(kind,k);\n\
        \x20   var v=vec4<u32>(0u);\n\
        \x20   switch d.w>>16u {\n\
        \x20       case 0u: {v=input_b[idx];}\n";
    for j in 0..m {
        repl += &format!("        case {}u: {{v=fx_buf_{j}[idx];}}\n", j + 1);
    }
    repl += "        default: {return vec4<f32>(0.0);}\n\
        \x20   }\n\
        \x20   if kind==0u {\n\
        \x20       let p=bitcast<vec4<f32>>(v);\n\
        \x20       if (d.w&16u)==0u {return vec4<f32>(p.x,p.x,p.x,1.0);}\n\
        \x20       return p;\n\
        \x20   }\n\
        \x20   return unpack_pixel(kind,k,v);\n\
        }";
    Ok(source.replacen(FX_FETCH, &repl, 1))
}

/// One extra read-only buffer bound at `@binding(4 + j)` for an FX-Map chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxExtraBuf {
    /// A resident graph image (`level == 0`, read in place without copying).
    Node(usize),
    /// One of `FxMapPatterns::mip_buffers` holding packed GPU-computed mip levels.
    Mip(usize),
}

/// GPU pattern buffers prepared once for an FX-Map node across all of its chunks.
pub struct FxMapPatterns {
    mip_buffers: Vec<Arc<wgpu::Buffer>>,
    pub chunk_extras: Vec<Vec<FxExtraBuf>>,
}

/// (usage, budget) of the device-local heaps of a Vulkan device, from VK_EXT_memory_budget.
fn vulkan_memory(device: &wgpu::Device) -> Option<(u64, u64)> {
    use ash::vk;
    // SAFETY: only queries properties of the physical device; nothing is created or destroyed
    unsafe {
        let hal = device.as_hal::<wgpu::hal::api::Vulkan>()?;
        let instance = hal.shared_instance().raw_instance();
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let heaps = {
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            instance.get_physical_device_memory_properties2(hal.raw_physical_device(), &mut props);
            props.memory_properties
        };
        let (mut usage, mut total) = (0u64, 0u64);
        for h in 0..heaps.memory_heap_count as usize {
            if heaps.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                usage += budget.heap_usage[h];
                total += budget.heap_budget[h];
            }
        }
        (total > 0).then_some((usage, total))
    }
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: Arc<wgpu::ComputePipeline>,
    /// prelude + one WGSL file each, compiled on first use (see `dispatch_passes`)
    kernels: HashMap<&'static str, Arc<wgpu::ComputePipeline>>,
    layout: wgpu::PipelineLayout,
    pp: HashMap<String, Arc<wgpu::ComputePipeline>>,
    pub dispatched: usize,
    pub downloads: usize,
    pub uploads: usize,
    pub input_copies: usize,
    images: HashMap<usize, Resident>,
    dummy: Arc<wgpu::Buffer>,
    encoder: Option<wgpu::CommandEncoder>,
    pending_dispatches: usize,
    pool: HashMap<u64, Vec<Arc<wgpu::Buffer>>>,
    pending_buffers: Vec<Arc<wgpu::Buffer>>,
    read_pool: HashMap<u64, Vec<wgpu::Buffer>>,
    /// bytes of the buffers in `pool` (bounded by POOL_BYTES)
    pooled: u64,
    /// bytes of the buffers in `read_pool` (bounded by POOL_BYTES)
    read_pooled: u64,
    params_pending: Vec<wgpu::Buffer>,
    /// bytes of buffers created since the last submission (see FLUSH_BYTES)
    unsubmitted: u64,
    budget: Budget,
    /// per node: the nodes that read it, ascending (`set_schedule`), and the node being run:
    /// a spill takes the image read again last
    uses: Vec<Vec<usize>>,
    cur: usize,
    /// images the dispatch being recorded reads (never spilled)
    pinned: Vec<usize>,
    /// The current node has read its inputs on the host (`inputs_read`).
    inputs_read: bool,
    pub spills: usize,
    pub reloads: usize,
    /// pipeline layouts of PP shaders with separately bound inputs, by input count
    separate_layouts: HashMap<usize, wgpu::PipelineLayout>,
    /// pipeline layouts of PP segments (inputs, then the state buffer), by input count
    segment_layouts: HashMap<usize, wgpu::PipelineLayout>,
    /// compact storage (SDRT_GPU_PACK=0: off) and its kernel
    pack_on: bool,
    pack_pipeline: Option<Arc<wgpu::ComputePipeline>>,
    /// set by gpu_pack.wgsl when a pixel would not expand to the same bits
    pack_flag: Arc<wgpu::Buffer>,
    /// FX-Map GPU mip / range-check kernel, its flag, and multi-buffer FX-Map pipelines
    fxmip_pipeline: Option<Arc<wgpu::ComputePipeline>>,
    fxmip_flag: Arc<wgpu::Buffer>,
    fxmap_pipelines: HashMap<(bool, usize), Arc<wgpu::ComputePipeline>>,
    /// SDRT_GPU_PACK_CHECK=1: read the flag after every packing (stops at the node)
    pack_check: bool,
    pub packs: usize,
    pub unpacks: usize,
    /// `keep_unpacked`
    skip_pack: bool,
    /// SDRT_GPU_MEMLOG=1: the largest allocation seen so far (logged when it grows)
    mem_peak: Option<u64>,
    pipeline_cache: Option<PipelineCache>,
}

/// Compiled PP pipelines on disk, one file per pipeline: the driver's compilation of a large
/// generated shader takes seconds to minutes (dirty-leather at 256²: 250 s of 268), and the
/// driver's own cache is bounded (NVIDIA: 1 GB, then new shaders are not kept). Directory:
/// SDRT_PIPELINE_CACHE (`0`: off), else $XDG_CACHE_HOME or ~/.cache, `open-sbsar/pipelines/`,
/// one subdirectory per device. A file is a Vulkan pipeline cache (wgpu `PipelineCache::get_data`)
/// named by a hash of the shader and layout; the driver checks its own key inside, so a stale
/// or mismatched file is only a miss. The oldest files go when the directory passes 4 GiB.
pub struct PipelineCache {
    dir: std::path::PathBuf,
}

/// Pipelines that compile faster than this are not stored.
const PIPELINE_CACHE_MIN_SECS: f64 = 0.2;
const PIPELINE_CACHE_MAX_BYTES: u64 = 4 << 30;

impl PipelineCache {
    fn open(device: &wgpu::Device) -> Option<PipelineCache> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let base = match std::env::var_os("SDRT_PIPELINE_CACHE") {
            Some(v) if v == "0" => return None,
            Some(v) => std::path::PathBuf::from(v),
            None => std::env::var_os("XDG_CACHE_HOME")
                .map(std::path::PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(".cache")))?
                .join("open-sbsar/pipelines"),
        };
        let dir = base.join(wgpu::util::pipeline_cache_key(&device.adapter_info())?);
        std::fs::create_dir_all(&dir).ok()?;
        let cache = PipelineCache { dir };
        cache.trim();
        Some(cache)
    }

    /// Remove the least recently used files while the directory is over its size limit.
    fn trim(&self) {
        let Ok(entries) = std::fs::read_dir(&self.dir) else { return };
        let mut files: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let m = e.metadata().ok()?;
                Some((m.modified().ok()?, m.len(), e.path()))
            })
            .collect();
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        if total <= PIPELINE_CACHE_MAX_BYTES {
            return;
        }
        // down to three quarters, so that trimming is not needed again at once
        files.sort();
        for (_, len, path) in files {
            if total <= PIPELINE_CACHE_MAX_BYTES / 4 * 3 {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                total -= len;
            }
        }
    }

    fn path(&self, source: &str, layout: &str) -> std::path::PathBuf {
        // two FNV-1a 64 hashes with different offsets
        let hash = |seed: u64| {
            let mut h = seed;
            for b in layout.bytes().chain([0]).chain(source.bytes()) {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
            h
        };
        self.dir.join(format!("{:016x}{:016x}-{}.bin", hash(0xcbf29ce484222325), hash(0x84222325cbf29ce4), source.len()))
    }
}

/// A compute pipeline of `source` (entry `main`) with `layout`, through the pipeline cache when
/// there is one: its stored compilation is reused, a new slow one stored. `layout_key` names the
/// layout (part of the file's key).
fn create_cached_pipeline(device: &wgpu::Device, cache: Option<&PipelineCache>, label: &str, source: &str, layout: &wgpu::PipelineLayout, layout_key: &str) -> wgpu::ComputePipeline {
    let path = cache.map(|c| c.path(source, layout_key));
    let data = path.as_ref().and_then(|p| std::fs::read(p).ok());
    if let (Some(p), Some(_)) = (&path, &data) {
        // least recently used order for `trim`
        let _ = std::fs::File::options().append(true).open(p).and_then(|f| f.set_modified(std::time::SystemTime::now()));
    }
    // SAFETY: the data was written from `PipelineCache::get_data` of this device type; wgpu checks
    // its header and `fallback` gives an empty cache for anything it does not accept
    let vk_cache = path.as_ref().map(|_| unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some(label), data: data.as_deref(), fallback: true }) });
    let start = std::time::Instant::now();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: vk_cache.as_ref(),
    });
    // a slow compilation: no file, or one the driver did not accept (rewritten)
    if let (Some(p), Some(c)) = (&path, &vk_cache) {
        if start.elapsed().as_secs_f64() >= PIPELINE_CACHE_MIN_SECS {
            if let Some(bytes) = c.get_data() {
                let tmp = p.with_extension(format!("tmp{}", std::process::id()));
                if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, p).is_err() {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
    }
    pipeline
}
impl Gpu {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        let (info, device, queue) = {
            let mut last_err = String::new();
            let mut res = None;
            for _ in 0..100 {
                let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
        apply_limit_buckets: false,
                })) else {
                    last_err = "no Vulkan adapter".into();
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    continue;
                };
                let info = adapter.get_info();
                if info.device_type == wgpu::DeviceType::Cpu {
                    return Err("Vulkan selected a software CPU adapter; hardware GPU required".into());
                }
                let mut required_limits = wgpu::Limits::default();
                let ad_limits = adapter.limits();
                required_limits.max_storage_buffer_binding_size = ad_limits.max_storage_buffer_binding_size;
                required_limits.max_buffer_size = ad_limits.max_buffer_size;
                // PP nodes whose inputs do not fit one packed binding bind each input separately
                required_limits.max_storage_buffers_per_shader_stage = ad_limits.max_storage_buffers_per_shader_stage;
                required_limits.max_bindings_per_bind_group = ad_limits.max_bindings_per_bind_group;
                // f64 arithmetic runs expf as the CPU does (expf.rs: Gaussian FX-Map patterns, PP exp)
                // (SDRT_GPU_F64=0: not requested, a test switch)
                let mut required_features = if std::env::var("SDRT_GPU_F64").as_deref() == Ok("0") { wgpu::Features::empty() } else { adapter.features() & wgpu::Features::SHADER_F64 };
                // compiled PP pipelines kept on disk (`PipelineCache`)
                required_features |= adapter.features() & wgpu::Features::PIPELINE_CACHE;
                let dq = pollster::block_on(adapter.request_device(
                    &wgpu::DeviceDescriptor { label: Some("sdrt"), required_features, required_limits, ..Default::default() },
                ));
                drop(adapter);
                match dq {
                    Ok((device, queue)) => { res = Some((info, device, queue)); break; }
                    Err(e) => {
                        last_err = e.to_string();
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                }
            }
            res.ok_or(last_err)?
        };
        if std::env::var_os("SDRT_GPU_LOG").is_some() {
            eprintln!("GPU: {} ({:?}, {}); initial hybrid backend", info.name, info.backend, info.driver);
        }
        Self::from_device(device, queue)
    }

    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, String> {
        let limits = device.limits();
        if limits.max_storage_buffer_binding_size < 176 || limits.max_buffer_size < 176
            || limits.max_storage_buffers_per_shader_stage < 4
            || limits.max_bind_groups < 1 || limits.max_bindings_per_bind_group < 4
            || limits.max_compute_workgroup_size_x < 8 || limits.max_compute_workgroup_size_y < 8
            || limits.max_compute_invocations_per_workgroup < 64 || limits.max_compute_workgroups_per_dimension < 1 {
            return Err("GPU device limits are too small: need four storage buffers, 176-byte bindings and 8x8 compute workgroups".into());
        }
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdrt basic atomic nodes"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}\n{}\n{}", include_str!("gpu_prelude.wgsl"), include_str!("gpu_sample.wgsl"), include_str!("gpu_atomic.wgsl")).into(),
            ),
        });
        let entries: Vec<_> = (0..4)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: binding != 3 },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("node buffers"), entries: &entries });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("node layout"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdrt atomic"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(error_scope.pop()) {
            return Err(error.to_string());
        }
        let dummy = Arc::new(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shared dummy"),
            contents: bytemuck::cast_slice(&[[0f32; 4]]),
            usage: wgpu::BufferUsages::STORAGE,
        }));
        let budget = match std::env::var("SDRT_GPU_BUDGET").ok().and_then(|v| v.parse::<u64>().ok()) {
            Some(mib) => Budget::Fixed(mib << 20),
            None if vulkan_memory(&device).is_some() => Budget::Vulkan,
            None => Budget::None,
        };
        let pipeline_cache = PipelineCache::open(&device);
        let device_flag = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packing flag"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let fxmip_flag = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fxmap mip range flag"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        Ok(Self {
            device,
            queue,
            pipeline: Arc::new(pipeline),
            kernels: HashMap::new(),
            layout,
            pp: HashMap::new(),
            dispatched: 0,
            downloads: 0,
            uploads: 0,
            input_copies: 0,
            images: HashMap::new(),
            dummy,
            encoder: None,
            pending_dispatches: 0,
            pool: HashMap::new(),
            pending_buffers: Vec::new(),
            read_pool: HashMap::new(),
            pooled: 0,
            read_pooled: 0,
            params_pending: Vec::new(),
            unsubmitted: 0,
            budget,
            uses: Vec::new(),
            cur: 0,
            pinned: Vec::new(),
            inputs_read: false,
            spills: 0,
            reloads: 0,
            separate_layouts: HashMap::new(),
            segment_layouts: HashMap::new(),
            pack_on: std::env::var("SDRT_GPU_PACK").as_deref() != Ok("0"),
            pack_pipeline: None,
            pack_flag: Arc::new(device_flag),
            fxmip_pipeline: None,
            fxmip_flag: Arc::new(fxmip_flag),
            fxmap_pipelines: HashMap::new(),
            pack_check: std::env::var("SDRT_GPU_PACK_CHECK").as_deref() == Ok("1"),
            packs: 0,
            unpacks: 0,
            skip_pack: false,
            mem_peak: std::env::var_os("SDRT_GPU_MEMLOG").map(|_| 0),
            pipeline_cache,
        })
    }

    fn ensure_encoder(&mut self) -> &mut wgpu::CommandEncoder {
        if self.encoder.is_none() {
            self.encoder = Some(self.device.create_command_encoder(&Default::default()));
        }
        self.encoder.as_mut().unwrap()
    }

    pub fn flush(&mut self) {
        self.unsubmitted = 0;
        if let Some(encoder) = self.encoder.take() {
            self.queue.submit(Some(encoder.finish()));
            self.pending_dispatches = 0;
        }
        // buffers released after the last submission are used by no recorded work
        self.reclaim();
    }

    /// After a dispatch: submit the recorded work once it holds 64 dispatches or released
    /// buffers of PENDING_BYTES (they are reused or freed only after a submission: packed nodes'
    /// RGBA f32 buffers and expansions would otherwise pile up, 4 GiB on ceramic_01).
    fn settle(&mut self) {
        let pending: u64 = self.pending_buffers.iter().map(|b| b.size()).sum();
        if pending > PENDING_BYTES {
            // wgpu destroys a dropped buffer once it sees the work using it done (a poll)
            self.flush();
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        } else if self.pending_dispatches >= 64 {
            self.flush();
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
    }

    fn reclaim(&mut self) {
        // released image buffers are kept for reuse up to POOL_BYTES, the rest are freed (wgpu
        // frees a dropped buffer once the submitted work using it is done)
        for buf in std::mem::take(&mut self.pending_buffers) {
            if self.pooled + buf.size() <= POOL_BYTES {
                self.pooled += buf.size();
                self.pool.entry(buf.size()).or_default().push(buf);
            }
        }
        self.params_pending.clear();
    }

    fn get_buffer(&mut self, size: u64, label: &'static str) -> Arc<wgpu::Buffer> {
        self.make_room(size);
        if let Some(list) = self.pool.get_mut(&size) {
            while let Some(buf) = list.pop() {
                self.pooled -= size;
                if Arc::strong_count(&buf) == 1 {
                    return buf;
                }
            }
        }
        self.unsubmitted += size;
        let buf = Arc::new(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        }));
        if let Some(peak) = self.mem_peak {
            let total = self.device.generate_allocator_report().map_or(0, |r| r.total_allocated_bytes);
            if total > peak + (256 << 20) {
                self.mem_peak = Some(total);
                let pending: u64 = self.pending_buffers.iter().map(|b| b.size()).sum();
                eprintln!("GPU mem in node {}: allocated {} MiB after a {} MiB {label}; pending {} MiB; pool {} MiB", self.cur, total >> 20, size >> 20, pending >> 20, self.pooled >> 20);
            }
        }
        buf
    }

    /// Before a new buffer of `size` bytes: when the buffers created since the last submission
    /// would pass FLUSH_BYTES, submit the recorded work and wait for it, so the buffers released
    /// meanwhile are reused (pool) or freed before more memory is taken.
    fn make_room(&mut self, size: u64) {
        if self.unsubmitted > 0 && self.unsubmitted + size > FLUSH_BYTES {
            self.flush();
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        let small = size < BUDGET_MIN_BYTES && matches!(self.budget, Budget::Vulkan);
        if small || !self.over_budget(size) {
            return;
        }
        // finish the recorded work so released buffers are really freed, drop the pools
        self.flush();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.trim();
        while self.over_budget(size) {
            let Some(victim) = self.victim() else { break };
            if let Err(e) = self.spill(victim) {
                if std::env::var_os("SDRT_GPU_LOG").is_some() {
                    eprintln!("GPU: spill of node {victim} failed: {e}");
                }
                break;
            }
        }
        if std::env::var_os("SDRT_GPU_LOG").is_some() && self.over_budget(size) {
            let (usage, budget) = vulkan_memory(&self.device).unwrap_or_default();
            let ours = self.device.generate_allocator_report().map_or(0, |r| r.total_allocated_bytes);
            eprintln!("GPU: {} MiB requested over budget after spilling: device usage {} MiB (this process {} MiB), budget {} MiB, {} resident images", size >> 20, usage >> 20, ours >> 20, budget >> 20, self.images.len());
            for (&id, r) in &self.images {
                let next = self.uses.get(id).and_then(|u| u.iter().copied().find(|&u| u >= self.cur));
                eprintln!("GPU:   image {id:#x} {}x{} on device {} pinned {} next reader {next:?} (current {})", r.w, r.h, r.buffer.is_some(), self.pinned.contains(&id), self.cur);
            }
        }
    }

    /// Whether `size` more bytes would pass the device memory budget.
    fn over_budget(&self, size: u64) -> bool {
        match self.budget {
            Budget::Vulkan => vulkan_memory(&self.device).is_some_and(|(usage, budget)| usage + size + BUDGET_MARGIN > budget),
            Budget::Fixed(limit) => self.device.generate_allocator_report().is_some_and(|r| r.total_allocated_bytes + size > limit),
            Budget::None => false,
        }
    }

    /// The nodes that read each node (ascending), for choosing what to spill; set per render.
    pub fn set_schedule(&mut self, uses: Vec<Vec<usize>>) {
        self.uses = uses;
        self.cur = 0;
    }
    /// The node being run.
    pub fn at_node(&mut self, i: usize) {
        self.settle();
        if let Some(peak) = self.mem_peak {
            // research aid: what device memory holds when it reaches a new high
            let total = self.device.generate_allocator_report().map_or(0, |r| r.total_allocated_bytes);
            if total > peak + (64 << 20) {
                self.mem_peak = Some(total);
                let (mut dev, mut full, mut n) = (0u64, 0u64, 0);
                for r in self.images.values() {
                    if let Some(b) = &r.buffer {
                        dev += b.size();
                        n += 1;
                        if r.packed == 0 { full += b.size(); }
                    }
                }
                let pending: u64 = self.pending_buffers.iter().map(|b| b.size()).sum();
                eprintln!("GPU mem before node {i}: allocated {} MiB; {n} resident images {} MiB ({} MiB unpacked); pool {} MiB; pending {} MiB; unsubmitted {} MiB",
                    total >> 20, dev >> 20, full >> 20, self.pooled >> 20, pending >> 20, self.unsubmitted >> 20);
            }
        }
        self.cur = i;
        self.inputs_read = false;
    }
    /// The current node read its inputs from host copies and binds none of them (an FX-Map's
    /// background and tables are built on the host): they may be spilled for its own buffers,
    /// ranked by their next reader after it (woodfloorsubstance005 node 37: five 8192² inputs).
    pub fn inputs_read(&mut self) {
        self.inputs_read = true;
    }

    /// The resident image read again last (never one the current node or dispatch reads, nor a
    /// table or other non-node buffer): no reader left first, then the furthest next reader,
    /// then the largest.
    fn victim(&self) -> Option<usize> {
        self.images
            .iter()
            .filter(|(id, r)| r.buffer.is_some() && **id < self.uses.len() && !self.pinned.contains(id))
            .filter_map(|(&id, r)| {
                let from = if self.inputs_read { self.cur + 1 } else { self.cur };
                let next = self.uses[id].iter().copied().find(|&u| u >= from).unwrap_or(usize::MAX);
                (next != self.cur).then_some(((next, r.w * r.h), id))
            })
            .max()
            .map(|(_, id)| id)
    }

    /// Copy resident image `id` to host memory and free its buffer.
    fn spill(&mut self, id: usize) -> Result<(), String> {
        let r = self.images.get(&id).ok_or("spill: no such image")?;
        let buffer = r.buffer.clone().ok_or("spill: not on the device")?;
        let bytes = resident_bytes(r);
        let host = self.read_raw(&buffer, bytes)?;
        drop(buffer);
        let r = self.images.get_mut(&id).unwrap();
        r.buffer = None;
        r.host = Some(host);
        self.spills += 1;
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }

    /// Put spilled image `id` back on the device (the same bytes).
    fn ensure_resident(&mut self, id: usize) -> Result<(), String> {
        let Some(r) = self.images.get(&id) else { return Ok(()) };
        if r.buffer.is_some() {
            return Ok(());
        }
        let host = self.images.get_mut(&id).unwrap().host.take().ok_or("GPU image neither on the device nor on the host")?;
        let buffer = self.upload_bytes(&host, "reloaded image");
        self.images.get_mut(&id).unwrap().buffer = Some(buffer);
        self.reloads += 1;
        Ok(())
    }

    /// A new device buffer holding `data` (a multiple of 4 bytes), written in pieces: each piece
    /// is staged by wgpu until the GPU has taken it, and the staging is bounded by submitting and
    /// waiting every 256 MiB (create_buffer_init staged all of it: a 1 GiB upload took 2 GiB).
    fn upload_bytes(&mut self, data: &[u8], label: &'static str) -> Arc<wgpu::Buffer> {
        const PIECE: usize = 64 << 20;
        let buffer = self.get_buffer((data.len() as u64).max(16), label);
        let mut staged = 0;
        for (i, piece) in data.chunks(PIECE).enumerate() {
            self.queue.write_buffer(&buffer, (i * PIECE) as u64, piece);
            staged += piece.len();
            if staged >= 256 << 20 {
                self.flush();
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                staged = 0;
            }
        }
        buffer
    }

    /// Resident image `id`'s buffer (after `ensure_resident`).
    fn buffer_of(&self, id: usize) -> Result<Arc<wgpu::Buffer>, String> {
        self.images.get(&id).and_then(|r| r.buffer.clone()).ok_or_else(|| format!("node {id} is not resident"))
    }

    /// Make every image a dispatch reads resident and keep them from being spilled meanwhile.
    fn pin(&mut self, ids: &[usize]) -> Result<(), String> {
        self.pinned = ids.to_vec();
        for &id in ids {
            self.ensure_resident(id)?;
        }
        Ok(())
    }

    /// The bytes of a buffer, read back to host memory.
    fn read_raw(&mut self, buffer: &Arc<wgpu::Buffer>, bytes: u64) -> Result<Vec<u8>, String> {
        let read = self.get_read_buffer(bytes);
        self.ensure_encoder().copy_buffer_to_buffer(buffer, 0, &read, 0, bytes);
        self.flush();
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let mapped = slice.get_mapped_range().expect("mapped buffer range");
        let out = mapped.to_vec();
        drop(mapped);
        read.unmap();
        self.recycle_read_buffer(bytes, read);
        Ok(out)
    }

    fn get_params_buffer(&mut self, words: &[u32]) -> (wgpu::Buffer, bool) {
        (self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::cast_slice(words),
            usage: wgpu::BufferUsages::STORAGE,
        }), false)
    }

    /// Free every pooled buffer (GPU memory is given back to the device).
    pub fn trim(&mut self) {
        self.flush();
        self.pool.clear();
        self.read_pool.clear();
        self.pooled = 0;
        self.read_pooled = 0;
    }

    fn get_read_buffer(&mut self, bytes: u64) -> wgpu::Buffer {
        if let Some(list) = self.read_pool.get_mut(&bytes) {
            if let Some(buf) = list.pop() {
                self.read_pooled -= bytes;
                return buf;
            }
        }
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CPU boundary readback"),
            size: bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        })
    }

    fn recycle_read_buffer(&mut self, bytes: u64, buf: wgpu::Buffer) {
        if self.read_pooled + bytes <= POOL_BYTES {
            self.read_pooled += bytes;
            self.read_pool.entry(bytes).or_default().push(buf);
        }
    }

    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    /// The device runs f64 arithmetic (expf.rs: the CPU's expf in shaders).
    pub fn has_f64(&self) -> bool {
        self.device.features().contains(wgpu::Features::SHADER_F64)
    }
    pub fn size(&self, id: usize) -> Option<(usize, usize)> {
        self.images.get(&id).map(|i| (i.w, i.h))
    }
    pub fn release(&mut self, id: usize) {
        if let Some(im) = self.images.remove(&id) {
            if let Some(b) = im.buffer {
                self.pending_buffers.push(b);
            }
        }
    }
    pub fn reset(&mut self) {
        self.flush();
        for (_, im) in self.images.drain() {
            if let Some(b) = im.buffer {
                self.pending_buffers.push(b);
            }
        }
        self.reclaim();
    }
    pub fn upload(&mut self, id: usize, im: &Image) -> Result<(), String> {
        if self.images.contains_key(&id) {
            return Ok(());
        }
        let bytes = (im.px.len() as u64) * 16;
        if bytes == 0 || bytes > self.device.limits().max_storage_buffer_binding_size as u64 || bytes > self.device.limits().max_buffer_size {
            return Err(format!("GPU input buffer limits exceeded for {}x{}", im.w, im.h));
        }
        let buffer = self.upload_bytes(bytemuck::cast_slice(&im.px), "CPU boundary upload");
        self.images.insert(id, Resident { buffer: Some(buffer), host: None, w: im.w, h: im.h, color: im.color, packed: 0 });
        self.uploads += 1;
        Ok(())
    }
    pub fn dispatch(
        &mut self,
        id: usize,
        w: usize,
        h: usize,
        color: bool,
        format: u32,
        config: &[u32; 40],
        a: Option<usize>,
        b: Option<usize>,
        shader: Option<(&str, &[u32])>,
        pp_inputs: &[(Option<usize>,u32)],
    ) -> Result<(), String> {
        let limits = self.device.limits();
        // more than two PP inputs: one packed buffer when the distinct images fit one binding,
        // else (or SDRT_PP_SEPARATE=1, a test switch) one binding each
        let distinct: Vec<usize> = {
            let mut d = Vec::new();
            for &(id, _) in pp_inputs {
                if let Some(id) = id { if !d.contains(&id) { d.push(id); } }
            }
            d
        };
        let packed_total: u64 = distinct.iter().map(|id| self.images.get(id).map_or(0, resident_bytes)).sum();
        let separate = pp_inputs.len() > 2
            && (packed_total.max(16) > limits.max_storage_buffer_binding_size as u64 || packed_total.max(16) > limits.max_buffer_size
                || std::env::var("SDRT_PP_SEPARATE").is_ok_and(|v| v == "1"));
        if separate && 4 + distinct.len() as u32 > limits.max_storage_buffers_per_shader_stage.min(limits.max_bindings_per_bind_group) {
            return Err("PP inputs exceed the storage buffers per shader stage".into());
        }
        let atomic_source;
        let base_source: Option<&str> = match shader {
            Some((source, _)) => Some(source),
            None if separate => {
                // the atomic kernel (blend with a mask input, ...), as compiled in from_device
                atomic_source = format!("{}\n{}\n{}", include_str!("gpu_prelude.wgsl"), include_str!("gpu_sample.wgsl"), include_str!("gpu_atomic.wgsl"));
                Some(atomic_source.as_str())
            }
            None => None,
        };
        let separate_source = match base_source {
            Some(source) if separate => Some(separate_inputs_source(source, distinct.len())?),
            _ => None,
        };
        let source = separate_source.as_deref().or(shader.map(|(s, _)| s));
        if let Some(source) = source {
            if !self.pp.contains_key(source) {
                let start = std::time::Instant::now();
                if separate && !self.separate_layouts.contains_key(&distinct.len()) {
                    let entries: Vec<_> = (0..4 + distinct.len() as u32)
                        .map(|binding| wgpu::BindGroupLayoutEntry {
                            binding,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: binding != 3 }, has_dynamic_offset: false, min_binding_size: None },
                            count: None,
                        })
                        .collect();
                    let bind_layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("PP separate inputs"), entries: &entries });
                    let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("PP separate inputs"), bind_group_layouts: &[Some(&bind_layout)], immediate_size: 0 });
                    self.separate_layouts.insert(distinct.len(), layout);
                }
                let layout = if separate { &self.separate_layouts[&distinct.len()] } else { &self.layout };
                let layout_key = if separate { format!("separate {}", distinct.len()) } else { "node".into() };
                let error_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                let pipeline = create_cached_pipeline(&self.device, self.pipeline_cache.as_ref(), "PP", source, layout, &layout_key);
                if let Some(e) = pollster::block_on(error_scope.pop()) {
                    return Err(e.to_string());
                }
                if std::env::var("SDRT_GPU_LOG").is_ok() {
                    eprintln!("GPU: PP pipeline for node {id} created in {:.1} ms{}", start.elapsed().as_secs_f64() * 1e3, if separate { format!(" ({} separately bound inputs)", distinct.len()) } else { String::new() });
                }
                self.pp.insert(source.into(), Arc::new(pipeline));
            }
        }
        let pipeline = source.map_or_else(|| self.pipeline.clone(), |s| self.pp[s].clone());
        let count = w.checked_mul(h).ok_or("GPU image size overflow")?;
        let bytes = (count as u64).checked_mul(16).ok_or("GPU buffer size overflow")?;
        let groups = [(w as u32).div_ceil(8), (h as u32).div_ceil(8)];
        if bytes == 0
            || bytes > limits.max_storage_buffer_binding_size as u64
            || bytes > limits.max_buffer_size
            || groups.iter().any(|&g| g > limits.max_compute_workgroups_per_dimension)
        {
            return Err(format!("GPU buffer limits exceeded for {w}x{h}; no silent CPU fallback"));
        }
        let mut config = *config;
        config[1] = count as u32;
        config[2] = w as u32;
        config[16] = format;
        config[17] = u32::from(color);
        config[18]=if separate {2} else {u32::from(pp_inputs.len()>2)};
        config[19]=pp_inputs.len() as u32;
        let reads: Vec<usize> = a.into_iter().chain(b).chain(pp_inputs.iter().filter_map(|&(id, _)| id)).collect();
        self.pin(&reads)?;
        let (kind_a, kind_b) = if separate || pp_inputs.len() > 2 {
            (0, 0)
        } else {
            (
                a.map_or(0, |id| self.images[&id].packed),
                b.map_or(0, |id| self.images[&id].packed),
            )
        };
        // A PP shader's per-node values follow the 44 Config words (its `config.lits`): one
        // word at least, padded to the struct's 16-byte alignment (the binding size the
        // shader expects).
        let mut words = Vec::with_capacity(44 + shader.map_or(0, |(_, l)| l.len() + 4));
        words.extend_from_slice(&config);
        words.extend_from_slice(&[kind_a, kind_b, 0, 0]);
        if let Some((_, lits)) = shader {
            words.extend_from_slice(lits);
            words.resize((words.len() + 1).next_multiple_of(4), 0);
        }
        let (params, params_reusable) = self.get_params_buffer(&words);
        let mut ba = self.dummy.clone();
        let mut bb = self.dummy.clone();
        let mut packed_ba: Option<Arc<wgpu::Buffer>> = None;
        let mut packed_bb: Option<Arc<wgpu::Buffer>> = None;
        let mut separate_buffers: Vec<Arc<wgpu::Buffer>> = Vec::new();
        if separate {
            // descriptors as for packed inputs, the second word the input's binding index and packing kind
            let mut descriptors=Vec::<[u32;4]>::new();
            for &(id,fmt) in pp_inputs {
                if let Some(id)=id {
                    let im=&self.images[&id];
                    descriptors.push([im.w as u32,im.h as u32,fmt,u32::from(im.color)]);
                    descriptors.push([distinct.iter().position(|&d| d == id).unwrap() as u32,im.packed,0,0]);
                } else {descriptors.extend([[0;4];2]);}
            }
            for &id in &distinct {
                separate_buffers.push(self.buffer_of(id)?);
            }
            let bb_buf = Arc::new(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("PP input descriptors"),
                contents: bytemuck::cast_slice(&descriptors),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            }));
            bb = bb_buf.clone();
            packed_bb = Some(bb_buf);
        } else if pp_inputs.len()>2 {
            // Portable variable input count: pack distinct images with GPU-to-GPU copies.
            // Repeated slots share the same offset; no CPU image readback is involved.
            let mut offsets=HashMap::new(); let mut copies=Vec::new(); let mut total=0u64;
            let mut descriptors=Vec::<[u32;4]>::new();
            for &(id,fmt) in pp_inputs {
                if let Some(id)=id {
                    let im=&self.images[&id];
                    let im_bytes = resident_bytes(im);
                    let offset=*offsets.entry(id).or_insert_with(|| {
                        let offset=total;total+=im_bytes;copies.push((id,offset,im_bytes));offset
                    });
                    descriptors.push([im.w as u32,im.h as u32,fmt,u32::from(im.color)]);
                    descriptors.push([(offset/16) as u32,im.packed,0,0]);
                } else {descriptors.extend([[0;4];2]);}
            }
            if total.max(16)>limits.max_storage_buffer_binding_size as u64 || total.max(16)>limits.max_buffer_size || (descriptors.len()*16) as u64>limits.max_storage_buffer_binding_size as u64 {
                return Err("packed PP inputs exceed GPU binding size limit".into());
            }
            let ba_buf = self.get_buffer(total.max(16), "packed PP inputs");
            let copy_specs: Vec<(Arc<wgpu::Buffer>, u64, u64)> = copies
                .into_iter()
                .map(|(id, offset, im_bytes)| Ok((self.buffer_of(id)?, offset, im_bytes)))
                .collect::<Result<_, String>>()?;
            self.input_copies += copy_specs.len();
            for (buf, offset, im_bytes) in copy_specs {
                self.ensure_encoder().copy_buffer_to_buffer(&buf, 0, &ba_buf, offset, im_bytes);
            }
            ba = ba_buf.clone();
            packed_ba = Some(ba_buf);
            let bb_buf = Arc::new(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("PP input descriptors"),
                contents: bytemuck::cast_slice(&descriptors),
                // returned to the buffer pool afterwards and reused as an image buffer: it needs
                // the pooled buffers' usages (a STORAGE-only buffer broke a later readback copy)
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            }));
            bb = bb_buf.clone();
            packed_bb = Some(bb_buf);
        } else {
            if let Some(id) = a { ba = self.buffer_of(id)?; }
            if let Some(id) = b { bb = self.buffer_of(id)?; }
        }
        let out = self.get_buffer(bytes, "output");
        let layout = pipeline.get_bind_group_layout(0);
        let buffers: Vec<&wgpu::Buffer> = [&params, ba.as_ref(), bb.as_ref(), out.as_ref()].into_iter().chain(separate_buffers.iter().map(|b| b.as_ref())).collect();
        let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("atomic inputs"), layout: &layout, entries: &entries });
        {
            let encoder = self.ensure_encoder();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("atomic"), timestamp_writes: None });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
        }
        if params_reusable {
            self.params_pending.push(params);
        }
        if let Some(pba) = packed_ba { self.pending_buffers.push(pba); }
        if let Some(pbb) = packed_bb { self.pending_buffers.push(pbb); }

        self.replace_image(id, Resident { buffer: Some(out), host: None, w, h, color, packed: 0 });
        self.pinned.clear();
        self.pack(id, format);
        self.dispatched += 1;
        self.pending_dispatches += 1;
        self.settle();
        Ok(())
    }
    /// Whether a dispatch can read these images, `(id, (w, h))`: packed into one binding when
    /// there are more than two, or each in its own binding (the device's storage buffer count
    /// permitting).
    pub fn can_bind_inputs(&self, inputs: &[(usize, (usize, usize))]) -> bool {
        if inputs.len() <= 2 {
            return true;
        }
        let mut distinct: Vec<(usize, (usize, usize))> = inputs.to_vec();
        distinct.sort_unstable();
        distinct.dedup_by_key(|x| x.0);
        let limits = self.device.limits();
        let total: u64 = distinct.iter().map(|&(id, (w, h))| self.images.get(&id).map_or((w * h * 16) as u64, resident_bytes)).sum();
        let packed = total.max(16) <= limits.max_storage_buffer_binding_size as u64 && total.max(16) <= limits.max_buffer_size;
        let separate = 4 + distinct.len() as u32 <= limits.max_storage_buffers_per_shader_stage.min(limits.max_bindings_per_bind_group);
        packed || separate
    }

    /// A PP shader split into segments (gpu_pp.rs segment_flow): every segment, in order, over
    /// bands of rows, passing each pixel's state through a buffer; the last one writes the node's
    /// output. Inputs are bound one per binding (options.z 2), the state buffer after them.
    /// Segment pipelines missing from the cache are compiled in parallel.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_segments(&mut self, id: usize, w: usize, h: usize, color: bool, format: u32, config: &[u32; 40], segments: &[String], lits: &[u32], stride: usize, pp_inputs: &[(Option<usize>, u32)]) -> Result<(), String> {
        let limits = self.device.limits();
        let mut distinct: Vec<usize> = Vec::new();
        for &(k, _) in pp_inputs {
            if let Some(k) = k {
                if !distinct.contains(&k) {
                    distinct.push(k);
                }
            }
        }
        let m = distinct.len();
        let bindings = 5 + m as u32;
        if bindings > limits.max_storage_buffers_per_shader_stage.min(limits.max_bindings_per_bind_group) {
            return Err("PP segments: inputs exceed the storage buffers per shader stage".into());
        }
        let count = w.checked_mul(h).ok_or("GPU image size overflow")?;
        let bytes = (count as u64) * 16;
        if bytes > limits.max_storage_buffer_binding_size as u64 || bytes > limits.max_buffer_size {
            return Err(format!("GPU buffer limits exceeded for {w}x{h}"));
        }
        // rows per band: the state buffer within 256 MiB and one binding, a multiple of 8
        let row_bytes = (w * stride.max(1) * 4) as u64;
        let cap = (256u64 << 20).min(limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let rows = (((cap / row_bytes) as usize) / 8 * 8).clamp(8, h.next_multiple_of(8));
        if row_bytes * rows as u64 > limits.max_storage_buffer_binding_size as u64 {
            return Err("PP segments: one band of state exceeds a storage binding".into());
        }
        // pipelines: the separate-input form of each segment, the state binding after the inputs
        let sources: Vec<String> = segments
            .iter()
            .map(|s| separate_inputs_source(s, m).map(|t| t.replace("PP_STATE_BINDING", &(4 + m).to_string())))
            .collect::<Result<_, _>>()?;
        if !self.segment_layouts.contains_key(&m) {
            let entries: Vec<_> = (0..bindings)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: binding != 3 && binding != 4 + m as u32 }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                })
                .collect();
            let bind_layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("PP segment"), entries: &entries });
            let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("PP segment"), bind_group_layouts: &[Some(&bind_layout)], immediate_size: 0 });
            self.segment_layouts.insert(m, layout);
        }
        let missing: Vec<&String> = sources.iter().filter(|s| !self.pp.contains_key(s.as_str())).collect();
        if !missing.is_empty() {
            let start = std::time::Instant::now();
            let layout = &self.segment_layouts[&m];
            let device = &self.device;
            let cache = self.pipeline_cache.as_ref();
            let layout_key = format!("segment {m}");
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(missing.len());
            let next = std::sync::atomic::AtomicUsize::new(0);
            let built: Vec<Result<(String, wgpu::ComputePipeline), String>> = std::thread::scope(|scope| {
                let workers: Vec<_> = (0..threads)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut out = Vec::new();
                            loop {
                                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(src) = missing.get(i) else { break };
                                let scope_guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
                                let pipeline = create_cached_pipeline(device, cache, "PP segment", src, layout, &layout_key);
                                out.push(match pollster::block_on(scope_guard.pop()) {
                                    Some(e) => Err(e.to_string()),
                                    None => Ok(((*src).clone(), pipeline)),
                                });
                            }
                            out
                        })
                    })
                    .collect();
                workers.into_iter().flat_map(|t| t.join().unwrap_or_else(|_| vec![Err("PP segment compilation panicked".into())])).collect()
            });
            for r in built {
                let (src, pipeline) = r?;
                self.pp.insert(src, Arc::new(pipeline));
            }
            if std::env::var("SDRT_GPU_LOG").is_ok() {
                eprintln!("GPU: {} PP segment pipelines for node {id} created in {:.1} s ({threads} threads)", missing.len(), start.elapsed().as_secs_f64());
            }
        }
        self.pin(&distinct)?;
        let mut descriptors = Vec::<[u32; 4]>::new();
        for &(k, fmt) in pp_inputs {
            match k {
                Some(k) => {
                    let im = &self.images[&k];
                    descriptors.push([im.w as u32, im.h as u32, fmt, u32::from(im.color)]);
                    descriptors.push([distinct.iter().position(|&d| d == k).unwrap() as u32, im.packed, 0, 0]);
                }
                None => descriptors.extend([[0; 4]; 2]),
            }
        }
        descriptors.resize(descriptors.len().max(1), [0; 4]);
        let desc_buf = Arc::new(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("PP input descriptors"),
            contents: bytemuck::cast_slice(&descriptors),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        }));
        let inputs: Vec<Arc<wgpu::Buffer>> = distinct.iter().map(|&k| self.buffer_of(k)).collect::<Result<_, _>>()?;
        let out = self.get_buffer(bytes, "output");
        let state = self.get_buffer(row_bytes * rows as u64, "PP segment state");
        let mut config = *config;
        config[1] = count as u32;
        config[2] = w as u32;
        config[16] = format;
        config[17] = u32::from(color);
        config[18] = 2;
        config[19] = pp_inputs.len() as u32;
        let mut row0 = 0;
        while row0 < h {
            let band = rows.min(h - row0);
            config[20] = row0 as u32;
            config[21] = band as u32;
            let mut words = Vec::with_capacity(44 + lits.len() + 4);
            words.extend_from_slice(&config);
            words.extend_from_slice(&[0, 0, 0, 0]);
            words.extend_from_slice(lits);
            words.resize((words.len() + 1).next_multiple_of(4), 0);
            let (params, _) = self.get_params_buffer(&words);
            for src in &sources {
                let pipeline = self.pp[src.as_str()].clone();
                let layout = pipeline.get_bind_group_layout(0);
                let buffers: Vec<&wgpu::Buffer> = [&params, self.dummy.as_ref(), desc_buf.as_ref(), out.as_ref()]
                    .into_iter()
                    .chain(inputs.iter().map(|b| b.as_ref()))
                    .chain(std::iter::once(state.as_ref()))
                    .collect();
                let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
                let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("PP segment"), layout: &layout, entries: &entries });
                {
                    let encoder = self.ensure_encoder();
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("PP segment"), timestamp_writes: None });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups((w as u32).div_ceil(8), (band as u32).div_ceil(8), 1);
                }
                self.dispatched += 1;
                self.pending_dispatches += 1;
            }
            self.params_pending.push(params);
            // keep the recorded work bounded (each band's params stay alive until submitted)
            if self.pending_dispatches >= 256 {
                self.flush();
            }
            row0 += band;
        }
        self.pending_buffers.push(state);
        self.pending_buffers.push(desc_buf);
        self.replace_image(id, Resident { buffer: Some(out), host: None, w, h, color, packed: 0 });
        self.pinned.clear();
        self.pack(id, format);
        self.settle();
        Ok(())
    }

    /// Whether a w x h RGBA f32 image fits one storage binding.
    pub fn fits(&self, w: usize, h: usize) -> bool {
        let limits = self.device.limits();
        let bytes = (w as u64).saturating_mul(h as u64).saturating_mul(16);
        bytes > 0 && bytes <= limits.max_storage_buffer_binding_size as u64 && bytes <= limits.max_buffer_size
    }
    pub fn color(&self, id: usize) -> Option<bool> {
        self.images.get(&id).map(|i| i.color)
    }

    /// A chain of passes of one kernel (`(name, WGSL)`, appended to the prelude and compiled
    /// on first use), recorded in one submission. Each pass reads graph images or earlier
    /// passes' outputs; the last output becomes resident image `id`. Intermediate buffers are
    /// not graph nodes and are freed once the GPU is done with them.
    pub fn dispatch_passes(&mut self, id: usize, kernel: (&'static str, &'static str), passes: &[Pass]) -> Result<(), String> {
        let last = passes.last().ok_or("kernel chain without passes")?;
        if !self.kernels.contains_key(kernel.0) {
            let error_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(kernel.0),
                source: wgpu::ShaderSource::Wgsl(format!("{}\n{}", include_str!("gpu_prelude.wgsl"), kernel.1).into()),
            });
            let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(kernel.0),
                layout: Some(&self.layout),
                module: &module,
                entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
            });
            if let Some(e) = pollster::block_on(error_scope.pop()) {
                return Err(format!("{} kernel: {e}", kernel.0));
            }
            self.kernels.insert(kernel.0, Arc::new(pipeline));
        }
        let reads: Vec<usize> = passes.iter().flat_map(|p| [p.a, p.b]).filter_map(|s| if let Src::Node(k) = s { Some(k) } else { None }).collect();
        self.pin(&reads)?;
        let limits = self.device.limits();
        let mut outputs: Vec<Arc<wgpu::Buffer>> = Vec::with_capacity(passes.len());
        for (i, pass) in passes.iter().enumerate() {
            let (w, h) = (pass.w, pass.h);
            let count = w.checked_mul(h).ok_or("GPU image size overflow")?;
            let bytes = (count as u64).checked_mul(16).ok_or("GPU buffer size overflow")?;
            let groups = [(w as u32).div_ceil(8), (h as u32).div_ceil(8)];
            if bytes == 0
                || bytes > limits.max_storage_buffer_binding_size as u64
                || bytes > limits.max_buffer_size
                || groups.iter().any(|&g| g > limits.max_compute_workgroups_per_dimension)
            {
                return Err(format!("GPU buffer limits exceeded for {w}x{h}; no silent CPU fallback"));
            }
            let source = |s: Src, dummy: &Arc<wgpu::Buffer>, outputs: &[Arc<wgpu::Buffer>]| -> Result<Arc<wgpu::Buffer>, String> {
                match s {
                    Src::None => Ok(dummy.clone()),
                    Src::Node(k) => self.buffer_of(k).map_err(|_| format!("{} pass {i}: node {k} is not resident", kernel.0)),
                    Src::Pass(j) if j < i => Ok(outputs[j].clone()),
                    Src::Pass(j) => Err(format!("{} pass {i} reads pass {j}", kernel.0)),
                }
            };
            let kind_of = |s: Src| match s {
                Src::Node(k) => self.images.get(&k).map_or(0, |r| r.packed),
                _ => 0,
            };
            let a = source(pass.a, &self.dummy, &outputs)?;
            let b = source(pass.b, &self.dummy, &outputs)?;
            let mut config = pass.config;
            config[1] = count as u32;
            config[2] = w as u32;
            config[16] = pass.format;
            config[17] = u32::from(pass.color);
            let mut words = [0u32; 44];
            words[..40].copy_from_slice(&config);
            words[40] = kind_of(pass.a);
            words[41] = kind_of(pass.b);
            let (params, params_reusable) = self.get_params_buffer(&words);
            let out = self.get_buffer(bytes, "pass output");
            let pipeline = self.kernels[kernel.0].clone();
            let layout = pipeline.get_bind_group_layout(0);
            let entries: Vec<_> = [&params, a.as_ref(), b.as_ref(), out.as_ref()]
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect();
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("pass inputs"), layout: &layout, entries: &entries });
            // One compute pass per step: wgpu orders each write before the next pass's read.
            {
                let encoder = self.ensure_encoder();
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(kernel.0), timestamp_writes: None });
                cpass.set_pipeline(&pipeline);
                cpass.set_bind_group(0, &bind, &[]);
                cpass.dispatch_workgroups(groups[0], groups[1], 1);
            }
            if params_reusable {
                self.params_pending.push(params);
            }
            outputs.push(out);
            self.dispatched += 1;
            self.pending_dispatches += 1;
        }
        if self.mem_peak.is_some() && passes.len() > 2 {
            let total: u64 = outputs.iter().map(|b| b.size()).sum();
            eprintln!("GPU chain node {id}: {} {} passes, outputs {} MiB", kernel.0, passes.len(), total >> 20);
        }
        let last_out = outputs.pop().unwrap();
        for buf in outputs {
            self.pending_buffers.push(buf);
        }
        self.replace_image(id, Resident { buffer: Some(last_out), host: None, w: last.w, h: last.h, color: last.color, packed: 0 });
        self.pinned.clear();
        self.pack(id, last.format);
        self.settle();
        Ok(())
    }
    /// Store a dispatch's result as resident image `id`; an earlier image of that id (a chunked
    /// node's previous pass) is released like any other.
    fn replace_image(&mut self, id: usize, r: Resident) {
        if let Some(old) = self.images.insert(id, r).and_then(|o| o.buffer) {
            self.pending_buffers.push(old);
        }
    }

    /// The next result is read again at once by the same node (a chunked FX-Map's next pass):
    /// it stays RGBA f32.
    pub fn keep_unpacked(&mut self) {
        self.skip_pack = true;
    }

    /// Pack resident image `id`, just stored with `format` (prelude `store`), into its compact
    /// layout and free the RGBA f32 buffer.
    fn pack(&mut self, id: usize, format: u32) {
        if !self.pack_on || std::mem::take(&mut self.skip_pack) {
            return;
        }
        let Some(r) = self.images.get(&id) else { return };
        let kind = packing(r.color, format);
        if r.packed != 0 || kind == 0 || r.w * r.h < PACK_MIN_PIXELS {
            return;
        }
        let Some(full) = r.buffer.clone() else { return };
        let count = r.w * r.h;
        self.pinned.push(id);
        let dst = self.get_buffer(packed_bytes(kind, count), "packed image");
        self.pinned.retain(|&p| p != id);
        self.record_pack(kind, count, 0, &full, &dst);
        self.pending_buffers.push(full);
        let r = self.images.get_mut(&id).unwrap();
        r.buffer = Some(dst);
        r.packed = kind;
        self.packs += 1;
        if self.pack_check && self.pack_errors() != 0 {
            panic!("GPU packing of node {id} (layout {kind}, {count} pixels) would change pixels");
        }
    }

    /// Record a packing (gpu_pack.wgsl, `src` RGBA f32 into `dst` starting at u32 `word_offset`)
    /// of `count` pixels.
    fn record_pack(&mut self, kind: u32, count: usize, word_offset: u32, src: &wgpu::Buffer, dst: &wgpu::Buffer) {
        if self.pack_pipeline.is_none() {
            let prelude = include_str!("gpu_prelude.wgsl");
            let unorm = &prelude[prelude.find("fn unorm_float").unwrap()..prelude.find("fn quantize").unwrap()];
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pack"),
                source: wgpu::ShaderSource::Wgsl(format!("{unorm}\n{}", include_str!("gpu_pack.wgsl")).into()),
            });
            self.pack_pipeline = Some(Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pack"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })));
        }
        let pipeline = self.pack_pipeline.clone().unwrap();
        let params = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packing params"),
            contents: bytemuck::cast_slice(&[kind, count as u32, word_offset, 0]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let flag = self.pack_flag.clone();
        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: flag.as_entire_binding() },
        ];
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("packing"), layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        // one thread per packed word
        let threads = match kind { 1 => count.div_ceil(4), 2 => count.div_ceil(2), _ => count } as u32;
        let groups = threads.div_ceil(256).max(1);
        let gx = groups.min(32768);
        {
            let encoder = self.ensure_encoder();
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("packing"), timestamp_writes: None });
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, &bind, &[]);
            cpass.dispatch_workgroups(gx, groups.div_ceil(gx), 1);
        }
        self.params_pending.push(params);
        self.dispatched += 1;
        self.pending_dispatches += 1;
    }

    /// The packing flag: nonzero when some packed pixel would not expand to the same bits.
    pub fn pack_errors(&mut self) -> u32 {
        let flag = self.pack_flag.clone();
        self.read_raw(&flag, 16).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn ensure_fxmip_pipeline(&mut self) -> Result<Arc<wgpu::ComputePipeline>, String> {
        if let Some(p) = &self.fxmip_pipeline {
            return Ok(p.clone());
        }
        let prelude = include_str!("gpu_prelude.wgsl");
        let cfg = &prelude[..prelude.find("@group(0) @binding(1)").unwrap()];
        let helpers = &prelude[prelude.find("fn unorm_float").unwrap()..prelude.find("fn unorm16_float4").unwrap()];
        let bindings = "@group(0) @binding(1) var<storage, read> src_words: array<u32>;\n\
            @group(0) @binding(2) var<storage, read_write> err_flag: array<atomic<u32>>;\n\
            @group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;\n";
        let source = format!("{cfg}{bindings}{helpers}\n{}", include_str!("gpu_fxmip.wgsl"));
        let entries: Vec<_> = (0..4)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: binding < 2 },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let error_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let bind_layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("fxmip bindings"), entries: &entries });
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fxmip layout"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("fxmip"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let pipeline = Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fxmip"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }));
        if let Some(e) = pollster::block_on(error_scope.pop()) {
            return Err(format!("fxmip kernel: {e}"));
        }
        self.fxmip_pipeline = Some(pipeline.clone());
        Ok(pipeline)
    }

    fn record_fxmip(&mut self, pipeline: &wgpu::ComputePipeline, config: &[u32; 40], src: &wgpu::Buffer, dst: &wgpu::Buffer) {
        let mut words = [0u32; 44];
        words[..40].copy_from_slice(config);
        let (params, params_reusable) = self.get_params_buffer(&words);
        let flag = self.fxmip_flag.clone();
        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: flag.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: dst.as_entire_binding() },
        ];
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("fxmip"), layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        let w = config[2];
        let h = config[1] / w;
        {
            let encoder = self.ensure_encoder();
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fxmip"), timestamp_writes: None });
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, &bind, &[]);
            cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        if params_reusable {
            self.params_pending.push(params);
        }
        self.dispatched += 1;
        self.pending_dispatches += 1;
    }

    fn ensure_separate_layout(&mut self, extra: usize) {
        if !self.separate_layouts.contains_key(&extra) {
            let entries: Vec<_> = (0..4 + extra as u32)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: binding != 3 },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            let bind_layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("PP separate inputs"), entries: &entries });
            let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("PP separate inputs"), bind_group_layouts: &[Some(&bind_layout)], immediate_size: 0 });
            self.separate_layouts.insert(extra, layout);
        }
    }

    /// Compute all needed GPU mip levels (`level >= 1`) across `tables` into compact packed GPU
    /// buffers, bind resident `level == 0` buffers directly in place, and patch each chunk's image
    /// descriptors with `(base_vec4, kind, buf_idx)`. Returns `Ok(None)` when a float (`format >= 2`)
    /// texel is non-finite or exceeds `65536.0` (matching `gpu_plan_chunk`'s CPU fallback check).
    pub fn prepare_fxmap_patterns(&mut self, tables: &mut [crate::fxmap::GpuTable]) -> Result<Option<FxMapPatterns>, String> {
        if tables.iter().all(|t| t.patterns.is_empty()) {
            return Ok(Some(FxMapPatterns { mip_buffers: Vec::new(), chunk_extras: vec![Vec::new(); tables.len()] }));
        }
        let limits = self.device.limits();
        let max_binding = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let max_extra = (limits.max_storage_buffers_per_shader_stage.min(limits.max_bindings_per_bind_group) as usize).saturating_sub(4);
        if max_extra == 0 {
            return Err("FX-Map patterns exceed storage buffers per shader stage".into());
        }
        let max_wg = limits.max_compute_workgroups_per_dimension;

        let mut groups: Vec<(usize, u32, bool)> = Vec::new();
        for p in tables.iter().flat_map(|t| &t.patterns) {
            if !groups.contains(&(p.node, p.format, p.color)) {
                let r = self.images.get(&p.node).ok_or_else(|| format!("node {} is not resident", p.node))?;
                if (r.w as u32).div_ceil(8) > max_wg || (r.h as u32).div_ceil(8) > max_wg {
                    return Err(format!("FX-Map input {}x{} exceeds compute workgroup limit", r.w, r.h));
                }
                groups.push((p.node, p.format, p.color));
            }
        }

        // Lay out all needed deeper mip levels (level >= 1) in compact 16-byte-aligned mip buffers.
        let mut mip_buf_sizes: Vec<u64> = Vec::new();
        let mut mip_loc: HashMap<(usize, u32, usize), (usize, u32, u32)> = HashMap::new();
        let mut place_entry = |bytes: u64| -> Result<(usize, u32), String> {
            let bytes = bytes.max(16);
            if bytes > max_binding {
                return Err("FX-Map mip level exceeds one GPU storage binding".into());
            }
            if let Some(last) = mip_buf_sizes.last_mut() {
                if *last + bytes <= max_binding {
                    let off = *last;
                    *last += bytes;
                    return Ok((mip_buf_sizes.len() - 1, (off / 16) as u32));
                }
            }
            mip_buf_sizes.push(bytes);
            Ok((mip_buf_sizes.len() - 1, 0))
        };

        for &(node_k, fmt, color) in &groups {
            let mut lvls: Vec<(usize, u32, u32)> = Vec::new();
            for p in tables.iter().flat_map(|t| &t.patterns) {
                if p.node == node_k && p.format == fmt && p.level >= 1 && !lvls.iter().any(|x| x.0 == p.level) {
                    lvls.push((p.level, p.w, p.h));
                }
            }
            lvls.sort_unstable_by_key(|x| x.0);
            for (lvl, lw, lh) in lvls {
                let mkind = if self.pack_on { packing(color, fmt) } else { 0 };
                let bytes = if mkind != 0 { packed_bytes(mkind, (lw * lh) as usize) } else { (lw as u64) * (lh as u64) * 16 };
                let (mb_idx, vec4_off) = place_entry(bytes)?;
                mip_loc.insert((node_k, fmt, lvl), (mb_idx, vec4_off, mkind));
            }
        }

        // Check whether binding each chunk's level-0 resident inputs separately fits `max_extra`;
        // if a restricted device has too few bindings, pack level-0 inputs into `mip_buffers` too.
        let separate_l0_fits = tables.iter().all(|t| {
            let mut n_l0: Vec<usize> = Vec::new();
            let mut n_mb: Vec<usize> = Vec::new();
            for p in &t.patterns {
                if p.level == 0 {
                    if !n_l0.contains(&p.node) { n_l0.push(p.node); }
                } else if let Some(&(mb, _, _)) = mip_loc.get(&(p.node, p.format, p.level)) {
                    if !n_mb.contains(&mb) { n_mb.push(mb); }
                }
            }
            n_l0.len() + n_mb.len() <= max_extra
        });
        if !separate_l0_fits {
            for &(node_k, fmt, _) in &groups {
                if tables.iter().flat_map(|t| &t.patterns).any(|p| p.node == node_k && p.format == fmt && p.level == 0) {
                    let r = &self.images[&node_k];
                    let bytes = resident_bytes(r);
                    let (mb_idx, vec4_off) = place_entry(bytes)?;
                    mip_loc.insert((node_k, fmt, 0), (mb_idx, vec4_off, r.packed));
                }
            }
            let fits_concatenated = tables.iter().all(|t| {
                let mut n_mb: Vec<usize> = Vec::new();
                for p in &t.patterns {
                    let &(mb, _, _) = mip_loc.get(&(p.node, p.format, p.level)).unwrap();
                    if !n_mb.contains(&mb) { n_mb.push(mb); }
                }
                n_mb.len() <= max_extra
            });
            if !fits_concatenated {
                return Err("FX-Map pattern buffers exceed storage buffers per shader stage".into());
            }
        }

        let mip_buffers: Vec<Arc<wgpu::Buffer>> = mip_buf_sizes.iter().map(|&sz| self.get_buffer(sz.max(16), "FX-Map mips")).collect();
        let any_float = tables.iter().flat_map(|t| &t.patterns).any(|p| p.format >= 2);
        let need_fxmip = any_float || tables.iter().flat_map(|t| &t.patterns).any(|p| p.level >= 1);
        let pipeline = match need_fxmip {
            true => Some(self.ensure_fxmip_pipeline().expect("FX-Map mip pipeline")),
            false => None,
        };
        if any_float {
            self.flush();
            self.queue.write_buffer(&self.fxmip_flag, 0, &[0u8; 16]);
        }

        let (mut max_l1_bytes, mut max_l2_bytes) = (0u64, 0u64);
        for &(node_k, fmt, _) in &groups {
            let max_level = tables.iter().flat_map(|t| &t.patterns).filter(|p| p.node == node_k && p.format == fmt).map(|p| p.level).max().unwrap_or(0);
            if max_level >= 1 {
                let r = &self.images[&node_k];
                let (w1, h1) = ((r.w / 2).max(1), (r.h / 2).max(1));
                max_l1_bytes = max_l1_bytes.max((w1 * h1 * 16) as u64);
                if max_level >= 2 {
                    let (w2, h2) = ((w1 / 2).max(1), (h1 / 2).max(1));
                    max_l2_bytes = max_l2_bytes.max((w2 * h2 * 16) as u64);
                }
            }
        }
        let ping = (max_l1_bytes > 0).then(|| self.get_buffer(max_l1_bytes, "FX-Map mip"));
        let pong = (max_l2_bytes > 0).then(|| self.get_buffer(max_l2_bytes, "FX-Map mip"));

        for &(node_k, fmt, color) in &groups {
            let max_level = tables.iter().flat_map(|t| &t.patterns).filter(|p| p.node == node_k && p.format == fmt).map(|p| p.level).max().unwrap_or(0);
            let has_l0 = tables.iter().flat_map(|t| &t.patterns).any(|p| p.node == node_k && p.format == fmt && p.level == 0);
            let l0_copy = mip_loc.get(&(node_k, fmt, 0)).copied();
            if max_level == 0 && !(has_l0 && fmt >= 2) && l0_copy.is_none() {
                continue;
            }
            self.pin(&[node_k])?;
            let (w0, h0, packed_kind, im_bytes, node_buf) = {
                let r = self.images.get(&node_k).ok_or_else(|| format!("node {node_k} is not resident"))?;
                let buf = r.buffer.clone().ok_or_else(|| format!("node {node_k} is not resident"))?;
                (r.w, r.h, r.packed, resident_bytes(r), buf)
            };
            if let Some((mb_idx, vec4_off, _)) = l0_copy {
                self.ensure_encoder().copy_buffer_to_buffer(&node_buf, 0, &mip_buffers[mb_idx], vec4_off as u64 * 16, im_bytes);
                self.input_copies += 1;
            }
            if has_l0 && fmt >= 2 {
                let fxmip = pipeline.as_ref().unwrap();
                let count = w0 * h0;
                let dummy = self.dummy.clone();
                let mut cfg = [0u32; 40];
                cfg[0] = 1;
                cfg[1] = count as u32;
                cfg[2] = w0 as u32;
                cfg[3] = 1;
                cfg[12..16].copy_from_slice(&[w0 as u32, h0 as u32, packed_kind, 0]);
                cfg[16] = fmt;
                cfg[17] = u32::from(color);
                self.record_fxmip(fxmip, &cfg, &node_buf, &dummy);
            }
            if max_level >= 1 {
                let fxmip = pipeline.as_ref().unwrap();
                let (mut pw, mut ph, mut pkind) = (w0, h0, packed_kind);
                for lvl in 1..=max_level {
                    let (lw, lh) = ((pw / 2).max(1), (ph / 2).max(1));
                    let count = lw * lh;
                    let needed = mip_loc.get(&(node_k, fmt, lvl)).copied();
                    let mip_buf = if lvl % 2 == 1 { ping.as_ref().unwrap() } else { pong.as_ref().unwrap() };
                    let src_buf = if lvl == 1 { &node_buf } else if lvl % 2 == 1 { pong.as_ref().unwrap() } else { ping.as_ref().unwrap() };
                    let mut cfg = [0u32; 40];
                    cfg[0] = 0;
                    cfg[1] = count as u32;
                    cfg[2] = lw as u32;
                    cfg[3] = u32::from(needed.is_some() && fmt >= 2);
                    cfg[12..16].copy_from_slice(&[pw as u32, ph as u32, pkind, 0]);
                    cfg[16] = fmt;
                    cfg[17] = u32::from(color);
                    self.record_fxmip(fxmip, &cfg, src_buf, mip_buf);
                    if let Some((mb_idx, vec4_off, mkind)) = needed {
                        if mkind != 0 {
                            self.record_pack(mkind, count, vec4_off * 4, mip_buf, &mip_buffers[mb_idx]);
                            self.packs += 1;
                            if self.pack_check && self.pack_errors() != 0 {
                                panic!("GPU packing of FX-Map mip (node {node_k} level {lvl}, layout {mkind}, {count} pixels) would change pixels");
                            }
                        } else {
                            self.ensure_encoder().copy_buffer_to_buffer(mip_buf, 0, &mip_buffers[mb_idx], vec4_off as u64 * 16, count as u64 * 16);
                        }
                    }
                    (pw, ph, pkind) = (lw, lh, 0);
                }
            }
            self.pinned.clear();
            self.settle();
        }
        if ping.is_some() || pong.is_some() {
            self.pending_buffers.extend(ping);
            self.pending_buffers.extend(pong);
            self.flush();
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }

        if any_float {
            let flag = self.fxmip_flag.clone();
            let bad = self.read_raw(&flag, 16).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))?;
            if bad != 0 {
                self.pending_buffers.extend(mip_buffers);
                self.settle();
                return Ok(None);
            }
        }

        let mut chunk_extras = Vec::with_capacity(tables.len());
        for t in tables.iter_mut() {
            let mut extras: Vec<FxExtraBuf> = Vec::new();
            let mut resolved: Vec<(u32, u32)> = Vec::with_capacity(t.patterns.len());
            for pat in &t.patterns {
                let (target, base_vec4, kind) = if let Some(&(mb_idx, vec4_off, mkind)) = mip_loc.get(&(pat.node, pat.format, pat.level)) {
                    (FxExtraBuf::Mip(mb_idx), vec4_off, mkind)
                } else {
                    let r = self.images.get(&pat.node).ok_or_else(|| format!("node {} is not resident", pat.node))?;
                    (FxExtraBuf::Node(pat.node), 0, r.packed)
                };
                let pos = extras.iter().position(|&e| e == target).unwrap_or_else(|| {
                    extras.push(target);
                    extras.len() - 1
                });
                let buf_idx = (pos + 1) as u32;
                resolved.push((base_vec4, (kind << 12) | (buf_idx << 16)));
            }
            for &desc_idx in &t.patch_descs {
                let pat_idx = t.records.px[desc_idx][0].to_bits() as usize;
                let (base_vec4, hi_flags) = resolved[pat_idx];
                t.records.px[desc_idx][0] = f32::from_bits(base_vec4);
                t.records.px[desc_idx][3] = f32::from_bits(t.records.px[desc_idx][3].to_bits() | hi_flags);
            }
            chunk_extras.push(extras);
        }

        Ok(Some(FxMapPatterns { mip_buffers, chunk_extras }))
    }

    /// Pin any resident graph nodes still bound by FX-Map chunks `from_chunk..` (and `bg_node` on
    /// chunk 0) while a chunk's tile table is uploaded, so spilling never evicts an active level-0
    /// pattern or background input.
    pub fn pin_fxmap_remaining(&mut self, bg_node: Option<usize>, patterns: &FxMapPatterns, from_chunk: usize) -> Result<(), String> {
        let mut reads: Vec<usize> = bg_node.into_iter().collect();
        for extras in &patterns.chunk_extras[from_chunk..] {
            for &e in extras {
                if let FxExtraBuf::Node(k) = e {
                    if !reads.contains(&k) {
                        reads.push(k);
                    }
                }
            }
        }
        self.pin(&reads)
    }

    /// Release any GPU mip buffers owned by `patterns`.
    pub fn release_fxmap_patterns(&mut self, patterns: FxMapPatterns) {
        self.pinned.clear();
        self.pending_buffers.extend(patterns.mip_buffers);
        self.settle();
    }

    /// Dispatch one FX-Map chunk `chunk_idx`, binding `patterns.chunk_extras[chunk_idx]` at
    /// `@binding(4..)` when non-empty, or delegating to the 4-binding `dispatch_passes` path.
    pub fn dispatch_fxmap(
        &mut self,
        id: usize,
        gaussian: bool,
        pass: &Pass,
        patterns: &FxMapPatterns,
        chunk_idx: usize,
    ) -> Result<(), String> {
        let kernel = if gaussian {
            ("fxmap gaussian", crate::fxmap::gaussian_source())
        } else {
            ("fxmap", concat!(include_str!("gpu_color_common.wgsl"), include_str!("gpu_fxmap.wgsl")))
        };
        let extras = &patterns.chunk_extras[chunk_idx];
        if extras.is_empty() {
            return self.dispatch_passes(id, kernel, std::slice::from_ref(pass));
        }
        let m = extras.len();
        if !self.fxmap_pipelines.contains_key(&(gaussian, m)) {
            self.ensure_separate_layout(m);
            let full = format!("{}\n{}", include_str!("gpu_prelude.wgsl"), kernel.1);
            let source = fxmap_buffers_source(&full, m)?;
            let layout = &self.separate_layouts[&m];
            let layout_key = format!("separate {m}");
            let error_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let pipeline = create_cached_pipeline(&self.device, self.pipeline_cache.as_ref(), kernel.0, &source, layout, &layout_key);
            if let Some(e) = pollster::block_on(error_scope.pop()) {
                return Err(format!("{} ({m} pattern buffers): {e}", kernel.0));
            }
            self.fxmap_pipelines.insert((gaussian, m), Arc::new(pipeline));
        }
        let pipeline = self.fxmap_pipelines[&(gaussian, m)].clone();

        let mut reads: Vec<usize> = [pass.a, pass.b].into_iter().filter_map(|s| if let Src::Node(k) = s { Some(k) } else { None }).collect();
        for &e in extras {
            if let FxExtraBuf::Node(k) = e {
                if !reads.contains(&k) {
                    reads.push(k);
                }
            }
        }
        self.pin(&reads)?;

        let limits = self.device.limits();
        let (w, h) = (pass.w, pass.h);
        let count = w.checked_mul(h).ok_or("GPU image size overflow")?;
        let bytes = (count as u64).checked_mul(16).ok_or("GPU buffer size overflow")?;
        let groups = [(w as u32).div_ceil(8), (h as u32).div_ceil(8)];
        if bytes == 0
            || bytes > limits.max_storage_buffer_binding_size as u64
            || bytes > limits.max_buffer_size
            || groups.iter().any(|&g| g > limits.max_compute_workgroups_per_dimension)
        {
            return Err(format!("GPU buffer limits exceeded for {w}x{h}; no silent CPU fallback"));
        }
        let a = match pass.a {
            Src::None => self.dummy.clone(),
            Src::Node(k) => self.buffer_of(k)?,
            Src::Pass(_) => return Err("FX-Map pass cannot read Src::Pass".into()),
        };
        let b = match pass.b {
            Src::None => self.dummy.clone(),
            Src::Node(k) => self.buffer_of(k)?,
            Src::Pass(_) => return Err("FX-Map pass cannot read Src::Pass".into()),
        };
        let kind_of = |s: Src| match s {
            Src::Node(k) => self.images.get(&k).map_or(0, |r| r.packed),
            _ => 0,
        };
        let mut config = pass.config;
        config[1] = count as u32;
        config[2] = w as u32;
        config[16] = pass.format;
        config[17] = u32::from(pass.color);
        let mut words = [0u32; 44];
        words[..40].copy_from_slice(&config);
        words[40] = kind_of(pass.a);
        words[41] = kind_of(pass.b);
        let (params, params_reusable) = self.get_params_buffer(&words);
        let extra_bufs: Vec<Arc<wgpu::Buffer>> = extras
            .iter()
            .map(|&e| match e {
                FxExtraBuf::Node(k) => self.buffer_of(k),
                FxExtraBuf::Mip(j) => Ok(patterns.mip_buffers[j].clone()),
            })
            .collect::<Result<_, _>>()?;
        let out = self.get_buffer(bytes, "pass output");
        let layout = pipeline.get_bind_group_layout(0);
        let all_refs: Vec<&wgpu::Buffer> = [&params, a.as_ref(), b.as_ref(), out.as_ref()]
            .into_iter()
            .chain(extra_bufs.iter().map(|buf| buf.as_ref()))
            .collect();
        let entries: Vec<_> = all_refs
            .iter()
            .enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry { binding: i as u32, resource: buf.as_entire_binding() })
            .collect();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("fxmap inputs"), layout: &layout, entries: &entries });
        {
            let encoder = self.ensure_encoder();
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(kernel.0), timestamp_writes: None });
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, &bind, &[]);
            cpass.dispatch_workgroups(groups[0], groups[1], 1);
        }
        if params_reusable {
            self.params_pending.push(params);
        }
        self.replace_image(id, Resident { buffer: Some(out), host: None, w, h, color: pass.color, packed: 0 });
        self.pinned.clear();
        self.pack(id, pass.format);
        self.dispatched += 1;
        self.pending_dispatches += 1;
        self.settle();
        Ok(())
    }

    /// Test helper: upload `im`, optionally force-pack it into its compact layout (even below
    /// `PACK_MIN_PIXELS`), prepare its full mip chain via `prepare_fxmap_patterns`, and decode
    /// every bound level (`0..`) back to host `Image`s to verify bit-exactness.
    #[doc(hidden)]
    pub fn compute_mip_chain_for_test(&mut self, im: &Image, format: u32, force_pack: bool) -> Result<Option<Vec<Image>>, String> {
        self.reset();
        self.upload(0, im)?;
        if force_pack {
            let kind = packing(im.color, format);
            if kind != 0 {
                let count = im.w * im.h;
                let full = self.images[&0].buffer.clone().unwrap();
                let dst = self.get_buffer(packed_bytes(kind, count), "test packed image");
                self.record_pack(kind, count, 0, &full, &dst);
                self.pending_buffers.push(full);
                let r = self.images.get_mut(&0).unwrap();
                r.buffer = Some(dst);
                r.packed = kind;
                if self.pack_errors() != 0 {
                    return Err("force_pack input not representable in format".into());
                }
            }
        }
        let mut dims = vec![(im.w, im.h)];
        while dims.last().unwrap().0 > 1 || dims.last().unwrap().1 > 1 {
            let &(w, h) = dims.last().unwrap();
            dims.push(((w / 2).max(1), (h / 2).max(1)));
        }
        let header_len = 5usize;
        let mut px = vec![[f32::from_bits(0xdead_beef); 4]; header_len];
        let mut patterns = Vec::with_capacity(dims.len());
        let mut patch_descs = Vec::with_capacity(dims.len());
        for (level, &(lw, lh)) in dims.iter().enumerate() {
            patch_descs.push(px.len());
            px.push([
                f32::from_bits(level as u32),
                f32::from_bits(lw as u32),
                f32::from_bits(lh as u32),
                f32::from_bits(format | ((im.color as u32) << 4)),
            ]);
            patterns.push(crate::fxmap::PatternRef { node: 0, format, color: im.color, level, w: lw as u32, h: lh as u32 });
        }
        let mut table = crate::fxmap::GpuTable {
            records: Image { w: px.len(), h: 1, color: true, px },
            patterns,
            patch_descs,
        };
        let prev_pack = self.pack_on;
        self.pack_on = force_pack;
        let prepared = self.prepare_fxmap_patterns(std::slice::from_mut(&mut table));
        self.pack_on = prev_pack;
        let Some(pats) = prepared? else {
            return Ok(None);
        };
        if self.pack_errors() != 0 {
            self.release_fxmap_patterns(pats);
            return Err("pack_flag set during FX-Map mip packing".into());
        }
        for p in &table.records.px[..header_len] {
            if p.map(f32::to_bits) != [0xdead_beef; 4] {
                self.release_fxmap_patterns(pats);
                return Err("table header corrupted by descriptor patching".into());
            }
        }
        let mut out = Vec::with_capacity(dims.len());
        for (level, &(lw, lh)) in dims.iter().enumerate() {
            let d = table.records.px[header_len + level].map(f32::to_bits);
            let base_bytes = (d[0] as u64) * 16;
            let kind = (d[3] >> 12) & 15;
            let buf_idx = (d[3] >> 16) as usize;
            let target = pats.chunk_extras[0][buf_idx - 1];
            let buf = match target {
                FxExtraBuf::Node(k) => self.buffer_of(k)?,
                FxExtraBuf::Mip(j) => pats.mip_buffers[j].clone(),
            };
            let count = lw * lh;
            let len_bytes = if kind != 0 { packed_bytes(kind, count) } else { (count * 16) as u64 };
            let raw_full = self.read_raw(&buf, base_bytes + len_bytes)?;
            let slice = &raw_full[base_bytes as usize..(base_bytes + len_bytes) as usize];
            let mut lpx = if kind != 0 {
                unpack_host(kind, count, slice)
            } else {
                bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(slice)
            };
            if kind == 0 && !im.color {
                for p in &mut lpx {
                    *p = [p[0], p[0], p[0], 1.0];
                }
            }
            out.push(Image { w: lw, h: lh, color: im.color, px: lpx });
        }
        self.release_fxmap_patterns(pats);
        Ok(Some(out))
    }

    pub fn download(&mut self, id: usize) -> Result<Image, String> {
        let im = self.images.get(&id).ok_or("missing GPU image")?;
        let (w, h, color, kind) = (im.w, im.h, im.color, im.packed);
        let bytes = if kind != 0 { packed_bytes(kind, w * h) } else { (w * h * 16) as u64 };
        let raw = match (&im.buffer, &im.host) {
            (Some(buffer), _) => {
                let buffer = buffer.clone();
                self.read_raw(&buffer, bytes)?
            }
            (None, Some(host)) => host.clone(),
            (None, None) => return Err("GPU image neither on the device nor on the host".into()),
        };
        let px = if kind != 0 { unpack_host(kind, w * h, &raw) } else { bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&raw) };
        self.downloads += 1;
        Ok(Image { w, h, color, px })
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        self.flush();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if std::env::var_os("SDRT_GPU_LOG").is_some() {
        eprintln!("GPU: {} cached PP pipelines, {} device input copies", self.pp.len(), self.input_copies);
        eprintln!("GPU: {} compute dispatches, {} uploads, {} readbacks (other nodes ran on CPU)", self.dispatched, self.uploads, self.downloads);
        eprintln!("GPU: {} images spilled to host memory, {} reloaded", self.spills, self.reloads);
        eprintln!("GPU: {} images packed, {} expansions", self.packs, self.unpacks);
        }
        if self.packs > 0 && self.pack_errors() != 0 {
            eprintln!("GPU: WARNING: a packed image would not expand to the bits stored (compact storage, gpu_pack.wgsl); SDRT_GPU_PACK=0 disables it");
        }
    }
}
