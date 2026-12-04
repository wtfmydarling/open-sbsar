//! Hybrid Vulkan backend with resident graph buffers and explicit CPU boundaries.
//!
//! Device memory: buffers are created under a budget (the Vulkan memory budget of the device,
//! or SDRT_GPU_BUDGET). When a buffer would not fit, resident images whose next reader is
//! furthest away are copied to host memory (`spill`, every byte) and their buffers freed; a pass
//! that reads one uploads the same bytes again (`ensure_resident`). Results do not change.
//!
//! Compact storage: a node's result is packed into its own format once computed (gray 8-bit one
//! byte per pixel, gray 16-bit two, ...; gpu_pack.wgsl) and expanded to RGBA f32 only while a
//! pass reads it (gpu_unpack.wgsl): the same bits, a fraction of the memory.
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

/// Bytes of a packed image of `count` pixels (at least one 16-byte binding).
fn packed_bytes(kind: u32, count: usize) -> u64 {
    let c = count as u64;
    let b = match kind {
        1 => c.div_ceil(4) * 4,
        2 => c.div_ceil(2) * 4,
        3 | 4 => c * 4,
        _ => c * 8,
    };
    b.max(16)
}

/// A packed image's pixels on the host: the values gpu_unpack.wgsl builds (q/(2^n-1) correctly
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
const PACKED_READ: &str = "    if config.options.z!=0u {return input_a[bitcast<vec4<u32>>(input_b[slot*2u+1u]).x+k];}";

/// A PP shader reading its `m` distinct inputs from bindings 4.. instead of one packed buffer
/// (options.z 2; the descriptors' second word then holds the binding's index, not an offset).
/// Only the address of a texel changes: sampling, filtering and storage are the same code.
fn separate_inputs_source(source: &str, m: usize) -> Result<String, String> {
    if !source.contains(PACKED_READ) {
        return Err("PP shader without the prelude's packed input read".into());
    }
    let read = format!("    if config.options.z==2u {{return separate_pixel(bitcast<vec4<u32>>(input_b[slot*2u+1u]).x,k);}}\n{PACKED_READ}");
    let mut s = source.replacen(PACKED_READ, &read, 1);
    for j in 0..m {
        s += &format!("@group(0) @binding({}) var<storage, read> pp_image_{j}: array<vec4<f32>>;\n", 4 + j);
    }
    s += "fn separate_pixel(j:u32,k:u32)->vec4<f32> {\n    switch j {\n";
    for j in 0..m {
        s += &format!("        case {j}u: {{return pp_image_{j}[k];}}\n");
    }
    s += "        default: {return vec4<f32>(0.0);}\n    }\n}\n";
    Ok(s)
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
    /// compact storage (SDRT_GPU_PACK=0: off) and its kernels
    pack_on: bool,
    pack_pipelines: Option<(Arc<wgpu::ComputePipeline>, Arc<wgpu::ComputePipeline>)>,
    /// set by gpu_pack.wgsl when a pixel would not expand to the same bits
    pack_flag: Arc<wgpu::Buffer>,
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
        if limits.max_storage_buffer_binding_size < 160 || limits.max_buffer_size < 160
            || limits.max_storage_buffers_per_shader_stage < 4
            || limits.max_bind_groups < 1 || limits.max_bindings_per_bind_group < 4
            || limits.max_compute_workgroup_size_x < 8 || limits.max_compute_workgroup_size_y < 8
            || limits.max_compute_invocations_per_workgroup < 64 || limits.max_compute_workgroups_per_dimension < 1 {
            return Err("GPU device limits are too small: need four storage buffers, 160-byte bindings and 8x8 compute workgroups".into());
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
            pack_pipelines: None,
            pack_flag: Arc::new(device_flag),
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
        let bytes = if r.packed != 0 { packed_bytes(r.packed, r.w * r.h) } else { (r.w * r.h * 16) as u64 };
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
        let packed_total: u64 = distinct.iter().map(|id| self.images.get(id).map_or(0, |im| (im.w * im.h * 16) as u64)).sum();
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
        // A PP shader's per-node values follow the 40 Config words (its `config.lits`): one
        // word at least, padded to the struct's 16-byte alignment (the binding size the
        // shader expects).
        let mut words = config.to_vec();
        if let Some((_, lits)) = shader {
            words.extend_from_slice(lits);
            words.resize((words.len() + 1).next_multiple_of(4), 0);
        }
        let reads: Vec<usize> = a.into_iter().chain(b).chain(pp_inputs.iter().filter_map(|&(id, _)| id)).collect();
        self.pin(&reads)?;
        let (params, params_reusable) = self.get_params_buffer(&words);
        let mut temps = Vec::new();
        let mut ba = match a { Some(id) => self.full_buffer(id, &mut temps)?, None => self.dummy.clone() };
        let mut bb = match b { Some(id) => self.full_buffer(id, &mut temps)?, None => self.dummy.clone() };
        let mut packed_ba: Option<Arc<wgpu::Buffer>> = None;
        let mut packed_bb: Option<Arc<wgpu::Buffer>> = None;
        let mut separate_buffers: Vec<Arc<wgpu::Buffer>> = Vec::new();
        if separate {
            // descriptors as for packed inputs, the second word the input's binding index
            let mut descriptors=Vec::<[u32;4]>::new();
            for &(id,fmt) in pp_inputs {
                if let Some(id)=id {
                    let im=&self.images[&id];
                    descriptors.push([im.w as u32,im.h as u32,fmt,u32::from(im.color)]);
                    descriptors.push([distinct.iter().position(|&d| d == id).unwrap() as u32,0,0,0]);
                } else {descriptors.extend([[0;4];2]);}
            }
            for &id in &distinct {
                separate_buffers.push(self.full_buffer(id, &mut temps)?);
            }
            ba = self.dummy.clone();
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
                    let offset=*offsets.entry(id).or_insert_with(|| {
                        let offset=total;total+=(im.w*im.h*16) as u64;copies.push((id,offset));offset
                    });
                    descriptors.push([im.w as u32,im.h as u32,fmt,u32::from(im.color)]);
                    descriptors.push([(offset/16) as u32,0,0,0]);
                } else {descriptors.extend([[0;4];2]);}
            }
            if total.max(16)>limits.max_storage_buffer_binding_size as u64 || total.max(16)>limits.max_buffer_size || (descriptors.len()*16) as u64>limits.max_storage_buffer_binding_size as u64 {
                return Err("packed PP inputs exceed GPU binding size limit".into());
            }
            let ba_buf = self.get_buffer(total.max(16), "packed PP inputs");
            // packed images expand straight into their place
            let copy_specs: Vec<(Arc<wgpu::Buffer>, u64, usize, u32)> = copies
                .into_iter()
                .map(|(id, offset)| {
                    let im = &self.images[&id];
                    Ok((self.buffer_of(id)?, offset, im.w * im.h, im.packed))
                })
                .collect::<Result<_, String>>()?;
            self.input_copies += copy_specs.len();
            for (buf, offset, count, kind) in copy_specs {
                if kind != 0 {
                    self.record_packing(kind, count, (offset / 16) as u32, &buf, &ba_buf, false);
                    self.unpacks += 1;
                } else {
                    self.ensure_encoder().copy_buffer_to_buffer(&buf, 0, &ba_buf, offset, count as u64 * 16);
                }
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
        for (_, t) in temps { self.pending_buffers.push(t); }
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
        let total: u64 = distinct.iter().map(|(_, (w, h))| (w * h * 16) as u64).sum();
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
                    descriptors.push([distinct.iter().position(|&d| d == k).unwrap() as u32, 0, 0, 0]);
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
        let mut temps = Vec::new();
        let inputs: Vec<Arc<wgpu::Buffer>> = distinct.iter().map(|&k| self.full_buffer(k, &mut temps)).collect::<Result<_, _>>()?;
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
            let mut words = config.to_vec();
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
        for (_, t) in temps { self.pending_buffers.push(t); }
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
        let mut temps = Vec::new();
        for &k in &reads {
            self.full_buffer(k, &mut temps)?;
        }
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
                    Src::Node(k) => temps.iter().find(|t| t.0 == k).map(|t| t.1.clone())
                        .or_else(|| self.images.get(&k).and_then(|r| r.buffer.clone()))
                        .ok_or_else(|| format!("{} pass {i}: node {k} is not resident", kernel.0)),
                    Src::Pass(j) if j < i => Ok(outputs[j].clone()),
                    Src::Pass(j) => Err(format!("{} pass {i} reads pass {j}", kernel.0)),
                }
            };
            let a = source(pass.a, &self.dummy, &outputs)?;
            let b = source(pass.b, &self.dummy, &outputs)?;
            let mut config = pass.config;
            config[1] = count as u32;
            config[2] = w as u32;
            config[16] = pass.format;
            config[17] = u32::from(pass.color);
            let (params, params_reusable) = self.get_params_buffer(&config);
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
        for (_, t) in temps { self.pending_buffers.push(t); }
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

    /// Resident image `id` as RGBA f32 for a pass: its buffer, or a packed one's expansion into
    /// a temporary buffer (kept in `temps`, once per image; released after the dispatch).
    fn full_buffer(&mut self, id: usize, temps: &mut Vec<(usize, Arc<wgpu::Buffer>)>) -> Result<Arc<wgpu::Buffer>, String> {
        if let Some((_, b)) = temps.iter().find(|t| t.0 == id) {
            return Ok(b.clone());
        }
        let r = self.images.get(&id).ok_or_else(|| format!("node {id} is not resident"))?;
        let buf = r.buffer.clone().ok_or_else(|| format!("node {id} is not resident"))?;
        if r.packed == 0 {
            return Ok(buf);
        }
        let (kind, count) = (r.packed, r.w * r.h);
        let full = self.get_buffer(count as u64 * 16, "unpacked image");
        self.record_packing(kind, count, 0, &buf, &full, false);
        self.unpacks += 1;
        temps.push((id, full.clone()));
        Ok(full)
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
        self.record_packing(kind, count, 0, &full, &dst, true);
        self.pending_buffers.push(full);
        let r = self.images.get_mut(&id).unwrap();
        r.buffer = Some(dst);
        r.packed = kind;
        self.packs += 1;
        if self.pack_check && self.pack_errors() != 0 {
            panic!("GPU packing of node {id} (layout {kind}, {count} pixels) would change pixels");
        }
    }

    /// Record a packing (gpu_pack.wgsl, `src` RGBA f32 into `dst`) or an expansion
    /// (gpu_unpack.wgsl, `src` packed into `dst` from pixel `offset`) of `count` pixels.
    fn record_packing(&mut self, kind: u32, count: usize, offset: u32, src: &wgpu::Buffer, dst: &wgpu::Buffer, pack: bool) {
        if self.pack_pipelines.is_none() {
            let prelude = include_str!("gpu_prelude.wgsl");
            let unorm = &prelude[prelude.find("fn unorm_float").unwrap()..prelude.find("fn quantize").unwrap()];
            let make = |label: &str, src: &str| {
                let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(format!("{unorm}\n{src}").into()) });
                Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                }))
            };
            self.pack_pipelines = Some((make("pack", include_str!("gpu_pack.wgsl")), make("unpack", include_str!("gpu_unpack.wgsl"))));
        }
        let (pack_p, unpack_p) = self.pack_pipelines.clone().unwrap();
        let pipeline = if pack { pack_p } else { unpack_p };
        let params = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("packing params"),
            contents: bytemuck::cast_slice(&[kind, count as u32, offset, 0]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
        ];
        let flag = self.pack_flag.clone();
        if pack {
            entries.push(wgpu::BindGroupEntry { binding: 3, resource: flag.as_entire_binding() });
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("packing"), layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        // one thread per packed word, or per pixel when expanding
        let threads = if pack { match kind { 1 => count.div_ceil(4), 2 => count.div_ceil(2), _ => count } } else { count } as u32;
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
