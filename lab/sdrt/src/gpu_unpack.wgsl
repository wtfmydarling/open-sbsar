// Expansion of a packed resident image (gpu_pack.wgsl) to RGBA f32 at `offset` (in pixels) of
// the destination: the bits the producing node stored.
struct PackConfig { kind: u32, count: u32, offset: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> pc: PackConfig;
@group(0) @binding(1) var<storage, read> packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> full: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let k = id.y * n.x * 256u + id.x;
    if k >= pc.count { return; }
    var p: vec4<f32>;
    switch pc.kind {
        case 1u: { let g = unorm_float((packed[k >> 2u] >> (8u * (k & 3u))) & 255u, 8u); p = vec4<f32>(g, g, g, 1.0); }
        case 2u: { let g = unorm_float((packed[k >> 1u] >> (16u * (k & 1u))) & 65535u, 16u); p = vec4<f32>(g, g, g, 1.0); }
        case 3u: { let g = bitcast<f32>(packed[k]); p = vec4<f32>(g, g, g, 1.0); }
        case 4u: {
            let w = packed[k];
            p = vec4<f32>(unorm_float(w & 255u, 8u), unorm_float((w >> 8u) & 255u, 8u), unorm_float((w >> 16u) & 255u, 8u), unorm_float(w >> 24u, 8u));
        }
        default: {
            let a = packed[k * 2u];
            let b = packed[k * 2u + 1u];
            p = vec4<f32>(unorm_float(a & 65535u, 16u), unorm_float(a >> 16u, 16u), unorm_float(b & 65535u, 16u), unorm_float(b >> 16u, 16u));
        }
    }
    full[pc.offset + k] = p;
}
