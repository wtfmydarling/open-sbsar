// Compact storage of resident images (gpu.rs Packing). Every kernel stores through the
// prelude's `store`: a node's pixels hold exactly the values of its format (8/16-bit: q/(2^n-1)
// as unorm_float builds them) and a grayscale node's are (g,g,g,1). Packing keeps the codes (or
// the one gray channel); expanding rebuilds the same bits. `pack` checks each pixel against its
// expansion and flags any that would not come back identical.
// kind: 1 gray 8-bit (4 per word), 2 gray 16-bit (2 per word), 3 gray f32, 4 colour 8-bit,
// 5 colour 16-bit (2 words per pixel)
struct PackConfig { kind: u32, count: u32, offset: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> pc: PackConfig;
@group(0) @binding(1) var<storage, read> full: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> packed: array<u32>;
@group(0) @binding(3) var<storage, read_write> flag: array<atomic<u32>>;

fn code(v: f32, bits: u32) -> u32 {
    let q = u32(round(clamp(v, 0.0, 1.0) * f32((1u << bits) - 1u)));
    if bitcast<u32>(unorm_float(q, bits)) != bitcast<u32>(v) { atomicOr(&flag[0], 1u); }
    return q;
}
fn gray(p: vec4<f32>) -> f32 {
    let b = bitcast<vec4<u32>>(p);
    if b.x != b.y || b.x != b.z || b.w != 0x3f800000u { atomicOr(&flag[0], 1u); }
    return p.x;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let i = id.y * n.x * 256u + id.x;
    switch pc.kind {
        case 1u: {
            if i * 4u >= pc.count { return; }
            var word = 0u;
            for (var j = 0u; j < 4u; j += 1u) {
                if i * 4u + j < pc.count { word |= code(gray(full[i * 4u + j]), 8u) << (8u * j); }
            }
            packed[pc.offset + i] = word;
        }
        case 2u: {
            if i * 2u >= pc.count { return; }
            var word = 0u;
            for (var j = 0u; j < 2u; j += 1u) {
                if i * 2u + j < pc.count { word |= code(gray(full[i * 2u + j]), 16u) << (16u * j); }
            }
            packed[pc.offset + i] = word;
        }
        case 3u: {
            if i >= pc.count { return; }
            packed[pc.offset + i] = bitcast<u32>(gray(full[i]));
        }
        case 4u: {
            if i >= pc.count { return; }
            let p = full[i];
            packed[pc.offset + i] = code(p.x, 8u) | (code(p.y, 8u) << 8u) | (code(p.z, 8u) << 16u) | (code(p.w, 8u) << 24u);
        }
        default: {
            if i >= pc.count { return; }
            let p = full[i];
            packed[pc.offset + i * 2u] = code(p.x, 16u) | (code(p.y, 16u) << 16u);
            packed[pc.offset + i * 2u + 1u] = code(p.z, 16u) | (code(p.w, 16u) << 16u);
        }
    }
}
