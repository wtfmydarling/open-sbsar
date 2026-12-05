// FX-Map pattern mip generation (`image::mip_level`) and float range validation.
// Prepended in gpu.rs: `Config`, bindings 0..3 (`config`, `src_words`, `err_flag`, `output`),
// and the prelude's quantization and correctly rounded arithmetic (`unorm_float` .. `div_rn`).
//
// header.x = 0: compute one mip level of size (header.z, header.y / header.z) from `src_words`
//   of size (selectors.x, selectors.y) and packed layout selectors.z (0 = RGBA f32, 1..5 =
//   gpu_pack.wgsl layouts), storing into `output` with `quantize` (options.x = format,
//   options.y = color), and setting `err_flag[0] = 1` on any non-finite or |x| > 65536 stored
//   texel when header.w != 0.
// header.x = 1: check `src_words` of size (header.z, header.y / header.z) and packed layout
//   selectors.z without writing `output`, setting `err_flag[0] = 1` on any non-finite or
//   |x| > 65536 texel.

fn fetch_src(idx: u32, kind: u32) -> vec4<f32> {
    switch kind {
        case 0u: {
            let base = idx * 4u;
            return vec4<f32>(
                bitcast<f32>(src_words[base]),
                bitcast<f32>(src_words[base + 1u]),
                bitcast<f32>(src_words[base + 2u]),
                bitcast<f32>(src_words[base + 3u]),
            );
        }
        case 1u: {
            let g = unorm_float((src_words[idx >> 2u] >> (8u * (idx & 3u))) & 255u, 8u);
            return vec4<f32>(g, g, g, 1.0);
        }
        case 2u: {
            let g = unorm_float((src_words[idx >> 1u] >> (16u * (idx & 1u))) & 65535u, 16u);
            return vec4<f32>(g, g, g, 1.0);
        }
        case 3u: {
            let g = bitcast<f32>(src_words[idx]);
            return vec4<f32>(g, g, g, 1.0);
        }
        case 4u: {
            let w = src_words[idx];
            return vec4<f32>(
                unorm_float(w & 255u, 8u),
                unorm_float((w >> 8u) & 255u, 8u),
                unorm_float((w >> 16u) & 255u, 8u),
                unorm_float(w >> 24u, 8u),
            );
        }
        default: {
            let a = src_words[idx * 2u];
            let b = src_words[idx * 2u + 1u];
            return vec4<f32>(
                unorm_float(a & 65535u, 16u),
                unorm_float(a >> 16u, 16u),
                unorm_float(b & 65535u, 16u),
                unorm_float(b >> 16u, 16u),
            );
        }
    }
}

fn mip_code16(v: f32) -> u32 {
    if nan_bits(v) { return 0u; }
    return u32(rs_round(barrier(clamp(v, 0.0, 1.0) * 65535.0)));
}

fn bad_texel(v: f32) -> bool {
    return !finite_bits(v) || abs(v) > 65536.0;
}

fn store_checked(k: u32, p: vec4<f32>) {
    var q: vec4<f32>;
    if config.options.y == 0u {
        let g = quantize(p.x);
        q = vec4<f32>(g, g, g, 1.0);
    } else {
        q = vec4<f32>(quantize(p.x), quantize(p.y), quantize(p.z), quantize(p.w));
    }
    if config.header.w != 0u {
        if bad_texel(q.x) || bad_texel(q.y) || bad_texel(q.z) || bad_texel(q.w) {
            atomicOr(&err_flag[0], 1u);
        }
    }
    output[k] = q;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = config.header.z;
    let h = config.header.y / w;
    if id.x >= w || id.y >= h { return; }
    let k = id.y * w + id.x;
    let kind = config.selectors.z;
    if config.header.x == 1u {
        let raw = fetch_src(k, kind);
        if bad_texel(raw.x) || bad_texel(raw.y) || bad_texel(raw.z) || bad_texel(raw.w) {
            atomicOr(&err_flag[0], 1u);
        }
        return;
    }
    let sw = config.selectors.x;
    let sh = config.selectors.y;
    let nx = sw / w;
    let ny = sh / h;
    let n = nx * ny;
    if config.options.x == 1u {
        var sum = vec4<u32>(0u);
        for (var dy = 0u; dy < ny; dy += 1u) {
            for (var dx = 0u; dx < nx; dx += 1u) {
                let p = fetch_src((id.y * ny + dy) * sw + (id.x * nx + dx), kind);
                sum += vec4<u32>(mip_code16(p.x), mip_code16(p.y), mip_code16(p.z), mip_code16(p.w));
            }
        }
        let q = (sum + vec4<u32>(n / 2u)) / vec4<u32>(n);
        store_checked(k, vec4<f32>(
            unorm_float(q.x, 16u),
            unorm_float(q.y, 16u),
            unorm_float(q.z, 16u),
            unorm_float(q.w, 16u),
        ));
        return;
    }
    var acc = vec4<f32>(bitcast<f32>(config.header.y >> 31u));
    for (var dy = 0u; dy < ny; dy += 1u) {
        for (var dx = 0u; dx < nx; dx += 1u) {
            let p = fetch_src((id.y * ny + dy) * sw + (id.x * nx + dx), kind);
            acc = barrier4(acc + p);
        }
    }
    let nf = f32(n);
    store_checked(k, vec4<f32>(
        div_rn(acc.x, nf),
        div_rn(acc.y, nf),
        div_rn(acc.z, nf),
        div_rn(acc.w, nf),
    ));
}
