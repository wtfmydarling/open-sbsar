//! Bit-exactness of `gpu_fxmip.wgsl`, `Gpu::prepare_fxmap_patterns`, and `Gpu::dispatch_fxmap`
//! against `image::mips` and CPU FX-Map image sampling across all storage formats (8-bit, 16-bit,
//! 16f, 32f), gray and colour, unpacked and packed resident/mip layouts, and square, non-square
//! and non-power-of-two sizes.
#![cfg(feature = "gpu")]

use open_sbsar::fxmap::{GpuTable, PatternRef};
use open_sbsar::gpu::{Gpu, Pass, Src};
use open_sbsar::image::{Image, mips};

fn bits(img: &Image) -> Vec<[u32; 4]> {
    img.px.iter().map(|p| p.map(f32::to_bits)).collect()
}

/// Deterministic test image quantized as a graph node in `format` would store it, covering signed
/// zeros, exact 16-bit/8-bit ties, subnormal halves, negative/HDR floats and full-mantissa values.
fn make_input(w: usize, h: usize, color: bool, format: u32, seed: u32) -> Image {
    let mut img = Image::new(w, h, color, [0.0; 4]);
    let mut s = seed ^ 0x9e37_79b9;
    for (k, p) in img.px.iter_mut().enumerate() {
        for (c, v) in p.iter_mut().enumerate() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = match (k + c) % 11 {
                0 => -0.0,
                1 => 0.0,
                // exact 16-bit codes (ties like (1,0,1,0) and (65535,0,0,0))
                2 => (s % 4) as f32 / 65535.0,
                3 => (s % 65536) as f32 / 65535.0,
                // exact 8-bit codes
                4 => (s % 256) as f32 / 255.0,
                // subnormal half range
                5 => ((s % 2048) as i32 - 1024) as f32 * 2f32.powi(-24),
                // HDR values within [-65504, 65504] for half/f32
                6 if format >= 2 => ((s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * 40000.0,
                // signed unit-ish values for float formats
                7 if format >= 2 => (s >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0,
                _ => (s >> 8) as f32 / (1u32 << 24) as f32,
            };
        }
    }
    img.quantize(format);
    img
}

#[test]
fn gpu_mips_match_cpu_bit_for_bit() {
    let mut gpu = Gpu::new().expect("Vulkan GPU required for gpu_fxmips test");
    let sizes = [
        (1, 1),
        (7, 3),
        (3, 7),
        (13, 5),
        (37, 23),
        (64, 64),
        (256, 16),
        (16, 256),
        (128, 4),
        (4, 128),
        (2048, 16),
        (256, 256),
    ];
    for &(w, h) in &sizes {
        for format in 0..4u32 {
            for color in [false, true] {
                let src = make_input(w, h, color, format, (w as u32 * 131 + h as u32 * 17) ^ (format << 8) ^ u32::from(color));
                let cpu_chain = mips(&src, format);
                for force_pack in [false, true] {
                    if force_pack && color && format >= 2 {
                        // colour 16f / 32f have no packed layout (packing == 0), already covered by false
                        continue;
                    }
                    let gpu_chain = gpu
                        .compute_mip_chain_for_test(&src, format, force_pack)
                        .unwrap_or_else(|e| panic!("{w}x{h} fmt={format} color={color} pack={force_pack}: {e}"))
                        .unwrap_or_else(|| panic!("{w}x{h} fmt={format} color={color} pack={force_pack}: unexpectedly flagged out-of-range"));
                    assert_eq!(gpu_chain.len(), cpu_chain.len(), "{w}x{h} fmt={format} color={color}");
                    for (lvl, (g, c)) in gpu_chain.iter().zip(&cpu_chain).enumerate() {
                        assert_eq!((g.w, g.h), (c.w, c.h), "level {lvl} size mismatch");
                        let gb = bits(g);
                        let cb = bits(c);
                        if gb != cb {
                            let idx = gb.iter().zip(&cb).position(|(a, b)| a != b).unwrap();
                            panic!(
                                "{w}x{h} fmt={format} color={color} pack={force_pack} level {lvl} ({}x{}) pixel {idx}: gpu {:08x?} ({:?}) != cpu {:08x?} ({:?})",
                                c.w, c.h, gb[idx], g.px[idx], cb[idx], c.px[idx]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn gpu_table_flags_nonfinite_and_excessive_float_texels() {
    let mut gpu = Gpu::new().expect("Vulkan GPU required");
    for &(format, bad) in &[(2u32, f32::NAN), (2, f32::INFINITY), (3, f32::NEG_INFINITY), (3, 70000.0), (3, -70000.0)] {
        for color in [false, true] {
            let mut img = Image::new(16, 8, color, if color { [0.25, 0.5, 0.75, 1.0] } else { Image::gray(0.5) });
            img.px[7] = if color { [0.1, bad, 0.2, 1.0] } else { Image::gray(bad) };
            let res = gpu.compute_mip_chain_for_test(&img, format, !color).expect("dispatch succeeded");
            assert!(res.is_none(), "fmt={format} color={color} bad={bad} should be rejected");
        }
    }
}

#[test]
fn gpu_fxmap_kernel_fetches_packed_l0_and_mips_bit_for_bit() {
    let mut gpu = Gpu::new().expect("Vulkan GPU required");
    let (out_w, out_h) = (32usize, 32usize);
    let words = |v: [u32; 4]| v.map(f32::from_bits);
    for format in 0..4u32 {
        for color in [false, true] {
            gpu.reset();
            // Two 256x256 inputs (>= PACK_MIN_PIXELS so GPU node outputs get packed automatically!)
            let src0 = make_input(256, 256, color, format, 0x1111 ^ format);
            let src1 = make_input(256, 256, color, format, 0x2222 ^ (format << 4));
            let mips0 = mips(&src0, format);
            let mips1 = mips(&src1, format);
            gpu.upload(100, &src0).unwrap();
            gpu.upload(101, &src1).unwrap();
            // Run identity shuffle (header.x = 1, selectors = 0,1,2,3) so nodes 0 and 1 are stored + packed via Gpu::pack
            let mut id_cfg = [0u32; 40];
            id_cfg[0] = 1;
            id_cfg[12..16].copy_from_slice(&[0, 1, 2, 3]);
            gpu.dispatch(0, 256, 256, color, format, &id_cfg, Some(100), None, None, &[]).unwrap();
            gpu.dispatch(1, 256, 256, color, format, &id_cfg, Some(101), None, None, &[]).unwrap();

            // Build one 32x32 FX-Map table with 4 stamps:
            //   stamp 0: node 0, level 0, bilinear (filter 0)
            //   stamp 1: node 1, level 2 (64x64), bilinear (filter 0)
            //   stamp 2: node 0, level 3 (32x32), nearest (filter 2)
            //   stamp 3: node 1, level 0, nearest (filter 2)
            let stamps: [(usize, usize, u32, [f32; 2], [f32; 2]); 4] = [
                (0, 0, 0, [0.35, 0.45], [0.6, 0.5]),
                (1, 2, 0, [0.65, 0.55], [0.55, 0.65]),
                (0, 3, 2, [0.5, 0.25], [0.45, 0.4]),
                (1, 0, 2, [0.25, 0.75], [0.4, 0.45]),
            ];
            let (tx, ty) = (out_w.div_ceil(16), out_h.div_ceil(16));
            let mut table = vec![[0.0f32; 4]; tx * ty];
            let mut patterns = Vec::new();
            let mut patch_descs = Vec::new();
            let mut stamp_offsets = Vec::new();
            for &(node, level, filter, center, sz) in &stamps {
                let chain = if node == 0 { &mips0 } else { &mips1 };
                let lvl_im = &chain[level];
                let pat_idx = patterns
                    .iter()
                    .position(|p: &PatternRef| p.node == node && p.level == level)
                    .unwrap_or_else(|| {
                        patterns.push(PatternRef { node, format, color, level, w: lvl_im.w as u32, h: lvl_im.h as u32 });
                        patterns.len() - 1
                    }) as u32;
                let r = table.len() as u32;
                stamp_offsets.push(r);
                let desc = [pat_idx, lvl_im.w as u32, lvl_im.h as u32, format | ((color as u32) << 4) | (filter << 8)];
                table.extend([
                    words([0, (out_w - 1) as u32, 0, (out_h - 1) as u32]),
                    [center[0], center[1], sz[0] * 0.5, sz[1] * 0.5],
                    words([0, 0, 16, 1]), // flags: image pattern (16), max/alpha blend (bm = 1)
                    [0.9, 0.8, 0.7, 0.85],
                    [1.0, 0.0, 0.0, 1.0], // weight=1, suppl=0, sa=0, ca=1
                    words([0, 0, 0, 0]),
                    words(desc),
                ]);
                patch_descs.push(r as usize + 6);
            }
            for tile in 0..tx * ty {
                let start = table.len() as u32;
                table[tile] = words([start, stamp_offsets.len() as u32, 0, 0]);
                for &r in &stamp_offsets {
                    table.push(words([r, 0, 0, 0]));
                }
            }
            let mut gpu_table = GpuTable {
                records: Image { w: table.len(), h: 1, color: true, px: table },
                patterns,
                patch_descs,
            };
            let pats = gpu
                .prepare_fxmap_patterns(std::slice::from_mut(&mut gpu_table))
                .unwrap()
                .expect("valid float range");
            gpu.upload(200, &Image { w: 1, h: 1, color, px: vec![if color { [0.1, 0.2, 0.3, 1.0] } else { Image::gray(0.1) }] }).unwrap();
            gpu.upload(201, &gpu_table.records).unwrap();
            let mut cfg = [0u32; 40];
            cfg[12] = tx as u32;
            cfg[13] = 1; // 16-bit accumulation semantics
            cfg[14] = 1; // uniform 1x1 background
            let pass = Pass { config: cfg, w: out_w, h: out_h, color, format: 1, a: Src::Node(200), b: Src::Node(201) };
            gpu.dispatch_fxmap(202, false, &pass, &pats, 0).unwrap();
            gpu.release_fxmap_patterns(pats);
            let gpu_out = gpu.download(202).unwrap();

            // Reference CPU evaluation of the exact same stamps using CPU `mips0`/`mips1`
            let mut cpu_out = Image::new(out_w, out_h, color, if color { [0.1, 0.2, 0.3, 1.0] } else { Image::gray(0.1) });
            for y in 0..out_h {
                for x in 0..out_w {
                    let mut dst = cpu_out.px[y * out_w + x];
                    for &(node, level, filter, center, sz) in &stamps {
                        let chain = if node == 0 { &mips0 } else { &mips1 };
                        let im = &chain[level];
                        let lx = ((x as f32 + 0.5) / out_w as f32 - center[0]) / (sz[0] * 0.5);
                        let ly = ((y as f32 + 0.5) / out_h as f32 - center[1]) / (sz[1] * 0.5);
                        let (u, v) = ((lx + 1.0) * 0.5, (ly + 1.0) * 0.5);
                        let s = if filter == 2 { im.nearest_border(u, v) } else { im.bilinear_border(u, v, format) };
                        let op = [0.9f32, 0.8, 0.7, 0.85];
                        if color {
                            let a = op[3] * s[3];
                            for ch in 0..3 {
                                let c = op[ch] * s[ch];
                                dst[ch] += (c - dst[ch]) * a;
                            }
                            dst[3] += a * (1.0 - dst[3]);
                        } else {
                            let p = if color { 0.0 } else { 1.0 - (1.0 - s[0]) };
                            let val = op[0] * p;
                            let g = dst[0].max(val);
                            dst = [g, g, g, 1.0];
                        }
                    }
                    cpu_out.px[y * out_w + x] = dst;
                }
            }
            cpu_out.quantize(1);
            assert_eq!(bits(&gpu_out), bits(&cpu_out), "FX-Map kernel mismatch for fmt={format} color={color}");
        }
    }
    assert_eq!(gpu.pack_errors(), 0);
}
