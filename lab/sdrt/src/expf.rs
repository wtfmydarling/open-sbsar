//! expf of glibc 2.27+ (`__expf_fma`, the variant selected on CPUs with FMA), bit for bit on every
//! f32 input, so that results do not depend on the machine's libm (glibc's SSE2 variant, other C
//! libraries) and the GPU can run the same algorithm (`EXPF_WGSL`, f64 arithmetic).
//!
//! x·32/ln2 = k + r, |r| ≤ 1/2; e^x = 2^(k/32)·2^(r/32) with 2^(r/32) from a cubic in double
//! precision. Constants and table as in libm.so.6 (`__exp2f_data`); `examples/expf_check.rs`
//! compares against the system's expf and the GPU on all 2^32 inputs.

const INV_LN2_N: f64 = f64::from_bits(0x40471547652b82fe);
const SHIFT: f64 = f64::from_bits(0x4338000000000000);
const C0: f64 = f64::from_bits(0x3ebc6af84b912394);
const C1: f64 = f64::from_bits(0x3f2ebfce50fac4f3);
const C2: f64 = f64::from_bits(0x3f962e42ff0c52d6);
/// 2^(i/32) with i·2^47 subtracted from the bits (the exponent part is added from k)
pub const TAB: [u64; 32] = [
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
];

#[inline(always)]
fn body(x: f32, fma: impl Fn(f64, f64, f64) -> f64) -> f32 {
    let bits = x.to_bits();
    if (bits >> 20) & 0x7ff >= 0x42a {
        // |x| ≥ 80
        if bits == 0xff800000 {
            return 0.0;
        }
        if (bits >> 20) & 0x7ff >= 0x7f8 {
            return x + x;
        }
        if x > f32::from_bits(0x42b17217) {
            return f32::INFINITY;
        }
        if x < f32::from_bits(0xc2cff1b4) {
            return 0.0;
        }
        if x < f32::from_bits(0xc2ce8ecf) {
            // __math_may_uflowf: (1.25·2^-75)², rounded to the smallest subnormal
            return f32::from_bits(1);
        }
    }
    let xd = x as f64;
    let kd = fma(INV_LN2_N, xd, SHIFT);
    let ki = kd.to_bits();
    let kd = kd - SHIFT;
    let r = fma(INV_LN2_N, xd, -kd);
    let s = f64::from_bits(TAB[(ki & 31) as usize].wrapping_add(ki << 47));
    let z = fma(r, C0, C1);
    let r2 = r * r;
    let y = fma(r, C2, 1.0);
    let y = fma(z, r2, y);
    (y * s) as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn expf_fma(x: f32) -> f32 {
    body(x, |a, b, c| a.mul_add(b, c))
}

/// e^x, as glibc's expf on an FMA machine.
#[inline]
pub fn expf(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") {
        return unsafe { expf_fma(x) };
    }
    body(x, f64::mul_add)
}

/// The same in WGSL with f64 arithmetic (wgpu SHADER_F64): `fn expf_rn(x: f32) -> f32`.
/// 2^(k/32) is built as table entry · 2^⌊k/32⌋ (exact power-of-two products, no 64-bit integers).
pub fn wgsl() -> String {
    let mut s = String::from("const EXPF_TAB=array<f64,32>(");
    for (i, &t) in TAB.iter().enumerate() {
        // the table's 2^(i/32), with the subtracted exponent part restored
        let v = f64::from_bits(t + ((i as u64) << 47));
        s += &format!("{}{v:e}lf", if i > 0 { "," } else { "" });
    }
    s += ");\n";
    let lit = |v: f64| format!("{v:e}lf");
    s += &format!(
        "fn expf_pow2(e:i32)->f64 {{ return f64(bitcast<f32>(u32(127+e)<<23u)); }}
fn expf_rn(x:f32)->f32 {{
    let bits=bitcast<u32>(x);
    if ((bits>>20u)&0x7ffu)>=0x42au {{
        if bits==0xff800000u {{ return 0.0; }}
        if ((bits>>20u)&0x7ffu)>=0x7f8u {{ return x+x; }}
        if x>bitcast<f32>(0x42b17217u) {{ return bitcast<f32>(0x7f800000u); }}
        if x<bitcast<f32>(0xc2cff1b4u) {{ return 0.0; }}
        if x<bitcast<f32>(0xc2ce8ecfu) {{ return bitcast<f32>(1u); }}
    }}
    let xd=f64(x);
    let kd=fma({inv},xd,{shift})-{shift};
    let r=fma({inv},xd,-kd);
    let ki=i32(kd);
    let e=ki>>5u;
    let s=EXPF_TAB[ki&31]*expf_pow2(e/2)*expf_pow2(e-e/2);
    let z=fma(r,{c0},{c1});
    let r2=r*r;
    let y=fma(z,r2,fma(r,{c2},1.0lf));
    return f32(y*s);
}}
",
        inv = lit(INV_LN2_N),
        shift = lit(SHIFT),
        c0 = lit(C0),
        c1 = lit(C1),
        c2 = lit(C2),
    );
    s
}
