//! Compact storage of node results (`image::Compact`): what is stored compactly must expand back
//! to the identical bits, and what cannot must be refused (the runtime then keeps the image).
use open_sbsar::image::{Image, Packed, Uniform};

fn bits(img: &Image) -> Vec<[u32; 4]> {
    img.px.iter().map(|p| p.map(f32::to_bits)).collect()
}

/// Values as the node's storage would leave them (Image::quantize), from a spread of inputs
/// including out-of-range ones, signed zeros and exact ties.
fn stored(format: u32, color: bool) -> Image {
    let (w, h) = (37, 23);
    let mut img = Image::new(w, h, color, [0.0; 4]);
    let mut s = 0x1234_5678u32;
    for (k, p) in img.px.iter_mut().enumerate() {
        for c in p.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *c = match k % 7 {
                0 => -0.0,
                1 => (s >> 8) as f32 / (1u32 << 24) as f32 * 3.0 - 1.0,
                2 => (s % 65536) as f32 / 65535.0,
                3 => 1e-6 * (s % 100) as f32,
                _ => (s >> 8) as f32 / (1u32 << 24) as f32,
            };
        }
    }
    img.quantize(format);
    img
}

#[test]
fn packed_round_trips_every_format() {
    for format in 0..4 {
        for color in [false, true] {
            let img = stored(format, color);
            let Some(p) = Packed::pack(&img, format) else {
                assert!(color && format == 3, "format {format} color {color}: not packed");
                continue;
            };
            assert!(p.bytes() < img.px.len() * 16, "format {format} color {color}: no saving");
            let back = p.expand();
            assert_eq!((back.w, back.h, back.color), (img.w, img.h, img.color));
            assert_eq!(bits(&back), bits(&img), "format {format} color {color}");
        }
    }
}

#[test]
fn packed_refuses_what_it_cannot_hold() {
    let mut img = stored(0, true);
    img.px[5][2] = 0.5; // not a multiple of 1/255
    assert!(Packed::pack(&img, 0).is_none());
    let mut img = stored(1, false);
    img.px[3][3] = 0.5; // gray alpha other than 1
    assert!(Packed::pack(&img, 1).is_none());
    let mut img = stored(1, false);
    img.px[4][1] = 0.25; // gray channels that differ
    assert!(Packed::pack(&img, 1).is_none());
    let mut img = stored(2, true);
    img.px[1][0] = 1.0 + 1.0 / 4096.0; // more mantissa than a half has
    assert!(Packed::pack(&img, 2).is_none());
    let mut img = stored(2, true);
    img.px[2][1] = f32::from_bits(0x7fc0_1234); // a NaN payload a half cannot keep
    assert!(Packed::pack(&img, 2).is_none());
    let mut img = stored(0, false);
    img.px[0] = [f32::NAN, f32::NAN, f32::NAN, 1.0];
    assert!(Packed::pack(&img, 0).is_none());
}

#[test]
fn half_specials_round_trip() {
    let vals = [0.0, -0.0, 65504.0, -65504.0, f32::INFINITY, f32::NEG_INFINITY, 2f32.powi(-24), -(2f32.powi(-24)), 2f32.powi(-14), 1023.0 * 2f32.powi(-24)];
    let mut img = Image::new(vals.len(), 1, true, [0.0; 4]);
    for (p, &v) in img.px.iter_mut().zip(&vals) {
        *p = [v, -v, v, 1.0];
    }
    let p = Packed::pack(&img, 2).expect("exact halves");
    assert_eq!(bits(&p.expand()), bits(&img));
}

#[test]
fn uniform_detection_is_bitwise() {
    let img = Image::new(8, 4, false, [0.25, 0.25, 0.25, 1.0]);
    let u = img.as_uniform().expect("uniform");
    assert_eq!(bits(&u.expand()), bits(&img));
    let mut img = Image::new(8, 4, true, [0.0; 4]);
    img.px[31][1] = -0.0; // same value, other bits: not uniform
    assert!(img.as_uniform().is_none());
    let a = Uniform { w: 4, h: 4, color: true, px: [0.0; 4] };
    let b = Uniform { px: [-0.0, 0.0, 0.0, 0.0], ..a };
    assert!(!a.same(&b));
}
