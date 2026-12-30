use dolby_vision::rpu::dovi_rpu::DoviRpu;
use dolby_vision::rpu::generate::GenerateConfig;
use dolby_vision::rpu::rpu_data_mapping::{DoviMMRCurve, DoviMappingMethod, DoviNlqMethod};
use dolby_vision::rpu::rpu_data_nlq::{DoviELType, RpuDataNlq};

use super::*;

/// Profile 8.1: identity curves, 10-bit base, 12-bit output, 2^23 denominator.
pub(crate) fn identity() -> DoviRpu {
    DoviRpu::profile81_config(&GenerateConfig::default()).expect("config")
}

/// Profile 7 FEL with identity curves. The residual has slope 1/256 and dead
/// zone 1/1024 around 512, limited to 1/4.
pub(crate) fn fel() -> DoviRpu {
    let mut rpu = identity();
    rpu.dovi_profile = 7;
    rpu.el_type = Some(DoviELType::FEL);
    rpu.header.el_spatial_resampling_filter_flag = true;
    rpu.header.disable_residual_flag = false;
    let mapping = rpu.rpu_data_mapping.as_mut().expect("mapping");
    mapping.nlq_method_idc = Some(DoviNlqMethod::LinearDeadzone);
    mapping.nlq_num_pivots_minus2 = Some(0);
    mapping.nlq_pred_pivot_value = Some([0, 1023]);
    mapping.nlq = Some(RpuDataNlq {
        nlq_offset: [512; 3],
        vdr_in_max_int: [0; 3],
        vdr_in_max: [1 << 21; 3],
        linear_deadzone_slope_int: [0; 3],
        linear_deadzone_slope: [1 << 15; 3],
        linear_deadzone_threshold_int: [0; 3],
        linear_deadzone_threshold: [1 << 13; 3],
    });
    rpu
}

pub(crate) fn nal(rpu: &DoviRpu) -> Vec<u8> {
    rpu.write_hevc_unspec62_nalu().expect("write")
}

fn composer(rpu: &DoviRpu) -> Composer {
    Composer::new(&nal(rpu)).expect("composer")
}

fn size(w: u32, h: u32) -> PictureSize {
    PictureSize { w, h }
}

/// A frame from its three planes.
fn frame(y: &[u16], u: &[u16], v: &[u16]) -> Vec<u8> {
    [y, u, v]
        .concat()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn flat(s: PictureSize, [y, u, v]: [u16; 3]) -> Vec<u8> {
    let n = (s.w * s.h) as usize;
    frame(&vec![y; n], &vec![u; n / 4], &vec![v; n / 4])
}

fn values(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect()
}

fn run(c: &Composer, s: PictureSize, base: &[u8], el: Option<(PictureSize, &[u8])>) -> Vec<u16> {
    let mut out = vec![0; base.len()];
    c.compose(s, base, el, &mut out, 1).expect("compose");
    values(&out)
}

/// The luma that `fel()` gives for a base value and a flat equal-size EL.
fn luma_with(c: &Composer, bl: u16, el: u16) -> u16 {
    let s = size(2, 2);
    let base = flat(s, [bl, 512, 512]);
    run(c, s, &base, Some((s, &flat(s, [el, 512, 512]))))[0]
}

#[test]
fn identity_curves_widen_every_value() {
    let c = composer(&identity());
    assert!(!c.has_residual());
    let s = size(1024, 4);
    let y: Vec<u16> = (0..4096).map(|i| i % 1024).collect();
    let chroma: Vec<u16> = (0..1024).collect();
    let base = frame(&y, &chroma, &chroma);
    let want: Vec<u16> = [&y, &chroma, &chroma]
        .into_iter()
        .flat_map(|p| p.iter().map(|v| v << 2))
        .collect();
    assert_eq!(run(&c, s, &base, None), want);
    // Values above 10 bits count as 1023.
    let wild = flat(size(2, 2), [u16::MAX, 2000, 1024]);
    assert_eq!(run(&c, size(2, 2), &wild, None), [4092; 6]);
}

#[test]
fn polynomial_segments() {
    let mut rpu = identity();
    let curve = &mut rpu.rpu_data_mapping.as_mut().expect("mapping").curves[0];
    // Segment 0 (64..512): x^2. Segment 1 (512..1023): 2x - 1.
    curve.num_pivots_minus2 = 1;
    curve.pivots = vec![64, 448, 511];
    let p = curve.polynomial.as_mut().expect("polynomial");
    p.poly_order_minus1 = vec![1, 0];
    p.linear_interp_flag = vec![false, false];
    p.poly_coef_int = vec![
        [0, 0, 1].into_iter().collect(),
        [-1, 2].into_iter().collect(),
    ];
    p.poly_coef = vec![
        [0, 0, 0].into_iter().collect(),
        [0, 0].into_iter().collect(),
    ];
    let c = composer(&rpu);
    let s = size(6, 2);
    let y = [0, 64, 400, 512, 768, 1023, 0, 64, 400, 512, 768, 1023];
    let base = frame(&y, &[512; 3], &[512; 3]);
    // Segment 0 is x^2 / 16 in 16 bits, then rounded to 12: below the first
    // pivot x is 64, giving 16; 400 gives 10000 -> 625. At x = 512, 2x - 1 is
    // zero (in units of 1024), at 768 one half, at 1023 it is 511/512.
    assert_eq!(run(&c, s, &base, None)[..6], [16, 16, 625, 0, 2048, 4088]);
}

/// An MMR curve whose coefficient `i` is `(i + 1) / 64`, constant 1/4.
fn mmr(order: usize) -> DoviMMRCurve {
    let ints = || (0..order).map(|_| [0; 7].into_iter().collect()).collect();
    DoviMMRCurve {
        mmr_order_minus1: vec![order as u8 - 1],
        mmr_constant_int: vec![0],
        mmr_constant: vec![1 << 21],
        mmr_coef_int: vec![ints()],
        mmr_coef: vec![
            (0..order)
                .map(|o| (0..7).map(|i| (o * 7 + i + 1) as u64 * (1 << 17)).collect())
                .collect(),
        ],
    }
}

fn with_chroma_mmr(mut rpu: DoviRpu, curve: &DoviMMRCurve) -> DoviRpu {
    let mapping = rpu.rpu_data_mapping.as_mut().expect("mapping");
    for c in &mut mapping.curves[1..] {
        c.mapping_idc = DoviMappingMethod::MMR;
        c.polynomial = None;
        c.mmr = Some(curve.clone());
    }
    rpu
}

#[test]
fn mmr_of_each_order() {
    // Y, U, V = 0.75, 0.5, 0.25 of full scale, so every term is exact. In
    // 12 bits the constant is 1024; the first order adds 406, the first two
    // add 1025, all three sum to 25.738.../64 of full scale.
    for (order, want) in [(1, 1430), (2, 2049), (3, 2671)] {
        let c = composer(&with_chroma_mmr(identity(), &mmr(order)));
        let s = size(4, 4);
        let out = run(&c, s, &flat(s, [768, 512, 256]), None);
        assert_eq!(out[..16], [3072; 16]);
        assert_eq!(out[16..], [want; 8], "order {order}");
    }
}

#[test]
fn mmr_luma_comes_from_the_neighbours() {
    let mut curve = mmr(1);
    curve.mmr_constant = vec![0];
    // Only the luma term, with coefficient 1.
    curve.mmr_coef[0][0] = [0; 7].into_iter().collect();
    curve.mmr_coef_int[0][0] = [1, 0, 0, 0, 0, 0, 0].into_iter().collect();
    let c = composer(&with_chroma_mmr(identity(), &curve));
    let y = [100, 200, 300, 400, 500, 600, 700, 800];
    let out = run(&c, size(4, 2), &frame(&y, &[0; 2], &[0; 2]), None);
    // (left + 2 * this + right) / 4 per row, rows averaged: 325 and 500; the
    // left edge repeats its sample.
    assert_eq!(out[8..], [1300, 2000, 1300, 2000]);
}

#[test]
fn residual_table() {
    let c = composer(&fel());
    assert!(c.has_residual());
    // 500 maps to 32000 in 16 bits. Around the offset the residual is 0, then
    // +-192 and 256 more per step, limited to +-16384.
    for (el, want) in [
        (512, 2000),
        (513, 2012),
        (514, 2028),
        (511, 1988),
        (1023, 3024),
        (0, 976),
    ] {
        assert_eq!(luma_with(&c, 500, el), want, "EL {el}");
    }
    assert_eq!(luma_with(&c, 1023, 1023), 4095);
    assert_eq!(luma_with(&c, 0, 0), 0);
    // Without an EL the residual is zero, whatever the table says at 0.
    let s = size(2, 2);
    assert_eq!(run(&c, s, &flat(s, [500, 512, 512]), None)[0], 2000);
}

#[test]
fn residual_is_off_without_fel() {
    let mut mel = fel();
    let mapping = mel.rpu_data_mapping.as_mut().expect("mapping");
    mapping.nlq = Some(RpuDataNlq::mel_default());
    assert!(!composer(&mel).has_residual());
    assert!(!composer(&identity()).has_residual());
}

#[test]
fn flat_el_of_half_size() {
    let c = composer(&fel());
    let (s, half) = (size(16, 8), size(8, 4));
    let base = flat(s, [500, 500, 500]);
    let out = run(&c, s, &base, Some((half, &flat(half, [514, 511, 513]))));
    assert!(out[..128].iter().all(|&v| v == 2028));
    assert!(out[128..160].iter().all(|&v| v == 1988));
    assert!(out[160..].iter().all(|&v| v == 2012));
}

#[test]
fn half_size_el_edges() {
    let c = composer(&fel());
    let (s, half) = (size(8, 8), size(4, 4));
    let base = flat(s, [500, 500, 500]);
    // The first column (or row) of the EL is 528, the rest 512. The two first
    // outputs are then 529 and 525, with the edge sample repeated.
    let step = |first: bool| if first { 528 } else { 512 };
    for transposed in [false, true] {
        let y: Vec<u16> = (0..16)
            .map(|i| step(if transposed { i < 4 } else { i % 4 == 0 }))
            .collect();
        let out = run(&c, s, &base, Some((half, &frame(&y, &[512; 4], &[512; 4]))));
        let at = |n: usize| out[if transposed { n * 8 } else { n }];
        assert_eq!([at(0), at(1)], [2268, 2204]);
    }
}

#[test]
fn upsampled_el_may_exceed_ten_bits() {
    let mut rpu = fel();
    let nlq = rpu
        .rpu_data_mapping
        .as_mut()
        .and_then(|m| m.nlq.as_mut())
        .expect("nlq");
    nlq.vdr_in_max_int = [100; 3];
    nlq.linear_deadzone_slope = [1 << 11; 3];
    nlq.linear_deadzone_threshold = [0; 3];
    let c = composer(&rpu);
    let (s, half) = (size(8, 4), size(4, 2));
    let y = [0, 1023, 1023, 0, 0, 1023, 1023, 0];
    let el = frame(&y, &[512; 2], &[512; 2]);
    // Between the two 1023 the filter overshoots to 1119.
    let out = run(&c, s, &flat(s, [0, 500, 500]), Some((half, &el)));
    assert_eq!(out[3], 607);
}

#[test]
fn el_of_equal_size_is_not_filtered() {
    let c = composer(&fel());
    let s = size(4, 2);
    let base = flat(s, [500, 500, 500]);
    let el = frame(
        &[512, 513, 514, 511, 512, 512, 513, 513],
        &[513, 512],
        &[511, 514],
    );
    assert_eq!(
        run(&c, s, &base, Some((s, &el))),
        [
            2000, 2012, 2028, 1988, 2000, 2000, 2012, 2012, 2012, 2000, 1988, 2028
        ]
    );
}

#[test]
fn threads_do_not_change_the_result() {
    let c = composer(&with_chroma_mmr(fel(), &mmr(3)));
    // 18 chroma rows do not divide by 7.
    let (s, half) = (size(64, 36), size(32, 18));
    let mut seed = 1u32;
    let mut noise = |len: usize| -> Vec<u8> {
        (0..len / 2)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 16) as u16 & 1023).to_le_bytes()
            })
            .collect()
    };
    let base = noise(64 * 36 * 3);
    let el = &noise(32 * 18 * 3)[..];
    let mut one = vec![0; base.len()];
    let mut seven = one.clone();
    c.compose(s, &base, Some((half, el)), &mut one, 1)
        .expect("one");
    c.compose(s, &base, Some((half, el)), &mut seven, 7)
        .expect("seven");
    assert_eq!(one, seven);
    c.compose(s, &base, Some((half, el)), &mut seven, 100)
        .expect("many");
    assert_eq!(one, seven);
}

#[test]
fn compose_checks_sizes() {
    let c = composer(&fel());
    let s = size(4, 4);
    let base = flat(s, [0; 3]);
    let mut out = base.clone();
    let mut check =
        |s, base: &[u8], el: Option<(PictureSize, &[u8])>| c.compose(s, base, el, &mut out, 2);
    for bad in [size(3, 4), size(4, 0), size(8, 4)] {
        assert!(matches!(
            check(bad, &base, None),
            Err(Error::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        check(s, &base[2..], None),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        check(s, &base, Some((size(2, 4), &base))),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        check(s, &base, Some((size(2, 2), &base))),
        Err(Error::InvalidArgument(_))
    ));
}

fn rejected(change: impl FnOnce(&mut DoviRpu)) {
    let mut rpu = with_chroma_mmr(fel(), &mmr(2));
    Composer::from_rpu(&rpu).expect("valid before the change");
    change(&mut rpu);
    assert!(matches!(
        Composer::from_rpu(&rpu),
        Err(Error::Unsupported(_))
    ));
}

fn mapping(rpu: &mut DoviRpu) -> &mut dolby_vision::rpu::rpu_data_mapping::RpuDataMapping {
    rpu.rpu_data_mapping.as_mut().expect("mapping")
}

fn nlq(rpu: &mut DoviRpu) -> &mut RpuDataNlq {
    mapping(rpu).nlq.as_mut().expect("nlq")
}

#[test]
fn every_limit() {
    rejected(|r| r.rpu_data_mapping = None);
    rejected(|r| r.header.coefficient_data_type = 1);
    rejected(|r| r.header.coefficient_log2_denom = 14);
    rejected(|r| r.header.coefficient_log2_denom = 24);
    rejected(|r| r.header.bl_bit_depth_minus8 = 3);
    rejected(|r| r.header.vdr_bit_depth_minus8 = 5);
    rejected(|r| r.header.el_bit_depth_minus8 = 3);
    rejected(|r| mapping(r).curves[0].num_pivots_minus2 = 8);
    rejected(|r| mapping(r).curves[0].num_pivots_minus2 = u64::MAX);
    rejected(|r| mapping(r).curves[0].pivots = vec![0]);
    rejected(|r| mapping(r).curves[0].pivots = vec![u16::MAX, 1]);
    rejected(|r| mapping(r).curves[0].polynomial = None);
    rejected(|r| mapping(r).curves[0].mapping_idc = DoviMappingMethod::MMR);
    rejected(|r| mapping(r).curves[0].mapping_idc = DoviMappingMethod::Invalid);
    rejected(|r| mapping(r).curves[1].mmr = None);
    rejected(|r| {
        let p = mapping(r).curves[0].polynomial.as_mut().expect("p");
        p.poly_coef_int[0][1] = 512;
    });
    rejected(|r| {
        let p = mapping(r).curves[0].polynomial.as_mut().expect("p");
        p.poly_coef_int[0][0] = -512;
    });
    rejected(|r| {
        let p = mapping(r).curves[0].polynomial.as_mut().expect("p");
        p.poly_coef.clear();
    });
    rejected(|r| {
        let p = mapping(r).curves[0].polynomial.as_mut().expect("p");
        p.poly_order_minus1[0] = 7;
    });
    rejected(|r| {
        let m = mapping(r).curves[2].mmr.as_mut().expect("m");
        m.mmr_constant_int[0] = i64::MIN;
    });
    rejected(|r| {
        let m = mapping(r).curves[2].mmr.as_mut().expect("m");
        m.mmr_coef_int[0][1][6] = 512;
    });
    rejected(|r| {
        let m = mapping(r).curves[2].mmr.as_mut().expect("m");
        m.mmr_coef[0].pop();
    });
    rejected(|r| {
        let m = mapping(r).curves[2].mmr.as_mut().expect("m");
        m.mmr_order_minus1[0] = 3;
    });
    rejected(|r| mapping(r).nlq_method_idc = None);
    rejected(|r| mapping(r).nlq_num_pivots_minus2 = Some(1));
    rejected(|r| mapping(r).nlq = None);
    rejected(|r| nlq(r).vdr_in_max_int[2] = 512);
    rejected(|r| nlq(r).linear_deadzone_slope_int[0] = u64::MAX);
    rejected(|r| nlq(r).linear_deadzone_threshold_int[1] = 512);
}

#[test]
fn the_largest_accepted_values_do_not_overflow() {
    const FRACTION: u64 = (1 << 23) - 1;
    for sign in [1, -1] {
        let int = 511 * sign;
        let mut curve = mmr(3);
        curve.mmr_constant_int = vec![int];
        curve.mmr_constant = vec![FRACTION];
        for o in 0..3 {
            curve.mmr_coef_int[0][o] = [int; 7].into_iter().collect();
            curve.mmr_coef[0][o] = [FRACTION; 7].into_iter().collect();
        }
        let mut rpu = with_chroma_mmr(fel(), &curve);
        let n = nlq(&mut rpu);
        n.vdr_in_max_int = [511; 3];
        n.linear_deadzone_slope_int = [511; 3];
        n.linear_deadzone_threshold_int = [511; 3];
        let luma = &mut mapping(&mut rpu).curves[0];
        // The parser reads each pivot in 10 bits; they add up.
        luma.num_pivots_minus2 = 7;
        luma.pivots = vec![1023; 9];
        let p = luma.polynomial.as_mut().expect("polynomial");
        p.poly_order_minus1 = vec![1; 8];
        p.linear_interp_flag = vec![false; 8];
        p.poly_coef_int = vec![[int; 3].into_iter().collect(); 8];
        p.poly_coef = vec![[FRACTION; 3].into_iter().collect(); 8];
        let c = composer(&rpu);
        let s = size(4, 2);
        for (bl, el) in [(1023, 1023), (1023, 0), (0, 1023), (0, 0)] {
            let el = flat(s, [el; 3]);
            let out = run(&c, s, &flat(s, [bl; 3]), Some((s, &el)));
            assert!(out.iter().all(|&v| v <= 4095));
        }
    }
}

#[test]
fn damaged_nals() {
    let good = nal(&with_chroma_mmr(fel(), &mmr(3)));
    Composer::new(&good).expect("good");
    // Only trailing zeros may be cut without harm.
    for len in 0..good.len() - 1 {
        assert!(Composer::new(&good[..len]).is_err(), "length {len}");
    }
    for at in 2..good.len() {
        for bit in [0x01, 0x80, 0xFF] {
            let mut bad = good.clone();
            bad[at] ^= bit;
            let _ = Composer::new(&bad);
        }
    }
}
