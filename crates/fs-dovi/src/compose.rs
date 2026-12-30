//! Builds the 12-bit picture of a profile 7 FEL stream from its layers:
//! `reshape(BL) + dequantize(upsample(EL))`, with the curves of the RPU.
//!
//! Ported from felbaker (<https://github.com/bbeny123/felbaker>), © 2026 Chire,
//! GPL-3.0-or-later, itself derived from DoViBaker by erazortt
//! (<https://github.com/erazortt/DoViBaker>, GPL-3.0). The integer arithmetic
//! matches felbaker bit for bit, so it must not be "simplified".

use dolby_vision::rpu::dovi_rpu::DoviRpu;
use dolby_vision::rpu::rpu_data_mapping::{DoviMappingMethod, DoviNlqMethod, DoviReshapingCurve};
use dolby_vision::rpu::rpu_data_nlq::{DoviELType, RpuDataNlq};

use crate::{Error, Result};

/// Entries of a table indexed by a 10-bit input sample.
const SAMPLES: usize = 1024;
/// Entries of a residual table: upsampling can overshoot to 12 bits.
const RESIDUALS: usize = 4096;
const MAX_10_BIT: u16 = 1023;
const MAX_12_BIT: i32 = 4095;
/// The largest integer part of a coefficient; keeps the fixed point inside i64.
const MAX_INTEGER: i64 = 511;
const MMR_TERMS: usize = 21;

/// Width and height in luma samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureSize {
    pub w: u32,
    pub h: u32,
}

impl PictureSize {
    /// Bytes of a planar 4:2:0 frame with 16-bit samples; `None` unless both
    /// sides are even, not zero and the frame is addressable.
    pub(crate) fn frame_len(self) -> Option<usize> {
        let (w, h) = (self.w as usize, self.h as usize);
        if w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 {
            return None;
        }
        w.checked_mul(h)?.checked_mul(3)
    }

    /// Whether this can be the enhancement layer of a `base` picture.
    pub(crate) fn fits(self, base: Self) -> bool {
        self == base
            || (u64::from(self.w) * 2 == u64::from(base.w)
                && u64::from(self.h) * 2 == u64::from(base.h))
    }
}

/// One MMR segment: the constant and seven coefficients per order.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MmrSegment {
    constant: i64,
    coeffs: [i64; MMR_TERMS],
}

/// The reshaping of one plane, up to (not including) the residual.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Map {
    /// Mapped value per input sample.
    Polynomial(Vec<u16>),
    Mmr {
        /// Segment per input sample of this plane.
        segment: Vec<u8>,
        segments: Vec<MmrSegment>,
        /// Highest order of any segment.
        order: usize,
    },
}

/// Scaling and clamping of a mapped value to the 12-bit output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Reconstruction {
    offset: i32,
    shift: u32,
    limit: i32,
    out_shift: u32,
}

impl Reconstruction {
    #[inline]
    fn apply(self, value: i32) -> u16 {
        (((value + self.offset) >> self.shift).clamp(0, self.limit) << self.out_shift) as u16
    }
}

/// What all MMR curves share: the clamped input range of every plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MmrInput {
    bl_shift: u32,
    mmr_shift: u32,
    map_shift: u32,
    range: [(u16, u16); 3],
}

impl MmrInput {
    /// The terms of all orders up to `order` for one Y, U, V triple.
    #[inline]
    fn terms(&self, samples: [u16; 3], order: usize) -> [i64; MMR_TERMS] {
        let [x, y, z] = std::array::from_fn(|i| {
            let (min, max) = self.range[i];
            i64::from((samples[i] >> self.bl_shift).clamp(min, max)) << self.mmr_shift
        });
        let mul = |a: i64, b: i64| (a * b) >> 20;
        let mut t = [0; MMR_TERMS];
        let (xy, xz, yz) = (mul(x, y), mul(x, z), mul(y, z));
        let first = [x, y, z, xy, xz, yz, mul(xy, z)];
        t[..7].copy_from_slice(&first);
        if order >= 2 {
            let second = first.map(|v| mul(v, v));
            t[7..14].copy_from_slice(&second);
            if order >= 3 {
                for i in 0..7 {
                    t[14 + i] = mul(first[i], second[i]);
                }
            }
        }
        t
    }

    #[inline]
    fn evaluate(&self, segment: &MmrSegment, terms: &[i64; MMR_TERMS], order: usize) -> i32 {
        let n = 7 * order;
        let sum: i64 = segment.coeffs[..n]
            .iter()
            .zip(&terms[..n])
            .map(|(c, t)| c * t)
            .sum();
        ((segment.constant + sum).max(0) >> self.map_shift).min(i64::from(u16::MAX)) as i32
    }
}

/// How one frame's layers combine, from its RPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Composer {
    planes: [Map; 3],
    mmr: MmrInput,
    recon: Reconstruction,
    /// Residual per EL sample and plane; `None` if the RPU adds none.
    residual: Option<[Vec<i16>; 3]>,
    el_bit_depth: u32,
}

fn unsupported(what: impl Into<String>) -> Error {
    Error::Unsupported(format!("Dolby Vision RPU: {}", what.into()))
}

fn ensure(condition: bool, what: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(unsupported(what))
    }
}

/// Parses a type-62 NAL. `dolby_vision` reports `anyhow` errors; only their
/// message is kept.
pub(crate) fn parse_rpu(nal: &[u8]) -> Result<DoviRpu> {
    DoviRpu::parse_unspec62_nalu(nal).map_err(|e| unsupported(format!("{e:#}")))
}

/// Fixed-point value of a coefficient with `denom` fraction bits.
fn fixed(int: i64, frac: u64, denom: u32) -> Result<i64> {
    ensure(
        (-MAX_INTEGER..=MAX_INTEGER).contains(&int) && frac >> denom == 0,
        "coefficient out of range",
    )?;
    Ok((int << denom) + frac as i64)
}

fn unsigned_fixed(int: u64, frac: u64, denom: u32) -> Result<i64> {
    fixed(i64::try_from(int).unwrap_or(i64::MAX), frac, denom)
}

/// The pivots, from their deltas, and the segment of every input sample.
fn pivots(curve: &DoviReshapingCurve) -> Result<(Vec<u16>, Vec<u8>)> {
    let segments = curve.num_pivots_minus2.saturating_add(1);
    ensure(
        (1..=8).contains(&segments) && curve.pivots.len() as u64 == segments + 1,
        "bad pivot count",
    )?;
    let mut sum = 0u16;
    let mut points = Vec::with_capacity(curve.pivots.len());
    for &delta in &curve.pivots {
        sum = sum
            .checked_add(delta)
            .ok_or_else(|| unsupported("pivots out of range"))?;
        points.push(sum);
    }
    let last = segments as usize - 1;
    let mut lut = vec![last as u8; SAMPLES];
    let mut start = 0;
    for p in 0..last {
        let end = usize::from(points[p + 1]).min(SAMPLES);
        if end > start {
            lut[start..end].fill(p as u8);
        }
        start = end;
    }
    Ok((points, lut))
}

/// The mapped value of every input sample under a polynomial curve.
fn polynomial(
    curve: &DoviReshapingCurve,
    points: &[u16],
    segment: &[u8],
    denom: u32,
    bl_depth: u32,
) -> Result<Vec<u16>> {
    let segments = points.len() - 1;
    let p = curve
        .polynomial
        .as_ref()
        .ok_or_else(|| unsupported("missing polynomial data"))?;
    ensure(
        p.poly_order_minus1.len() == segments
            && p.poly_coef_int.len() == segments
            && p.poly_coef.len() == segments,
        "polynomial data does not match the pivots",
    )?;
    let mut coeffs = Vec::with_capacity(segments);
    for s in 0..segments {
        let order = p.poly_order_minus1[s];
        ensure(order <= 1, "polynomial order")?;
        let count = order as usize + 2;
        ensure(
            p.poly_coef_int[s].len() == count && p.poly_coef[s].len() == count,
            "polynomial coefficient count",
        )?;
        let c = (0..count)
            .map(|i| Ok(fixed(p.poly_coef_int[s][i], p.poly_coef[s][i], denom)? << 20))
            .collect::<Result<Vec<i64>>>()?;
        coeffs.push(c);
    }
    let (min, max) = (points[0], points[segments]);
    Ok((0..SAMPLES)
        .map(|sample| {
            let v = (sample as u16) >> (10 - bl_depth.min(10));
            let c = &coeffs[usize::from(segment[usize::from(v)])];
            let x = i64::from(v.clamp(min, max));
            let mut result = c[c.len() - 1];
            for &k in c[..c.len() - 1].iter().rev() {
                result = ((result * x) >> bl_depth) + k;
            }
            (result.max(0) >> (denom + 4)).min(i64::from(u16::MAX)) as u16
        })
        .collect())
}

fn mmr(
    curve: &DoviReshapingCurve,
    segments: usize,
    denom: u32,
) -> Result<(Vec<MmrSegment>, usize)> {
    let m = curve
        .mmr
        .as_ref()
        .ok_or_else(|| unsupported("missing MMR data"))?;
    ensure(
        m.mmr_order_minus1.len() == segments
            && m.mmr_constant_int.len() == segments
            && m.mmr_constant.len() == segments
            && m.mmr_coef_int.len() == segments
            && m.mmr_coef.len() == segments,
        "MMR data does not match the pivots",
    )?;
    let mut highest = 0;
    let mut out = Vec::with_capacity(segments);
    for s in 0..segments {
        let order = usize::from(m.mmr_order_minus1[s]) + 1;
        ensure(
            order <= 3 && m.mmr_coef_int[s].len() == order && m.mmr_coef[s].len() == order,
            "MMR order",
        )?;
        highest = highest.max(order);
        let mut coeffs = [0; MMR_TERMS];
        for o in 0..order {
            let (int, frac) = (&m.mmr_coef_int[s][o], &m.mmr_coef[s][o]);
            ensure(int.len() == 7 && frac.len() == 7, "MMR coefficient count")?;
            for c in 0..7 {
                coeffs[o * 7 + c] = fixed(int[c], frac[c], denom)?;
            }
        }
        out.push(MmrSegment {
            constant: fixed(m.mmr_constant_int[s], m.mmr_constant[s], denom)? << 20,
            coeffs,
        });
    }
    Ok((out, highest))
}

/// The residual of every EL value (linear dead zone quantization).
fn nlq_tables(nlq: &RpuDataNlq, el_depth: u32, denom: u32) -> Result<[Vec<i16>; 3]> {
    let el_shift = 10 - el_depth;
    let coeff_shift = 11 - el_depth;
    let res_shift = denom - 5 - el_depth;
    let mut out: [Vec<i16>; 3] = Default::default();
    for (cmp, table) in out.iter_mut().enumerate() {
        let offset = i64::from(nlq.nlq_offset[cmp]);
        let limit =
            unsigned_fixed(nlq.vdr_in_max_int[cmp], nlq.vdr_in_max[cmp], denom)? << coeff_shift;
        let slope = unsigned_fixed(
            nlq.linear_deadzone_slope_int[cmp],
            nlq.linear_deadzone_slope[cmp],
            denom,
        )?;
        let threshold = unsigned_fixed(
            nlq.linear_deadzone_threshold_int[cmp],
            nlq.linear_deadzone_threshold[cmp],
            denom,
        )? << coeff_shift;
        let step = (2i64 << el_shift) * slope;
        let below = ((1 - (offset << 1)) << el_shift) * slope - threshold;
        let above = (1i64 << el_shift) * slope + threshold;
        *table = (0..RESIDUALS as i64)
            .map(|el| {
                let dq = match el.cmp(&offset) {
                    std::cmp::Ordering::Less => below + el * step,
                    std::cmp::Ordering::Equal => return 0,
                    std::cmp::Ordering::Greater => above + (el - offset - 1) * step,
                };
                (dq.clamp(-limit, limit) >> res_shift) as i16
            })
            .collect();
    }
    Ok(out)
}

impl Composer {
    /// `nal`: the type-62 NAL unit, header included, emulation-prevented (as in
    /// `SourceFrame::rpu`).
    pub fn new(nal: &[u8]) -> Result<Self> {
        Self::from_rpu(&parse_rpu(nal)?)
    }

    pub(crate) fn from_rpu(rpu: &DoviRpu) -> Result<Self> {
        let header = &rpu.header;
        let mapping = rpu
            .rpu_data_mapping
            .as_ref()
            .ok_or_else(|| unsupported("no mapping data"))?;
        ensure(header.coefficient_data_type == 0, "floating-point data")?;
        ensure(
            (15..=23).contains(&header.coefficient_log2_denom),
            "coefficient denominator",
        )?;
        ensure(header.bl_bit_depth_minus8 <= 2, "base layer bit depth")?;
        ensure(header.vdr_bit_depth_minus8 <= 4, "output bit depth")?;
        let denom = header.coefficient_log2_denom as u32;
        let bl_depth = header.bl_bit_depth_minus8 as u32 + 8;
        let vdr_depth = header.vdr_bit_depth_minus8 as u32 + 8;

        let mut range = [(0, 0); 3];
        let mut planes = Vec::with_capacity(3);
        for (cmp, curve) in mapping.curves.iter().enumerate() {
            let (points, segment) = pivots(curve)?;
            range[cmp] = (points[0], points[points.len() - 1]);
            planes.push(match curve.mapping_idc {
                DoviMappingMethod::Polynomial => {
                    Map::Polynomial(polynomial(curve, &points, &segment, denom, bl_depth)?)
                }
                DoviMappingMethod::MMR if cmp != 0 => {
                    let (segments, order) = mmr(curve, points.len() - 1, denom)?;
                    Map::Mmr {
                        segment,
                        segments,
                        order,
                    }
                }
                _ => return Err(unsupported("mapping method")),
            });
        }
        let planes = planes.try_into().map_err(|_| unsupported("plane count"))?;

        // MEL has nothing to add, and only profile 7 has an enhancement layer.
        let fel = rpu.dovi_profile == 7
            && rpu.el_type == Some(DoviELType::FEL)
            && !header.disable_residual_flag;
        let mut el_bit_depth = 10;
        let residual = if fel {
            ensure(
                header.el_bit_depth_minus8 <= 2,
                "enhancement layer bit depth",
            )?;
            el_bit_depth = header.el_bit_depth_minus8 as u32 + 8;
            ensure(
                mapping.nlq_method_idc == Some(DoviNlqMethod::LinearDeadzone)
                    && mapping.nlq_num_pivots_minus2 == Some(0),
                "NLQ method",
            )?;
            let nlq = mapping
                .nlq
                .as_ref()
                .ok_or_else(|| unsupported("missing NLQ data"))?;
            Some(nlq_tables(nlq, el_bit_depth, denom)?)
        } else {
            None
        };

        Ok(Self {
            planes,
            mmr: MmrInput {
                bl_shift: 10 - bl_depth,
                mmr_shift: 20 - bl_depth,
                map_shift: denom + 4,
                range,
            },
            recon: Reconstruction {
                offset: 1 << (15 - vdr_depth),
                shift: 16 - vdr_depth,
                limit: (1 << vdr_depth) - 1,
                out_shift: 12 - vdr_depth,
            },
            residual,
            el_bit_depth,
        })
    }

    /// Whether the RPU adds a residual (profile 7 FEL with the residual enabled).
    pub fn has_residual(&self) -> bool {
        self.residual.is_some()
    }

    /// Frames are planar 4:2:0 (Y, U, V, no padding), 16-bit little-endian
    /// samples: `base` and `el` hold 10-bit values, `out` gets 12-bit values.
    /// `el` has the base's size or half of it per axis; `None` means a zero
    /// residual. Rows are split over `threads` threads; the result never depends
    /// on `threads`.
    pub fn compose(
        &self,
        size: PictureSize,
        base: &[u8],
        el: Option<(PictureSize, &[u8])>,
        out: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        let bad = |what: &str| Error::InvalidArgument(format!("{what} for {size:?}"));
        let len = size.frame_len().ok_or_else(|| bad("odd or empty size"))?;
        if base.len() != len || out.len() != len {
            return Err(bad("wrong frame length"));
        }
        if let Some((el_size, data)) = el {
            if !el_size.fits(size) {
                return Err(Error::Unsupported(format!(
                    "enhancement layer of {el_size:?} on a base of {size:?}"
                )));
            }
            if el_size.frame_len() != Some(data.len()) {
                return Err(bad("wrong enhancement layer length"));
            }
        }

        let (w, h) = (size.w as usize, size.h as usize);
        let base = Planes::new(base, w, h);
        let el = match (&self.residual, el) {
            (Some(tables), Some((s, data))) => {
                Some((tables, Planes::new(data, s.w as usize, s.h as usize)))
            }
            _ => None,
        };

        let rows = h / 2;
        let band = rows.div_ceil(threads.clamp(1, rows));
        let (out_y, out_uv) = out.split_at_mut(w * h * 2);
        let (out_u, out_v) = out_uv.split_at_mut(w * h / 2);
        // Bytes of one chroma row, and of the two luma rows beside it.
        let chroma = w;
        let luma = 4 * w;
        let bands = out_y
            .chunks_mut(band * luma)
            .zip(out_u.chunks_mut(band * chroma))
            .zip(out_v.chunks_mut(band * chroma))
            .enumerate();
        std::thread::scope(|scope| {
            for (i, ((y, u), v)) in bands {
                let (base, el) = (&base, &el);
                scope.spawn(move || self.band(base, el.as_ref(), i * band, [y, u, v]));
            }
        });
        Ok(())
    }

    /// Composes the chroma rows from `first` on, with their luma rows.
    fn band(
        &self,
        base: &Planes<'_>,
        el: Option<&(&[Vec<i16>; 3], Planes<'_>)>,
        first: usize,
        [out_y, out_u, out_v]: [&mut [u8]; 3],
    ) {
        let w = base.w;
        let cw = w / 2;
        let mut luma = [vec![0u16; w], vec![0u16; w]];
        let mut chroma = [vec![0u16; cw], vec![0u16; cw]];
        let mut el_row = vec![0u16; w];
        let mut scratch = vec![0u16; w];
        let mut mmr_y = vec![0u16; cw];

        for (i, ((out_y, out_u), out_v)) in out_y
            .chunks_mut(4 * w)
            .zip(out_u.chunks_mut(w))
            .zip(out_v.chunks_mut(w))
            .enumerate()
        {
            let row = first + i;
            base.read(0, 2 * row, &mut luma[0]);
            base.read(0, 2 * row + 1, &mut luma[1]);
            base.read(1, row, &mut chroma[0]);
            base.read(2, row, &mut chroma[1]);

            // The luma sample beside each chroma sample, for MMR.
            for (x, mmr_y) in mmr_y.iter_mut().enumerate() {
                let at = 2 * x;
                let left = at.saturating_sub(1);
                let average = |r: &[u16]| {
                    (2 + 2 * u32::from(r[at]) + u32::from(r[at + 1]) + u32::from(r[left])) >> 2
                };
                *mmr_y = ((average(&luma[0]) + average(&luma[1]) + 1) >> 1) as u16;
            }

            for (j, out) in out_y.chunks_mut(2 * w).enumerate() {
                let Map::Polynomial(table) = &self.planes[0] else {
                    // `from_rpu` accepts only polynomial luma.
                    return;
                };
                let residual = el.map(|(tables, plane)| {
                    plane.upsample(0, 2 * row + j, &mut scratch, &mut el_row);
                    (&tables[0], &el_row[..])
                });
                self.map_table(table, &luma[j], residual, out);
            }

            for (cmp, out) in [(1, &mut *out_u), (2, &mut *out_v)] {
                let residual = el.map(|(tables, plane)| {
                    plane.upsample(cmp, row, &mut scratch, &mut el_row[..cw]);
                    (&tables[cmp], &el_row[..cw])
                });
                match &self.planes[cmp] {
                    Map::Polynomial(table) => {
                        self.map_table(table, &chroma[cmp - 1], residual, out);
                    }
                    Map::Mmr {
                        segment,
                        segments,
                        order,
                    } => {
                        for (x, out) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                            let samples = [mmr_y[x], chroma[0][x], chroma[1][x]];
                            let terms = self.mmr.terms(samples, *order);
                            let own = chroma[cmp - 1][x] >> self.mmr.bl_shift;
                            let s = &segments[usize::from(segment[usize::from(own)])];
                            let mut value = self.mmr.evaluate(s, &terms, *order);
                            if let Some((table, el)) = residual {
                                value += self.residual_of(table, el[x]);
                            }
                            *out = self.recon.apply(value).to_le_bytes();
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn residual_of(&self, table: &[i16], el: u16) -> i32 {
        i32::from(table[usize::from(el >> (10 - self.el_bit_depth)) & (RESIDUALS - 1)])
    }

    fn map_table(
        &self,
        table: &[u16],
        input: &[u16],
        residual: Option<(&Vec<i16>, &[u16])>,
        out: &mut [u8],
    ) {
        let mapped = |sample: u16| i32::from(table[usize::from(sample & MAX_10_BIT)]);
        match residual {
            Some((nlq, el)) => {
                for ((out, &bl), &el) in out.as_chunks_mut::<2>().0.iter_mut().zip(input).zip(el) {
                    let value = mapped(bl) + self.residual_of(nlq, el);
                    *out = self.recon.apply(value).to_le_bytes();
                }
            }
            None => {
                for (out, &bl) in out.as_chunks_mut::<2>().0.iter_mut().zip(input) {
                    *out = self.recon.apply(mapped(bl)).to_le_bytes();
                }
            }
        }
    }
}

/// The three planes of an input frame.
struct Planes<'a> {
    w: usize,
    h: usize,
    data: [&'a [u8]; 3],
}

impl<'a> Planes<'a> {
    fn new(frame: &'a [u8], w: usize, h: usize) -> Self {
        let (y, uv) = frame.split_at(w * h * 2);
        let (u, v) = uv.split_at(w * h / 2);
        Self {
            w,
            h,
            data: [y, u, v],
        }
    }

    fn dims(&self, cmp: usize) -> (usize, usize) {
        if cmp == 0 {
            (self.w, self.h)
        } else {
            (self.w / 2, self.h / 2)
        }
    }

    fn row(&self, cmp: usize, row: usize) -> &'a [u8] {
        let (w, _) = self.dims(cmp);
        &self.data[cmp][row * w * 2..(row + 1) * w * 2]
    }

    /// One row as values, limited to 10 bits.
    fn read(&self, cmp: usize, row: usize, out: &mut [u16]) {
        for (out, b) in out.iter_mut().zip(self.row(cmp, row).as_chunks::<2>().0) {
            *out = u16::from_le_bytes(*b).min(MAX_10_BIT);
        }
    }

    /// Row `row` of the plane at the size of `out`: as stored if the widths
    /// agree, else doubled per axis with felbaker's Spline16 filters (vertical
    /// first, edges clamped).
    fn upsample(&self, cmp: usize, row: usize, scratch: &mut [u16], out: &mut [u16]) {
        let (w, h) = self.dims(cmp);
        if out.len() == w {
            self.read(cmp, row, out);
            return;
        }
        let (y0, odd) = (row / 2, row % 2 == 1);
        let vertical = &mut scratch[..w];
        let line = |offset: isize| self.row(cmp, y0.saturating_add_signed(offset).min(h - 1));
        let lines = [line(-2), line(-1), line(0), line(1), line(2)];
        for (x, v) in vertical.iter_mut().enumerate() {
            let taps = lines
                .map(|l| i32::from(u16::from_le_bytes([l[2 * x], l[2 * x + 1]]).min(MAX_10_BIT)));
            *v = filter(cmp == 0, odd, taps);
        }
        for (x0, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let at =
                |offset: isize| i32::from(vertical[x0.saturating_add_signed(offset).min(w - 1)]);
            let taps = [at(-2), at(-1), at(0), at(1), at(2)];
            pair[0] = filter(cmp == 0, false, taps);
            pair[1] = filter(cmp == 0, true, taps);
        }
    }
}

/// One output sample from the five inputs centred on its source sample. These
/// assume top-left chroma siting.
#[inline]
fn filter(luma: bool, odd: bool, [a, b, c, d, e]: [i32; 5]) -> u16 {
    let value = match (luma, odd) {
        (true, false) => (-3 * a + 29 * b + 111 * c - 9 * d + 64) >> 7,
        (true, true) => (-9 * b + 111 * c + 29 * d - 3 * e + 64) >> 7,
        (false, false) => c,
        (false, true) => (-307 * b + 2355 * c + 2355 * d - 307 * e + 2048) >> 12,
    };
    value.clamp(0, MAX_12_BIT) as u16
}

#[cfg(test)]
pub(crate) mod tests;
