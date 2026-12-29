//! Maps source RPUs onto output frames, converting and adjusting them.

use dolby_vision::rpu::ConversionMode;
use dolby_vision::rpu::dovi_rpu::DoviRpu;
use dolby_vision::rpu::extension_metadata::blocks::ExtMetadataBlock;

use crate::{Error, Result, SourceRpus};

/// Largest value of a 13-bit L5 offset.
const MAX_OFFSET: u64 = 8191;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conversion {
    /// Keep the source's profile.
    Keep,
    /// Convert to profile 8.1.
    To81,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub src_w: u32,
    pub src_h: u32,
    pub crop: Option<Crop>,
    pub out_w: u32,
    pub out_h: u32,
}

/// The region of the source that is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crop {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Geometry {
    fn kept(&self) -> Result<Crop> {
        let c = self.crop.unwrap_or(Crop {
            x: 0,
            y: 0,
            w: self.src_w,
            h: self.src_h,
        });
        let inside = |at: u32, len: u32, max: u32| {
            len > 0 && at.checked_add(len).is_some_and(|end| end <= max)
        };
        if inside(c.x, c.w, self.src_w)
            && inside(c.y, c.h, self.src_h)
            && self.out_w > 0
            && self.out_h > 0
        {
            Ok(c)
        } else {
            Err(Error::InvalidArgument(format!(
                "bad output geometry {self:?}"
            )))
        }
    }

    /// L5 offsets (left, right, top, bottom) of the source, in output pixels.
    fn offsets(&self, kept: Crop, (l, r, t, b): (u16, u16, u16, u16)) -> (u16, u16, u16, u16) {
        // `cut` source pixels of the bar are removed by the crop; round to nearest.
        let scale = |offset: u16, cut: u32, out: u32, dim: u32| {
            let v = u64::from(u32::from(offset).saturating_sub(cut));
            let (out, dim) = (u64::from(out), u64::from(dim));
            (2 * v * out + dim) / (2 * dim)
        };
        // The two bars of an axis must leave at least one pixel.
        let clamp = |a: u64, b: u64, out: u32| {
            let room = u64::from(out - 1);
            let a = a.min(room).min(MAX_OFFSET);
            (a as u16, b.min(room - a).min(MAX_OFFSET) as u16)
        };
        let right_cut = self.src_w - kept.x - kept.w;
        let bottom_cut = self.src_h - kept.y - kept.h;
        let (l, r) = clamp(
            scale(l, kept.x, self.out_w, kept.w),
            scale(r, right_cut, self.out_w, kept.w),
            self.out_w,
        );
        let (t, b) = clamp(
            scale(t, kept.y, self.out_h, kept.h),
            scale(b, bottom_cut, self.out_h, kept.h),
            self.out_h,
        );
        (l, r, t, b)
    }
}

/// The NAL for one output frame; the source bytes if nothing has to change.
/// `dolby_vision` reports `anyhow` errors; only their message is kept.
fn prepare(
    nal: &[u8],
    conv: Conversion,
    geom: &Geometry,
    kept: Crop,
) -> std::result::Result<Vec<u8>, String> {
    let mut rpu = DoviRpu::parse_unspec62_nalu(nal).map_err(|e| format!("{e:#}"))?;
    let mut changed = false;
    if conv == Conversion::To81 {
        rpu.convert_with_mode(ConversionMode::To81)
            .map_err(|e| format!("{e:#}"))?;
        changed = true;
    }
    let l5 = rpu
        .vdr_dm_data
        .as_ref()
        .and_then(|dm| match dm.get_block(5) {
            Some(ExtMetadataBlock::Level5(b)) => Some(b.get_offsets()),
            _ => None,
        });
    if let Some(old) = l5 {
        let new = geom.offsets(kept, old);
        if new != old {
            rpu.set_active_area_offsets(new.0, new.1, new.2, new.3)
                .map_err(|e| format!("{e:#}"))?;
            changed = true;
        }
    }
    if changed {
        rpu.write_hevc_unspec62_nalu().map_err(|e| format!("{e:#}"))
    } else {
        Ok(nal.to_vec())
    }
}

/// Whether any RPU declares black bars (L5 active-area offsets).
pub fn has_active_area(src: &SourceRpus) -> bool {
    src.frames
        .iter()
        .filter_map(|f| f.rpu.as_deref())
        .any(|nal| {
            DoviRpu::parse_unspec62_nalu(nal).is_ok_and(|rpu| {
                rpu.vdr_dm_data.as_ref().is_some_and(|dm| {
                    matches!(dm.get_block(5), Some(ExtMetadataBlock::Level5(b))
                        if b.get_offsets() != (0, 0, 0, 0))
                })
            })
        })
}

/// RPUs for output frames `0..count`, where output frame `j` shows source frame
/// `k0 + j`. A frame without an RPU reuses the nearest earlier one, or the
/// first later one at the very start.
pub fn prepare_rpus(
    src: &SourceRpus,
    k0: usize,
    count: usize,
    conv: Conversion,
    geom: &Geometry,
) -> Result<Vec<Vec<u8>>> {
    let kept = geom.kept()?;
    let range = k0
        .checked_add(count)
        .filter(|&end| end <= src.frames.len())
        .map(|end| k0..end)
        .ok_or(Error::ShortSource {
            needed: k0.saturating_add(count),
            available: src.frames.len(),
        })?;
    let rpu = |f: &crate::SourceFrame| f.rpu.clone();
    let mut last = src.frames[..k0]
        .iter()
        .rev()
        .find_map(rpu)
        .or_else(|| src.frames[k0..].iter().find_map(rpu))
        .ok_or(Error::NoRpu)?;
    src.frames[range]
        .iter()
        .enumerate()
        .map(|(j, f)| {
            if let Some(own) = &f.rpu {
                last.clone_from(own);
            }
            prepare(&last, conv, geom, kept).map_err(|message| Error::Rpu { frame: j, message })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom(crop: Option<Crop>, out_w: u32, out_h: u32) -> Geometry {
        Geometry {
            src_w: 1920,
            src_h: 1080,
            crop,
            out_w,
            out_h,
        }
    }

    fn map(g: Geometry, o: (u16, u16, u16, u16)) -> (u16, u16, u16, u16) {
        g.offsets(g.kept().expect("geometry"), o)
    }

    #[test]
    fn active_area() {
        let bars = (0, 0, 140, 140);
        assert_eq!(map(geom(None, 1920, 1080), bars), bars);
        assert_eq!(map(geom(None, 3840, 2160), bars), (0, 0, 280, 280));
        let crop = Crop {
            x: 0,
            y: 140,
            w: 1920,
            h: 800,
        };
        assert_eq!(map(geom(Some(crop), 3840, 1600), bars), (0, 0, 0, 0));
        // Partly cropped bars, asymmetric, rounded to nearest.
        let crop = Crop {
            x: 10,
            y: 100,
            w: 1900,
            h: 900,
        };
        assert_eq!(
            map(geom(Some(crop), 1900, 900), (25, 5, 140, 90)),
            (15, 0, 40, 10)
        );
        assert_eq!(map(geom(None, 2880, 1620), (1, 3, 1, 3)), (2, 5, 2, 5));
        // Never covers the whole picture.
        assert_eq!(
            map(geom(None, 192, 108), (1900, 1900, 0, 1080)),
            (190, 1, 0, 107)
        );
    }

    #[test]
    fn rejects_bad_input() {
        let outside = Crop {
            x: 1,
            y: 0,
            w: 1920,
            h: 1080,
        };
        assert!(geom(Some(outside), 1920, 1080).kept().is_err());
        assert!(geom(None, 0, 1080).kept().is_err());
        let src = SourceRpus {
            frames: vec![crate::SourceFrame {
                pts_ns: 0,
                rpu: None,
            }],
        };
        let g = geom(None, 1920, 1080);
        assert!(matches!(
            prepare_rpus(&src, 0, 1, Conversion::Keep, &g),
            Err(Error::NoRpu)
        ));
        assert!(matches!(
            prepare_rpus(&src, 1, 1, Conversion::Keep, &g),
            Err(Error::ShortSource {
                needed: 2,
                available: 1
            })
        ));
    }
}
