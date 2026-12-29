//! The DOVI decoder configuration record and Dolby Vision levels.

/// `DOVIDecoderConfigurationRecord` (dvcC / dvvC), without metadata compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoviConfig {
    pub profile: u8,
    pub level: u8,
    pub rpu_present: bool,
    pub el_present: bool,
    pub bl_present: bool,
    pub bl_compat_id: u8,
}

impl DoviConfig {
    /// Version 1.0, `dv_md_compression` 0, reserved bits zero.
    pub fn to_bytes(&self) -> [u8; 24] {
        let flags = (u16::from(self.profile & 0x7f) << 9)
            | (u16::from(self.level & 0x3f) << 3)
            | (u16::from(self.rpu_present) << 2)
            | (u16::from(self.el_present) << 1)
            | u16::from(self.bl_present);
        let mut out = [0u8; 24];
        out[0] = 1;
        out[2..4].copy_from_slice(&flags.to_be_bytes());
        out[4] = (self.bl_compat_id & 0x0f) << 4;
        out
    }

    /// `None` if `b` is shorter than a record or has no version.
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 24 || b[0] == 0 {
            return None;
        }
        let flags = u16::from_be_bytes([b[2], b[3]]);
        Some(Self {
            profile: (flags >> 9) as u8,
            level: ((flags >> 3) & 0x3f) as u8,
            rpu_present: flags & 4 != 0,
            el_present: flags & 2 != 0,
            bl_present: flags & 1 != 0,
            bl_compat_id: b[4] >> 4,
        })
    }

    /// Profile 8 record for an output stream: RPU and BL present, no EL.
    pub fn profile8(bl_compat_id: u8, width: u32, height: u32, fps_num: u32, fps_den: u32) -> Self {
        Self {
            profile: 8,
            level: dv_level(width, height, fps_num, fps_den),
            rpu_present: true,
            el_present: false,
            bl_present: true,
            bl_compat_id,
        }
    }
}

/// (max pixels per second, max width) for levels 1..=13, as in FFmpeg's `dovi_rpuenc.c`.
const LEVELS: [(u64, u32); 13] = [
    (1280 * 720 * 24, 1280),
    (1280 * 720 * 30, 1280),
    (1920 * 1080 * 24, 1920),
    (1920 * 1080 * 30, 2560),
    (1920 * 1080 * 60, 3840),
    (3840 * 2160 * 24, 3840),
    (3840 * 2160 * 30, 3840),
    (3840 * 2160 * 48, 3840),
    (3840 * 2160 * 60, 3840),
    (3840 * 2160 * 120, 3840),
    (3840 * 2160 * 120, 7680),
    (7680 * 4320 * 60, 7680),
    (7680 * 4320 * 120, 7680),
];

/// Smallest level that fits the pixel rate and the longer side; 13 if none does.
/// An unknown frame rate counts as 25 fps.
pub fn dv_level(width: u32, height: u32, fps_num: u32, fps_den: u32) -> u8 {
    let (num, den) = if fps_num == 0 || fps_den == 0 {
        (25, 1)
    } else {
        (fps_num, fps_den)
    };
    let pps = u128::from(width) * u128::from(height) * u128::from(num) / u128::from(den);
    let side = width.max(height);
    LEVELS
        .iter()
        .position(|&(max_pps, max_side)| pps <= u128::from(max_pps) && side <= max_side)
        .map_or(13, |i| i as u8 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_round_trip() {
        let c = DoviConfig {
            profile: 8,
            level: 6,
            rpu_present: true,
            el_present: false,
            bl_present: true,
            bl_compat_id: 1,
        };
        let mut known = [0u8; 24];
        // version 1.0 | profile 8, level 6, rpu 1, el 0, bl 1 | compat 1
        known[..5].copy_from_slice(&[0x01, 0x00, 0x10, 0x35, 0x10]);
        assert_eq!(c.to_bytes(), known);
        assert_eq!(DoviConfig::from_bytes(&known), Some(c));
        assert_eq!(DoviConfig::from_bytes(&known[..23]), None);
        assert_eq!(DoviConfig::from_bytes(&[0; 24]), None);

        let p7 = DoviConfig {
            profile: 7,
            level: 13,
            el_present: true,
            bl_compat_id: 6,
            ..c
        };
        assert_eq!(DoviConfig::from_bytes(&p7.to_bytes()), Some(p7));
    }

    #[test]
    fn levels() {
        assert_eq!(dv_level(256, 144, 24, 1), 1);
        assert_eq!(dv_level(1920, 1080, 24, 1), 3);
        assert_eq!(dv_level(3840, 2160, 24000, 1001), 6);
        assert_eq!(dv_level(3840, 2160, 60, 1), 9);
        assert_eq!(dv_level(7680, 4320, 24, 1), 11);
        assert_eq!(dv_level(7680, 4320, 60, 1), 12);
        assert_eq!(dv_level(1080, 1920, 30, 1), 4);
        assert_eq!(dv_level(16384, 8640, 120, 1), 13);
        assert_eq!(dv_level(1920, 1080, 0, 0), 4);
        assert_eq!(DoviConfig::profile8(1, 3840, 2160, 24, 1).level, 6);
    }
}
