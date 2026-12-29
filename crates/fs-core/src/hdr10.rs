//! Step 4a: write the source's HDR10 static metadata into the rendered video,
//! for encoders that couldn't. Blocking; a failure only costs the metadata.

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use fs_dovi::{Hdr10, LightLevel, Mastering};
use fs_types::media::ColorProfile;

/// The source's metadata, or `None` if it has none.
pub(crate) fn hdr10_meta(color: &ColorProfile) -> Option<Hdr10> {
    let narrow = |v: u32| u16::try_from(v).unwrap_or(u16::MAX);
    let mastering = color.mastering.map(|m| Mastering {
        red: m.red.map(narrow),
        green: m.green.map(narrow),
        blue: m.blue.map(narrow),
        white: m.white.map(narrow),
        max_luminance: m.max_luminance,
        min_luminance: m.min_luminance,
    });
    let light = color.content_light.map(|c| LightLevel {
        max_cll: narrow(c.max_cll),
        max_fall: narrow(c.max_fall),
    });
    (mastering.is_some() || light.is_some()).then_some(Hdr10 { mastering, light })
}

#[derive(Debug)]
pub(crate) struct Hdr10Step {
    meta: Hdr10,
    video: PathBuf,
    out: PathBuf,
    cancel: Arc<AtomicBool>,
}

impl Hdr10Step {
    pub(crate) fn new(meta: Hdr10, video: PathBuf, out: PathBuf) -> Self {
        Self {
            meta,
            video,
            out,
            cancel: Arc::default(),
        }
    }

    /// Set to cancel a running step.
    pub(crate) fn stop_handle(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// Write `out`; on error nothing of it is left behind.
    pub(crate) fn run(self) -> Result<(), String> {
        let part = self.out.with_extension("mkv.part");
        let result = self
            .write(&part)
            .and_then(|()| std::fs::rename(&part, &self.out).map_err(|e| e.to_string()));
        if result.is_err() {
            let _ = std::fs::remove_file(&part);
            let _ = std::fs::remove_file(&self.out);
        }
        result
    }

    fn write(&self, part: &Path) -> Result<(), String> {
        let input = File::open(&self.video).map_err(|e| e.to_string())?;
        let output = File::create(part).map_err(|e| e.to_string())?;
        let mut output = BufWriter::new(output);
        fs_dovi::add_hdr10(input, &mut output, &self.meta, &self.cancel)
            .map_err(|e| e.to_string())?;
        output.into_inner().map_err(|e| e.to_string())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_types::media::*;

    #[test]
    fn meta_from_the_color_profile() {
        let mut color = ColorProfile {
            primaries: ColorPrimaries::Bt2020,
            transfer: TransferCharacteristic::Pq,
            matrix: MatrixCoefficients::Bt2020Nc,
            range: ColorRange::Limited,
            bit_depth: 10,
            mastering: None,
            content_light: None,
            inferred: false,
        };
        assert_eq!(hdr10_meta(&color), None);

        color.content_light = Some(ContentLightLevel {
            max_cll: 100_000,
            max_fall: 400,
        });
        let meta = hdr10_meta(&color).expect("light");
        assert_eq!(meta.mastering, None);
        assert_eq!(
            meta.light,
            Some(LightLevel {
                max_cll: u16::MAX,
                max_fall: 400
            })
        );

        color.content_light = None;
        color.mastering = Some(MasteringDisplay {
            red: [34000, 16000],
            green: [13250, 34500],
            blue: [7500, 3000],
            white: [15635, 16450],
            max_luminance: 10_000_000,
            min_luminance: 50,
        });
        let meta = hdr10_meta(&color).expect("mastering");
        assert_eq!(meta.light, None);
        let m = meta.mastering.expect("mastering");
        assert_eq!((m.red, m.green), ([34000, 16000], [13250, 34500]));
        assert_eq!((m.blue, m.white), ([7500, 3000], [15635, 16450]));
        assert_eq!((m.max_luminance, m.min_luminance), (10_000_000, 50));
    }
}
