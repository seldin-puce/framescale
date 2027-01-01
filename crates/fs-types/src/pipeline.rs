//! The user's processing request: stage chain + output settings.

use serde::{Deserialize, Serialize};
use ts_rs::TS;

use crate::device::DeviceUuid;

/// Stages in their only valid order. Deinterlace must precede the CFR conform
/// (bwdif doubles the rate). Stabilize works on whole (deinterlaced) frames,
/// before any AI stage. Interpolation runs last because it is the cheapest
/// stage per pixel, so running it before upscaling would double the most
/// expensive stage's work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub enum StageKind {
    Deinterlace,
    Stabilize,
    Denoise,
    Upscale,
    FaceFix,
    Interpolate,
}

impl StageKind {
    pub const ORDER: [StageKind; 6] = [
        Self::Deinterlace,
        Self::Stabilize,
        Self::Denoise,
        Self::Upscale,
        Self::FaceFix,
        Self::Interpolate,
    ];
}

/// A model to run: a bundled id, or a user-supplied file (BYOM).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub struct ModelRef {
    /// Bundled model id (e.g. `realesrgan-x4plus`), or `custom:<slug>` for a
    /// model the user imported.
    pub id: String,
    /// Imported model: the folder holding its converted `model.param` and
    /// `model.bin`. Never bundled.
    pub path: Option<String>,
    /// Imported upscale model: the scale it was trained for (1–4). Bundled
    /// models leave it out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(optional)]
    pub native_scale: Option<u8>,
}

impl ModelRef {
    pub fn bundled(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            path: None,
            native_scale: None,
        }
    }

    /// The scale the engine produces when asked for ×`requested`: bundled
    /// models do ×2, ×3 and ×4; an imported model runs at the scale it was
    /// trained for, and a ×4 one can also give ×2 and ×3 (downscaled on the
    /// GPU). Anything else is finished by ordinary resizing in the encoder.
    pub fn engine_scale(&self, requested: u32) -> u32 {
        match self.native_scale.map(u32::from) {
            None => requested,
            Some(n) if n == requested || (n == 4 && (2..4).contains(&requested)) => requested,
            Some(n) => n,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
#[ts(export)]
pub enum StageConfig {
    /// FFmpeg `bwdif` (motion-adaptive). Runs in the decoder, not on the GPU path.
    Deinterlace {
        send_field: bool,
    },
    /// Camera-shake removal with vid.stab (FFmpeg): a motion-analysis pass,
    /// then each frame is moved along a smoothed camera path. Runs in the
    /// decoder. `strength` 0–2: light, medium, strong smoothing.
    Stabilize {
        strength: u8,
    },
    Denoise {
        model: ModelRef,
        strength: u8,
    },
    Upscale {
        model: ModelRef,
        scale: u8,
        /// Noise removal 0–1 for models that blend two checkpoints
        /// (realesr-general-x4v3: 0 keeps grain, 1 removes the most). `None`:
        /// the model's default.
        #[serde(default)]
        denoise: Option<f32>,
        /// AI strength 0–1: how much of the model's result to keep, mixed
        /// with a plain Lanczos resize of the same picture (0 is only the
        /// resize). `None`: 1, the model's result as it is.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[ts(optional)]
        ai_strength: Option<f32>,
    },
    FaceFix {
        model: ModelRef,
        fidelity: f32,
    },
    Interpolate {
        model: ModelRef,
        factor: u8,
        scene_threshold: f32,
    },
}

impl StageConfig {
    pub fn kind(&self) -> StageKind {
        match self {
            Self::Deinterlace { .. } => StageKind::Deinterlace,
            Self::Stabilize { .. } => StageKind::Stabilize,
            Self::Denoise { .. } => StageKind::Denoise,
            Self::Upscale { .. } => StageKind::Upscale,
            Self::FaceFix { .. } => StageKind::FaceFix,
            Self::Interpolate { .. } => StageKind::Interpolate,
        }
    }

    pub fn model(&self) -> Option<&ModelRef> {
        match self {
            Self::Deinterlace { .. } | Self::Stabilize { .. } => None,
            Self::Denoise { model, .. }
            | Self::Upscale { model, .. }
            | Self::FaceFix { model, .. }
            | Self::Interpolate { model, .. } => Some(model),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(
    tag = "code",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
#[ts(export)]
pub enum PipelineError {
    OutOfOrder { stage: StageKind },
    Duplicate { stage: StageKind },
    InvalidParameter { stage: StageKind, message: String },
    Empty,
}

/// Upscale until the picture fills this frame, keeping its shape: 4K is
/// 3840×2160, so a 4:3 clip becomes 2880×2160 and a 2.39:1 film 3840×1608.
/// Portrait clips use the frame turned on its side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub struct OutputSize {
    pub width: u32,
    pub height: u32,
}

/// What Interpolate does with the frame rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, TS)]
#[serde(
    tag = "mode",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
#[ts(export)]
pub enum FrameRate {
    /// Multiply the frame rate by the Interpolate stage's `factor`.
    #[default]
    Multiply,
    /// A fixed output rate. Sources on the NTSC clock (23.976, 29.97…) get
    /// the matching NTSC rate: 60 becomes 59.94.
    Fps { fps: u16 },
    /// `factor` times as many frames at the source's own rate: the clip plays
    /// that many times slower. Audio, subtitles and chapters are left out.
    SlowMotion { factor: u8 },
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub struct PipelineSpec {
    pub stages: Vec<StageConfig>,
    /// Upscale to fit this frame instead of by the Upscale stage's `scale`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(optional)]
    pub output_size: Option<OutputSize>,
    #[serde(default)]
    pub frame_rate: FrameRate,
}

impl PipelineSpec {
    /// Validate the chain. Returns every problem, not just the first.
    pub fn validate(&self) -> Result<(), Vec<PipelineError>> {
        let mut errs = Vec::new();
        if self.stages.is_empty() {
            errs.push(PipelineError::Empty);
        }
        let mut last: Option<StageKind> = None;
        for s in &self.stages {
            let k = s.kind();
            match last {
                Some(prev) if prev == k => errs.push(PipelineError::Duplicate { stage: k }),
                Some(prev) if prev > k => errs.push(PipelineError::OutOfOrder { stage: k }),
                _ => {}
            }
            last = Some(k);
            let bad = |m: &str| PipelineError::InvalidParameter {
                stage: k,
                message: m.into(),
            };
            match s {
                StageConfig::Stabilize { strength } if *strength > 2 => {
                    errs.push(bad("strength must be 0–2"))
                }
                StageConfig::Denoise { strength, .. } if *strength > 3 => {
                    errs.push(bad("strength must be 0–3"))
                }
                StageConfig::Upscale { scale, .. } if !(2..=4).contains(scale) => {
                    errs.push(bad("scale must be 2, 3 or 4"))
                }
                StageConfig::Upscale {
                    denoise: Some(d), ..
                } if !(0.0..=1.0).contains(d) => errs.push(bad("denoise must be between 0 and 1")),
                StageConfig::Upscale {
                    ai_strength: Some(s),
                    ..
                } if !(0.0..=1.0).contains(s) => {
                    errs.push(bad("AI strength must be between 0 and 1"))
                }
                StageConfig::FaceFix { fidelity, .. } if !(0.0..=1.0).contains(fidelity) => {
                    errs.push(bad("fidelity must be within 0–1"))
                }
                StageConfig::Interpolate {
                    factor,
                    scene_threshold,
                    ..
                } => {
                    if !(2..=4).contains(factor) {
                        errs.push(bad("factor must be 2, 3 or 4"));
                    }
                    if !(1.0..=100.0).contains(scene_threshold) {
                        errs.push(bad("scene threshold must be within 1–100"));
                    }
                }
                _ => {}
            }
        }
        if let Some(size) = self.output_size {
            let bad = |m: &str| PipelineError::InvalidParameter {
                stage: StageKind::Upscale,
                message: m.into(),
            };
            if self.get(StageKind::Upscale).is_none() {
                errs.push(bad("an output size needs the Upscale stage"));
            }
            if !(64..=16_384).contains(&size.width) || !(64..=16_384).contains(&size.height) {
                errs.push(bad("output size must be 64–16384 pixels on each side"));
            }
        }
        if self.frame_rate != FrameRate::Multiply {
            let bad = |m: &str| PipelineError::InvalidParameter {
                stage: StageKind::Interpolate,
                message: m.into(),
            };
            if self.get(StageKind::Interpolate).is_none() {
                errs.push(bad("a frame-rate target needs the Interpolate stage"));
            }
            match self.frame_rate {
                FrameRate::Fps { fps } if !(10..=240).contains(&fps) => {
                    errs.push(bad("target frame rate must be 10–240 fps"))
                }
                FrameRate::SlowMotion { factor } if !(2..=8).contains(&factor) => {
                    errs.push(bad("slow motion must be 2–8 times slower"))
                }
                _ => {}
            }
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }

    /// Output frames per input frame, and the output frame rate, for a
    /// source conformed to `conform`. Errors name what to change.
    pub fn frame_rates(
        &self,
        conform: crate::media::Rational,
    ) -> Result<(crate::media::Rational, crate::media::Rational), String> {
        use crate::media::Rational;
        if self.get(StageKind::Interpolate).is_none() {
            return Ok((Rational::new(1, 1), conform));
        }
        match self.frame_rate {
            FrameRate::Multiply => {
                let f = i64::from(self.interpolation_factor());
                Ok((Rational::new(f, 1), conform.times(f)))
            }
            FrameRate::SlowMotion { factor } => Ok((Rational::new(i64::from(factor), 1), conform)),
            FrameRate::Fps { fps } => {
                // Keep the NTSC clock: 23.976 → 59.94, not 60.
                let out = if conform.den % 1001 == 0 {
                    Rational::new(i64::from(fps) * 1000, 1001)
                } else {
                    Rational::new(i64::from(fps), 1)
                };
                // out / conform, reduced.
                let ratio = Rational::new(out.num * conform.den, out.den * conform.num).reduced();
                if ratio.num <= ratio.den {
                    return Err(format!(
                        "this clip is already {:.3} fps, so {fps} fps wouldn't add frames: \
                         choose a higher frame rate or ×2",
                        conform.as_f64()
                    )
                    .replace(".000 fps", " fps"));
                }
                Ok((ratio, out))
            }
        }
    }

    /// Slow motion's factor, when the pipeline makes one.
    pub fn slow_motion(&self) -> Option<u32> {
        match (self.get(StageKind::Interpolate), self.frame_rate) {
            (Some(_), FrameRate::SlowMotion { factor }) => Some(u32::from(factor)),
            _ => None,
        }
    }

    pub fn stabilize(&self) -> Option<u8> {
        match self.get(StageKind::Stabilize) {
            Some(StageConfig::Stabilize { strength }) => Some(*strength),
            _ => None,
        }
    }

    pub fn get(&self, kind: StageKind) -> Option<&StageConfig> {
        self.stages.iter().find(|s| s.kind() == kind)
    }

    pub fn scale_factor(&self) -> u32 {
        match self.get(StageKind::Upscale) {
            Some(StageConfig::Upscale { scale, .. }) => u32::from(*scale),
            _ => 1,
        }
    }

    pub fn interpolation_factor(&self) -> u32 {
        match self.get(StageKind::Interpolate) {
            Some(StageConfig::Interpolate { factor, .. }) => u32::from(*factor),
            _ => 1,
        }
    }

    pub fn deinterlace(&self) -> Option<bool> {
        match self.get(StageKind::Deinterlace) {
            Some(StageConfig::Deinterlace { send_field }) => Some(*send_field),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub enum VideoCodec {
    /// HEVC Main10. The LGPL FFmpeg build has no software HEVC encoder, so a
    /// hardware encoder is required.
    Hevc10,
    /// AV1 10-bit: hardware where available, SVT-AV1 otherwise.
    Av1,
    /// H.264 8-bit (hardware only in the LGPL build). For compatibility exports.
    H264,
    /// Apple ProRes 422 HQ (macOS VideoToolbox only).
    ProRes422Hq,
    /// Apple ProRes 4444 (macOS VideoToolbox only).
    ProRes4444,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub enum Container {
    Mp4,
    Mov,
    Mkv,
}

impl Container {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
        }
    }
    pub fn muxer(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Mkv => "matroska",
        }
    }

    /// Whether FFmpeg can store `codec` in this container: AV1 isn't allowed
    /// in MOV, ProRes isn't allowed in MP4; MKV takes everything.
    pub fn accepts(self, codec: VideoCodec) -> bool {
        !matches!(
            (self, codec),
            (Self::Mov, VideoCodec::Av1)
                | (Self::Mp4, VideoCodec::ProRes422Hq | VideoCodec::ProRes4444)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub enum EncoderPreference {
    #[default]
    Auto,
    Hardware,
    Software,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub struct OutputSpec {
    pub path: String,
    pub codec: VideoCodec,
    pub container: Container,
    /// Constant-quality value on a CRF-like 0–51 scale (lower = better).
    pub quality: u8,
    pub encoder: EncoderPreference,
}

impl OutputSpec {
    /// A user-facing reason this output can't be written, if any.
    pub fn problem(&self) -> Option<String> {
        (!self.container.accepts(self.codec)).then(|| {
            let (name, instead) = match self.codec {
                VideoCodec::Av1 => ("AV1", "MP4"),
                _ => ("ProRes", "MOV"),
            };
            format!(
                "{name} video can't be stored in {}: choose {instead} or MKV",
                self.container.extension().to_uppercase()
            )
        })
    }
}

/// Render only part of a clip: seconds from its first video frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub struct Trim {
    pub start_s: f64,
    pub end_s: f64,
}

impl Trim {
    pub fn problem(&self) -> Option<&'static str> {
        if !(self.start_s.is_finite() && self.end_s.is_finite()) || self.start_s < 0.0 {
            Some("the trim times aren't valid")
        // The allowance: `start + 0.1 - start` can come out just under 0.1.
        } else if self.end_s - self.start_s < 0.1 - 1e-9 {
            Some("the trimmed part must be at least 0.1 s long")
        } else {
            None
        }
    }
}

/// The part of each frame to keep, in source pixels as the clip is displayed
/// (after rotation), e.g. without letterbox bars. Even values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub struct Crop {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Crop {
    /// Why this crop doesn't fit a `w`×`h` frame, if it doesn't.
    pub fn problem(&self, w: u32, h: u32) -> Option<String> {
        let even = |v: u32| v.is_multiple_of(2);
        if self.width < 16 || self.height < 16 {
            Some("the cropped picture must be at least 16×16".into())
        } else if !(even(self.x) && even(self.y) && even(self.width) && even(self.height)) {
            Some("crop values must be even".into())
        } else if u64::from(self.x) + u64::from(self.width) > u64::from(w)
            || u64::from(self.y) + u64::from(self.height) > u64::from(h)
        {
            Some(format!(
                "the crop {}×{} at {},{} doesn't fit the {w}×{h} picture",
                self.width, self.height, self.x, self.y
            ))
        } else {
            None
        }
    }

    pub fn is_full(&self, w: u32, h: u32) -> bool {
        self.x == 0 && self.y == 0 && self.width == w && self.height == h
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(rename_all = "camelCase")]
#[ts(export)]
pub struct JobSpec {
    pub input: String,
    pub pipeline: PipelineSpec,
    pub output: OutputSpec,
    /// Explicit device; `None` → the ranked default.
    pub device: Option<DeviceUuid>,
    /// Render only this part of the clip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(optional)]
    pub trim: Option<Trim>,
    /// Keep only this part of each frame (e.g. drop black bars).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(optional)]
    pub crop: Option<Crop>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn containers_accept_what_ffmpeg_can_mux() {
        use Container::*;
        use VideoCodec::*;
        // Measured with FFmpeg 8.1 (`-c copy -f <muxer>`).
        assert!(!Mov.accepts(Av1), "mov: av1 only supported in MP4 and AVIF");
        assert!(!Mp4.accepts(ProRes422Hq) && !Mp4.accepts(ProRes4444));
        for c in [Hevc10, Av1, H264, ProRes422Hq, ProRes4444] {
            assert!(Mkv.accepts(c));
        }
        assert!(Mp4.accepts(Av1) && Mov.accepts(Hevc10) && Mov.accepts(ProRes4444));
        let out = |codec, container| OutputSpec {
            path: "o".into(),
            codec,
            container,
            quality: 20,
            encoder: EncoderPreference::Auto,
        };
        assert_eq!(
            out(Av1, Mov).problem().as_deref(),
            Some("AV1 video can't be stored in MOV: choose MP4 or MKV")
        );
        assert_eq!(out(Av1, Mp4).problem(), None);
    }

    fn m() -> ModelRef {
        ModelRef {
            id: "x".into(),
            path: None,
            native_scale: None,
        }
    }

    #[test]
    fn validates_order_duplicates_and_params() {
        let ok = PipelineSpec {
            stages: vec![
                StageConfig::Upscale {
                    model: m(),
                    scale: 4,
                    denoise: None,
                    ai_strength: None,
                },
                StageConfig::Interpolate {
                    model: m(),
                    factor: 2,
                    scene_threshold: 10.0,
                },
            ],
            ..Default::default()
        };
        assert!(ok.validate().is_ok());
        assert_eq!(ok.scale_factor(), 4);
        assert_eq!(ok.interpolation_factor(), 2);

        let bad = PipelineSpec {
            stages: vec![
                StageConfig::Interpolate {
                    model: m(),
                    factor: 5,
                    scene_threshold: 10.0,
                },
                StageConfig::Upscale {
                    model: m(),
                    scale: 4,
                    denoise: None,
                    ai_strength: None,
                },
                StageConfig::Upscale {
                    model: m(),
                    scale: 4,
                    denoise: None,
                    ai_strength: None,
                },
            ],
            ..Default::default()
        };
        let errs = bad.validate().expect_err("invalid");
        assert!(errs.contains(&PipelineError::OutOfOrder {
            stage: StageKind::Upscale
        }));
        assert!(errs.contains(&PipelineError::Duplicate {
            stage: StageKind::Upscale
        }));
        assert!(
            errs.iter()
                .any(|e| matches!(e, PipelineError::InvalidParameter { .. }))
        );
    }

    #[test]
    fn ai_strength_is_a_share() {
        let with = |ai_strength| PipelineSpec {
            stages: vec![StageConfig::Upscale {
                model: m(),
                scale: 2,
                denoise: None,
                ai_strength,
            }],
            ..Default::default()
        };
        for ok in [None, Some(0.0), Some(0.6), Some(1.0)] {
            assert!(with(ok).validate().is_ok(), "{ok:?}");
        }
        for bad in [-0.1, 1.1, f32::NAN] {
            assert!(with(Some(bad)).validate().is_err(), "{bad}");
        }
        // Jobs and presets saved before it existed still load, at full strength.
        let old = r#"{"kind":"upscale","model":{"id":"x","path":null},"scale":2,"denoise":null}"#;
        let stage: StageConfig = serde_json::from_str(old).expect("old stage");
        assert!(matches!(
            stage,
            StageConfig::Upscale {
                ai_strength: None,
                ..
            }
        ));
        assert!(
            !serde_json::to_string(&stage)
                .expect("json")
                .contains("aiStrength")
        );
    }

    #[test]
    fn frame_rate_targets() {
        use crate::media::Rational;
        let interp = |frame_rate| PipelineSpec {
            stages: vec![StageConfig::Interpolate {
                model: m(),
                factor: 2,
                scene_threshold: 10.0,
            }],
            frame_rate,
            ..Default::default()
        };
        let ntsc = Rational::new(24_000, 1001);
        // 23.976 → 59.94: ×2.5 on the NTSC clock.
        let (ratio, out) = interp(FrameRate::Fps { fps: 60 })
            .frame_rates(ntsc)
            .expect("ok");
        assert_eq!(
            (ratio, out),
            (Rational::new(5, 2), Rational::new(60_000, 1001))
        );
        // PAL 25 → 60.
        let (ratio, out) = interp(FrameRate::Fps { fps: 60 })
            .frame_rates(Rational::new(25, 1))
            .expect("ok");
        assert_eq!((ratio, out), (Rational::new(12, 5), Rational::new(60, 1)));
        // Already there.
        let err = interp(FrameRate::Fps { fps: 60 })
            .frame_rates(Rational::new(60, 1))
            .expect_err("no frames to add");
        assert!(err.contains("already 60 fps"), "{err}");
        // Slow motion keeps the rate and multiplies the frames.
        let (ratio, out) = interp(FrameRate::SlowMotion { factor: 8 })
            .frame_rates(Rational::new(30, 1))
            .expect("ok");
        assert_eq!((ratio, out), (Rational::new(8, 1), Rational::new(30, 1)));
        let (ratio, out) = interp(FrameRate::Multiply)
            .frame_rates(Rational::new(30, 1))
            .expect("ok");
        assert_eq!((ratio, out), (Rational::new(2, 1), Rational::new(60, 1)));
        assert!(
            interp(FrameRate::SlowMotion { factor: 9 })
                .validate()
                .is_err()
        );
        // A target without the stage is rejected.
        let no_stage = PipelineSpec {
            stages: vec![StageConfig::Deinterlace { send_field: false }],
            frame_rate: FrameRate::Fps { fps: 60 },
            ..Default::default()
        };
        assert!(no_stage.validate().is_err());
    }

    #[test]
    fn imported_models_run_at_their_own_scale() {
        let custom = |n| ModelRef {
            native_scale: Some(n),
            ..m()
        };
        assert_eq!(m().engine_scale(3), 3);
        assert_eq!(custom(4).engine_scale(2), 2);
        assert_eq!(custom(4).engine_scale(3), 3);
        assert_eq!(custom(2).engine_scale(4), 2);
        assert_eq!(custom(1).engine_scale(2), 1);
        assert_eq!(custom(2).engine_scale(2), 2);
    }

    #[test]
    fn crop_and_trim_checks() {
        let c = Crop {
            x: 0,
            y: 140,
            width: 1920,
            height: 800,
        };
        assert_eq!(c.problem(1920, 1080), None);
        assert!(c.problem(1280, 720).is_some());
        assert!(Crop { x: 1, ..c }.problem(1920, 1080).is_some());
        assert!(
            Trim {
                start_s: 2.0,
                end_s: 2.05
            }
            .problem()
            .is_some()
        );
        // The preview's one-frame still asks for exactly 0.1 s.
        let start_s = 661.0 / 60.0;
        let still = Trim {
            start_s,
            end_s: start_s + 0.1,
        };
        assert!(
            still.end_s - still.start_s < 0.1,
            "the float case this covers"
        );
        assert_eq!(still.problem(), None);
        // Old journal entries have no trim, crop, size or rate.
        let old = r#"{"input":"a","pipeline":{"stages":[]},"output":{"path":"o","codec":"av1",
            "container":"mp4","quality":20,"encoder":"auto"},"device":null}"#;
        let spec: JobSpec = serde_json::from_str(old).expect("old spec");
        assert!(spec.trim.is_none() && spec.crop.is_none());
        assert_eq!(spec.pipeline.frame_rate, FrameRate::Multiply);
        let back = serde_json::to_string(&spec).expect("json");
        assert!(
            !back.contains("trim") && !back.contains("outputSize"),
            "{back}"
        );
    }

    #[test]
    fn stage_json_shape_is_tagged_camel_case() {
        let s = StageConfig::Interpolate {
            model: m(),
            factor: 2,
            scene_threshold: 10.0,
        };
        let j = serde_json::to_string(&s).expect("json");
        assert!(
            j.contains(r#""kind":"interpolate""#) && j.contains("sceneThreshold"),
            "{j}"
        );
    }
}
