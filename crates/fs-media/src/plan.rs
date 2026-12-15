//! Compile (probe + analysis + user request + device) into a [`RenderPlan`].
//! This is the single place where pipeline policy is decided. The worker
//! only executes the plan.

use fs_types::media::{AnalysisReport, ColorProfile, MediaInfo};
use fs_types::pipeline::{JobSpec, OutputSize, PipelineError, StageConfig};
use fs_types::worker::{
    DecodePlan, EncodePlan, EnginePlan, FrameFormat, HwDecode, RenderPlan, StabilizePlan,
};
use fs_types::{GpuDevice, Rational, Vendor, WarningCode};

use crate::encoders::{self, EncodeTarget, EncoderEnv, EncoderError, Os};
use crate::rate;

/// Decision D4: 4-second closed-GOP segments.
pub const SEGMENT_SECONDS: f64 = 4.0;

#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error("invalid pipeline: {0:?}")]
    Pipeline(Vec<PipelineError>),
    #[error(transparent)]
    Encoder(#[from] EncoderError),
    #[error("source has invalid dimensions {0}×{1}")]
    BadDimensions(u32, u32),
    #[error("{0}")]
    Output(String),
}

#[derive(Debug, Clone)]
pub struct PlanInputs<'a> {
    pub info: &'a MediaInfo,
    pub analysis: &'a AnalysisReport,
    pub spec: &'a JobSpec,
    pub device: Option<&'a GpuDevice>,
    pub encoders: &'a EncoderEnv,
    pub ffmpeg: &'a str,
    pub segment_dir: &'a str,
    pub models_dir: &'a str,
    /// Models downloaded on demand (see `EnginePlan::downloads_dir`).
    pub downloads_dir: Option<&'a str>,
    /// Tuned tile sizes (see `EnginePlan::tile_cache`).
    pub tile_cache: Option<&'a str>,
    /// Where the Stabilize stage's motion analysis is (or will be) stored.
    pub stabilize_transforms: Option<&'a str>,
}

#[derive(Debug, Clone)]
pub struct Planned {
    pub plan: RenderPlan,
    pub warnings: Vec<(WarningCode, String)>,
    pub encoder_fell_back: bool,
}

/// Hardware decode API for the selected device.
pub fn hw_decode_for(device: Option<&GpuDevice>, os: Os) -> HwDecode {
    match (os, device.map(|d| d.vendor)) {
        (Os::MacOs, _) => HwDecode::VideoToolbox,
        (_, Some(Vendor::Nvidia)) => HwDecode::Cuda,
        (Os::Windows, Some(_)) => HwDecode::D3d11va,
        (Os::Linux, Some(Vendor::Amd | Vendor::Intel)) => {
            match device.and_then(|d| d.drm_render_minor) {
                Some(minor) => HwDecode::Vaapi {
                    device: format!("/dev/dri/renderD{minor}"),
                },
                None => HwDecode::None,
            }
        }
        _ => HwDecode::None,
    }
}

/// The output size for an `OutputSize` target: the largest size with the
/// picture's shape (square pixels) that fits the frame, turned for portrait
/// pictures. `display_w` is the picture's width after its pixel aspect.
pub fn fit_size(display_w: f64, h: u32, target: OutputSize) -> (u32, u32) {
    let (long, short) = (
        target.width.max(target.height),
        target.width.min(target.height),
    );
    let (bw, bh) = if display_w >= f64::from(h) {
        (long, short)
    } else {
        (short, long)
    };
    let s = (f64::from(bw) / display_w).min(f64::from(bh) / f64::from(h));
    let even = |v: f64, max: u32| ((v / 2.0).round() as u32 * 2).clamp(2, max);
    (even(display_w * s, bw), even(f64::from(h) * s, bh))
}

/// The AI scale for a target size: the smallest of ×2, ×3, ×4 that reaches
/// it (a little short is fine: the encoder's resize makes up 3%), else ×4.
fn ai_scale_for(w: u32, h: u32, out_w: u32, out_h: u32) -> u32 {
    let need = (f64::from(out_w) / f64::from(w)).max(f64::from(out_h) / f64::from(h));
    [2, 3, 4]
        .into_iter()
        .find(|&k| f64::from(k) * 1.03 >= need)
        .unwrap_or(4)
}

pub fn compile(i: &PlanInputs<'_>) -> Result<Planned, PlanError> {
    i.spec.pipeline.validate().map_err(PlanError::Pipeline)?;
    if let Some(why) = i.spec.output.problem() {
        return Err(PlanError::Output(why));
    }
    let v = &i.info.video;
    if v.width == 0 || v.height == 0 {
        return Err(PlanError::BadDimensions(v.width, v.height));
    }
    let mut warnings = Vec::new();
    let pipe = &i.spec.pipeline;

    // FFmpeg autorotates on decode, so the engine sees display orientation.
    let (rot_w, rot_h) = if v.rotation % 180 == 90 {
        (v.height, v.width)
    } else {
        (v.width, v.height)
    };
    let crop = match i.spec.crop {
        Some(c) if c.is_full(rot_w, rot_h) => None,
        Some(c) => match c.problem(rot_w, rot_h) {
            Some(why) => return Err(PlanError::Output(why)),
            None => Some(c),
        },
        None => None,
    };
    let (in_w, in_h) = crop.map_or((rot_w, rot_h), |c| (c.width, c.height));

    let deinterlace = pipe.deinterlace();
    let base_rate = i.analysis.conform_rate;
    // bwdif send_field emits one frame per field → twice the frame rate.
    let field_mul = if deinterlace == Some(true) { 2 } else { 1 };
    let conform = base_rate.times(field_mul);
    let (frame_ratio, out_rate) = pipe.frame_rates(conform).map_err(PlanError::Output)?;

    // Pixel aspect: carried over as is, unless a target size asks for a
    // picture of a given size (square pixels then).
    let sar = v.sample_aspect;
    let sar_ok = sar.num > 0 && sar.den > 0;
    let upscale = pipe.get(fs_types::pipeline::StageKind::Upscale);
    let requested = pipe.scale_factor();
    let (scale, out_w, out_h, out_sar) = match (pipe.output_size, upscale) {
        (Some(target), Some(_)) => {
            let display_w = if sar_ok {
                f64::from(in_w) * sar.as_f64()
            } else {
                f64::from(in_w)
            };
            let (w, h) = fit_size(display_w, in_h, target);
            if u64::from(w) * u64::from(h) <= u64::from(in_w) * u64::from(in_h) {
                return Err(PlanError::Output(format!(
                    "this clip is already {in_w}×{in_h}, so {}p wouldn't make it bigger: \
                     choose a larger size or ×2",
                    target.width.min(target.height)
                )));
            }
            (ai_scale_for(in_w, in_h, w, h), w, h, Rational::new(1, 1))
        }
        _ => (requested, in_w * requested, in_h * requested, sar),
    };
    // What the model really makes; the encoder resizes the rest of the way.
    let engine_scale = match upscale {
        Some(StageConfig::Upscale { model, .. }) => model.engine_scale(scale),
        _ => 1,
    };
    let (engine_w, engine_h) = (in_w * engine_scale, in_h * engine_scale);

    // Trim: the analysis covers just the trimmed part (see
    // `analyze::argv`), so frame 0 is its first frame.
    let total_frames = i.analysis.total_frames * field_mul as u64;
    let trim_start_s = match i.spec.trim {
        Some(t) => {
            if let Some(why) = t.problem() {
                return Err(PlanError::Output(why.into()));
            }
            if total_frames == 0 {
                return Err(PlanError::Output(
                    "the trimmed part is outside the clip".into(),
                ));
            }
            Some(t.start_s.max(0.0))
        }
        None => None,
    };
    let stabilize = match (pipe.stabilize(), i.stabilize_transforms) {
        (Some(strength), Some(trf)) => Some(StabilizePlan::for_strength(strength, trf.to_owned())),
        (Some(_), None) => {
            return Err(PlanError::Output(
                "stabilization needs a place for its motion analysis".into(),
            ));
        }
        _ => None,
    };

    if i.analysis.is_vfr {
        warnings.push((
            WarningCode::VfrConformed,
            format!(
                "variable frame rate source conformed to {:.3} fps",
                base_rate.as_f64()
            ),
        ));
    }
    if v.dolby_vision || v.hdr10_plus {
        warnings.push((
            WarningCode::DynamicHdrStripped,
            "Dolby Vision / HDR10+ dynamic metadata can't survive resizing; output is HDR10".into(),
        ));
    }

    let frame_format = if v.color.needs_high_precision() {
        FrameFormat::Rgb48
    } else {
        FrameFormat::Rgb24
    };
    let os = i.encoders.os;
    let hw = hw_decode_for(i.device, os);

    let target = EncodeTarget {
        quality: i.spec.output.quality,
        width: out_w,
        height: out_h,
        rate: out_rate,
    };
    if engine_scale != scale {
        warnings.push((
            WarningCode::ResizedAfterModel,
            format!(
                "the model makes ×{engine_scale}; ordinary resizing takes it to {out_w}×{out_h}"
            ),
        ));
    }
    let sel = encoders::select(
        i.spec.output.codec,
        i.spec.output.encoder,
        &v.color,
        target,
        i.encoders,
    )?;
    if sel.fell_back {
        warnings.push((
            WarningCode::EncoderFallback,
            format!("no usable hardware encoder; using {}", sel.encoder),
        ));
    }
    if sel.hdr == fs_types::worker::HdrEmbedding::TagsOnly && v.color.mastering.is_some() {
        warnings.push((
            WarningCode::HdrStaticMetadataTagsOnly,
            format!(
                "{} will tag the output PQ/HLG + BT.2020, but mastering-display and \
                 content-light values are not embedded; choose AV1 to keep them",
                sel.encoder
            ),
        ));
    }
    let out_color = ColorProfile {
        bit_depth: sel.out_bit_depth,
        ..v.color.clone()
    };

    let scene_cuts = i
        .analysis
        .scene_cuts
        .iter()
        .map(|c| c * field_mul as u64)
        .collect();
    let models_dir = i.models_dir.to_owned();
    let stages = pipe
        .stages
        .iter()
        .filter(|s| {
            !matches!(
                s,
                StageConfig::Deinterlace { .. } | StageConfig::Stabilize { .. }
            )
        })
        .map(|s| match s {
            StageConfig::Upscale { model, denoise, .. } => StageConfig::Upscale {
                model: model.clone(),
                scale: engine_scale as u8,
                denoise: *denoise,
            },
            other => other.clone(),
        })
        .collect();

    let plan = RenderPlan {
        ffmpeg: i.ffmpeg.to_owned(),
        segment_dir: i.segment_dir.to_owned(),
        decode: DecodePlan {
            input: i.info.path.clone(),
            stream_index: v.index,
            hw,
            conform_rate: conform,
            deinterlace,
            width: in_w,
            height: in_h,
            frame_format,
            color: v.color.clone(),
            seek_base_s: crate::mux::video_offset(i.info),
            trim_start_s: trim_start_s.unwrap_or(0.0),
            frame_limit: trim_start_s.map(|_| total_frames),
            crop,
            stabilize,
        },
        encode: EncodePlan {
            encoder: sel.encoder,
            args: sel.args,
            pix_fmt: sel.pix_fmt,
            vaapi_device: sel.vaapi_device,
            width: out_w,
            height: out_h,
            rate: out_rate,
            color: out_color,
            hdr: sel.hdr,
            sample_aspect: out_sar,
        },
        engine: EnginePlan {
            stages,
            scene_cuts,
            in_width: in_w,
            in_height: in_h,
            out_width: engine_w,
            out_height: engine_h,
            frame_format,
            device: i.device.map(|d| d.uuid),
            tile: None,
            models_dir,
            downloads_dir: i.downloads_dir.map(str::to_owned),
            tile_cache: i.tile_cache.map(str::to_owned),
            backend: None,
            frame_ratio: (frame_ratio != Rational::new(i64::from(pipe.interpolation_factor()), 1)
                || pipe.slow_motion().is_some())
            .then_some(frame_ratio),
        },
        total_frames,
        segment_frames: rate::segment_frames(conform, SEGMENT_SECONDS),
    };
    Ok(Planned {
        plan,
        warnings,
        encoder_fell_back: sel.fell_back,
    })
}

/// Rough output size for the storage preflight: bits-per-pixel heuristics per
/// codec family, intentionally pessimistic (×1.5).
pub fn estimate_output_bytes(plan: &RenderPlan) -> u64 {
    let e = &plan.encode;
    let bpp = match e.encoder.as_str() {
        x if x.starts_with("prores") => 1.6,
        x if x.contains("av1") => 0.05,
        x if x.contains("hevc") || x == "libkvazaar" => 0.07,
        _ => 0.12,
    };
    let frames_out = plan.total_frames as f64 * plan.engine.frame_ratio().as_f64();
    let bytes = f64::from(e.width) * f64::from(e.height) * frames_out * bpp / 8.0;
    (bytes * 1.5) as u64
}

/// Conformed frame count estimate from probe data (used before analysis completes).
pub fn estimate_frames(info: &MediaInfo, conform: Rational) -> u64 {
    (info.duration_s * conform.as_f64()).round() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_types::media::*;
    use fs_types::pipeline::*;

    fn info() -> MediaInfo {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"h264","width":1920,
          "height":1080,"pix_fmt":"yuv420p","r_frame_rate":"30/1","avg_frame_rate":"30/1",
          "start_time":"0.0","side_data_list":[{"side_data_type":"Display Matrix","rotation":90}]}],
          "format":{"format_name":"mov","duration":"10","start_time":"0"}}"#;
        crate::probe::parse_streams(json, "/in.mov").expect("parse")
    }

    #[test]
    fn plan_upscale_interpolate_with_deinterlace() {
        let m = ModelRef::bundled("realesrgan-x4plus");
        let spec = JobSpec {
            input: "/in.mov".into(),
            pipeline: PipelineSpec {
                stages: vec![
                    StageConfig::Deinterlace { send_field: true },
                    StageConfig::Upscale {
                        model: m.clone(),
                        scale: 2,
                        denoise: None,
                    },
                    StageConfig::Interpolate {
                        model: m,
                        factor: 2,
                        scene_threshold: 10.0,
                    },
                ],
                ..Default::default()
            },
            output: OutputSpec {
                path: "/out.mp4".into(),
                codec: VideoCodec::Av1,
                container: Container::Mp4,
                quality: 20,
                encoder: EncoderPreference::Auto,
            },
            device: None,
            trim: None,
            crop: None,
        };
        let analysis = AnalysisReport {
            conform_rate: Rational::new(30, 1),
            vfr_ratio: 0.0,
            is_vfr: false,
            field_order: FieldOrder::TopFirst,
            scene_cuts: vec![100],
            total_frames: 300,
        };
        let env = EncoderEnv {
            os: Os::Linux,
            vendor: None,
            usable: ["libsvtav1".to_owned()].into(),
            vaapi_device: None,
        };
        let info = info();
        let p = compile(&PlanInputs {
            info: &info,
            analysis: &analysis,
            spec: &spec,
            device: None,
            encoders: &env,
            ffmpeg: "ffmpeg",
            segment_dir: "/tmp/seg",
            models_dir: "/models",
            downloads_dir: None,
            tile_cache: None,
            stabilize_transforms: None,
        })
        .expect("plan")
        .plan;
        // Rotation 90° swaps dimensions; ×2 upscale.
        assert_eq!((p.decode.width, p.decode.height), (1080, 1920));
        assert_eq!((p.encode.width, p.encode.height), (2160, 3840));
        // send_field doubles the conform rate; interpolation doubles again.
        assert_eq!(p.decode.conform_rate, Rational::new(60, 1));
        assert_eq!(p.encode.rate, Rational::new(120, 1));
        assert_eq!(p.total_frames, 600);
        assert_eq!(p.engine.scene_cuts, vec![200]);
        assert_eq!(p.segment_frames, 240);
        assert_eq!(p.segments_total(), 3);
        assert!(
            p.engine
                .stages
                .iter()
                .all(|s| s.kind() != StageKind::Deinterlace)
        );
        assert!(estimate_output_bytes(&p) > 0);
    }

    #[test]
    fn target_sizes_fit_the_frame() {
        let uhd = OutputSize {
            width: 3840,
            height: 2160,
        };
        assert_eq!(fit_size(640.0, 480, uhd), (2880, 2160), "4:3");
        assert_eq!(fit_size(1920.0, 804, uhd), (3840, 1608), "2.39:1");
        assert_eq!(fit_size(1080.0, 1920, uhd), (2160, 3840), "portrait");
        // NTSC DV: 720×480 at 10:11 shows as 654.5×480.
        assert_eq!(
            fit_size(
                654.5,
                480,
                OutputSize {
                    width: 1920,
                    height: 1080
                }
            ),
            (1472, 1080)
        );
        assert_eq!(ai_scale_for(640, 480, 2880, 2160), 4, "×4.5: ×4 + resize");
        assert_eq!(ai_scale_for(1920, 1080, 3840, 2160), 2);
        assert_eq!(ai_scale_for(720, 480, 1472, 1080), 3);
        assert_eq!(ai_scale_for(1280, 720, 3840, 2160), 3);
    }

    fn compile_with(
        spec: &JobSpec,
        info: &MediaInfo,
        analysis: &AnalysisReport,
    ) -> Result<Planned, PlanError> {
        let env = EncoderEnv {
            os: Os::Linux,
            vendor: None,
            usable: ["libsvtav1".to_owned()].into(),
            vaapi_device: None,
        };
        compile(&PlanInputs {
            info,
            analysis,
            spec,
            device: None,
            encoders: &env,
            ffmpeg: "ffmpeg",
            segment_dir: "/tmp/seg",
            models_dir: "/models",
            downloads_dir: None,
            tile_cache: None,
            stabilize_transforms: Some("/tmp/job/transforms.trf"),
        })
    }

    #[test]
    fn plans_4k_60fps_trimmed_cropped_and_stabilized() {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"h264","width":1440,
          "height":1080,"pix_fmt":"yuv420p","r_frame_rate":"24000/1001","avg_frame_rate":"24000/1001",
          "start_time":"0.0"}],"format":{"format_name":"mov","duration":"60","start_time":"0"}}"#;
        let info = crate::probe::parse_streams(json, "/in.mov").expect("parse");
        let m = ModelRef::bundled("realesr-general-x4v3");
        let spec = JobSpec {
            input: "/in.mov".into(),
            pipeline: PipelineSpec {
                stages: vec![
                    StageConfig::Stabilize { strength: 1 },
                    StageConfig::Upscale {
                        model: m.clone(),
                        scale: 2,
                        denoise: None,
                    },
                    StageConfig::Interpolate {
                        model: m,
                        factor: 2,
                        scene_threshold: 10.0,
                    },
                ],
                output_size: Some(OutputSize {
                    width: 3840,
                    height: 2160,
                }),
                frame_rate: FrameRate::Fps { fps: 60 },
            },
            output: OutputSpec {
                path: "/out.mp4".into(),
                codec: VideoCodec::Av1,
                container: Container::Mp4,
                quality: 20,
                encoder: EncoderPreference::Auto,
            },
            device: None,
            trim: Some(Trim {
                start_s: 10.0,
                end_s: 20.0,
            }),
            // Keep the centred square.
            crop: Some(Crop {
                x: 180,
                y: 0,
                width: 1080,
                height: 1080,
            }),
        };
        let analysis = AnalysisReport {
            conform_rate: Rational::new(24000, 1001),
            vfr_ratio: 0.0,
            is_vfr: false,
            field_order: FieldOrder::Progressive,
            scene_cuts: vec![50],
            total_frames: 240,
        };
        let p = compile_with(&spec, &info, &analysis).expect("plan").plan;
        assert_eq!((p.decode.width, p.decode.height), (1080, 1080));
        assert_eq!((p.encode.width, p.encode.height), (2160, 2160));
        assert_eq!(p.engine.stages.len(), 2, "Stabilize runs in FFmpeg");
        assert!(matches!(
            p.engine.stages[0],
            StageConfig::Upscale { scale: 2, .. }
        ));
        assert_eq!((p.engine.out_width, p.engine.out_height), (2160, 2160));
        assert_eq!(p.encode.rate, Rational::new(60_000, 1001));
        assert_eq!(p.engine.frame_ratio, Some(Rational::new(5, 2)));
        assert_eq!(p.decode.trim_start_s, 10.0);
        assert_eq!(p.decode.frame_limit, Some(240));
        assert_eq!(p.total_frames, 240);
        assert_eq!(p.engine.scene_cuts, vec![50]);
        let st = p.decode.stabilize.as_ref().expect("stabilize");
        assert_eq!(st.transforms, "/tmp/job/transforms.trf");

        // Already 4K-wide: no target size can enlarge it.
        let mut big = spec.clone();
        big.crop = None;
        big.pipeline.output_size = Some(OutputSize {
            width: 1280,
            height: 720,
        });
        let e = compile_with(&big, &info, &analysis).expect_err("too small");
        assert!(e.to_string().contains("already 1440×1080"), "{e}");
        // A crop that doesn't fit.
        let mut bad = spec.clone();
        bad.crop = Some(Crop {
            x: 800,
            y: 0,
            width: 1080,
            height: 1080,
        });
        assert!(compile_with(&bad, &info, &analysis).is_err());
    }
}
