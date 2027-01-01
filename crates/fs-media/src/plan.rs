//! Compile (probe + analysis + user request + device) into a [`RenderPlan`].
//! This is the single place where pipeline policy is decided. The worker
//! only executes the plan.

use fs_dovi::{Conversion, Geometry, SourceRpus};
use fs_types::media::{AnalysisReport, ColorProfile, MediaInfo, TransferCharacteristic};
use fs_types::pipeline::{
    Container, JobSpec, OutputSize, PipelineError, StageConfig, StageKind, VideoCodec,
};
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
    if sel.hdr == fs_types::worker::HdrEmbedding::TagsOnly
        && (v.color.mastering.is_some() || v.color.content_light.is_some())
    {
        warnings.push((
            WarningCode::HdrStaticMetadataTagsOnly,
            format!(
                "{} tags the output as HDR, but can't carry the source's mastering-display \
                 and light-level values; choose HEVC or AV1 to keep them",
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
            StageConfig::Upscale {
                model,
                denoise,
                ai_strength,
                ..
            } => StageConfig::Upscale {
                model: model.clone(),
                scale: engine_scale as u8,
                denoise: *denoise,
                ai_strength: *ai_strength,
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
            loose_seek: crate::seek::is_loose(&i.info.format),
            trim_start_s: trim_start_s.unwrap_or(0.0),
            frame_limit: trim_start_s.map(|_| total_frames),
            crop,
            stabilize,
            enhancement: merges_enhancement_layer(i.info),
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
    if v.dolby_vision {
        // The same decision as at mux time, where the frames themselves are
        // checked too (that is where a variable rate shows).
        match dolby_vision(i.info, i.spec, &plan) {
            Err(why) => {
                let result = if v.dovi.is_some_and(|d| d.profile == 5) {
                    "The output's colors will be wrong".to_owned()
                } else {
                    format!("The output is {}", base_picture(i.info))
                };
                warnings.push((
                    WarningCode::DynamicHdrStripped,
                    format!("Dolby Vision is dropped: {why}. {result}"),
                ));
            }
            Ok(_) if v.hdr10_plus => warnings.push((
                WarningCode::DynamicHdrStripped,
                "HDR10+ dynamic metadata is dropped; Dolby Vision is kept".into(),
            )),
            Ok(_) => {}
        }
    } else if v.hdr10_plus {
        warnings.push((
            WarningCode::DynamicHdrStripped,
            "Dolby Vision / HDR10+ dynamic metadata can't survive resizing; output is HDR10".into(),
        ));
    }

    Ok(Planned {
        plan,
        warnings,
        encoder_fell_back: sel.fell_back,
    })
}

/// How the source's Dolby Vision metadata goes onto the render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoviPlan {
    pub conversion: Conversion,
    /// Base-layer compatibility id of the output.
    pub bl_compat_id: u8,
    /// In the source's coded orientation.
    pub geometry: Geometry,
    pub fps_num: u32,
    pub fps_den: u32,
    /// The picture is turned at decode; active-area offsets can't follow.
    pub rotated: bool,
}

/// Whether the source's Dolby Vision enhancement layer is merged into its
/// picture before anything else. Every output gets it, also without Dolby
/// Vision: it is part of the source's picture that the base layer lacks.
pub fn merges_enhancement_layer(info: &MediaInfo) -> bool {
    let v = &info.video;
    v.dovi.is_some_and(|d| {
        d.profile == 7 && d.fel && d.rpu_present && d.el_present && d.bl_present
    }) && v.pix_fmt.starts_with("yuv420p10")
        && v.width.is_multiple_of(2)
        && v.height.is_multiple_of(2)
        // The layers would have to be turned before they are merged.
        && v.rotation % 360 == 0
}

/// What the output looks like without the dynamic metadata.
pub fn base_picture(info: &MediaInfo) -> &'static str {
    match info.video.color.transfer {
        TransferCharacteristic::Pq => "HDR10",
        TransferCharacteristic::Hlg => "HLG",
        _ => "SDR",
    }
}

/// Whether the render can keep the source's Dolby Vision, else why not (only
/// meaningful for a source that has it). Every output frame must show exactly
/// one source frame, in order.
pub fn dolby_vision(
    info: &MediaInfo,
    spec: &JobSpec,
    plan: &RenderPlan,
) -> Result<DoviPlan, String> {
    let v = &info.video;
    let dovi = v
        .dovi
        .ok_or("the source has no Dolby Vision configuration record")?;
    if !dovi.rpu_present || !dovi.bl_present {
        return Err("the source's video stream lacks the base picture or the metadata".into());
    }
    let (conversion, bl_compat_id) = match (dovi.profile, dovi.bl_compat_id) {
        (7, _) => (Conversion::To81, 1),
        (8, id @ (1 | 2 | 4)) => (Conversion::Keep, id),
        (5, _) => return Err("profile 5 has no HDR10 or SDR base picture".into()),
        (8, id) => return Err(format!("profile 8.{id} isn't supported")),
        (p, _) => return Err(format!("profile {p} isn't supported")),
    };
    if spec.output.codec != VideoCodec::Hevc10 {
        return Err("Dolby Vision is kept only with HEVC output".into());
    }
    // FFmpeg's MOV muxer leaves out the DOVI configuration record.
    if spec.output.container == Container::Mov {
        return Err("MOV can't store it; choose MP4 or MKV".into());
    }
    let pipe = &spec.pipeline;
    if pipe.slow_motion().is_some() {
        return Err("not with slow motion".into());
    }
    if pipe.get(StageKind::Interpolate).is_some() {
        return Err("not with frame interpolation".into());
    }
    if plan.decode.deinterlace == Some(true) {
        return Err("not when deinterlacing to one frame per field".into());
    }
    let conform = plan.decode.conform_rate;
    let near = |r: Rational, tolerance: f64| {
        (r.as_f64() - conform.as_f64()).abs() <= conform.as_f64() * tolerance
    };
    if plan.encode.rate != conform
        || !near(v.r_frame_rate, 0.0005)
        || (v.avg_frame_rate.is_valid() && !near(v.avg_frame_rate, 0.005))
    {
        return Err("the frame rate is converted".into());
    }
    let transfer = v.color.transfer;
    let fits = match bl_compat_id {
        1 => transfer == TransferCharacteristic::Pq,
        4 => transfer == TransferCharacteristic::Hlg,
        _ => !v.color.is_hdr(),
    };
    if !fits || plan.encode.color.transfer != transfer {
        return Err("the picture's transfer doesn't match the Dolby Vision profile".into());
    }
    let (out_w, out_h) = (plan.encode.width, plan.encode.height);
    // The encoder pads odd sizes by a pixel.
    if !out_w.is_multiple_of(2) || !out_h.is_multiple_of(2) {
        return Err("the output picture needs padding".into());
    }
    let rotated = v.rotation % 360 != 0;
    if rotated && plan.decode.crop.is_some() {
        return Err("not when cropping a rotated video".into());
    }
    let (out_w, out_h) = if v.rotation % 180 != 0 {
        (out_h, out_w)
    } else {
        (out_w, out_h)
    };
    let rate = |n: i64| u32::try_from(n).ok().filter(|&n| n > 0);
    let (Some(fps_num), Some(fps_den)) = (rate(conform.num), rate(conform.den)) else {
        return Err("the frame rate is invalid".into());
    };
    Ok(DoviPlan {
        conversion,
        bl_compat_id,
        geometry: Geometry {
            src_w: v.width,
            src_h: v.height,
            crop: plan.decode.crop.map(|c| fs_dovi::Crop {
                x: c.x,
                y: c.y,
                w: c.width,
                h: c.height,
            }),
            out_w,
            out_h,
        },
        fps_num,
        fps_den,
        rotated,
    })
}

/// The source frame shown by output frame 0, after checking that the next
/// `rendered` source frames are the ones the decoder gave: all of them for a
/// whole clip, and evenly spaced at the render's rate. `first_shown_s` is when
/// the decoder's first frame shows on the source's timeline, as FFmpeg reports
/// it (see [`crate::seek::first_frame_s`]): near frame boundaries only FFmpeg
/// knows which frame it starts at.
pub fn dolby_vision_first_frame(
    src: &SourceRpus,
    decode: &DecodePlan,
    dv: &DoviPlan,
    rendered: usize,
    first_shown_s: f64,
) -> Result<usize, String> {
    let frame_ns = 1e9 * f64::from(dv.fps_den) / f64::from(dv.fps_num);
    let off = |f: &fs_dovi::SourceFrame| (f.pts_ns as f64 - first_shown_s * 1e9).abs();
    let k0 = src
        .frames
        .iter()
        .enumerate()
        .min_by(|a, b| off(a.1).total_cmp(&off(b.1)))
        .filter(|(_, f)| off(f) < frame_ns / 2.0)
        .map(|(k, _)| k)
        .ok_or("the decoder's first frame isn't in the source")?;
    let trimmed = decode.trim_start_s > 0.0 || decode.frame_limit.is_some();
    let available = src.frames.len();
    let end = k0.saturating_add(rendered);
    if end > available || (!trimmed && end != available) {
        return Err(format!(
            "{rendered} frames were rendered but the source has {available}"
        ));
    }
    let frames = &src.frames[k0..end];
    let even = frames.iter().enumerate().all(|(j, f)| {
        let at = (f.pts_ns - frames[0].pts_ns) as f64;
        (at - j as f64 * frame_ns).abs() < frame_ns / 2.0
    });
    if !even {
        return Err("the source's frames aren't evenly spaced".into());
    }
    Ok(k0)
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
                        ai_strength: None,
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
                        ai_strength: Some(0.6),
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
        assert!(
            matches!(
                p.engine.stages[0],
                StageConfig::Upscale {
                    scale: 2,
                    ai_strength: Some(0.6),
                    ..
                }
            ),
            "the engine gets the AI strength: {:?}",
            p.engine.stages[0]
        );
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

    /// A 3840×2160 23.976 fps PQ source with the given Dolby Vision profile.
    fn dv_info(profile: u8, compat: u8) -> MediaInfo {
        let json = format!(
            r#"{{"streams":[{{"index":0,"codec_type":"video","codec_name":"hevc","width":3840,
              "height":2160,"pix_fmt":"yuv420p10le","r_frame_rate":"24000/1001",
              "avg_frame_rate":"24000/1001","color_transfer":"smpte2084",
              "color_primaries":"bt2020","color_space":"bt2020nc","side_data_list":[
              {{"side_data_type":"DOVI configuration record","dv_profile":{profile},"dv_level":6,
              "rpu_present_flag":1,"el_present_flag":0,"bl_present_flag":1,
              "dv_bl_signal_compatibility_id":{compat}}}]}}],
              "format":{{"format_name":"matroska","duration":"10"}}}}"#
        );
        crate::probe::parse_streams(&json, "/in.mkv").expect("parse")
    }

    fn dv_spec(codec: VideoCodec, extra: Option<StageConfig>, rate: FrameRate) -> JobSpec {
        let mut stages = vec![StageConfig::Upscale {
            model: ModelRef::bundled("realesr-general-x4v3"),
            scale: 2,
            denoise: None,
            ai_strength: None,
        }];
        stages.extend(extra);
        JobSpec {
            input: "/in.mkv".into(),
            pipeline: PipelineSpec {
                stages,
                output_size: None,
                frame_rate: rate,
            },
            output: OutputSpec {
                path: "/out.mkv".into(),
                codec,
                container: Container::Mkv,
                quality: 20,
                encoder: EncoderPreference::Auto,
            },
            device: None,
            trim: None,
            crop: None,
        }
    }

    fn dv_compile(info: &MediaInfo, spec: &JobSpec) -> Planned {
        let env = EncoderEnv {
            os: Os::Linux,
            vendor: None,
            usable: ["libsvtav1".to_owned(), "libx265".to_owned()].into(),
            vaapi_device: None,
        };
        let analysis = AnalysisReport {
            conform_rate: Rational::new(24000, 1001),
            vfr_ratio: 0.0,
            is_vfr: false,
            field_order: FieldOrder::Progressive,
            scene_cuts: vec![],
            total_frames: 240,
        };
        compile(&PlanInputs {
            info,
            analysis: &analysis,
            spec,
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
    }

    #[test]
    fn warns_only_when_hdr10_metadata_cant_be_carried() {
        let mut info = dv_info(8, 1);
        info.video.color.content_light = Some(ContentLightLevel {
            max_cll: 1000,
            max_fall: 400,
        });
        let analysis = AnalysisReport {
            conform_rate: Rational::new(24000, 1001),
            vfr_ratio: 0.0,
            is_vfr: false,
            field_order: FieldOrder::Progressive,
            scene_cuts: vec![],
            total_frames: 240,
        };
        let warned = |codec, encoder: &str| {
            let spec = dv_spec(codec, None, FrameRate::Multiply);
            let env = EncoderEnv {
                os: Os::MacOs,
                vendor: Some(fs_types::Vendor::Apple),
                usable: [encoder.to_owned()].into(),
                vaapi_device: None,
            };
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
            .expect("plan");
            p.warnings
                .iter()
                .any(|w| w.0 == WarningCode::HdrStaticMetadataTagsOnly)
        };
        assert!(warned(VideoCodec::ProRes422Hq, "prores_videotoolbox"));
        assert!(!warned(VideoCodec::Hevc10, "hevc_videotoolbox"));
    }

    fn dv_warnings(p: &Planned) -> Vec<&str> {
        p.warnings
            .iter()
            .filter(|w| w.0 == WarningCode::DynamicHdrStripped)
            .map(|w| w.1.as_str())
            .collect()
    }

    #[test]
    fn dolby_vision_is_kept_or_dropped() {
        let hevc = dv_spec(VideoCodec::Hevc10, None, FrameRate::Multiply);
        let p81 = dv_info(8, 1);
        let p = dv_compile(&p81, &hevc);
        assert!(dv_warnings(&p).is_empty(), "{:?}", p.warnings);
        let dv = dolby_vision(&p81, &hevc, &p.plan).expect("kept");
        assert_eq!((dv.conversion, dv.bl_compat_id), (Conversion::Keep, 1));
        assert_eq!((dv.fps_num, dv.fps_den), (24000, 1001));

        let p7 = dv_info(7, 6);
        let p = dv_compile(&p7, &hevc);
        let dv = dolby_vision(&p7, &hevc, &p.plan).expect("kept");
        assert_eq!((dv.conversion, dv.bl_compat_id), (Conversion::To81, 1));

        let dropped = |info: &MediaInfo, spec: &JobSpec, why: &str| {
            let p = dv_compile(info, spec);
            let e = dolby_vision(info, spec, &p.plan).expect_err(why);
            assert!(e.contains(why), "{e}");
            let w = dv_warnings(&p);
            assert!(w.len() == 1 && w[0].contains(why), "{w:?}");
        };
        let av1 = dv_spec(VideoCodec::Av1, None, FrameRate::Multiply);
        dropped(&p81, &av1, "only with HEVC");
        let rife = Some(StageConfig::Interpolate {
            model: ModelRef::bundled("rife-v4.25"),
            factor: 2,
            scene_threshold: 10.0,
        });
        let twice = dv_spec(VideoCodec::Hevc10, rife.clone(), FrameRate::Multiply);
        dropped(&p81, &twice, "interpolation");
        let slow = dv_spec(
            VideoCodec::Hevc10,
            rife,
            FrameRate::SlowMotion { factor: 4 },
        );
        dropped(&p81, &slow, "slow motion");
        let mut fields = hevc.clone();
        fields
            .pipeline
            .stages
            .insert(0, StageConfig::Deinterlace { send_field: true });
        dropped(&p81, &fields, "per field");
        let mut mov = hevc.clone();
        mov.output.container = Container::Mov;
        dropped(&p81, &mov, "MOV");
        dropped(&dv_info(5, 0), &hevc, "profile 5");
        dropped(&dv_info(8, 4), &hevc, "transfer");
        let mut converted = p81.clone();
        converted.video.r_frame_rate = Rational::new(30, 1);
        dropped(&converted, &hevc, "frame rate");
    }

    #[test]
    fn a_full_enhancement_layer_is_merged_into_every_output() {
        let fel = || {
            let mut info = dv_info(7, 6);
            let dovi = info.video.dovi.as_mut().expect("record");
            dovi.el_present = true;
            dovi.fel = true;
            info
        };
        let merges = |info: &MediaInfo, codec: VideoCodec| {
            let p = dv_compile(info, &dv_spec(codec, None, FrameRate::Multiply));
            p.plan.decode.enhancement
        };
        // It is part of the picture, whether Dolby Vision is kept or not.
        assert!(merges(&fel(), VideoCodec::Hevc10));
        assert!(merges(&fel(), VideoCodec::Av1));

        let not_with = |change: fn(&mut VideoStream, &mut DoviInfo)| {
            let mut info = fel();
            let mut dovi = info.video.dovi.expect("record");
            change(&mut info.video, &mut dovi);
            info.video.dovi = Some(dovi);
            assert!(!merges(&info, VideoCodec::Hevc10));
        };
        not_with(|_, dovi| dovi.fel = false);
        not_with(|_, dovi| dovi.el_present = false);
        not_with(|video, _| video.pix_fmt = "yuv420p".into());
        not_with(|video, _| video.rotation = 90);
    }

    #[test]
    fn dolby_vision_geometry_follows_crop_and_rotation() {
        let info = dv_info(8, 1);
        let mut spec = dv_spec(VideoCodec::Hevc10, None, FrameRate::Multiply);
        spec.crop = Some(Crop {
            x: 0,
            y: 280,
            width: 3840,
            height: 1600,
        });
        let p = dv_compile(&info, &spec);
        let dv = dolby_vision(&info, &spec, &p.plan).expect("kept");
        assert_eq!(
            dv.geometry,
            Geometry {
                src_w: 3840,
                src_h: 2160,
                crop: Some(fs_dovi::Crop {
                    x: 0,
                    y: 280,
                    w: 3840,
                    h: 1600
                }),
                out_w: 7680,
                out_h: 3200,
            }
        );

        let mut turned = info.clone();
        turned.video.rotation = 90;
        let mut spec = dv_spec(VideoCodec::Hevc10, None, FrameRate::Multiply);
        let p = dv_compile(&turned, &spec);
        let dv = dolby_vision(&turned, &spec, &p.plan).expect("kept");
        assert!(dv.rotated);
        assert_eq!((p.plan.encode.width, p.plan.encode.height), (4320, 7680));
        assert_eq!((dv.geometry.out_w, dv.geometry.out_h), (7680, 4320));
        spec.crop = Some(Crop {
            x: 0,
            y: 0,
            width: 2000,
            height: 2000,
        });
        let p = dv_compile(&turned, &spec);
        let e = dolby_vision(&turned, &spec, &p.plan).expect_err("rotated crop");
        assert!(e.contains("rotated"), "{e}");
    }

    #[test]
    fn dolby_vision_with_hdr10_plus() {
        let mut info = dv_info(8, 1);
        info.video.hdr10_plus = true;
        let spec = dv_spec(VideoCodec::Hevc10, None, FrameRate::Multiply);
        let p = dv_compile(&info, &spec);
        assert_eq!(
            dv_warnings(&p),
            ["HDR10+ dynamic metadata is dropped; Dolby Vision is kept"]
        );
        let p = dv_compile(&info, &dv_spec(VideoCodec::Av1, None, FrameRate::Multiply));
        assert_eq!(
            dv_warnings(&p),
            [
                "Dolby Vision is dropped: Dolby Vision is kept only with HEVC output. The output is HDR10"
            ]
        );
    }

    #[test]
    fn dolby_vision_frames_must_line_up() {
        let info = dv_info(8, 1);
        let spec = dv_spec(VideoCodec::Hevc10, None, FrameRate::Multiply);
        let mut p = dv_compile(&info, &spec).plan;
        let dv = dolby_vision(&info, &spec, &p).expect("kept");
        // Millisecond timestamps, as Matroska has them.
        let mut src = SourceRpus {
            frames: (0..48)
                .map(|i| fs_dovi::SourceFrame {
                    pts_ns: (i64::from(i) * 1001 + 12) / 24 * 1_000_000,
                    rpu: None,
                })
                .collect(),
        };
        let first = |src: &SourceRpus, p: &RenderPlan, n, at| {
            dolby_vision_first_frame(src, &p.decode, &dv, n, at)
        };
        p.decode.frame_limit = None;
        assert_eq!(first(&src, &p, 48, 0.0), Ok(0));
        assert!(
            first(&src, &p, 47, 0.0).is_err(),
            "the whole clip or nothing"
        );
        p.decode.trim_start_s = 0.5;
        p.decode.frame_limit = Some(24);
        // Frame 12 is at 0.5005 s (0.501 s in milliseconds).
        assert_eq!(first(&src, &p, 24, 0.5005), Ok(12));
        // FFmpeg's pick counts, even a frame later than the trim suggests.
        assert_eq!(first(&src, &p, 24, 0.5422), Ok(13));
        assert!(first(&src, &p, 24, 9.0).is_err(), "not a source frame");
        assert!(first(&src, &p, 37, 0.5005).is_err(), "past the end");
        // A dropped frame.
        src.frames.remove(20);
        assert!(first(&src, &p, 24, 0.5005).is_err());
    }
}
