//! ffprobe → [`MediaInfo`].
//!
//! Two probes:
//! 1. Container and streams (`-show_format -show_streams -show_chapters`).
//! 2. For PQ/HLG sources only: the first frame's side data, because HEVC
//!    carries mastering-display and content-light metadata in SEI messages,
//!    not in the stream headers.

use std::path::Path;
use std::process::Stdio;

use fs_dovi::MasterLight;
use fs_types::media::{
    AudioStream, ColorProfile, ContentLightLevel, DoviInfo, FieldOrder, MasteringDisplay,
    MediaInfo, Rational, SubtitleStream, VideoStream,
};
use serde_json::Value;

use crate::argv::{self, Argv};
use crate::color::{self, RawColorTags};
use crate::seek::{self, Seek};

#[derive(Debug, thiserror::Error)]
pub enum ProbeError {
    #[error("could not run ffprobe: {0}")]
    Spawn(#[from] std::io::Error),
    #[error("ffprobe failed: {0}")]
    Failed(String),
    #[error("ffprobe output is not valid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("no video stream found")]
    NoVideo,
}

pub fn streams_argv(input: &Path) -> Argv {
    let mut a = Argv::new();
    a.args(["-v", "error", "-print_format", "json"]);
    a.args(["-show_format", "-show_streams", "-show_chapters"]);
    a.arg(input);
    a
}

/// The metadata of the frames, or only the `keyframes`, in ffprobe's
/// `intervals`.
pub fn frame_side_data_argv(
    input: &Path,
    stream_index: u32,
    intervals: &str,
    keyframes: bool,
) -> Argv {
    let mut a = Argv::new();
    a.args(["-v", "error", "-print_format", "json"]);
    a.args(["-select_streams", &stream_index.to_string()]);
    if keyframes {
        a.args(["-skip_frame", "nokey"]);
    }
    a.args(["-read_intervals", intervals]);
    a.args(["-show_frames", "-show_entries", "frame=side_data_list"]);
    a.arg(input);
    a
}

/// Run the probes (all but the first only when needed).
pub fn probe(ffmpeg: &Path, ffprobe: &Path, input: &Path) -> Result<MediaInfo, ProbeError> {
    let run = |a: Argv| -> Result<String, ProbeError> {
        let out = fs_proc::command(ffprobe).args(a.as_slice()).output()?;
        if !out.status.success() {
            return Err(ProbeError::Failed(
                String::from_utf8_lossy(&out.stderr).trim().to_owned(),
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let mut info = parse_streams(&run(streams_argv(input))?, &input.to_string_lossy())?;
    let video = &mut info.video;
    if seek::is_loose(&info.format) {
        // A recording can begin in the middle of a group of pictures. FFmpeg
        // then gives the first packet's time, but no frame before the next
        // keyframe.
        let first = seek::first_frame_s(ffmpeg, input, video.index, &Seek::exact(0.0));
        video.start_time += first.unwrap_or(0.0).max(0.0);
    }
    if video.color.is_hdr() {
        let index = video.index;
        let frames = |intervals: &str, keyframes| {
            run(frame_side_data_argv(input, index, intervals, keyframes))
        };
        // An edit list can hide the frames of the first packets.
        if !apply_frame_side_data(video, &frames("%+#1", false)?)? {
            apply_frame_side_data(video, &frames("%+#120", true)?)?;
        }
        // The first frame's enhancement layer can be empty in a full one, too:
        // look at a few others.
        if let Some(dovi) = &mut video.dovi
            && (dovi.profile == 7 && dovi.el_present && !dovi.fel)
        {
            let spread = [0.1, 0.3, 0.5, 0.7, 0.9]
                .map(|part| format!("{:.3}%+#1", part * info.duration_s))
                .join(",");
            dovi.fel = any_residual(&frames(&spread, false)?)?;
        }
    }
    Ok(info)
}

fn s<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k)?.as_str()
}
fn num<T: std::str::FromStr>(v: &Value, k: &str) -> Option<T> {
    match v.get(k)? {
        Value::String(s) => s.parse().ok(),
        Value::Number(n) => n.to_string().parse().ok(),
        _ => None,
    }
}
fn language(v: &Value) -> Option<String> {
    v.get("tags")?
        .get("language")?
        .as_str()
        .filter(|l| *l != "und")
        .map(str::to_owned)
}
fn side_data(v: &Value) -> impl Iterator<Item = &Value> {
    v.get("side_data_list")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// Parse probe 1.
pub fn parse_streams(json: &str, path: &str) -> Result<MediaInfo, ProbeError> {
    let root: Value = serde_json::from_str(json)?;
    let streams = root
        .get("streams")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let format = root.get("format").cloned().unwrap_or(Value::Null);

    // First real video stream: skip cover art / attached pictures.
    let v = streams
        .iter()
        .find(|st| {
            s(st, "codec_type") == Some("video")
                && st
                    .get("disposition")
                    .and_then(|d| d.get("attached_pic"))
                    .and_then(Value::as_i64)
                    != Some(1)
        })
        .ok_or(ProbeError::NoVideo)?;

    let video = parse_video(v);
    let audio = streams
        .iter()
        .filter(|st| s(st, "codec_type") == Some("audio"))
        .map(|st| AudioStream {
            index: num(st, "index").unwrap_or(0),
            codec: s(st, "codec_name").unwrap_or("unknown").to_owned(),
            channels: num(st, "channels").unwrap_or(0),
            sample_rate: num(st, "sample_rate").unwrap_or(0),
            start_time: num(st, "start_time").unwrap_or(0.0),
            language: language(st),
        })
        .collect();
    let subtitles = streams
        .iter()
        .filter(|st| s(st, "codec_type") == Some("subtitle"))
        .map(|st| {
            let codec = s(st, "codec_name").unwrap_or("unknown").to_owned();
            SubtitleStream {
                index: num(st, "index").unwrap_or(0),
                bitmap: matches!(
                    codec.as_str(),
                    "hdmv_pgs_subtitle" | "dvd_subtitle" | "dvb_subtitle" | "xsub"
                ),
                codec,
                start_time: num(st, "start_time"),
                language: language(st),
            }
        })
        .collect();

    Ok(MediaInfo {
        path: path.to_owned(),
        format: s(&format, "format_name").unwrap_or("unknown").to_owned(),
        duration_s: num(&format, "duration").unwrap_or(0.0),
        size_bytes: num(&format, "size").unwrap_or(0),
        bit_rate: num(&format, "bit_rate"),
        start_time: num(&format, "start_time").unwrap_or(0.0),
        video,
        audio,
        subtitles,
        chapters: root
            .get("chapters")
            .and_then(Value::as_array)
            .map_or(0, |c| c.len() as u32),
    })
}

fn parse_video(v: &Value) -> VideoStream {
    let width = num(v, "width").unwrap_or(0);
    let height = num(v, "height").unwrap_or(0);
    let pix_fmt = s(v, "pix_fmt").unwrap_or("yuv420p").to_owned();
    let bit_depth = num::<u8>(v, "bits_per_raw_sample")
        .filter(|d| *d > 8)
        .unwrap_or_else(|| color::bit_depth_of(&pix_fmt));
    let tags = RawColorTags {
        primaries: s(v, "color_primaries"),
        transfer: s(v, "color_transfer"),
        matrix: s(v, "color_space"),
        range: s(v, "color_range"),
    };
    let color = color::resolve(
        &tags,
        width,
        height,
        bit_depth,
        color::is_rgb_pix_fmt(&pix_fmt),
    );

    let rotation = side_data(v)
        .find(|d| s(d, "side_data_type") == Some("Display Matrix"))
        .and_then(|d| num::<f64>(d, "rotation"))
        .or_else(|| v.get("tags").and_then(|t| num::<f64>(t, "rotate")))
        .map_or(0, |r| (r.round() as i32).rem_euclid(360));

    let dovi_record = side_data(v)
        .find(|d| s(d, "side_data_type").is_some_and(|t| t.starts_with("DOVI configuration")));
    let dolby_vision = dovi_record.is_some();
    let dovi = dovi_record.and_then(parse_dovi);

    let field_order = match s(v, "field_order") {
        Some("progressive") => FieldOrder::Progressive,
        Some("tt" | "tb") => FieldOrder::TopFirst,
        Some("bb" | "bt") => FieldOrder::BottomFirst,
        _ => FieldOrder::Unknown,
    };

    VideoStream {
        index: num(v, "index").unwrap_or(0),
        codec: s(v, "codec_name").unwrap_or("unknown").to_owned(),
        profile: s(v, "profile").map(str::to_owned),
        width,
        height,
        sample_aspect: s(v, "sample_aspect_ratio")
            .and_then(|r| Rational::parse(&r.replace(':', "/")))
            .unwrap_or(Rational::new(1, 1)),
        r_frame_rate: s(v, "r_frame_rate")
            .and_then(Rational::parse)
            .unwrap_or(Rational::new(0, 1)),
        avg_frame_rate: s(v, "avg_frame_rate")
            .and_then(Rational::parse)
            .unwrap_or(Rational::new(0, 1)),
        frame_count: num(v, "nb_frames"),
        start_time: num(v, "start_time").unwrap_or(0.0),
        pix_fmt,
        color,
        rotation,
        field_order,
        dolby_vision,
        dovi,
        hdr10_plus: false,
    }
}

fn parse_dovi(d: &Value) -> Option<DoviInfo> {
    let flag = |k: &str| num::<u8>(d, k) == Some(1);
    Some(DoviInfo {
        profile: num(d, "dv_profile")?,
        level: num(d, "dv_level").unwrap_or(0),
        rpu_present: flag("rpu_present_flag"),
        el_present: flag("el_present_flag"),
        bl_present: flag("bl_present_flag"),
        bl_compat_id: num(d, "dv_bl_signal_compatibility_id").unwrap_or(0),
        // Only the frames' own metadata tells (see `apply_frame_side_data`).
        fel: false,
    })
}

/// Whether a frame's Dolby Vision metadata adds a picture from the enhancement
/// layer. A minimal layer's values make every residual zero.
fn adds_residual(metadata: &Value) -> Option<bool> {
    if num::<u8>(metadata, "disable_residual_flag")? != 0 {
        return Some(false);
    }
    let one = 1u64.checked_shl(num(metadata, "coef_log2_denom")?)?;
    let is = |c: &Value, k: &str, n: u64| num::<u64>(c, k).map(|v| v == n);
    metadata
        .get("components")?
        .as_array()?
        .iter()
        .map(|c| {
            Some(
                !(is(c, "nlq_offset", 0)?
                    && is(c, "vdr_in_max", one)?
                    && is(c, "linear_deadzone_slope", 0)?
                    && is(c, "linear_deadzone_threshold", 0)?),
            )
        })
        .try_fold(false, |any, adds| Some(any | adds?))
}

/// Whether any of the frames has metadata that [`adds_residual`].
fn any_residual(json: &str) -> Result<bool, ProbeError> {
    let root: Value = serde_json::from_str(json)?;
    let frames = root.get("frames").and_then(Value::as_array);
    Ok(frames
        .into_iter()
        .flatten()
        .flat_map(side_data)
        .any(|d| adds_residual(d) == Some(true)))
}

/// Packets [`probe_layers`] reads: enough to get past a damaged first frame.
const LAYER_PROBE_PACKETS: u32 = 8;

/// Completes the probe of a source whose enhancement layer is to be merged
/// (`plan::merges_enhancement_layer`), from its first packets: the HDR10
/// values become those of the merged picture. If the layers can't be merged
/// after all, the source counts as one without a full layer, and the error
/// says why.
pub fn probe_layers(ffmpeg: &Path, info: &mut MediaInfo) -> Result<(), String> {
    let argv = argv::first_packets(Path::new(&info.path), info.video.index, LAYER_PROBE_PACKETS);
    let layers = fs_proc::command(ffmpeg)
        .args(argv.as_slice())
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("could not run ffmpeg: {e}"))
        .and_then(|out| fs_dovi::read_layer_info(out.stdout.as_slice()).map_err(|e| e.to_string()))
        .and_then(|layers| match layers.mergeable {
            true => Ok(layers),
            false => Err("the video stream doesn't hold it in a form that can be read".into()),
        });
    match layers {
        Ok(layers) => {
            if let Some(master) = &layers.master {
                apply_master(&mut info.video.color, master);
            }
            Ok(())
        }
        Err(e) => {
            if let Some(dovi) = &mut info.video.dovi {
                dovi.fel = false;
            }
            Err(e)
        }
    }
}

/// The HDR10 values of the merged picture. The source's own describe its base
/// layer, which is often mastered for a darker display.
fn apply_master(color: &mut ColorProfile, master: &MasterLight) {
    let brighter = color
        .mastering
        .is_some_and(|m| master.max_luminance > m.max_luminance);
    if let Some(m) = &mut color.mastering {
        m.max_luminance = master.max_luminance;
        m.min_luminance = master.min_luminance;
    }
    match master.light {
        Some(l) => {
            color.content_light = Some(ContentLightLevel {
                max_cll: l.max_cll.into(),
                max_fall: l.max_fall.into(),
            });
        }
        // Unknown is better than the base layer's, which is too low.
        None if brighter => color.content_light = None,
        None => {}
    }
}

/// The first frame's time in `showinfo`'s log (see `argv::first_frame`).
pub fn showinfo_pts_time(stderr: &str) -> Option<f64> {
    stderr.lines().find_map(|l| {
        let (_, rest) = l.split_once("Parsed_showinfo")?.1.split_once("pts_time:")?;
        rest.split_whitespace().next()?.parse().ok()
    })
}

/// The first packets and the frames decoded from them, to see whether the
/// decoder skips pictures at the start of the stream.
pub fn leading_frames_argv(input: &Path, stream_index: u32) -> Argv {
    let mut a = Argv::new();
    a.args(["-v", "error", "-print_format", "json"]);
    a.args([
        "-select_streams",
        &stream_index.to_string(),
        "-read_intervals",
        "%+#32",
    ]);
    a.args([
        "-show_packets",
        "-show_frames",
        "-show_entries",
        "packet=pts_time:frame=best_effort_timestamp_time",
    ]);
    a.arg(input);
    a
}

/// Whether some of the first packets show before the first decoded frame (an
/// edit list, or leading pictures of an open GOP): source frame `j` is then
/// not decoded frame `j`. `None` if the output can't tell.
pub fn skips_leading_frames(json: &str) -> Option<bool> {
    let root: Value = serde_json::from_str(json).ok()?;
    // ffprobe lists both kinds in one array when both are asked for.
    let entries = root.get("packets_and_frames")?.as_array()?;
    let kind = |e: &Value, k: &str| s(e, "type") == Some(k);
    let mut packets = entries.iter().filter(|e| kind(e, "packet")).peekable();
    packets.peek()?;
    let Some(frame) = entries.iter().find(|e| kind(e, "frame")) else {
        // Not one of the first packets gave a picture.
        return Some(true);
    };
    let first_frame: f64 = num(frame, "best_effort_timestamp_time")?;
    Some(
        packets
            .filter_map(|e| num::<f64>(e, "pts_time"))
            .any(|pts| pts < first_frame - 0.0005),
    )
}

/// `"34000/50000"` → value scaled by `unit` (e.g. 50 000 for chromaticity).
fn scaled(d: &Value, k: &str, unit: f64) -> Option<u32> {
    let r = s(d, k)?;
    let (n, den) = r.split_once('/').unwrap_or((r, "1"));
    let x = n.parse::<f64>().ok()? / den.parse::<f64>().ok()?;
    Some((x * unit).round() as u32)
}

/// Parse probe 2: mastering display, content light, HDR10+, DV RPU. `false`
/// if it holds no frame.
pub fn apply_frame_side_data(video: &mut VideoStream, json: &str) -> Result<bool, ProbeError> {
    let root: Value = serde_json::from_str(json)?;
    let Some(frame) = root
        .get("frames")
        .and_then(Value::as_array)
        .and_then(|f| f.first())
    else {
        return Ok(false);
    };
    for d in side_data(frame) {
        match s(d, "side_data_type").unwrap_or_default() {
            "Mastering display metadata" => {
                let xy = |c: &str| -> Option<[u32; 2]> {
                    Some([
                        scaled(d, &format!("{c}_x"), 50_000.0)?,
                        scaled(d, &format!("{c}_y"), 50_000.0)?,
                    ])
                };
                if let (Some(red), Some(green), Some(blue), Some(white), Some(max), Some(min)) = (
                    xy("red"),
                    xy("green"),
                    xy("blue"),
                    xy("white_point"),
                    scaled(d, "max_luminance", 10_000.0),
                    scaled(d, "min_luminance", 10_000.0),
                ) {
                    video.color.mastering = Some(MasteringDisplay {
                        red,
                        green,
                        blue,
                        white,
                        max_luminance: max,
                        min_luminance: min,
                    });
                }
            }
            "Content light level metadata" => {
                video.color.content_light = Some(ContentLightLevel {
                    max_cll: num(d, "max_content").unwrap_or(0),
                    max_fall: num(d, "max_average").unwrap_or(0),
                });
            }
            t if t.starts_with("HDR Dynamic Metadata SMPTE2094-40") => video.hdr10_plus = true,
            t if t.starts_with("Dolby Vision") => {
                video.dolby_vision = true;
                if let Some(dovi) = &mut video.dovi
                    && dovi.profile == 7
                    && adds_residual(d) == Some(true)
                {
                    dovi.fel = true;
                }
            }
            _ => {}
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_types::media::{MatrixCoefficients, TransferCharacteristic};

    const HDR_STREAMS: &str = r#"{
      "streams": [
        { "index": 0, "codec_type": "video", "codec_name": "mjpeg", "width": 600, "height": 600,
          "pix_fmt": "yuvj420p", "disposition": { "attached_pic": 1 } },
        { "index": 1, "codec_type": "video", "codec_name": "hevc", "profile": "Main 10",
          "width": 3840, "height": 2160, "pix_fmt": "yuv420p10le", "sample_aspect_ratio": "1:1",
          "r_frame_rate": "24000/1001", "avg_frame_rate": "24000/1001", "start_time": "0.042000",
          "color_range": "tv", "color_space": "bt2020nc", "color_transfer": "smpte2084",
          "color_primaries": "bt2020", "field_order": "progressive", "nb_frames": "1000",
          "side_data_list": [
            { "side_data_type": "Display Matrix", "rotation": -90 },
            { "side_data_type": "DOVI configuration record", "dv_profile": 8 }
          ] },
        { "index": 2, "codec_type": "audio", "codec_name": "eac3", "channels": 6,
          "sample_rate": "48000", "start_time": "0.000000", "tags": { "language": "eng" } },
        { "index": 3, "codec_type": "subtitle", "codec_name": "hdmv_pgs_subtitle", "tags": { "language": "und" } }
      ],
      "chapters": [ {}, {} ],
      "format": { "format_name": "matroska,webm", "duration": "41.708000", "size": "123456789",
                  "bit_rate": "23680000", "start_time": "0.000000" }
    }"#;

    const HDR_FRAME: &str = r#"{ "frames": [ { "side_data_list": [
        { "side_data_type": "Mastering display metadata",
          "red_x": "34000/50000", "red_y": "16000/50000", "green_x": "13250/50000", "green_y": "34500/50000",
          "blue_x": "7500/50000", "blue_y": "3000/50000", "white_point_x": "15635/50000", "white_point_y": "16450/50000",
          "min_luminance": "50/10000", "max_luminance": "10000000/10000" },
        { "side_data_type": "Content light level metadata", "max_content": 1000, "max_average": 400 },
        { "side_data_type": "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)" }
    ] } ] }"#;

    #[test]
    fn parses_hdr_source() {
        let mut info = parse_streams(HDR_STREAMS, "/x.mkv").expect("parse");
        let v = &info.video;
        assert_eq!(v.index, 1, "cover art skipped");
        assert_eq!(v.color.transfer, TransferCharacteristic::Pq);
        assert_eq!(v.color.matrix, MatrixCoefficients::Bt2020Nc);
        assert_eq!(v.color.bit_depth, 10);
        assert_eq!(v.rotation, 270);
        assert!(v.dolby_vision);
        assert_eq!(v.frame_count, Some(1000));
        assert_eq!(info.audio[0].language.as_deref(), Some("eng"));
        assert!(info.subtitles[0].bitmap && info.subtitles[0].language.is_none());
        assert_eq!(info.chapters, 2);

        assert!(!apply_frame_side_data(&mut info.video, r#"{"frames": []}"#).expect("no frame"));
        assert_eq!(info.video.color.mastering, None);
        assert!(apply_frame_side_data(&mut info.video, HDR_FRAME).expect("frame"));
        let md = info.video.color.mastering.expect("mdcv");
        assert_eq!(md.red, [34000, 16000]);
        assert_eq!(md.white, [15635, 16450]);
        assert_eq!((md.max_luminance, md.min_luminance), (10_000_000, 50));
        assert_eq!(
            info.video.color.content_light.map(|c| c.max_cll),
            Some(1000)
        );
        assert!(info.video.hdr10_plus);
    }

    #[test]
    fn parses_the_dovi_record() {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"hevc",
          "width":3840,"height":2160,"pix_fmt":"yuv420p10le","side_data_list":[
          {"side_data_type":"DOVI configuration record","dv_version_major":1,"dv_profile":7,
           "dv_level":6,"rpu_present_flag":1,"el_present_flag":1,"bl_present_flag":1,
           "dv_bl_signal_compatibility_id":6}]}],"format":{}}"#;
        let v = parse_streams(json, "/x.mkv").expect("parse").video;
        assert!(v.dolby_vision);
        assert_eq!(
            v.dovi,
            Some(DoviInfo {
                profile: 7,
                level: 6,
                rpu_present: true,
                el_present: true,
                bl_present: true,
                bl_compat_id: 6,
                fel: false,
            })
        );
        // Stored data from before the field loads.
        let mut old = serde_json::to_value(&v).expect("json");
        old.as_object_mut().expect("object").remove("dovi");
        let back: VideoStream = serde_json::from_value(old).expect("load");
        assert_eq!(back.dovi, None);
    }

    #[test]
    fn tells_a_full_enhancement_layer_from_a_minimal_one() {
        let fel = |profile: u8, disabled: u8, last: &str| {
            let mut video = parse_streams(
                &format!(
                    r#"{{"streams":[{{"index":0,"codec_type":"video","side_data_list":[
                    {{"side_data_type":"DOVI configuration record","dv_profile":{profile},
                      "rpu_present_flag":1,"el_present_flag":1,"bl_present_flag":1}}]}}]}}"#
                ),
                "/x.mkv",
            )
            .expect("streams")
            .video;
            let zero = r#"{"nlq_offset":0,"vdr_in_max":8388608,
                "linear_deadzone_slope":0,"linear_deadzone_threshold":0}"#;
            let frame = format!(
                r#"{{"frames":[{{"side_data_list":[{{"side_data_type":"Dolby Vision RPU Data"}},
                {{"side_data_type":"Dolby Vision Metadata","coef_log2_denom":23,
                  "disable_residual_flag":{disabled},"components":[{zero},{zero},{last}]}}]}}]}}"#
            );
            apply_frame_side_data(&mut video, &frame).expect("frame");
            assert!(video.dolby_vision);
            video.dovi.expect("record").fel
        };
        let zero = r#"{"nlq_offset":0,"vdr_in_max":8388608,
            "linear_deadzone_slope":0,"linear_deadzone_threshold":0}"#;
        let some = r#"{"nlq_offset":300,"vdr_in_max":500000,
            "linear_deadzone_slope":1000,"linear_deadzone_threshold":0}"#;
        assert!(fel(7, 0, some));
        assert!(!fel(7, 0, zero), "minimal layer");
        assert!(!fel(7, 1, some), "residual switched off");
        assert!(!fel(8, 0, some), "not profile 7");
        // Metadata without the values (or with other names) says nothing.
        assert!(!fel(7, 0, r#"{"pivots":"0 1023"}"#));

        // Frames from further into the file.
        let frame = |c: &str| {
            format!(
                r#"{{"side_data_list":[{{"side_data_type":"Dolby Vision Metadata",
                "coef_log2_denom":23,"disable_residual_flag":0,"components":[{c},{c},{c}]}}]}}"#
            )
        };
        let any = |list: &[&str]| {
            let frames: Vec<_> = list.iter().map(|c| frame(c)).collect();
            any_residual(&format!(r#"{{"frames":[{}]}}"#, frames.join(","))).expect("frames")
        };
        assert!(any(&[zero, zero, some]));
        assert!(!any(&[zero, zero]));
        assert!(!any(&[]));
    }

    #[test]
    fn the_merged_picture_has_its_masters_light_levels() {
        let display = |max: u32| MasteringDisplay {
            red: [34000, 16000],
            green: [13250, 34500],
            blue: [7500, 3000],
            white: [15635, 16450],
            max_luminance: max,
            min_luminance: 50,
        };
        let base = |max: Option<u32>| ColorProfile {
            mastering: max.map(display),
            content_light: Some(ContentLightLevel {
                max_cll: 900,
                max_fall: 300,
            }),
            ..color::resolve(&RawColorTags::default(), 3840, 2160, 10, false)
        };
        let master = |max: u32, light: Option<(u16, u16)>| MasterLight {
            max_luminance: max,
            min_luminance: 1,
            light: light.map(|(max_cll, max_fall)| fs_dovi::LightLevel { max_cll, max_fall }),
        };
        let apply = |mut c: ColorProfile, m: MasterLight| {
            apply_master(&mut c, &m);
            (
                c.mastering
                    .map(|d| (d.max_luminance, d.min_luminance, d.red)),
                c.content_light.map(|l| (l.max_cll, l.max_fall)),
            )
        };
        let red = [34000, 16000];
        let (nits_1000, nits_4000) = (10_000_000, 40_000_000);
        assert_eq!(
            apply(base(Some(nits_1000)), master(nits_4000, Some((3500, 700)))),
            (Some((nits_4000, 1, red)), Some((3500, 700)))
        );
        // Without light levels of its own, the base layer's are too low.
        assert_eq!(
            apply(base(Some(nits_1000)), master(nits_4000, None)),
            (Some((nits_4000, 1, red)), None)
        );
        assert_eq!(
            apply(base(Some(nits_1000)), master(nits_1000, None)),
            (Some((nits_1000, 1, red)), Some((900, 300)))
        );
        // No display to correct: its primaries aren't known.
        assert_eq!(
            apply(base(None), master(nits_4000, Some((3500, 700)))),
            (None, Some((3500, 700)))
        );
    }

    #[test]
    fn reads_showinfo_pts_time() {
        let log = "[Parsed_showinfo_0 @ 0x55d0] config in time_base: 1/1000, frame_rate: 24000/1001\n\
            [Parsed_showinfo_0 @ 0x55d0] n:   0 pts:   2044 pts_time:2.044   duration:     42 \
            duration_time:0.042   fmt:yuv420p10le cl:left sar:1/1 s:256x144 i:P iskey:0 type:B\n";
        assert_eq!(showinfo_pts_time(log), Some(2.044));
        assert_eq!(
            showinfo_pts_time("[Parsed_showinfo_0 @ 0x1] n: 0 pts: NOPTS pts_time:NOPTS"),
            None
        );
        assert_eq!(
            showinfo_pts_time("frame=    1 fps=0.0 time=00:00:00.04"),
            None
        );
    }

    #[test]
    fn sees_skipped_leading_frames() {
        let out = |first: &str| {
            format!(
                r#"{{"packets_and_frames":[{{"type":"packet","pts_time":"-0.040000"}},
                {{"type":"packet","pts_time":"0.000000"}},
                {{"type":"frame","best_effort_timestamp_time":"{first}"}}]}}"#
            )
        };
        assert_eq!(skips_leading_frames(&out("-0.040000")), Some(false));
        assert_eq!(skips_leading_frames(&out("0.000000")), Some(true));
        assert_eq!(skips_leading_frames("{}"), None);
        let no_frame = r#"{"packets_and_frames":[{"type":"packet","pts_time":"-3.0"}]}"#;
        assert_eq!(skips_leading_frames(no_frame), Some(true));
    }

    #[test]
    fn no_video_is_an_error() {
        let j = r#"{"streams":[{"index":0,"codec_type":"audio"}],"format":{}}"#;
        assert!(matches!(
            parse_streams(j, "a.flac"),
            Err(ProbeError::NoVideo)
        ));
    }
}
