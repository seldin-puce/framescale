//! Final mux: AI video + original audio/subtitles/chapters/metadata.
//!
//! Audio is never decoded (`-c:a copy`) when the container accepts the codec,
//! so samples and timestamps stay bit-exact. The only timing correction is when
//! the source's video and its other tracks start, applied with `-itsoffset`.

use std::path::Path;

use fs_types::WarningCode;
use fs_types::media::{MediaInfo, SubtitleStream};
use fs_types::pipeline::{Container, VideoCodec};

use crate::argv::Argv;
use crate::seek;

#[derive(Debug, Clone, PartialEq)]
pub struct MuxPlan {
    pub argv: Argv,
    pub warnings: Vec<(WarningCode, String)>,
}

fn audio_copy_ok(container: Container, codec: &str) -> bool {
    match container {
        Container::Mkv => true,
        Container::Mp4 => matches!(
            codec,
            "aac" | "mp3" | "ac3" | "eac3" | "opus" | "flac" | "alac"
        ),
        Container::Mov => {
            matches!(codec, "aac" | "alac" | "mp3" | "ac3" | "eac3") || codec.starts_with("pcm_")
        }
    }
}

fn is_text_sub(codec: &str) -> bool {
    matches!(
        codec,
        "subrip" | "srt" | "ass" | "ssa" | "mov_text" | "webvtt" | "text"
    )
}

/// Offset of the first video frame relative to the container start. Our
/// rendered video starts at 0, so it has to be shifted by this to keep sync.
pub fn video_offset(source: &MediaInfo) -> f64 {
    (source.video.start_time - source.start_time).max(0.0)
}

/// How much too early FFmpeg would place the source's tracks, of which the
/// first starts at one of `starts`, when it reads from `from_s` on: in a loose
/// format its clock starts with the tracks that are read, not with the file.
fn tracks_offset(source: &MediaInfo, starts: impl Iterator<Item = f64>, from_s: f64) -> f64 {
    if !seek::is_loose(&source.format) {
        return 0.0;
    }
    // A time before the file's start stands for an unknown one.
    let known = starts
        .map(|s| s - source.start_time)
        .filter(|s| *s > -0.001);
    let first = known.fold(f64::INFINITY, f64::min);
    if first.is_finite() {
        (first - from_s).max(0.0)
    } else {
        0.0
    }
}

/// Bitstream filters that cut a subtitle track to a trimmed part: drop lines
/// that ended before it, and shorten those that run into or out of it.
/// Otherwise one that is still shown at the end makes the file longer.
fn cut_lines(duration_s: f64) -> String {
    format!(
        "noise=drop=lte(pts+d\\,0),setts=pts=max(PTS\\,0):dts=max(DTS\\,0):\
         duration=min(PTS+DURATION\\,{duration_s:.6}/TB)-max(PTS\\,0)"
    )
}

/// What a subtitle track becomes in this container, if it can hold it.
fn subtitle_codec(container: Container, sub: &SubtitleStream) -> Option<&'static str> {
    match container {
        Container::Mkv => Some("copy"),
        _ if !sub.bitmap && is_text_sub(&sub.codec) => Some("mov_text"),
        _ => None,
    }
}

/// What the rendered video covers of the source.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Span {
    /// Trim: the video starts this many seconds after the source's first
    /// video frame and lasts `duration_s`.
    pub trim: Option<(f64, f64)>,
    /// Slow motion: the video is longer than the source, so its audio,
    /// subtitles and chapters can't go with it.
    pub slow_motion: bool,
}

pub fn plan(
    video: &Path,
    source: &MediaInfo,
    container: Container,
    codec: VideoCodec,
    span: Span,
    dolby_vision: bool,
    out: &Path,
) -> MuxPlan {
    let mut warnings = Vec::new();
    let mut a = Argv::new();
    a.args([
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-y", // the output is our own `.part`; a crashed attempt may have left one
        "-loglevel",
        "warning",
        "-progress",
        "pipe:1",
    ]);
    let shift = |a: &mut Argv, offset: f64| {
        if offset > 0.0005 {
            a.args(["-itsoffset", &format!("{offset:.6}")]);
        }
    };
    let offset = video_offset(source);
    // The source is read from the trimmed part's first frame, so both inputs
    // start at 0 together.
    let from_s = match span.trim {
        Some((start, _)) => offset + start,
        None => {
            shift(&mut a, offset);
            0.0
        }
    };
    a.arg("-i").arg(video);
    if let Some((_, duration)) = span.trim {
        a.args([
            "-ss",
            &format!("{from_s:.6}"),
            "-t",
            &format!("{duration:.6}"),
        ]);
    }
    if !span.slow_motion {
        let audio = source.audio.iter().map(|t| t.start_time);
        let subtitles = source
            .subtitles
            .iter()
            .filter(|t| subtitle_codec(container, t).is_some())
            .filter_map(|t| t.start_time);
        let offset = tracks_offset(source, audio.chain(subtitles), from_s);
        shift(&mut a, offset);
    }
    a.arg("-i").arg(&source.path);
    a.args(["-map", "0:v:0", "-c:v", "copy"]);
    if dolby_vision && container == Container::Mp4 {
        // Without it the muxer leaves out the DOVI configuration record.
        a.args(["-strict", "unofficial"]);
    }

    if span.slow_motion {
        if !source.audio.is_empty() || !source.subtitles.is_empty() {
            warnings.push((
                WarningCode::AudioDropped,
                "slow motion leaves out the sound, subtitles and chapters".into(),
            ));
        }
        a.args(["-map_chapters", "-1", "-map_metadata", "1"]);
        a.args(["-metadata:s:v:0", "rotate=0"]);
        if matches!(container, Container::Mp4 | Container::Mov) {
            a.args(["-movflags", "+faststart"]);
            if codec == VideoCodec::Hevc10 {
                a.args(["-tag:v", "hvc1"]);
            }
        }
        a.args(["-f", container.muxer()]).arg(out);
        return MuxPlan { argv: a, warnings };
    }

    for (n, au) in source.audio.iter().enumerate() {
        a.args(["-map", &format!("1:{}", au.index)]);
        if audio_copy_ok(container, &au.codec) {
            a.args([format!("-c:a:{n}"), "copy".into()]);
            if span.trim.is_some() {
                // By default it also copies what's between the keyframe before
                // the trim and the trim, and moves the picture back by that.
                a.args([format!("-copypriorss:a:{n}"), "0".into()]);
            }
        } else {
            a.args([
                format!("-c:a:{n}"),
                "aac".into(),
                format!("-b:a:{n}"),
                "320k".into(),
            ]);
            warnings.push((
                WarningCode::AudioTranscoded,
                format!(
                    "audio track {n} ({}) re-encoded to AAC for {container:?}",
                    au.codec
                ),
            ));
        }
    }

    let mut sn = 0usize;
    for sub in &source.subtitles {
        match subtitle_codec(container, sub) {
            Some(c) => {
                a.args(["-map", &format!("1:{}", sub.index)]);
                a.args([format!("-c:s:{sn}"), c.to_owned()]);
                if let Some((_, duration)) = span.trim {
                    a.args([format!("-bsf:s:{sn}"), cut_lines(duration)]);
                }
                sn += 1;
            }
            None => warnings.push((
                WarningCode::SubtitlesDropped,
                format!(
                    "{} subtitle track can't be stored in {container:?}; use MKV to keep it",
                    sub.codec
                ),
            )),
        }
    }

    a.args(["-map_chapters", "1", "-map_metadata", "1"]);
    // Rotation was applied at decode time; don't carry the source's display matrix.
    a.args(["-metadata:s:v:0", "rotate=0"]);
    if matches!(container, Container::Mp4 | Container::Mov) {
        a.args(["-movflags", "+faststart"]);
        if codec == VideoCodec::Hevc10 {
            // Apple players only accept the `hvc1` sample entry.
            a.args(["-tag:v", "hvc1"]);
        }
    }
    if let Some((_, duration)) = span.trim {
        // Ends the chapters with it.
        a.args(["-t", &format!("{duration:.6}")]);
    }
    a.args(["-f", container.muxer()]).arg(out);
    MuxPlan { argv: a, warnings }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> MediaInfo {
        let json = r#"{"streams":[
          {"index":0,"codec_type":"video","codec_name":"h264","width":1920,"height":1080,"pix_fmt":"yuv420p","start_time":"0.100000"},
          {"index":1,"codec_type":"audio","codec_name":"pcm_s24le","channels":2,"sample_rate":"48000","start_time":"0.000000"},
          {"index":2,"codec_type":"audio","codec_name":"aac","channels":2,"sample_rate":"48000","start_time":"0.000000"},
          {"index":3,"codec_type":"subtitle","codec_name":"subrip"},
          {"index":4,"codec_type":"subtitle","codec_name":"hdmv_pgs_subtitle"}],
          "format":{"format_name":"matroska","start_time":"0.000000","duration":"10"}}"#;
        crate::probe::parse_streams(json, "/in.mkv").expect("parse")
    }

    #[test]
    fn mp4_mux_maps_transcodes_and_drops_correctly() {
        let p = plan(
            Path::new("/v.mkv"),
            &source(),
            Container::Mp4,
            VideoCodec::Hevc10,
            Span::default(),
            false,
            Path::new("/o.mp4.part"),
        );
        let s = p.argv.to_string();
        assert_eq!(p.argv.value_of("-itsoffset").as_deref(), Some("0.100000"));
        assert!(s.contains("-map 1:1 -c:a:0 aac -b:a:0 320k"), "{s}");
        assert!(s.contains("-map 1:2 -c:a:1 copy"), "{s}");
        assert!(s.contains("-map 1:3 -c:s:0 mov_text"), "{s}");
        assert!(!s.contains("1:4"), "PGS can't go into MP4: {s}");
        assert_eq!(p.argv.value_of("-tag:v").as_deref(), Some("hvc1"));
        let codes: Vec<_> = p.warnings.iter().map(|w| w.0).collect();
        assert_eq!(
            codes,
            vec![WarningCode::AudioTranscoded, WarningCode::SubtitlesDropped]
        );
    }

    #[test]
    fn mkv_copies_everything() {
        let p = plan(
            Path::new("/v.mkv"),
            &source(),
            Container::Mkv,
            VideoCodec::Av1,
            Span::default(),
            false,
            Path::new("/o.mkv"),
        );
        assert!(p.warnings.is_empty());
        assert!(p.argv.to_string().contains("-map 1:4 -c:s:1 copy"));
        assert!(!p.argv.contains("-movflags"));
    }

    #[test]
    fn trimmed_sound_starts_with_the_trimmed_picture() {
        let p = plan(
            Path::new("/v.mkv"),
            &source(),
            Container::Mkv,
            VideoCodec::Av1,
            Span {
                trim: Some((2.0, 3.5)),
                slow_motion: false,
            },
            false,
            Path::new("/o.mkv"),
        );
        let s = p.argv.to_string();
        assert!(!p.argv.contains("-itsoffset"), "{s}");
        // The source's video starts 0.1 s in: its trimmed part at 2.1 s.
        assert!(
            s.contains("-i /v.mkv -ss 2.100000 -t 3.500000 -i /in.mkv"),
            "{s}"
        );
        // Nothing from before the trim or after its end comes along.
        assert!(s.contains("-c:a:1 copy -copypriorss:a:1 0"), "{s}");
        for n in 0..2 {
            let lines = p.argv.value_of(&format!("-bsf:s:{n}")).expect("cut");
            assert!(lines.starts_with("noise=drop=lte(pts+d\\,0),"), "{lines}");
            assert!(lines.contains("3.500000/TB"), "{lines}");
        }
        assert!(s.ends_with("-t 3.500000 -f matroska /o.mkv"), "{s}");
    }

    #[test]
    fn a_whole_video_keeps_its_tracks_untouched() {
        let p = plan(
            Path::new("/v.mkv"),
            &source(),
            Container::Mkv,
            VideoCodec::Av1,
            Span::default(),
            false,
            Path::new("/o.mkv"),
        );
        for option in ["-ss", "-t", "-copypriorss:a:0", "-bsf:s:0"] {
            assert!(!p.argv.contains(option), "{}", p.argv);
        }
    }

    #[test]
    fn sound_that_starts_late_in_an_mpeg_stream_stays_late() {
        let offsets = |format: &str, trim, container| {
            let mut src = source();
            src.format = format.into();
            src.start_time = 1.4;
            src.video.start_time = 1.5;
            for (t, start) in src.audio.iter_mut().zip([2.4, 2.1]) {
                t.start_time = start;
            }
            // One of unknown start doesn't count, nor does a dropped track.
            src.subtitles[1].start_time = Some(1.9);
            let span = Span {
                trim,
                slow_motion: false,
            };
            let codec = VideoCodec::Av1;
            let (v, o) = (Path::new("/v.mkv"), Path::new("/o"));
            let s = plan(v, &src, container, codec, span, false, o)
                .argv
                .to_string();
            let before = |input: &str| {
                let options = s.split(input).next().unwrap_or_default();
                let after_last_input = options.rsplit("-i ").next().unwrap_or_default();
                let mut words = after_last_input.split(' ');
                words.find(|w| *w == "-itsoffset")?;
                words.next().map(str::to_owned)
            };
            (before("-i /v.mkv"), before("-i /in.mkv"))
        };
        let at = |s: &str| Some(s.to_owned());
        let mp4 = Container::Mp4;
        assert_eq!(
            offsets("mpegts", None, mp4),
            (at("0.100000"), at("0.700000"))
        );
        // PGS subtitles only go into MKV.
        assert_eq!(
            offsets("mpeg", None, Container::Mkv),
            (at("0.100000"), at("0.500000"))
        );
        // Trimmed, 0.6 s into the file: the sound comes 0.1 s after that.
        assert_eq!(
            offsets("mpegts", Some((0.5, 3.0)), mp4),
            (None, at("0.100000"))
        );
        assert_eq!(offsets("mpegts", Some((2.0, 3.0)), mp4), (None, None));
        // With an index, FFmpeg counts from the start of the file.
        assert_eq!(offsets("matroska", None, mp4), (at("0.100000"), None));
    }

    #[test]
    fn dolby_vision_needs_strict_unofficial_in_mp4() {
        let strict = |container, dolby_vision| {
            plan(
                Path::new("/v.mkv"),
                &source(),
                container,
                VideoCodec::Hevc10,
                Span::default(),
                dolby_vision,
                Path::new("/o"),
            )
            .argv
            .value_of("-strict")
        };
        assert_eq!(strict(Container::Mp4, true).as_deref(), Some("unofficial"));
        assert_eq!(strict(Container::Mp4, false), None);
        assert_eq!(strict(Container::Mkv, true), None);
    }

    #[test]
    fn slow_motion_is_silent() {
        let p = plan(
            Path::new("/v.mkv"),
            &source(),
            Container::Mp4,
            VideoCodec::Av1,
            Span {
                trim: None,
                slow_motion: true,
            },
            false,
            Path::new("/o.mp4"),
        );
        let s = p.argv.to_string();
        assert!(!s.contains("-map 1:"), "{s}");
        assert!(s.contains("-map_chapters -1"), "{s}");
        assert_eq!(p.warnings[0].0, WarningCode::AudioDropped);
    }
}
