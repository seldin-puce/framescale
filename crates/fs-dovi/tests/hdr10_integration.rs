//! Adds HDR10 metadata to real encodes and reads it back with FFmpeg.
//!
//! Set `FS_FFMPEG` and `FS_FFPROBE`; without them, these tests skip.
#![allow(clippy::disallowed_methods)] // tests start tools directly

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use fs_dovi::{Hdr10, Hdr10Stats, LightLevel, Mastering, add_hdr10};

const MASTERING: &str = "Mastering display metadata";
const LIGHT: &str = "Content light level metadata";

const META: Hdr10 = Hdr10 {
    mastering: Some(Mastering {
        red: [34000, 16000],
        green: [13250, 34500],
        blue: [7500, 3000],
        white: [15635, 16450],
        max_luminance: 10_000_000,
        min_luminance: 50,
    }),
    light: Some(LightLevel {
        max_cll: 1000,
        max_fall: 400,
    }),
};

struct Tools {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    dir: PathBuf,
}

fn tools(name: &str) -> Option<Tools> {
    let ffmpeg = std::env::var_os("FS_FFMPEG")?.into();
    let ffprobe = std::env::var_os("FS_FFPROBE")?.into();
    let dir = std::env::temp_dir().join(format!("fs-hdr10-it-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tmp");
    Some(Tools {
        ffmpeg,
        ffprobe,
        dir,
    })
}

fn arg(p: &Path) -> &str {
    p.to_str().expect("utf8")
}

/// Runs ffmpeg at log level error and returns what it printed.
fn ffmpeg(t: &Tools, args: &[&str]) -> String {
    let out = Command::new(&t.ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .output()
        .expect("spawn");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "ffmpeg {args:?}: {err}");
    err
}

/// ffprobe's text for each decoded video frame.
fn frames(t: &Tools, file: &Path) -> Vec<String> {
    let out = Command::new(&t.ffprobe)
        .args(["-v", "error", "-select_streams", "v:0", "-show_frames"])
        .arg(file)
        .output()
        .expect("spawn");
    assert!(out.status.success(), "ffprobe");
    String::from_utf8_lossy(&out.stdout)
        .split("[FRAME]")
        .skip(1)
        .map(str::to_owned)
        .collect()
}

/// The fields of one side data block of a frame.
fn side_data<'a>(frame: &'a str, kind: &str) -> &'a str {
    // By whole lines: ffprobe ends them with \r\n on Windows.
    let header = format!("side_data_type={kind}");
    frame
        .split("[SIDE_DATA]")
        .find(|s| s.lines().any(|l| l == header))
        .unwrap_or_else(|| panic!("no {kind} in {frame}"))
}

fn field<'a>(data: &'a str, name: &str) -> &'a str {
    data.lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("no {name} in {data}"))
}

fn number(data: &str, name: &str) -> f64 {
    let v = field(data, name);
    let (n, d) = v.split_once('/').expect("rational");
    n.parse::<f64>().expect("number") / d.parse::<f64>().expect("number")
}

fn check_light(frame: &str) {
    let light = side_data(frame, LIGHT);
    assert_eq!(field(light, "max_content"), "1000");
    assert_eq!(field(light, "max_average"), "400");
}

/// Encodes 12 HDR-tagged frames without metadata, adds it, and checks every
/// keyframe with `mastering`, the decode and an MP4 remux.
fn round_trip(t: &Tools, encoder: &[&str], mastering: impl Fn(&str)) {
    let (input, out) = (t.dir.join("in.mkv"), t.dir.join("out.mkv"));
    let mut args = vec!["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24"];
    args.extend(["-frames:v", "12", "-pix_fmt", "yuv420p10le"]);
    args.extend_from_slice(encoder);
    args.extend(["-color_primaries", "bt2020", "-color_trc", "smpte2084"]);
    args.extend(["-colorspace", "bt2020nc", arg(&input)]);
    ffmpeg(t, &args);
    for f in frames(t, &input) {
        assert!(!f.contains(MASTERING) && !f.contains(LIGHT), "{f}");
    }

    let stats = add_hdr10(
        File::open(&input).expect("open"),
        File::create(&out).expect("create"),
        &META,
        &AtomicBool::new(false),
    )
    .expect("add");
    let decoded = frames(t, &out);
    let keys: Vec<_> = decoded
        .iter()
        .filter(|f| f.lines().any(|l| l == "key_frame=1"))
        .collect();
    assert!(keys.len() >= 2, "{} keyframes", keys.len());
    assert_eq!(
        stats,
        Hdr10Stats {
            frames: 12,
            keyframes: keys.len()
        }
    );
    assert_eq!(decoded.len(), 12);
    for f in keys {
        mastering(side_data(f, MASTERING));
        check_light(f);
    }
    let errors = ffmpeg(t, &["-xerror", "-i", arg(&out), "-f", "null", "-"]);
    assert_eq!(errors, "", "decode errors");

    let mp4 = t.dir.join("out.mp4");
    ffmpeg(t, &["-i", arg(&out), "-c", "copy", arg(&mp4)]);
    let first = &frames(t, &mp4)[0];
    mastering(side_data(first, MASTERING));
    check_light(first);
    std::fs::remove_dir_all(&t.dir).ok();
}

#[test]
fn hevc_keyframes_carry_the_metadata() {
    let Some(t) = tools("hevc") else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    let params = "keyint=6:min-keyint=6:colorprim=bt2020:transfer=smpte2084:\
                  colormatrix=bt2020nc:log-level=error";
    round_trip(&t, &["-c:v", "libx265", "-x265-params", params], |m| {
        for (name, want) in [
            ("red_x", "34000/50000"),
            ("red_y", "16000/50000"),
            ("green_x", "13250/50000"),
            ("green_y", "34500/50000"),
            ("blue_x", "7500/50000"),
            ("blue_y", "3000/50000"),
            ("white_point_x", "15635/50000"),
            ("white_point_y", "16450/50000"),
            ("max_luminance", "10000000/10000"),
            ("min_luminance", "50/10000"),
        ] {
            assert_eq!(field(m, name), want, "{name}");
        }
    });
}

#[test]
fn av1_keyframes_carry_the_metadata() {
    let Some(t) = tools("av1") else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    round_trip(&t, &["-c:v", "libsvtav1", "-g", "6"], |m| {
        // Within one step of AV1's fixed-point formats.
        let (xy, max, min) = (1.0 / 65536.0, 1.0 / 256.0, 1.0 / 16384.0);
        for (name, want, step) in [
            ("red_x", 0.68, xy),
            ("red_y", 0.32, xy),
            ("green_x", 0.265, xy),
            ("green_y", 0.69, xy),
            ("blue_x", 0.15, xy),
            ("blue_y", 0.06, xy),
            ("white_point_x", 0.3127, xy),
            ("white_point_y", 0.329, xy),
            ("max_luminance", 1000.0, max),
            ("min_luminance", 0.005, min),
        ] {
            let got = number(m, name);
            assert!((got - want).abs() <= step, "{name}: {got} vs {want}");
        }
    });
}
