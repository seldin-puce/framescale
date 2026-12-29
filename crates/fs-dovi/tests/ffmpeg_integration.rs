//! Runs the crate against a real FFmpeg.
//!
//! Set `FS_FFMPEG` and `FS_FFPROBE` (e.g. to the sidecars installed by
//! `cargo xtask setup`). Without them, these tests skip.
#![allow(clippy::disallowed_methods)] // tests start tools directly

use std::fs::File;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;

use dolby_vision::rpu::dovi_rpu::DoviRpu;
use fs_dovi::{
    Conversion, DoviConfig, Geometry, SourceRpus, dv_level, inject, prepare_rpus, read_source_rpus,
};

const FPS: (u32, u32) = (24000, 1001);
const FRAMES: usize = 259;

struct Tools {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    dir: PathBuf,
}

fn tools(name: &str) -> Option<Tools> {
    let ffmpeg = std::env::var_os("FS_FFMPEG")?.into();
    let ffprobe = std::env::var_os("FS_FFPROBE")?.into();
    let dir = std::env::temp_dir().join(format!("fs-dovi-it-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tmp");
    Some(Tools {
        ffmpeg,
        ffprobe,
        dir,
    })
}

fn sample() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/regular.mkv")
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

fn ffprobe(t: &Tools, args: &[&str], input: &Path) -> String {
    let out = Command::new(&t.ffprobe)
        .args(["-v", "error", "-select_streams", "v:0"])
        .args(args)
        .args(["-of", "default=noprint_wrappers=1"])
        .arg(input)
        .output()
        .expect("spawn");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && err.is_empty(), "ffprobe: {err}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Reads the source the way the app does: piped through a stream copy.
fn source_rpus(t: &Tools, input: &Path) -> SourceRpus {
    let mut child = Command::new(&t.ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i", arg(input)])
        .args(["-map", "0:v:0", "-c:v", "copy", "-an", "-sn", "-dn"])
        .args(["-f", "matroska", "pipe:1"])
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut out = child.stdout.take().expect("stdout");
    let src = read_source_rpus(&mut out, &AtomicBool::new(false)).expect("read");
    std::io::copy(&mut out, &mut std::io::sink()).expect("drain");
    assert!(child.wait().expect("wait").success());
    src
}

fn rpus(src: &SourceRpus) -> Vec<Vec<u8>> {
    src.frames
        .iter()
        .map(|f| f.rpu.clone().expect("rpu"))
        .collect()
}

fn inject_file(input: &Path, output: &Path, rpus: &[Vec<u8>], config: &DoviConfig) {
    let stats = inject(
        File::open(input).expect("open"),
        File::create(output).expect("create"),
        rpus,
        config,
        FPS.0,
        FPS.1,
        &AtomicBool::new(false),
    )
    .expect("inject");
    assert_eq!(stats.frames, rpus.len());
}

/// libx265 with B-frames into video-only Matroska, as the renderer's segments.
fn encode(t: &Tools, input: &[&str], filter: &str, x265: &str, output: &Path) {
    let mut args = input.to_vec();
    args.extend(["-map", "0:v:0", "-vf", filter]);
    args.extend(["-c:v", "libx265", "-pix_fmt", "yuv420p10le"]);
    let params = format!("bframes=4:log-level=error{x265}");
    args.extend(["-x265-params", &params, "-an"]);
    args.extend(["-f", "matroska", arg(output)]);
    ffmpeg(t, &args);
}

fn assert_has_b_frames(t: &Tools, file: &Path) {
    let types = ffprobe(t, &["-show_entries", "frame=pict_type"], file);
    assert!(types.contains("pict_type=B"), "no B-frames in {file:?}");
}

/// The DOVI record fields ffprobe reports, or `None` without the side data.
fn record(t: &Tools, file: &Path) -> Option<(u8, u8, u8)> {
    let out = ffprobe(t, &["-show_entries", "stream_side_data_list"], file);
    let field = |name: &str| {
        out.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix('='))
            .and_then(|v| v.parse().ok())
    };
    Some((
        field("dv_profile")?,
        field("dv_level")?,
        field("dv_bl_signal_compatibility_id")?,
    ))
}

/// Decodes everything: the number of frames, and of frames with an RPU.
fn decoded(t: &Tools, file: &Path) -> (usize, usize) {
    let errors = ffmpeg(t, &["-xerror", "-i", arg(file), "-f", "null", "-"]);
    assert_eq!(errors, "", "decode errors");
    let out = ffprobe(t, &["-show_frames"], file);
    let count = |line: &str| out.lines().filter(|l| *l == line).count();
    (
        count("media_type=video"),
        count("side_data_type=Dolby Vision RPU Data"),
    )
}

#[test]
fn upscaled_encode_keeps_dolby_vision() {
    let Some(t) = tools("upscale") else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    let video = t.dir.join("video.mkv");
    let out = t.dir.join("out.mkv");
    encode(&t, &["-i", arg(&sample())], "scale=512:288", "", &video);
    assert_has_b_frames(&t, &video);

    let src = source_rpus(&t, &sample());
    assert_eq!(src.frames.len(), FRAMES);
    let geom = Geometry {
        src_w: 256,
        src_h: 144,
        crop: None,
        out_w: 512,
        out_h: 288,
    };
    let prepared = prepare_rpus(&src, 0, FRAMES, Conversion::Keep, &geom).expect("prepare");
    let config = DoviConfig::profile8(1, 512, 288, FPS.0, FPS.1);
    inject_file(&video, &out, &prepared, &config);

    let level = dv_level(512, 288, FPS.0, FPS.1);
    assert_eq!(record(&t, &out), Some((8, level, 1)));
    assert_eq!(decoded(&t, &out), (FRAMES, FRAMES));
    let data = std::fs::read(&out).expect("read");
    let back = read_source_rpus(Cursor::new(data), &AtomicBool::new(false)).expect("read");
    assert_eq!(rpus(&back), prepared);

    // To 8.1 re-serializes and stays decodable.
    let converted = prepare_rpus(&src, 0, FRAMES, Conversion::To81, &geom).expect("to 8.1");
    let out81 = t.dir.join("out81.mkv");
    inject_file(&video, &out81, &converted, &config);
    assert_eq!(decoded(&t, &out81), (FRAMES, FRAMES));

    // Which stream copies keep the configuration record.
    for (name, flags) in [
        ("copy.mkv", &[][..]),
        ("strict.mkv", &["-strict", "unofficial"][..]),
        ("copy.mp4", &[][..]),
        ("strict.mp4", &["-strict", "unofficial"][..]),
    ] {
        let remux = t.dir.join(name);
        let mut args = vec!["-i", arg(&out), "-c", "copy"];
        args.extend_from_slice(flags);
        args.push(arg(&remux));
        let log = ffmpeg(&t, &args);
        let kept = record(&t, &remux);
        println!("remux {name} {flags:?}: record {kept:?} {log}");
        assert_eq!(decoded(&t, &remux), (FRAMES, FRAMES), "{name}");
        // mp4 writes the record only with -strict unofficial on some versions.
        if name != "copy.mp4" {
            assert_eq!(kept, Some((8, level, 1)), "{name}");
        }
    }
    std::fs::remove_dir_all(&t.dir).ok();
}

#[test]
fn source_containers_give_the_same_rpus() {
    let Some(t) = tools("containers") else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    let want = rpus(&source_rpus(&t, &sample()));
    for name in ["src.mp4", "src.ts"] {
        let file = t.dir.join(name);
        ffmpeg(&t, &["-i", arg(&sample()), "-c", "copy", arg(&file)]);
        assert_eq!(rpus(&source_rpus(&t, &file)), want, "{name}");
    }
    std::fs::remove_dir_all(&t.dir).ok();
}

/// The frame number stored in an RPU's L5 bottom offset.
fn marker(nal: &[u8]) -> u16 {
    use dolby_vision::rpu::extension_metadata::blocks::ExtMetadataBlock;
    let rpu = DoviRpu::parse_unspec62_nalu(nal).expect("parse");
    match rpu.vdr_dm_data.expect("dm").get_block(5) {
        Some(ExtMetadataBlock::Level5(b)) => b.get_offsets().3,
        other => panic!("no L5: {other:?}"),
    }
}

#[test]
fn trimmed_renders_stay_aligned() {
    let Some(t) = tools("align") else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    // A source whose RPU differs on every frame, numbered in display order.
    let unique: Vec<Vec<u8>> = rpus(&source_rpus(&t, &sample()))
        .iter()
        .enumerate()
        .map(|(i, nal)| {
            let mut rpu = DoviRpu::parse_unspec62_nalu(nal).expect("parse");
            rpu.set_active_area_offsets(0, 0, i as u16, i as u16)
                .expect("set");
            rpu.write_hevc_unspec62_nalu().expect("write")
        })
        .collect();
    let source = t.dir.join("unique.mkv");
    let config = DoviConfig::profile8(1, 256, 144, FPS.0, FPS.1);
    inject_file(&sample(), &source, &unique, &config);
    let src = source_rpus(&t, &source);
    assert_eq!(rpus(&src), unique);

    // Identity geometry, large enough that no marker is clamped.
    let geom = Geometry {
        src_w: 1024,
        src_h: 1024,
        crop: None,
        out_w: 1024,
        out_h: 1024,
    };
    let frame_s = f64::from(FPS.1) / f64::from(FPS.0);
    for (start, k0) in [(0.0, 0), (2.5 * frame_s, 3), (100.0 * frame_s, 100)] {
        let count = FRAMES - k0;
        // Two segments joined by the concat demuxer, as the app renders them.
        let split = 61;
        let ss = format!("{start:.6}");
        let ss2 = format!("{:.6}", (k0 + split) as f64 * frame_s - 0.0005);
        let (a, b) = (t.dir.join("a.mkv"), t.dir.join("b.mkv"));
        let first = split.to_string();
        let rest = (count - split).to_string();
        // The app feeds the encoder raw frames, so timestamps restart at zero.
        let restart = format!("setpts=N*{}/{}/TB", FPS.1, FPS.0);
        for (seek, frames, part) in [(&ss, &first, &a), (&ss2, &rest, &b)] {
            let input = ["-ss", seek, "-i", arg(&source), "-frames:v", frames];
            encode(&t, &input, &restart, ":lossless=1", part);
        }
        assert_has_b_frames(&t, &a);
        let list = t.dir.join("list.txt");
        std::fs::write(&list, "file 'a.mkv'\nfile 'b.mkv'\n").expect("list");
        let video = t.dir.join("video.mkv");
        ffmpeg(
            &t,
            &["-f", "concat", "-i", arg(&list), "-c", "copy", arg(&video)],
        );

        let prepared = prepare_rpus(&src, k0, count, Conversion::Keep, &geom).expect("prepare");
        let out = t.dir.join("out.mkv");
        inject_file(&video, &out, &prepared, &config);
        assert_eq!(decoded(&t, &out), (count, count));
        let got: Vec<u16> = rpus(&source_rpus(&t, &out))
            .iter()
            .map(|n| marker(n))
            .collect();
        let want: Vec<u16> = (k0..FRAMES).map(|i| i as u16).collect();
        assert_eq!(got, want, "start {start}");
        // The pictures (encoded losslessly) are the frames the markers claim.
        assert_eq!(frame_hashes(&t, &out), frame_hashes(&t, &source)[k0..]);
    }
    std::fs::remove_dir_all(&t.dir).ok();
}

/// The hash of every decoded picture, in display order.
fn frame_hashes(t: &Tools, file: &Path) -> Vec<String> {
    let out = Command::new(&t.ffmpeg)
        .args(["-v", "error", "-i", arg(file), "-fps_mode", "passthrough"])
        .args(["-f", "framemd5", "pipe:1"])
        .output()
        .expect("spawn");
    assert!(out.status.success());
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.rsplit(',').next().map(|h| h.trim().to_owned()))
        .collect()
}
