//! Trim, crop, stabilization, target sizes, frame-rate targets and Dolby
//! Vision through `run_job` with the real worker, models and FFmpeg.
//! Needs FS_FFMPEG, FS_FFPROBE and FS_WORKER (path to a built fs-worker).
#![allow(clippy::disallowed_methods)] // tests start tools directly

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use fs_core::{Services, run_job};
use fs_dovi::{Conversion, Geometry, SourceRpus};
use fs_media::encoders::{EncoderEnv, Os};
use fs_media::seek::Seek;
use fs_types::pipeline::*;
use fs_types::{JobEvent, JobId, JobState, MediaInfo, WarningCode};

fn env(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).map(Into::into)
}

struct Rig {
    dir: PathBuf,
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    svc: Arc<Services>,
    journal: Arc<Mutex<fs_journal::Journal>>,
}

fn rig(name: &str) -> Option<Rig> {
    let (Some(ffmpeg), Some(ffprobe), Some(worker)) =
        (env("FS_FFMPEG"), env("FS_FFPROBE"), env("FS_WORKER"))
    else {
        eprintln!("skip: FS_FFMPEG/FS_FFPROBE/FS_WORKER unset");
        return None;
    };
    let dir = std::env::temp_dir().join(format!("fs-core-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let journal = Arc::new(Mutex::new(
        fs_journal::Journal::open_in_memory().expect("journal"),
    ));
    let svc = Arc::new(Services {
        journal: journal.clone(),
        ffmpeg: ffmpeg.clone(),
        ffprobe: ffprobe.clone(),
        worker,
        work_root: dir.join("work"),
        models_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../apps/desktop/src-tauri/resources/models"),
        downloads_dir: None,
        tile_cache: None,
        encoders: EncoderEnv {
            os: Os::current(),
            vendor: None,
            usable: ["libsvtav1".to_owned(), "libx265".to_owned()].into(),
            vaapi_device: None,
        },
        device: None,
        ledger: Arc::new(fs_proc::Ledger::new(dir.join("ledger.jsonl"))),
        duty: 1.0,
    });
    Some(Rig {
        dir,
        ffmpeg,
        ffprobe,
        svc,
        journal,
    })
}

/// A shaky 25 fps clip letterboxed into 192×144 (18-pixel bars), with sound.
fn shaky_letterboxed(r: &Rig) -> PathBuf {
    let src = r.dir.join("src.mp4");
    let st = Command::new(&r.ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x240:r=25:d=6,crop=192:108:x='64+14*sin(t*13)':y='66+9*sin(t*17)',pad=192:144:0:18:black",
            "-f",
            "lavfi",
            "-i",
            "sine=f=330:d=6",
            "-c:v",
            "libsvtav1",
            "-preset",
            "12",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(&src)
        .status()
        .expect("gen");
    assert!(st.success());
    src
}

async fn render(r: &Rig, spec: JobSpec) -> MediaInfo {
    render_with_warnings(r, spec).await.0
}

async fn render_with_warnings(r: &Rig, spec: JobSpec) -> (MediaInfo, Vec<(WarningCode, String)>) {
    let out = PathBuf::from(&spec.output.path);
    let id = JobId::new();
    r.journal
        .lock()
        .expect("lock")
        .insert_job(id, &spec)
        .expect("insert");
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let (_cmd_tx, cmd_rx) = tokio::sync::mpsc::unbounded_channel();
    let task = tokio::spawn(run_job(id, r.svc.clone(), ev_tx, cmd_rx));
    let mut states = Vec::new();
    let mut warnings = Vec::new();
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            JobEvent::StateChanged { state, reason, .. } => states.push((state, reason)),
            JobEvent::Warning { code, message, .. } => warnings.push((code, message)),
            JobEvent::Error { message, .. } => panic!("job error: {message}"),
            _ => {}
        }
    }
    let final_state = task.await.expect("join");
    assert_eq!(final_state, JobState::Done, "states: {states:?}");
    let info = fs_media::probe::probe(&r.ffmpeg, &r.ffprobe, &out).expect("probe out");
    (info, warnings)
}

fn spec(src: &Path, out: &Path, pipeline: PipelineSpec) -> JobSpec {
    JobSpec {
        input: src.to_string_lossy().into(),
        pipeline,
        output: OutputSpec {
            path: out.to_string_lossy().into(),
            codec: VideoCodec::Av1,
            container: Container::Mp4,
            quality: 30,
            encoder: EncoderPreference::Auto,
        },
        device: None,
        trim: None,
        crop: None,
    }
}

/// The stream's declared rate. (The average is frames over duration, which
/// timestamp rounding moves a little on a 1-second clip.)
fn fps(info: &MediaInfo) -> f64 {
    let (r, a) = (info.video.r_frame_rate, info.video.avg_frame_rate);
    eprintln!(
        "rate {}/{}, average {}/{}, frames {:?}, duration {:.3} s",
        r.num, r.den, a.num, a.den, info.video.frame_count, info.duration_s
    );
    r.num as f64 / r.den as f64
}

#[tokio::test(flavor = "multi_thread")]
async fn trim_crop_stabilize_to_a_target_size() {
    let Some(r) = rig("geometry") else { return };
    let src = shaky_letterboxed(&r);

    // The bars are found the way the app looks for them.
    let a = fs_media::argv::crop_detect(&src, 0, &Seek::exact(1.0), 24);
    let o = Command::new(&r.ffmpeg)
        .args(a.as_slice())
        .output()
        .expect("cropdetect");
    let found =
        fs_media::argv::parse_crop_detect(&String::from_utf8_lossy(&o.stderr)).expect("bars found");
    assert_eq!((found.y, found.height), (18, 108), "{found:?}");

    let m = ModelRef::bundled("realesr-animevideov3");
    let mut s = spec(
        &src,
        &r.dir.join("geometry.mp4"),
        PipelineSpec {
            stages: vec![
                StageConfig::Stabilize { strength: 1 },
                StageConfig::Upscale {
                    model: m,
                    scale: 2,
                    denoise: None,
                    ai_strength: None,
                },
            ],
            // 192×108 fits 640×360 at ×3.33: the AI runs ×4 and the encoder resizes.
            output_size: Some(OutputSize {
                width: 640,
                height: 360,
            }),
            ..Default::default()
        },
    );
    s.trim = Some(Trim {
        start_s: 1.5,
        end_s: 3.0,
    });
    s.crop = Some(Crop {
        x: 0,
        y: 18,
        width: 192,
        height: 108,
    });
    let info = render(&r, s).await;
    assert_eq!((info.video.width, info.video.height), (640, 360));
    assert!(
        (info.duration_s - 1.5).abs() < 0.2,
        "duration {}",
        info.duration_s
    );
    assert_eq!(info.audio.len(), 1, "trimmed sound is kept");
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn frame_rate_targets_and_slow_motion() {
    let Some(r) = rig("rates") else { return };
    let src = shaky_letterboxed(&r);
    let rife = || StageConfig::Interpolate {
        model: ModelRef::bundled("rife-v4.25"),
        factor: 2,
        scene_threshold: 10.0,
    };

    // 25 → 60 fps: 12 output frames for every 5 input frames.
    let mut s = spec(
        &src,
        &r.dir.join("sixty.mp4"),
        PipelineSpec {
            stages: vec![rife()],
            frame_rate: FrameRate::Fps { fps: 60 },
            ..Default::default()
        },
    );
    s.trim = Some(Trim {
        start_s: 2.0,
        end_s: 3.0,
    });
    let info = render(&r, s).await;
    assert!((fps(&info) - 60.0).abs() < 0.01, "fps {}", fps(&info));
    assert!(
        (info.duration_s - 1.0).abs() < 0.15,
        "duration {}",
        info.duration_s
    );
    assert_eq!(info.audio.len(), 1);

    // Slow motion ×4: same rate, four times as long, no sound.
    let mut s = spec(
        &src,
        &r.dir.join("slow.mp4"),
        PipelineSpec {
            stages: vec![rife()],
            frame_rate: FrameRate::SlowMotion { factor: 4 },
            ..Default::default()
        },
    );
    s.trim = Some(Trim {
        start_s: 0.0,
        end_s: 1.0,
    });
    let info = render(&r, s).await;
    assert!((fps(&info) - 25.0).abs() < 0.01, "fps {}", fps(&info));
    assert!(
        (info.duration_s - 4.0).abs() < 0.2,
        "duration {}",
        info.duration_s
    );
    assert!(info.audio.is_empty(), "slow motion drops the sound");
    let _ = std::fs::remove_dir_all(&r.dir);
}

/// HEVC Main10 256×144 PQ, Dolby Vision 8.1, 259 frames at 23.976 fps.
fn dv_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fs-dovi/tests/fixtures/regular.mkv")
}

/// The RPUs of `file`, read the way the app reads a source's.
fn rpus(r: &Rig, file: &Path) -> SourceRpus {
    let a = fs_media::argv::dovi_extract(file, 0);
    let o = Command::new(&r.ffmpeg)
        .args(a.as_slice())
        .output()
        .expect("extract");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    fs_dovi::read_source_rpus(o.stdout.as_slice(), &AtomicBool::new(false)).expect("rpus")
}

/// How many decoded frames there are, and how many carry an RPU.
fn frames_with_rpu(r: &Rig, file: &Path) -> (usize, usize) {
    let o = Command::new(&r.ffprobe)
        .args(["-v", "error", "-of", "json", "-select_streams", "v:0"])
        .args([
            "-show_frames",
            "-show_entries",
            "frame_side_data=side_data_type",
        ])
        .arg(file)
        .output()
        .expect("frames");
    assert!(o.status.success());
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).expect("json");
    let frames = v["frames"].as_array().expect("frames");
    let tagged = frames
        .iter()
        .filter(|f| {
            f["side_data_list"].as_array().is_some_and(|l| {
                l.iter()
                    .any(|d| d["side_data_type"] == "Dolby Vision RPU Data")
            })
        })
        .count();
    (frames.len(), tagged)
}

fn upscale_x2_hevc(src: &Path, out: &Path, container: Container) -> JobSpec {
    let mut s = spec(
        src,
        out,
        PipelineSpec {
            stages: vec![StageConfig::Upscale {
                model: ModelRef::bundled("realesr-animevideov3"),
                scale: 2,
                denoise: None,
                ai_strength: None,
            }],
            ..Default::default()
        },
    );
    s.output.codec = VideoCodec::Hevc10;
    s.output.container = container;
    s
}

/// `out` shows source frames `k0..k0 + count` with their metadata.
fn assert_dolby_vision(r: &Rig, info: &MediaInfo, out: &Path, k0: usize, count: usize) {
    assert_rpus(r, info, out, &dv_fixture(), Conversion::Keep, k0, count);
}

/// Like [`assert_dolby_vision`], for frames of `src` whose metadata goes
/// through `conversion`.
fn assert_rpus(
    r: &Rig,
    info: &MediaInfo,
    out: &Path,
    src: &Path,
    conversion: Conversion,
    k0: usize,
    count: usize,
) {
    let dv = info.video.dovi.expect("DOVI record");
    assert_eq!((dv.profile, dv.bl_compat_id), (8, 1));
    assert_eq!(dv.level, fs_dovi::dv_level(512, 288, 24000, 1001));
    assert_eq!(frames_with_rpu(r, out), (count, count));
    let geometry = Geometry {
        src_w: 256,
        src_h: 144,
        crop: None,
        out_w: 512,
        out_h: 288,
    };
    let want =
        fs_dovi::prepare_rpus(&rpus(r, src), k0, count, conversion, &geometry).expect("prepare");
    let got: Vec<_> = rpus(r, out)
        .frames
        .into_iter()
        .map(|f| f.rpu.expect("rpu"))
        .collect();
    assert!(got == want, "the output's RPUs differ");
}

#[tokio::test(flavor = "multi_thread")]
async fn dolby_vision_is_carried_over() {
    let Some(r) = rig("dovi") else { return };
    let src = dv_fixture();

    for container in [Container::Mkv, Container::Mp4] {
        let out = r.dir.join(format!("dv.{}", container.extension()));
        let (info, warnings) =
            render_with_warnings(&r, upscale_x2_hevc(&src, &out, container)).await;
        assert!(
            !warnings
                .iter()
                .any(|w| w.0 == WarningCode::DynamicHdrStripped),
            "{container:?}: {warnings:?}"
        );
        assert_dolby_vision(&r, &info, &out, 0, 259);
    }

    // Trimmed, starting between two frames.
    let out = r.dir.join("trim.mkv");
    // Frame 48 shows at 2.002 s and frame 49 at 2.044 s. Half a millisecond
    // past frame 48, FFmpeg's seek already leaves it out.
    for start_s in [2.02, 2.0025] {
        let mut s = upscale_x2_hevc(&src, &out, Container::Mkv);
        s.trim = Some(Trim {
            start_s,
            end_s: 5.0,
        });
        let (info, warnings) = render_with_warnings(&r, s).await;
        assert!(
            !warnings
                .iter()
                .any(|w| w.0 == WarningCode::DynamicHdrStripped),
            "{start_s}: {warnings:?}"
        );
        let count = rpus(&r, &out).frames.len();
        assert!((70..=73).contains(&count), "{start_s}: {count} frames");
        assert_dolby_vision(&r, &info, &out, 49, count);
    }

    // MOV can't store the configuration record: said up front.
    let out = r.dir.join("dv.mov");
    let (info, warnings) =
        render_with_warnings(&r, upscale_x2_hevc(&src, &out, Container::Mov)).await;
    assert!(info.video.dovi.is_none());
    assert!(
        warnings
            .iter()
            .any(|w| w.0 == WarningCode::DynamicHdrStripped && w.1.contains("MOV can't store")),
        "{warnings:?}"
    );

    // AV1 can't carry it.
    let out = r.dir.join("av1.mkv");
    let mut s = upscale_x2_hevc(&src, &out, Container::Mkv);
    s.output.codec = VideoCodec::Av1;
    let (info, warnings) = render_with_warnings(&r, s).await;
    assert!(info.video.dovi.is_none());
    assert!(
        warnings
            .iter()
            .any(|w| w.0 == WarningCode::DynamicHdrStripped && w.1.contains("only with HEVC")),
        "{warnings:?}"
    );

    // An edit list hides the first frames: found at mux time, and the render
    // still finishes, without Dolby Vision.
    let cut = r.dir.join("cut.mp4");
    let st = Command::new(&r.ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            "0.2",
            "-i",
        ])
        .arg(&src)
        .args(["-c", "copy", "-strict", "unofficial"])
        .arg(&cut)
        .status()
        .expect("cut");
    assert!(st.success());
    let out = r.dir.join("cut-out.mkv");
    let (info, warnings) =
        render_with_warnings(&r, upscale_x2_hevc(&cut, &out, Container::Mkv)).await;
    assert!(info.video.dovi.is_none());
    assert!(
        warnings
            .iter()
            .any(|w| w.0 == WarningCode::DynamicHdrStripped
                && w.1.starts_with("Couldn't keep Dolby Vision")),
        "{warnings:?}"
    );
    let _ = std::fs::remove_dir_all(&r.dir);
}

/// Mean 10-bit luma of the first and third of the clip's 4×2 patches, per
/// frame. The base layer never changes there: the metadata's curves change
/// both from frame to frame, the enhancement layer changes the third one.
fn patches(r: &Rig, file: &Path) -> Vec<[f64; 2]> {
    let o = Command::new(&r.ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(file)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "pipe:1"])
        .output()
        .expect("decode");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let (w, h) = (512, 288);
    let mean = |frame: &[u8], cx: usize, cy: usize| {
        let mut sum = 0;
        for y in cy - 16..cy + 16 {
            for x in cx - 16..cx + 16 {
                let at = (y * w + x) * 2;
                sum += u32::from(u16::from_le_bytes([frame[at], frame[at + 1]]));
            }
        }
        f64::from(sum) / 1024.0
    };
    o.stdout
        .chunks_exact(w * h * 3)
        .map(|f| [mean(f, w / 8, h / 4), mean(f, w * 5 / 8, h / 4)])
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_enhancement_layer_ends_up_in_the_picture() {
    let Some(r) = rig("fel") else { return };
    // See its README for what it shows.
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fs-dovi/tests/fixtures/fel.mkv");
    let picture = |n: usize| {
        let lift = 12.0 * (n % 3) as f64;
        let residual = match 32.0 * (n % 7) as f64 - 96.0 {
            0.0 => 0.0,
            el => el.signum() * ((el.abs() - 0.5) * 0.502 + 4.0),
        };
        [200.0 + lift, 400.0 + lift + residual]
    };
    // 1.49 s is between frames 35 and 36.
    let trimmed = Trim {
        start_s: 1.49,
        end_s: 2.33,
    };
    for (codec, trim, k0, frames) in [
        (VideoCodec::Hevc10, None, 0, 72..=72),
        (VideoCodec::Hevc10, Some(trimmed), 36, 20..=21),
        (VideoCodec::Av1, None, 0, 72..=72),
    ] {
        let out = r.dir.join("fel.mkv");
        let mut s = upscale_x2_hevc(&src, &out, Container::Mkv);
        s.output.codec = codec;
        s.trim = trim;
        let (info, warnings) = render_with_warnings(&r, s).await;
        let got = patches(&r, &out);
        let count = got.len();
        assert!(frames.contains(&count), "{codec:?}: {count} frames");
        // The model shifts flat areas a little, so only the changes count.
        for (i, frame) in got.iter().enumerate() {
            for p in 0..2 {
                let change = frame[p] - got[0][p];
                let want = picture(k0 + i)[p] - picture(k0)[p];
                assert!(
                    (change - want).abs() < 6.0,
                    "{codec:?}, frame {i}, patch {p}: {change} instead of {want}"
                );
            }
        }

        // The HDR10 values are the merged picture's, not the base layer's.
        let color = &info.video.color;
        let mastering = color.mastering.expect("mastering display");
        assert_eq!(mastering.max_luminance, 40_000_000);
        let light = color.content_light.expect("light levels");
        assert_eq!((light.max_cll, light.max_fall), (3200, 640));

        let lost: Vec<_> = warnings
            .iter()
            .filter(|w| {
                matches!(
                    w.0,
                    WarningCode::DynamicHdrStripped
                        | WarningCode::HdrStaticMetadataTagsOnly
                        | WarningCode::CorruptPackets
                )
            })
            .collect();
        if codec == VideoCodec::Hevc10 {
            assert_rpus(&r, &info, &out, &src, Conversion::To81, k0, count);
            assert!(lost.is_empty(), "{lost:?}");
        } else {
            assert!(info.video.dovi.is_none());
            assert!(
                matches!(&lost[..], [(WarningCode::DynamicHdrStripped, _)]),
                "{lost:?}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&r.dir);
}
