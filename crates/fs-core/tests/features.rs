//! Trim, crop, stabilization, target sizes and frame-rate targets through
//! `run_job` with the real worker, models and FFmpeg.
//! Needs FS_FFMPEG, FS_FFPROBE and FS_WORKER (path to a built fs-worker).
#![allow(clippy::disallowed_methods)] // tests start tools directly

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use fs_core::{Services, run_job};
use fs_media::encoders::{EncoderEnv, Os};
use fs_types::pipeline::*;
use fs_types::{JobEvent, JobId, JobState, MediaInfo};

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
            usable: ["libsvtav1".to_owned()].into(),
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
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            JobEvent::StateChanged { state, reason, .. } => states.push((state, reason)),
            JobEvent::Error { message, .. } => panic!("job error: {message}"),
            _ => {}
        }
    }
    let final_state = task.await.expect("join");
    assert_eq!(final_state, JobState::Done, "states: {states:?}");
    fs_media::probe::probe(&r.ffprobe, &out).expect("probe out")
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
    let a = fs_media::argv::crop_detect(&src, 0, 1.0, 24);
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
