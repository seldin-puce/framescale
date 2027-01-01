//! End-to-end: the real fs-worker binary + the real FFmpeg.
//!
//! Requires `FS_FFMPEG` / `FS_FFPROBE`; skips otherwise. Uses a lossless
//! (FFV1) segment encoder so pixels can be compared exactly.
#![allow(clippy::disallowed_methods)] // tests start tools directly

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use fs_media::encoders::{EncoderEnv, Os};
use fs_media::seek::Video;
use fs_media::{analyze, mux, plan, probe, rate};
use fs_types::JobId;
use fs_types::pipeline::*;
use fs_types::worker::{
    PROTOCOL_VERSION, RenderPlan, SegmentInfo, StartPoint, WorkerCommand, WorkerEvent, WorkerJob,
    exit,
};

struct Tools {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
}

fn tools() -> Option<Tools> {
    Some(Tools {
        ffmpeg: std::env::var_os("FS_FFMPEG")?.into(),
        ffprobe: std::env::var_os("FS_FFPROBE")?.into(),
    })
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fs-worker-e2e-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("tmp");
    d
}

fn ff(t: &Tools, args: &[&str]) {
    let o = Command::new(&t.ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .output()
        .expect("ffmpeg");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

/// 3 scenes × 2 s @ 24 fps (cuts at 48, 96), 6 s audio, video starts at +0.25 s.
fn source(t: &Tools, dir: &Path) -> PathBuf {
    let p = dir.join("src.mkv");
    ff(
        t,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x120:r=24:d=2",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=s=160x120:r=24,trim=duration=2",
            "-f",
            "lavfi",
            "-i",
            "smptehdbars=s=160x120:r=24:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=6.25",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0,format=yuv420p,setsar=16/15,setpts=PTS+0.25/TB[v]",
            "-map",
            "[v]",
            "-map",
            "3:a",
            "-c:v",
            "ffv1",
            "-c:a",
            "flac",
            p.to_str().expect("utf8"),
        ],
    );
    p
}

fn make_plan(t: &Tools, src: &Path, seg_dir: &Path) -> (RenderPlan, fs_types::MediaInfo) {
    let stages = vec![
        StageConfig::Upscale {
            model: reference(),
            scale: 2,
            denoise: None,
            ai_strength: None,
        },
        StageConfig::Interpolate {
            model: reference(),
            factor: 2,
            scene_threshold: 10.0,
        },
    ];
    let (plan, info, cuts) = lossless_plan(t, src, seg_dir, stages, None, "yuv420p");
    assert_eq!(cuts, vec![48, 96]);
    (plan, info)
}

fn reference() -> ModelRef {
    ModelRef {
        id: "reference".into(),
        path: None,
        native_scale: None,
    }
}

/// A plan with lossless segments, so pixels can be compared exactly. Also the
/// scene cuts it found.
fn lossless_plan(
    t: &Tools,
    src: &Path,
    seg_dir: &Path,
    stages: Vec<StageConfig>,
    trim: Option<Trim>,
    pix_fmt: &str,
) -> (RenderPlan, fs_types::MediaInfo, Vec<u64>) {
    let info = probe::probe(&t.ffmpeg, &t.ffprobe, src).expect("probe");
    let conform = rate::conform_rate(
        Some(info.video.r_frame_rate),
        Some(info.video.avg_frame_rate),
    );
    let range = trim.map(|part| {
        Video::new(src, &info)
            .seek(&t.ffmpeg, mux::video_offset(&info) + part.start_s)
            .lasting(part.end_s - part.start_s)
    });
    let a = analyze::argv(
        src,
        info.video.index,
        &fs_types::worker::HwDecode::None,
        conform,
        Some(10.0),
        range.as_ref(),
    );
    let out = Command::new(&t.ffmpeg)
        .args(a.as_slice())
        .output()
        .expect("analyze");
    let mut p = analyze::AnalyzeParser::new();
    String::from_utf8_lossy(&out.stderr)
        .lines()
        .for_each(|l| p.feed_stderr(l));
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .for_each(|l| p.feed_progress(l));
    let analysis = p.finish(conform);
    let spec = JobSpec {
        input: src.to_string_lossy().into(),
        pipeline: PipelineSpec {
            stages,
            ..Default::default()
        },
        output: OutputSpec {
            path: "unused".into(),
            codec: VideoCodec::Av1,
            container: Container::Mkv,
            quality: 20,
            encoder: EncoderPreference::Auto,
        },
        device: None,
        trim,
        crop: None,
    };
    let env = EncoderEnv {
        os: Os::current(),
        vendor: None,
        usable: ["libsvtav1".to_owned()].into(),
        vaapi_device: None,
    };
    let mut planned = plan::compile(&plan::PlanInputs {
        info: &info,
        analysis: &analysis,
        spec: &spec,
        device: None,
        encoders: &env,
        ffmpeg: t.ffmpeg.to_str().expect("utf8"),
        segment_dir: seg_dir.to_str().expect("utf8"),
        models_dir: "",
        downloads_dir: None,
        tile_cache: None,
        stabilize_transforms: None,
    })
    .expect("plan")
    .plan;
    planned.encode.encoder = "ffv1".into();
    planned.encode.args = vec![];
    planned.encode.pix_fmt = pix_fmt.into();
    (planned, info, analysis.scene_cuts)
}

#[derive(Default)]
struct RunLog {
    committed: Vec<SegmentInfo>,
    finished: Option<(u64, u64)>,
    stopped: Option<u32>,
    exit: i32,
    errors: Vec<String>,
    warnings: Vec<(fs_types::WarningCode, String)>,
    engine: Option<fs_types::EngineStats>,
}

fn run_worker(plan: &RenderPlan, start: StartPoint, stop_after_ready: bool) -> RunLog {
    // Deterministic non-AI backend: these tests check pixels bit-exactly.
    run_engine(plan, start, stop_after_ready, &[("FS_ENGINE", "reference")])
}

fn run_engine(
    plan: &RenderPlan,
    start: StartPoint,
    stop_after_ready: bool,
    env: &[(&str, &str)],
) -> RunLog {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fs-worker"))
        .envs(env.iter().copied())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("worker");
    let mut stdin = child.stdin.take().expect("stdin");
    let job = WorkerJob {
        protocol: PROTOCOL_VERSION,
        job: JobId::new(),
        plan: plan.clone(),
        start,
        duty: 1.0,
        preview: None,
    };
    writeln!(
        stdin,
        "{}",
        serde_json::to_string(&WorkerCommand::Start(Box::new(job))).expect("json")
    )
    .expect("send");
    let mut log = RunLog::default();
    for line in BufReader::new(child.stdout.take().expect("stdout")).lines() {
        let line = line.expect("line");
        match serde_json::from_str::<WorkerEvent>(&line).expect("event") {
            WorkerEvent::Ready { .. } if stop_after_ready => {
                writeln!(
                    stdin,
                    "{}",
                    serde_json::to_string(&WorkerCommand::Stop { checkpoint: true }).expect("j")
                )
                .expect("stop");
            }
            WorkerEvent::SegmentCommitted(s) => log.committed.push(s),
            WorkerEvent::Finished {
                frames_in,
                frames_out,
            } => log.finished = Some((frames_in, frames_out)),
            WorkerEvent::Stopped { next_segment } => log.stopped = Some(next_segment),
            WorkerEvent::Error { message, .. } => log.errors.push(message),
            WorkerEvent::Warning { code, message } => log.warnings.push((code, message)),
            WorkerEvent::Progress {
                engine: Some(e), ..
            } => log.engine = Some(e),
            _ => {}
        }
    }
    drop(stdin);
    log.exit = child.wait().expect("wait").code().unwrap_or(-1);
    log
}

fn framemd5(t: &Tools, file: &Path) -> Vec<String> {
    let o = Command::new(&t.ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(file)
        .args(["-map", "0:v:0", "-f", "framemd5", "-"])
        .output()
        .expect("framemd5");
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.rsplit(',').next().map(|s| s.trim().to_owned()))
        .collect()
}

fn concat(t: &Tools, dir: &Path, segs: &[SegmentInfo], out: &Path) {
    let list = dir.join("list.txt");
    std::fs::write(
        &list,
        fs_media::argv::concat_list(segs.iter().map(|s| s.file_name.as_str())),
    )
    .expect("list");
    let a = fs_media::argv::concat(&list, out);
    let o = Command::new(&t.ffmpeg)
        .args(a.as_slice())
        .output()
        .expect("concat");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn full_run_cut_holds_and_bit_exact_resume() {
    let Some(t) = tools() else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    let dir = tmp("main");
    let src = source(&t, &dir);

    // --- 1. uninterrupted run -------------------------------------------------------
    let seg_a = dir.join("a");
    let (plan_a, info) = make_plan(&t, &src, &seg_a);
    // Regression: a `.part` left by a killed earlier attempt must not block the
    // render (FFmpeg used to refuse with "already exists").
    std::fs::create_dir_all(&seg_a).expect("seg dir");
    std::fs::write(seg_a.join("seg_00000.mkv.part"), b"stale partial segment").expect("stale");
    assert_eq!(plan_a.segment_frames, 96);
    let a = run_worker(
        &plan_a,
        StartPoint {
            segment: 0,
            first_frame: 0,
            expected_hash: None,
        },
        false,
    );
    assert!(a.errors.is_empty(), "{:?}", a.errors);
    assert_eq!(a.exit, exit::OK);
    assert_eq!(a.finished, Some((144, 288)), "factor × N frames");
    assert_eq!(
        a.committed
            .iter()
            .map(|s| (s.index, s.frame_count, s.out_frames))
            .collect::<Vec<_>>(),
        vec![(0, 96, 192), (1, 48, 96)]
    );
    assert!(a.committed[0].next_hash.is_some() && a.committed[1].next_hash.is_none());

    let full_a = dir.join("a.mkv");
    concat(&t, &seg_a, &a.committed, &full_a);
    let md5_a = framemd5(&t, &full_a);
    assert_eq!(md5_a.len(), 288);
    // Cut between input 47 and 48 → output 95 is a hold of output 94.
    assert_eq!(md5_a[95], md5_a[94], "must not morph across the cut");
    // Inside a scene, the intermediate is a real blend.
    assert_ne!(md5_a[3], md5_a[2]);

    // --- 2. hard pause after segment 0, then resume ---------------------------------
    let seg_b = dir.join("b");
    let (plan_b, _) = make_plan(&t, &src, &seg_b);
    let b1 = run_worker(
        &plan_b,
        StartPoint {
            segment: 0,
            first_frame: 0,
            expected_hash: None,
        },
        true,
    );
    assert_eq!(b1.exit, exit::STOPPED, "{:?}", b1.errors);
    assert_eq!(b1.stopped, Some(1));
    assert_eq!(b1.committed.len(), 1);
    assert!(
        !seg_b.join("seg_00001.mkv.part").exists(),
        "no partial segment left behind"
    );

    let resume = StartPoint {
        segment: 1,
        first_frame: 96,
        expected_hash: b1.committed[0].next_hash,
    };
    let b2 = run_worker(&plan_b, resume, false);
    assert_eq!(b2.exit, exit::OK, "{:?}", b2.errors);
    assert_eq!(b2.committed.len(), 1);
    assert_eq!(b2.committed[0].index, 1);

    let mut segs = b1.committed.clone();
    segs.extend(b2.committed.clone());
    let full_b = dir.join("b.mkv");
    concat(&t, &seg_b, &segs, &full_b);
    assert_eq!(
        framemd5(&t, &full_b),
        md5_a,
        "resumed render must be bit-identical"
    );

    // --- 3. final mux: audio back, A/V offset preserved -----------------------------
    let out = dir.join("final.mkv");
    let m = mux::plan(
        &full_b,
        &info,
        Container::Mkv,
        VideoCodec::Av1,
        mux::Span::default(),
        false,
        &out,
    );
    let o = Command::new(&t.ffmpeg)
        .args(m.argv.as_slice())
        .output()
        .expect("mux");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let fin = probe::probe(&t.ffmpeg, &t.ffprobe, &out).expect("probe final");
    assert_eq!(fin.audio.len(), 1);
    assert_eq!((fin.video.width, fin.video.height), (320, 240));
    assert_eq!(
        fin.video.sample_aspect,
        fs_types::Rational::new(16, 15),
        "anamorphic pixel aspect must survive segments, concat and mux"
    );
    assert!(
        (fin.video.start_time - fin.audio[0].start_time - 0.25).abs() < 0.02,
        "video must start 0.25 s after audio, got v={} a={}",
        fin.video.start_time,
        fin.audio[0].start_time
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// FFmpeg can't start at an exact frame of a transport stream. A trimmed
/// render that is stopped still continues with the right one.
#[test]
fn a_transport_stream_resumes_bit_exactly() {
    let Some(t) = tools() else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    let dir = tmp("ts");
    let src = dir.join("src.ts");
    #[rustfmt::skip]
    ff(&t, &[
        "-f", "lavfi", "-i", "testsrc2=s=160x96:r=24:d=8", "-c:v", "mpeg2video",
        "-b:v", "2M", "-bf", "2", "-g", "80", "-sc_threshold", "1000000000",
        src.to_str().expect("utf8"),
    ]);
    let run = |name: &str, stop: bool| {
        let segments = dir.join(name);
        let stages = vec![StageConfig::Upscale {
            model: reference(),
            scale: 2,
            denoise: None,
            ai_strength: None,
        }];
        // Frames 24 to 144: neither end is a keyframe.
        let trim = Some(Trim {
            start_s: 1.0,
            end_s: 6.0,
        });
        let (plan, ..) = lossless_plan(&t, &src, &segments, stages, trim, "yuv420p");
        assert_eq!((plan.total_frames, plan.segment_frames), (120, 96));
        let start = StartPoint {
            segment: 0,
            first_frame: 0,
            expected_hash: None,
        };
        let mut log = run_worker(&plan, start, stop);
        let mut done = std::mem::take(&mut log.committed);
        if stop {
            assert_eq!((log.exit, done.len()), (exit::STOPPED, 1));
            let resume = StartPoint {
                segment: 1,
                first_frame: 96,
                expected_hash: done[0].next_hash,
            };
            log = run_worker(&plan, resume, false);
            done.append(&mut log.committed);
        }
        assert_eq!(log.exit, exit::OK, "{:?}", log.errors);
        assert!(log.warnings.is_empty(), "{:?}", log.warnings);
        let out = dir.join(format!("{name}.mkv"));
        concat(&t, &segments, &done, &out);
        framemd5(&t, &out)
    };
    let whole = run("whole", false);
    assert_eq!(whole.len(), 120);
    assert_eq!(run("resumed", true), whole);
    let _ = std::fs::remove_dir_all(dir);
}

/// The mock engine runs the real worker pipeline (decode → tiler and
/// scheduler → interpolation → segments) and must produce exactly the
/// reference backend's frames, also with more tiles in flight, after VRAM
/// OOMs (the tile halves) and not at all once the device is lost.
#[test]
fn mock_engine_runs_the_real_pipeline_like_the_reference() {
    let Some(t) = tools() else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    let dir = tmp("mock");
    let src = source(&t, &dir);
    let start = || StartPoint {
        segment: 0,
        first_frame: 0,
        expected_hash: None,
    };
    let render = |name: &str, env: &[(&str, &str)]| {
        let seg = dir.join(name);
        let (plan, _) = make_plan(&t, &src, &seg);
        let log = run_engine(&plan, start(), false, env);
        let md5 = (log.exit == exit::OK).then(|| {
            let out = dir.join(format!("{name}.mkv"));
            concat(&t, &seg, &log.committed, &out);
            framemd5(&t, &out)
        });
        (log, md5)
    };

    let (r, want) = render("ref", &[("FS_ENGINE", "reference")]);
    assert_eq!(r.exit, exit::OK, "{:?}", r.errors);
    let want = want.expect("reference frames");

    for (name, env) in [
        ("mock", vec![("FS_ENGINE", "mock")]),
        (
            "mock3",
            vec![("FS_ENGINE", "mock"), ("FS_MOCK_IN_FLIGHT", "3")],
        ),
        // 128 px tiles + 4 px context each side = 136 > 100: OOM, the tile
        // halves to 64 (72 ≤ 100) and the frame is retried.
        (
            "mock-oom",
            vec![("FS_ENGINE", "mock"), ("FS_MOCK_OOM_ABOVE", "100")],
        ),
    ] {
        let (log, got) = render(name, &env);
        assert_eq!(log.exit, exit::OK, "{name}: {:?}", log.errors);
        assert_eq!(log.finished, r.finished, "{name}");
        assert_eq!(got.as_ref(), Some(&want), "{name}: frames differ");
        let stats = log.engine.expect("engine stats in progress");
        assert_eq!(stats.backend, Some(fs_types::BackendKind::Mock));
        let reduced = log
            .warnings
            .iter()
            .any(|(c, _)| *c == fs_types::WarningCode::TileReduced);
        assert_eq!(reduced, name == "mock-oom", "{name}: {:?}", log.warnings);
        if name == "mock-oom" {
            assert_eq!(stats.tile, Some(64));
        }
    }

    let (lost, _) = render(
        "mock-lost",
        &[("FS_ENGINE", "mock"), ("FS_MOCK_LOST_AFTER", "10")],
    );
    assert_eq!(lost.exit, exit::DEVICE_LOST, "{:?}", lost.errors);
    assert!(lost.committed.is_empty() || lost.committed.len() < r.committed.len());
}

/// The composed picture of frame `n` of `fel.mkv`: 10-bit Y, U and V of its
/// 4×2 patches, from the formulas in the fixture's README.
fn fel_clip(n: usize) -> [[f64; 8]; 3] {
    let b = 40.0 * (n % 5) as f64;
    let r = 32.0 * (n % 7) as f64 - 96.0;
    let o = 12.0 * (n % 3) as f64;
    let base = [
        200.0,
        300.0 + b,
        400.0,
        700.0,
        600.0,
        250.0 + b,
        480.0,
        850.0,
    ];
    let v = [512.0, 512.0, 512.0, 512.0, 450.0, 512.0, 560.0, 512.0];
    let residual = |el: f64, step: f64| match el {
        0.0 => 0.0,
        _ => el.signum() * ((el.abs() - 0.5) * step + 4.0),
    };
    let curve = |y: f64| if y < 512.0 { y } else { 1.15 * y - 76.8 };
    let el_y = [0.0, 0.0, r, 0.0, 0.0, r, 0.0, -100.0];
    [
        std::array::from_fn(|p| curve(base[p]) + o + residual(el_y[p], 0.502)),
        [
            512.0,
            512.0,
            512.0,
            512.0,
            600.0,
            512.0,
            512.0 + residual(60.0, 0.251),
            440.0,
        ],
        std::array::from_fn(|p| {
            let el = if p == 7 { -60.0 } else { 0.0 };
            v[p] + 0.1 * base[p] - 51.2 + residual(el, 0.251)
        }),
    ]
}

/// Checks the middle of every patch in a 512×288 render of `fel.mkv` from
/// frame `first` on; returns the number of frames.
fn assert_fel_clip(t: &Tools, file: &Path, first: usize) -> usize {
    let o = Command::new(&t.ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(file)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "pipe:1"])
        .output()
        .expect("decode");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let (w, h) = (512, 288);
    let frames = o.stdout.chunks_exact(w * h * 3);
    let count = frames.len();
    for (i, frame) in frames.enumerate() {
        let want = fel_clip(first + i);
        let mut plane = 0;
        for (c, want) in want.iter().enumerate() {
            let (w, h) = if c == 0 { (w, h) } else { (w / 2, h / 2) };
            for (p, want) in want.iter().enumerate() {
                let (x, y) = ((p % 4 * 2 + 1) * w / 8, (p / 4 * 2 + 1) * h / 4);
                let at = plane + (y * w + x) * 2;
                let got = f64::from(u16::from_le_bytes([frame[at], frame[at + 1]]));
                assert!(
                    (got - want).abs() <= 1.6,
                    "frame {i}, plane {c}, patch {p}: {got} instead of {want}"
                );
            }
            plane += w * h * 2;
        }
    }
    count
}

#[test]
fn the_enhancement_layer_is_merged_into_the_picture() {
    let Some(t) = tools() else {
        return eprintln!("skip: FS_FFMPEG/FS_FFPROBE unset");
    };
    let dir = tmp("fel");
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../fs-dovi/tests/fixtures/fel.mkv");
    let begin = || StartPoint {
        segment: 0,
        first_frame: 0,
        expected_hash: None,
    };
    let render = |src: &Path, name: &str, trim: Option<Trim>, start: StartPoint, stop: bool| {
        let seg_dir = dir.join(name);
        let stages = vec![StageConfig::Upscale {
            model: reference(),
            scale: 2,
            denoise: None,
            ai_strength: None,
        }];
        let (mut plan, info, _) = lossless_plan(&t, src, &seg_dir, stages, trim, "yuv420p10le");
        assert!(info.video.dovi.is_some_and(|d| d.profile == 7 && d.fel));
        assert!(plan.decode.enhancement);
        plan.segment_frames = 30;
        let log = run_worker(&plan, start, stop);
        assert!(log.errors.is_empty(), "{:?}", log.errors);
        assert!(log.warnings.is_empty(), "{:?}", log.warnings);
        (log, seg_dir)
    };
    let join = |segs: &[SegmentInfo], seg_dir: &Path, name: &str| {
        let out = dir.join(name);
        concat(&t, seg_dir, segs, &out);
        out
    };

    let (all, seg_dir) = render(&src, "all", None, begin(), false);
    assert_eq!((all.exit, all.finished), (exit::OK, Some((72, 72))));
    let whole = join(&all.committed, &seg_dir, "all.mkv");
    assert_eq!(assert_fel_clip(&t, &whole, 0), 72);

    // A trim from between two keyframes: the layers and the metadata line up.
    // 1.49 s is between frames 35 and 36.
    let trim = Trim {
        start_s: 1.49,
        end_s: 2.33,
    };
    let (cut, seg_dir) = render(&src, "cut", Some(trim), begin(), false);
    assert_eq!(cut.exit, exit::OK);
    let (frames, _) = cut.finished.expect("finished");
    assert!((20..=21).contains(&frames), "{frames} frames");
    let cut = join(&cut.committed, &seg_dir, "cut.mkv");
    assert_eq!(assert_fel_clip(&t, &cut, 36) as u64, frames);

    // Copied out from 0.3 s: the MP4's edit list hides the first eight frames,
    // which start before zero.
    let copied = dir.join("copied.mp4");
    let [from, to] = [&src, &copied].map(|p| p.to_str().expect("path"));
    let args = ["-ss", "0.3", "-i", from, "-map", "0:v", "-c", "copy"];
    ff(&t, &[&args[..], &["-strict", "unofficial", to]].concat());
    let (hidden, seg_dir) = render(&copied, "copied", None, begin(), false);
    assert_eq!((hidden.exit, hidden.finished), (exit::OK, Some((64, 64))));
    let hidden = join(&hidden.committed, &seg_dir, "copied.mkv");
    assert_eq!(assert_fel_clip(&t, &hidden, 8), 64);

    // Stopped after the first segment and resumed: the same picture.
    let (half, seg_dir) = render(&src, "resumed", None, begin(), true);
    assert_eq!(half.exit, exit::STOPPED);
    let resume = StartPoint {
        segment: 1,
        first_frame: 30,
        expected_hash: half.committed[0].next_hash,
    };
    let (rest, _) = render(&src, "resumed", None, resume, false);
    assert_eq!(rest.exit, exit::OK);
    let mut segs = half.committed;
    segs.extend(rest.committed);
    let resumed = join(&segs, &seg_dir, "resumed.mkv");
    assert_eq!(framemd5(&t, &resumed), framemd5(&t, &whole));
    let _ = std::fs::remove_dir_all(dir);
}
