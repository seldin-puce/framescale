//! Dolby Vision sources. Before planning: the enhancement layer's probe.
//! Step 4b: read the source's RPUs and write them into the rendered video.
//! Blocking; a failure only costs the Dolby Vision.

use std::fs::File;
use std::io::{BufWriter, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use fs_dovi::{DoviConfig, SourceRpus};
use fs_media::plan::{self, DoviPlan};
use fs_media::{argv, probe};
use fs_types::MediaInfo;
use fs_types::worker::{DecodePlan, RenderPlan};

use crate::runner::Services;

/// Probes a source that is to be rendered. If it has a full enhancement layer
/// that can't be merged into its picture, the second value says why.
pub(crate) async fn probe_source(
    ffmpeg: &Path,
    ffprobe: &Path,
    input: &Path,
) -> Result<(MediaInfo, Option<String>), String> {
    let (ffmpeg, ffprobe) = (ffmpeg.to_path_buf(), ffprobe.to_path_buf());
    let input = input.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let mut info = probe::probe(&ffprobe, &input).map_err(|e| e.to_string())?;
        let problem = if plan::merges_enhancement_layer(&info) {
            probe::probe_layers(&ffmpeg, &mut info).err()
        } else {
            None
        };
        Ok((info, problem))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Cancels a running [`DoviStep`] from outside.
#[derive(Debug, Clone, Default)]
pub(crate) struct Stop {
    flag: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
}

impl Stop {
    pub(crate) fn stop(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.kill();
    }

    fn kill(&self) {
        if let Ok(mut child) = self.child.lock()
            && let Some(c) = child.as_mut()
        {
            let _ = c.kill();
        }
    }
}

#[derive(Debug)]
pub(crate) struct DoviStep {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    source: PathBuf,
    stream_index: u32,
    decode: DecodePlan,
    dv: DoviPlan,
    /// The encoded size.
    size: (u32, u32),
    rendered: u64,
    video: PathBuf,
    out: PathBuf,
    stop: Stop,
}

impl DoviStep {
    pub(crate) fn new(
        svc: &Services,
        plan: &RenderPlan,
        dv: DoviPlan,
        info: &MediaInfo,
        rendered: u64,
        video: PathBuf,
        out: PathBuf,
    ) -> Self {
        Self {
            ffmpeg: svc.ffmpeg.clone(),
            ffprobe: svc.ffprobe.clone(),
            source: PathBuf::from(&info.path),
            stream_index: info.video.index,
            decode: plan.decode.clone(),
            dv,
            size: (plan.encode.width, plan.encode.height),
            rendered,
            video,
            out,
            stop: Stop::default(),
        }
    }

    pub(crate) fn stop_handle(&self) -> Stop {
        self.stop.clone()
    }

    /// Write `out`; on error nothing of it is left behind.
    pub(crate) fn run(self) -> Result<(), String> {
        let part = self.out.with_extension("mkv.part");
        let result = self
            .write(&part)
            .and_then(|()| std::fs::rename(&part, &self.out).map_err(|e| e.to_string()));
        if result.is_err() {
            let _ = std::fs::remove_file(&part);
            let _ = std::fs::remove_file(&self.out);
        }
        result
    }

    fn write(&self, part: &Path) -> Result<(), String> {
        self.check_leading_frames()?;
        let first_shown_s = self.first_shown_s()?;
        let src = self.source_rpus()?;
        let rendered = usize::try_from(self.rendered).map_err(|e| e.to_string())?;
        let k0 =
            plan::dolby_vision_first_frame(&src, &self.decode, &self.dv, rendered, first_shown_s)?;
        // Black-bar offsets can only be scaled and cropped.
        let moved = if self.dv.rotated {
            Some("rotated")
        } else if self.decode.stabilize.is_some() {
            Some("stabilized")
        } else {
            None
        };
        if let Some(how) = moved
            && fs_dovi::has_active_area(&src)
        {
            return Err(format!(
                "its black-bar offsets can't follow a {how} picture"
            ));
        }
        let dv = &self.dv;
        let rpus = fs_dovi::prepare_rpus(&src, k0, rendered, dv.conversion, &dv.geometry)
            .map_err(|e| e.to_string())?;
        let config = DoviConfig::profile8(
            dv.bl_compat_id,
            self.size.0,
            self.size.1,
            dv.fps_num,
            dv.fps_den,
        );
        let input = File::open(&self.video).map_err(|e| e.to_string())?;
        let output = File::create(part).map_err(|e| e.to_string())?;
        let mut output = BufWriter::new(output);
        fs_dovi::inject(
            input,
            &mut output,
            &rpus,
            &config,
            dv.fps_num,
            dv.fps_den,
            &self.stop.flag,
        )
        .map_err(|e| e.to_string())?;
        output.into_inner().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// When the decoder's first frame shows, on the source's timeline.
    fn first_shown_s(&self) -> Result<f64, String> {
        let out = fs_proc::command(&self.ffmpeg)
            .args(argv::first_frame_probe(&self.decode).as_slice())
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("could not run ffmpeg: {e}"))?;
        let at = probe::showinfo_pts_time(&String::from_utf8_lossy(&out.stderr))
            .ok_or("the decoder's first frame couldn't be read")?;
        Ok(at + argv::seek_seconds(&self.decode, 0))
    }

    fn check_leading_frames(&self) -> Result<(), String> {
        let out = fs_proc::command(&self.ffprobe)
            .args(probe::leading_frames_argv(&self.source, self.stream_index).as_slice())
            .output()
            .map_err(|e| format!("could not run ffprobe: {e}"))?;
        match probe::skips_leading_frames(&String::from_utf8_lossy(&out.stdout)) {
            Some(false) => Ok(()),
            Some(true) => Err("the source starts with frames that aren't shown".into()),
            None => Err("the source's first frames couldn't be read".into()),
        }
    }

    fn source_rpus(&self) -> Result<SourceRpus, String> {
        let mut cmd = fs_proc::command(&self.ffmpeg);
        cmd.args(argv::dovi_extract(&self.source, self.stream_index).as_slice())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        fs_proc::prepare(&mut cmd);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("could not start ffmpeg: {e}"))?;
        let (Some(stdout), Some(mut stderr)) = (child.stdout.take(), child.stderr.take()) else {
            return Err("no ffmpeg pipes".into());
        };
        if let Ok(mut slot) = self.stop.child.lock() {
            *slot = Some(child);
        }
        // Cancelled before the child could be killed.
        if self.stop.flag.load(Ordering::SeqCst) {
            self.stop.kill();
        }
        let errors = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stderr.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        });
        // A failed read drops the pipe, which ends ffmpeg.
        let read = fs_dovi::read_source_rpus(stdout, &self.stop.flag);
        if read.is_err() {
            self.stop.kill();
        }
        let child = self.stop.child.lock().ok().and_then(|mut c| c.take());
        let status = child.ok_or("lost ffmpeg")?.wait();
        let errors = errors.join().unwrap_or_default();
        let ok = status.map_err(|e| e.to_string())?.success();
        if !ok && !errors.trim().is_empty() {
            let tail: Vec<_> = errors.lines().rev().take(5).collect();
            return Err(tail.join(" | "));
        }
        let src = read.map_err(|e| e.to_string())?;
        if !ok {
            return Err("ffmpeg failed while reading the source".into());
        }
        Ok(src)
    }
}
