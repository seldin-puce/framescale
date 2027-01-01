//! IPC commands. Every Pro gate is enforced here in Rust (and again in the
//! worker). The UI's lock icons are only hints.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use fs_core::JobCommand;
use fs_types::{
    DeviceUuid, EcoMode, GpuDevice, JobEvent, JobId, JobSpec, JobState, JobSummary, MediaInfo,
    PauseMode, Telemetry,
};
use serde::Serialize;
use tauri::State;
use tauri::ipc::Channel;

use crate::state::AppState;

type S<'a> = State<'a, Arc<AppState>>;

/// Error shape the UI can switch on.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CmdError {
    pub code: &'static str,
    pub message: String,
}

type R<T> = Result<T, CmdError>;

fn err(code: &'static str, message: impl Into<String>) -> CmdError {
    CmdError {
        code,
        message: message.into(),
    }
}

fn journal<T>(
    s: &AppState,
    f: impl FnOnce(&mut fs_journal::Journal) -> fs_journal::Result<T>,
) -> R<T> {
    let mut j = s
        .journal
        .lock()
        .map_err(|_| err("internal", "journal lock poisoned"))?;
    f(&mut j).map_err(|e| err("journal", e.to_string()))
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    pub ready: bool,
    pub devices: Vec<GpuDevice>,
    pub selected: Option<DeviceUuid>,
    pub discovery_error: Option<String>,
    pub encoders: Vec<String>,
}

#[tauri::command]
pub fn hardware_info(state: S<'_>) -> HardwareInfo {
    let selected = state.selected_device().map(|d| d.uuid);
    let hw = state.hw.read();
    match hw {
        Ok(h) => HardwareInfo {
            ready: h.encoders.is_some(),
            devices: h.devices.clone(),
            selected,
            discovery_error: h.discovery_error.clone(),
            encoders: h.encoders.iter().flatten().cloned().collect(),
        },
        Err(_) => HardwareInfo {
            ready: false,
            devices: vec![],
            selected,
            discovery_error: None,
            encoders: vec![],
        },
    }
}

/// Manual GPU override (`None` = automatic). Takes effect for the next job.
#[tauri::command]
pub fn set_preferred_device(state: S<'_>, uuid: Option<DeviceUuid>) -> R<()> {
    let mut s = state
        .settings
        .lock()
        .map_err(|_| err("internal", "settings lock"))?;
    s.preferred_device = uuid;
    s.save(&state.paths.settings)
        .map_err(|e| err("io", e.to_string()))
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeResult {
    pub path: String,
    pub info: Option<MediaInfo>,
    pub error: Option<String>,
}

#[tauri::command]
pub async fn probe_media(state: S<'_>, paths: Vec<String>) -> R<Vec<ProbeResult>> {
    let (ffmpeg, ffprobe) = (state.paths.ffmpeg.clone(), state.paths.ffprobe.clone());
    tauri::async_runtime::spawn_blocking(move || {
        paths
            .into_iter()
            .map(
                |p| match fs_media::probe::probe(&ffmpeg, &ffprobe, &PathBuf::from(&p)) {
                    Ok(info) => ProbeResult {
                        path: p,
                        info: Some(info),
                        error: None,
                    },
                    Err(e) => ProbeResult {
                        path: p,
                        info: None,
                        error: Some(e.to_string()),
                    },
                },
            )
            .collect()
    })
    .await
    .map_err(|e| err("internal", e.to_string()))
}

#[tauri::command]
pub fn enqueue_jobs(app: tauri::AppHandle, state: S<'_>, mut specs: Vec<JobSpec>) -> R<Vec<JobId>> {
    use tauri::Manager;
    for spec in &mut specs {
        validate_pipeline(&spec.pipeline)?;
        models_ready(&state, &spec.pipeline)?;
        crate::custom_models::resolve(&state.paths.downloads, &mut spec.pipeline)
            .map_err(|e| err("modelMissing", e))?;
        if let Some(why) = spec.output.problem() {
            return Err(err("invalidOutput", why));
        }
        if let Some(why) = spec.trim.as_ref().and_then(fs_types::Trim::problem) {
            return Err(err("invalidTrim", why));
        }
        if spec.pipeline.stabilize().is_some() && !stabilize_available(&state) {
            return Err(err(
                "unsupported",
                "this FFmpeg build has no vid.stab, so Stabilize isn't available",
            ));
        }
    }
    // Never overwrite: not an existing file, not another job's pending output.
    let mut taken: std::collections::HashSet<String> = journal(&state, |j| j.list_jobs())?
        .into_iter()
        .filter(|j| !matches!(j.state, JobState::Done | JobState::Cancelled))
        .map(|j| j.spec.output.path)
        .collect();
    let videos = app.path().video_dir().ok();
    for spec in &mut specs {
        let out =
            crate::portal::safe_output(&spec.output.path, videos.as_deref()).ok_or_else(|| {
                err(
                    "invalidOutput",
                    "FrameScale can't save next to a video opened through the file portal, \
                     and it can't write to your Videos folder. Choose an output folder in \
                     the Output settings.",
                )
            })?;
        if out != spec.output.path {
            tracing::info!(from = %spec.output.path, to = %out, "output moved out of a portal document folder");
        }
        spec.output.path = unique_output(&out, &taken);
        taken.insert(spec.output.path.clone());
    }
    let mut ids = Vec::with_capacity(specs.len());
    for spec in &specs {
        let id = JobId::new();
        journal(&state, |j| j.insert_job(id, spec))?;
        state.emit(JobEvent::StateChanged {
            job: id,
            state: JobState::Queued,
            reason: None,
        });
        ids.push(id);
    }
    state.queue_changed.notify_one();
    Ok(ids)
}

/// `clip_framescale_2x.mp4` → `clip_framescale_2x (2).mp4`, … while the name
/// is taken on disk or by a queued job.
fn unique_output(path: &str, taken: &std::collections::HashSet<String>) -> String {
    let free = |c: &std::path::Path| !c.exists() && !taken.contains(c.to_string_lossy().as_ref());
    let p = std::path::Path::new(path);
    if free(p) {
        return path.to_owned();
    }
    let stem = p
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let ext = p
        .extension()
        .map_or_else(String::new, |e| format!(".{}", e.to_string_lossy()));
    (2u32..)
        .map(|i| p.with_file_name(format!("{stem} ({i}){ext}")))
        .find(|c| free(c))
        .map_or_else(|| path.to_owned(), |c| c.to_string_lossy().into_owned())
}

fn validate_pipeline(pipeline: &fs_types::PipelineSpec) -> R<()> {
    pipeline
        .validate()
        .map_err(|e| err("invalidPipeline", format!("{e:?}")))
}

/// Face Fix needs CodeFormer, which the user downloads on first use.
fn models_ready(state: &AppState, pipeline: &fs_types::PipelineSpec) -> R<()> {
    let face_fix = pipeline
        .stages
        .iter()
        .any(|s| matches!(s, fs_types::StageConfig::FaceFix { .. }));
    if face_fix
        && !crate::downloads::status(&state.paths.downloads, "codeformer")
            .is_ok_and(|s| s.installed)
    {
        return Err(err(
            "modelMissing",
            "Face Fix needs the CodeFormer model: turn Face Fix off and on to download it",
        ));
    }
    Ok(())
}

/// Is an on-demand model (CodeFormer, 2xLiveActionV1) downloaded? Also its size and license.
#[tauri::command]
pub fn model_status(state: S<'_>, id: String) -> R<fs_types::ModelStatus> {
    crate::downloads::status(&state.paths.downloads, &id).map_err(|e| err("modelStatus", e))
}

/// Download an on-demand model the user agreed to (verified against the
/// pinned SHA-256). One download at a time; `cancel_model_download` stops it.
#[tauri::command]
pub async fn download_model(
    state: S<'_>,
    id: String,
    on_progress: Channel<fs_types::DownloadProgress>,
) -> R<()> {
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let mut slot = state
            .model_download
            .lock()
            .map_err(|_| err("download", "internal lock poisoned"))?;
        if slot.is_some() {
            return Err(err("download", "a model is already downloading"));
        }
        *slot = Some(cancel.clone());
    }
    tracing::info!(%id, "downloading model");
    let result = crate::downloads::download(&state.paths.downloads, &id, &cancel, |p| {
        let _ = on_progress.send(p);
    })
    .await;
    if let Ok(mut slot) = state.model_download.lock() {
        *slot = None;
    }
    match &result {
        Ok(()) => tracing::info!(%id, "model downloaded"),
        Err(e) => tracing::warn!(%id, error = %e, "model download failed"),
    }
    result.map_err(|e| {
        if e == "cancelled" {
            err("cancelled", e)
        } else {
            err("download", e)
        }
    })
}

#[tauri::command]
pub fn cancel_model_download(state: S<'_>) {
    if let Ok(slot) = state.model_download.lock()
        && let Some(c) = slot.as_ref()
    {
        c.store(true, Ordering::Relaxed);
    }
}

/// Resolves once a newer preview (or `cancel_preview`) has replaced `epoch`.
async fn preview_superseded(state: &AppState, epoch: u64) {
    loop {
        let changed = state.preview_cancel.notified();
        tokio::pin!(changed);
        changed.as_mut().enable();
        if state.preview_epoch.load(Ordering::SeqCst) != epoch {
            return;
        }
        changed.await;
    }
}

/// Stop the running preview render, if any (its worker is killed).
#[tauri::command]
pub fn cancel_preview(state: S<'_>) {
    state.preview_epoch.fetch_add(1, Ordering::SeqCst);
    state.preview_cancel.notify_waiters();
}

/// Render a 2 s preview of `path` at `at_s` with the given pipeline. The
/// result's `prefix` is served through the `fs://` protocol. Progress streams
/// over `on_progress`. One preview runs at a time: starting one stops the last.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn render_preview(
    state: S<'_>,
    path: String,
    at_s: f64,
    seconds: f64,
    mut pipeline: fs_types::PipelineSpec,
    crop: Option<fs_types::Crop>,
    on_progress: Channel<fs_types::PreviewProgress>,
) -> R<fs_types::PreviewResult> {
    validate_pipeline(&pipeline)?;
    models_ready(&state, &pipeline)?;
    crate::custom_models::resolve(&state.paths.downloads, &mut pipeline)
        .map_err(|e| err("modelMissing", e))?;
    if pipeline.stabilize().is_some() && !stabilize_available(&state) {
        return Err(err(
            "unsupported",
            "this FFmpeg build has no vid.stab, so Stabilize isn't available",
        ));
    }
    let epoch = state.preview_epoch.fetch_add(1, Ordering::SeqCst) + 1;
    state.preview_cancel.notify_waiters();
    let tools = fs_core::preview::PreviewTools {
        ffmpeg: state.paths.ffmpeg.clone(),
        ffprobe: state.paths.ffprobe.clone(),
        worker: state.paths.worker.clone(),
        models_dir: state.paths.models.clone(),
        downloads_dir: Some(state.paths.downloads.clone()),
        tile_cache: Some(state.paths.tile_cache.clone()),
        device: state.selected_device(),
    };
    fs_core::preview::prune(&state.paths.previews, 6);
    tracing::info!(%path, at_s, seconds, stages = pipeline.stages.len(), "rendering preview");
    let report = |p: fs_types::PreviewProgress| {
        let _ = on_progress.send(p);
    };
    let input = PathBuf::from(&path);
    let render = fs_core::preview::render(
        &tools,
        &input,
        at_s,
        seconds,
        &pipeline,
        crop,
        &state.paths.previews,
        &report,
    );
    let res = tokio::select! {
        r = render => r,
        () = preview_superseded(&state, epoch) => {
            tracing::info!(%path, "preview cancelled");
            return Err(err("cancelled", "preview cancelled"));
        }
    };
    match res {
        Ok(r) => {
            tracing::info!(
                frames = r.after_frames,
                w = r.width,
                h = r.height,
                ms = r.elapsed_ms,
                device = ?r.device,
                "preview ready"
            );
            Ok(r)
        }
        Err(e) => {
            tracing::warn!(error = %e, "preview failed");
            Err(err("preview", e))
        }
    }
}

/// Cached JPEG thumbnail; returns its `fs://` path (e.g. `thumbs/<key>.jpg`).
#[tauri::command]
pub async fn thumbnail(state: S<'_>, path: String) -> R<String> {
    // Adding 200 clips asks for 200 thumbnails at once: make a few at a time
    // rather than start 200 FFmpeg processes together.
    static MAKING: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);
    let _permit = MAKING
        .acquire()
        .await
        .map_err(|e| err("internal", e.to_string()))?;
    fs_core::preview::thumbnail(
        &state.paths.ffmpeg,
        &state.paths.ffprobe,
        &PathBuf::from(&path),
        &state.paths.thumbs,
    )
    .await
    .map_err(|e| {
        tracing::warn!(%path, error = %e, "thumbnail failed");
        err("thumbnail", e)
    })
}

/// The output file of a finished job. Paths come from the journal, never from
/// the webview, so these commands can't be used to open arbitrary files.
fn finished_output(state: &AppState, id: JobId) -> R<PathBuf> {
    let (job_state, spec) = journal(state, |j| Ok((j.state(id)?, j.spec(id)?)))?;
    if job_state != JobState::Done {
        return Err(err("notFinished", "this job hasn't finished yet"));
    }
    let path = PathBuf::from(spec.output.path);
    if !path.exists() {
        return Err(err(
            "notFound",
            format!("{} was moved or deleted", path.display()),
        ));
    }
    Ok(path)
}

/// Play the rendered video in the system's default player.
#[tauri::command]
pub fn open_output(app: tauri::AppHandle, state: S<'_>, id: JobId) -> R<()> {
    use tauri_plugin_opener::OpenerExt;
    let path = finished_output(&state, id)?;
    app.opener()
        .open_path(path.to_string_lossy(), None::<&str>)
        .map_err(|e| err("open", e.to_string()))
}

/// Show the rendered video in the file manager, selected.
#[tauri::command]
pub fn reveal_output(app: tauri::AppHandle, state: S<'_>, id: JobId) -> R<()> {
    use tauri_plugin_opener::OpenerExt;
    let path = finished_output(&state, id)?;
    app.opener()
        .reveal_item_in_dir(path)
        .map_err(|e| err("reveal", e.to_string()))
}

/// Play the original source of a job in the system's default player.
#[tauri::command]
pub fn open_source(app: tauri::AppHandle, state: S<'_>, id: JobId) -> R<()> {
    use tauri_plugin_opener::OpenerExt;
    let path = PathBuf::from(journal(&state, |j| j.spec(id))?.input);
    if !path.exists() {
        return Err(err(
            "notFound",
            format!("{} was moved or deleted", path.display()),
        ));
    }
    app.opener()
        .open_path(path.to_string_lossy(), None::<&str>)
        .map_err(|e| err("open", e.to_string()))
}

/// Keep a newly opened viewer session; older ones are closed.
fn keep_session(
    state: &AppState,
    session: fs_core::compare::CompareSession,
) -> fs_types::CompareInfo {
    let info = session.info.clone();
    if let Ok(mut open) = state.compare.lock() {
        open.push_back(Arc::new(session));
        // One viewer: older sessions only linger while the UI switches over.
        while open.len() > 2 {
            if let Some(old) = open.pop_front() {
                old.close();
            }
        }
    }
    info
}

/// Show a clip that hasn't been rendered (the frame under the preview
/// marker): a source-only session on the same frame server as
/// `compare_open`, so `compare/<session>/before/<n>.jpg` is source frame n.
#[tauri::command]
pub async fn source_open(state: S<'_>, path: String, max_width: u32) -> R<fs_types::CompareInfo> {
    let source = PathBuf::from(&path);
    if !source.is_file() {
        return Err(err("notFound", format!("{path} was moved or deleted")));
    }
    let session = fs_core::compare::CompareSession::open_source(
        &state.paths.ffmpeg,
        &state.paths.ffprobe,
        &source,
        max_width,
    )
    .await
    .map_err(|e| err("compare", e))?;
    Ok(keep_session(&state, session))
}

/// Start comparing a finished render with its source. Frames are served by
/// the `fs://` protocol (`compare/<session>/…`, see `protocol.rs`).
#[tauri::command]
pub async fn compare_open(state: S<'_>, id: JobId, max_width: u32) -> R<fs_types::CompareInfo> {
    let output = finished_output(&state, id)?;
    let spec = journal(&state, |j| j.spec(id))?;
    let view = fs_core::compare::SourceView {
        offset_s: spec.trim.map_or(0.0, |t| t.start_s),
        slow: spec.pipeline.slow_motion().unwrap_or(1),
        crop: spec.crop,
    };
    let source = PathBuf::from(spec.input);
    if !source.exists() {
        return Err(err(
            "notFound",
            format!("the original, {}, was moved or deleted", source.display()),
        ));
    }
    let session = fs_core::compare::CompareSession::open(
        &state.paths.ffmpeg,
        &state.paths.ffprobe,
        &source,
        &output,
        view,
        max_width,
    )
    .await
    .map_err(|e| err("compare", e))?;
    Ok(keep_session(&state, session))
}

/// Stop a comparison's decoders.
#[tauri::command]
pub fn compare_close(state: S<'_>, session: String) {
    if let Ok(mut open) = state.compare.lock() {
        open.retain(|s| {
            let keep = s.info.session != session;
            if !keep {
                s.close();
            }
            keep
        });
    }
}

#[tauri::command]
pub fn list_jobs(state: S<'_>) -> R<Vec<JobSummary>> {
    journal(&state, |j| j.list_jobs())
}

fn active_commands(
    state: &AppState,
    id: JobId,
) -> Option<tokio::sync::mpsc::UnboundedSender<JobCommand>> {
    state
        .active
        .lock()
        .ok()?
        .as_ref()
        .filter(|a| a.id == id)
        .map(|a| a.commands.clone())
}

#[tauri::command]
pub fn pause_job(state: S<'_>, id: JobId, mode: PauseMode) -> R<()> {
    let tx = active_commands(&state, id).ok_or_else(|| err("notRunning", "job is not running"))?;
    tx.send(JobCommand::Pause(mode))
        .map_err(|_| err("notRunning", "job finished"))
}

/// Resume a paused job, or re-queue an interrupted/failed one (it continues
/// from its last committed segment).
#[tauri::command]
pub fn resume_job(state: S<'_>, id: JobId) -> R<()> {
    if let Some(tx) = active_commands(&state, id) {
        return tx
            .send(JobCommand::Resume)
            .map_err(|_| err("notRunning", "job finished"));
    }
    match journal(&state, |j| j.state(id))? {
        JobState::Interrupted | JobState::Failed | JobState::Paused => {
            journal(&state, |j| j.set_state(id, JobState::Queued, None))?;
            state.emit(JobEvent::StateChanged {
                job: id,
                state: JobState::Queued,
                reason: None,
            });
            state.queue_changed.notify_one();
            Ok(())
        }
        s => Err(err("invalidState", format!("cannot resume a {s:?} job"))),
    }
}

#[tauri::command]
pub fn cancel_job(state: S<'_>, id: JobId) -> R<()> {
    if let Some(tx) = active_commands(&state, id) {
        return tx
            .send(JobCommand::Cancel)
            .map_err(|_| err("notRunning", "job finished"));
    }
    journal(&state, |j| j.set_state(id, JobState::Cancelled, None))?;
    let _ = std::fs::remove_dir_all(state.paths.work_root.join(id.to_string()));
    state.emit(JobEvent::StateChanged {
        job: id,
        state: JobState::Cancelled,
        reason: None,
    });
    Ok(())
}

#[tauri::command]
pub fn remove_job(state: S<'_>, id: JobId) -> R<()> {
    if active_commands(&state, id).is_some() {
        return Err(err("running", "cancel the job before removing it"));
    }
    journal(&state, |j| j.delete_job(id))?;
    let _ = std::fs::remove_dir_all(state.paths.work_root.join(id.to_string()));
    Ok(())
}

#[tauri::command]
pub fn reorder_jobs(state: S<'_>, order: Vec<JobId>) -> R<()> {
    journal(&state, |j| j.reorder(&order))?;
    state.queue_changed.notify_one();
    Ok(())
}

#[tauri::command]
pub fn set_eco_mode(state: S<'_>, mode: EcoMode) -> R<()> {
    let mut s = state
        .settings
        .lock()
        .map_err(|_| err("internal", "settings lock"))?;
    s.eco = mode;
    s.save(&state.paths.settings)
        .map_err(|e| err("io", e.to_string()))
}

#[tauri::command]
pub fn disk_free(path: String) -> Option<u64> {
    fs_core::storage::free_space(&PathBuf::from(path))
}

/// Stream job events to the UI until the window goes away.
#[tauri::command]
pub fn subscribe_jobs(state: S<'_>, channel: Channel<JobEvent>) {
    let mut rx = state.job_events.subscribe();
    tauri::async_runtime::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    if channel.send(ev).is_err() {
                        return;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => return,
            }
        }
    });
}

/// Stream telemetry (≈2 Hz) to the UI.
#[tauri::command]
pub fn subscribe_telemetry(state: S<'_>, channel: Channel<Telemetry>) {
    let mut rx = state.telemetry.subscribe();
    tauri::async_runtime::spawn(async move {
        while rx.changed().await.is_ok() {
            let t = rx.borrow_and_update().clone();
            if channel.send(t).is_err() {
                return;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::unique_output;

    #[test]
    fn output_names_never_collide() {
        let dir = std::env::temp_dir().join(format!("fs-unique-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let p = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let none = std::collections::HashSet::new();
        assert_eq!(unique_output(&p("a_2x.mp4"), &none), p("a_2x.mp4"));
        std::fs::write(p("a_2x.mp4"), b"").expect("w");
        assert_eq!(unique_output(&p("a_2x.mp4"), &none), p("a_2x (2).mp4"));
        let taken = [p("a_2x (2).mp4")].into_iter().collect();
        assert_eq!(unique_output(&p("a_2x.mp4"), &taken), p("a_2x (3).mp4"));
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// What this build's FFmpeg can do beyond the basics.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Capabilities {
    /// vid.stab (`vidstabdetect`/`vidstabtransform`) for the Stabilize stage.
    pub stabilize: bool,
}

/// Asked once per run: `ffmpeg -filters`.
fn stabilize_available(state: &AppState) -> bool {
    static FOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| {
        let mut cmd = fs_proc::command(&state.paths.ffmpeg);
        cmd.args(["-hide_banner", "-filters"])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        fs_proc::prepare(&mut cmd);
        cmd.output().is_ok_and(|o| {
            let text = String::from_utf8_lossy(&o.stdout);
            text.contains(" vidstabdetect ") && text.contains(" vidstabtransform ")
        })
    })
}

#[tauri::command]
pub async fn capabilities(state: S<'_>) -> R<Capabilities> {
    let state = Arc::clone(&state);
    tauri::async_runtime::spawn_blocking(move || Capabilities {
        stabilize: stabilize_available(&state),
    })
    .await
    .map_err(|e| err("internal", e.to_string()))
}

/// Find black bars: `cropdetect` at five points through the clip, merged
/// into the smallest crop that keeps every picture found. `None`: no bars.
#[tauri::command]
pub async fn detect_crop(state: S<'_>, path: String) -> R<Option<fs_types::Crop>> {
    let (ffmpeg, ffprobe) = (state.paths.ffmpeg.clone(), state.paths.ffprobe.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let input = PathBuf::from(&path);
        let info = fs_media::probe::probe(&ffmpeg, &ffprobe, &input)
            .map_err(|e| err("probe", e.to_string()))?;
        let v = &info.video;
        let (w, h) = if v.rotation % 180 == 90 {
            (v.height, v.width)
        } else {
            (v.width, v.height)
        };
        let duration = info.duration_s.max(0.0);
        let mut found: Option<(u32, u32, u32, u32)> = None; // x0, y0, x1, y1
        for k in 1..=5 {
            let at = if duration > 4.0 {
                duration * f64::from(k) / 6.0
            } else {
                0.0
            };
            let seek = fs_media::seek::Video::new(&input, &info).seek(&ffmpeg, at);
            let argv = fs_media::argv::crop_detect(&input, v.index, &seek, 24);
            let mut cmd = fs_proc::command(&ffmpeg);
            cmd.args(argv.as_slice())
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null());
            fs_proc::prepare(&mut cmd);
            let Ok(o) = cmd.output() else { continue };
            let Some(c) = fs_media::argv::parse_crop_detect(&String::from_utf8_lossy(&o.stderr))
            else {
                continue;
            };
            // A dark scene reports a tiny box; it says nothing about the bars.
            if c.width < w / 4 || c.height < h / 4 {
                continue;
            }
            let b = (c.x, c.y, c.x + c.width, c.y + c.height);
            found = Some(match found {
                None => b,
                Some(f) => (f.0.min(b.0), f.1.min(b.1), f.2.max(b.2), f.3.max(b.3)),
            });
            if duration <= 4.0 {
                break;
            }
        }
        let Some((x0, y0, x1, y1)) = found else {
            return Ok(None);
        };
        // Even values inside the frame, rounded inwards.
        let (x0, y0) = (x0.div_ceil(2) * 2, y0.div_ceil(2) * 2);
        let (x1, y1) = (x1.min(w) / 2 * 2, y1.min(h) / 2 * 2);
        let crop = fs_types::Crop {
            x: x0,
            y: y0,
            width: x1.saturating_sub(x0),
            height: y1.saturating_sub(y0),
        };
        // Bars thinner than 1 % aren't worth cropping.
        let trivial = crop.width * 100 >= w * 99 && crop.height * 100 >= h * 99;
        Ok((!trivial && crop.problem(w, h).is_none()).then_some(crop))
    })
    .await
    .map_err(|e| err("internal", e.to_string()))?
}

#[tauri::command]
pub fn list_custom_models(state: S<'_>) -> Vec<crate::custom_models::CustomModel> {
    crate::custom_models::list(&state.paths.downloads)
}

/// Import an ESRGAN, Compact or SPAN checkpoint the user picked.
#[tauri::command]
pub async fn import_model(state: S<'_>, path: String) -> R<crate::custom_models::CustomModel> {
    let downloads = state.paths.downloads.clone();
    tracing::info!(%path, "importing a model");
    let r = tauri::async_runtime::spawn_blocking(move || {
        crate::custom_models::import(&downloads, std::path::Path::new(&path))
    })
    .await
    .map_err(|e| err("internal", e.to_string()))?;
    if let Err(e) = &r {
        tracing::warn!(error = %e, "model import failed");
    }
    r.map_err(|e| err("import", e))
}

#[tauri::command]
pub fn remove_custom_model(state: S<'_>, id: String) -> R<()> {
    crate::custom_models::remove(&state.paths.downloads, &id).map_err(|e| err("io", e))
}

#[tauri::command]
pub fn update_prefs(app: tauri::AppHandle, state: S<'_>) -> R<crate::updates::UpdatePrefs> {
    let s = state
        .settings
        .lock()
        .map_err(|_| err("internal", "settings lock"))?;
    Ok(crate::updates::UpdatePrefs {
        auto: s.update_checks,
        last_check: s.last_update_check,
        current: app.package_info().version.to_string(),
        managed: crate::updates::managed_by().map(str::to_owned),
    })
}

#[tauri::command]
pub fn set_update_checks(state: S<'_>, enabled: bool) -> R<()> {
    let mut s = state
        .settings
        .lock()
        .map_err(|_| err("internal", "settings lock"))?;
    s.update_checks = Some(enabled);
    s.save(&state.paths.settings)
        .map_err(|e| err("io", e.to_string()))
}

/// `manual`: the user clicked "Check for updates". Otherwise this checks
/// only when automatic checks are on and the last one is a day old, and
/// resolves to `None` without going online.
#[tauri::command]
pub async fn check_for_update(
    app: tauri::AppHandle,
    state: S<'_>,
    manual: bool,
) -> R<Option<crate::updates::UpdateInfo>> {
    if let Some(by) = crate::updates::managed_by() {
        return if manual {
            Err(err(
                "update",
                format!("Updates for this copy come from {by}."),
            ))
        } else {
            Ok(None)
        };
    }
    let now = crate::updates::now();
    {
        let mut s = state
            .settings
            .lock()
            .map_err(|_| err("internal", "settings lock"))?;
        if !manual && !crate::updates::due(s.update_checks, s.last_update_check, now) {
            return Ok(None);
        }
        s.last_update_check = Some(now);
        let _ = s.save(&state.paths.settings);
    }
    crate::updates::check(&app)
        .await
        .map_err(|e| err("update", e))
}

#[tauri::command]
pub async fn install_update(
    app: tauri::AppHandle,
    on_progress: Channel<fs_types::DownloadProgress>,
) -> R<()> {
    if let Some(by) = crate::updates::managed_by() {
        return Err(err(
            "update",
            format!("Updates for this copy come from {by}."),
        ));
    }
    crate::updates::install(&app, on_progress)
        .await
        .map_err(|e| err("update", e))
}
