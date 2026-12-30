//! FFmpeg child processes owned by the worker: decoder and segment encoders.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, bounded};
use fs_dovi::{MergeEnd, Merged};
use fs_engine::Frame;
use fs_media::Argv;
use fs_media::argv::LayeredDecode;
use fs_media::classify::{FfmpegIssue, classify};
use fs_types::worker::FrameFormat;

use crate::control::Control;

/// Last stderr lines + classified issues, shared with the stderr thread.
#[derive(Debug, Default)]
pub struct StderrLog {
    pub tail: VecDeque<String>,
    pub issues: Vec<FfmpegIssue>,
    pub corrupt: u64,
}

impl StderrLog {
    pub fn worst(&self) -> Option<FfmpegIssue> {
        // Most actionable first.
        use FfmpegIssue::*;
        [
            NoSpace,
            EncoderSessionLimit,
            EncoderUnavailable,
            HwDecodeFailed,
            InvalidInput,
            PermissionDenied,
            OutOfMemory,
        ]
        .into_iter()
        .find(|i| self.issues.contains(i))
    }
    pub fn summary(&self) -> String {
        self.tail
            .iter()
            .rev()
            .take(6)
            .rev()
            .cloned()
            .collect::<Vec<_>>()
            .join(" | ")
    }
}

/// FFmpeg children stay in the worker's process group (no `fs_proc::prepare`),
/// so killing the worker's group takes them down too.
fn command(ffmpeg: &str, argv: &Argv) -> Command {
    let mut c = fs_proc::command(ffmpeg);
    c.args(argv.as_slice());
    c
}

fn spawn_stderr(child: &mut Child) -> (Arc<Mutex<StderrLog>>, Option<JoinHandle<()>>) {
    let log = Arc::new(Mutex::new(StderrLog::default()));
    let handle = log_stderr(child, &log);
    (log, handle)
}

fn log_stderr(child: &mut Child, log: &Arc<Mutex<StderrLog>>) -> Option<JoinHandle<()>> {
    child.stderr.take().map(|err| {
        let log = log.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                let Ok(mut l) = log.lock() else { return };
                match classify(&line) {
                    Some(FfmpegIssue::CorruptInput) => l.corrupt += 1,
                    Some(i) if !l.issues.contains(&i) => l.issues.push(i),
                    _ => {}
                }
                l.tail.push_back(line);
                if l.tail.len() > 50 {
                    l.tail.pop_front();
                }
            }
        })
    })
}

pub enum DecodeMsg {
    Frame(Frame),
    Eof,
    Error(String),
}

/// Raw RGB frames from FFmpeg.
pub struct Decoder {
    child: Child,
    layers: Option<Layers>,
    rx: Receiver<DecodeMsg>,
    stderr: Arc<Mutex<StderrLog>>,
    stderr_threads: Vec<JoinHandle<()>>,
}

/// How a [`Decoder`] ended.
pub struct DecodeEnd {
    /// Everything that was asked for has been decoded.
    pub ok: bool,
    pub log: Arc<Mutex<StderrLog>>,
    /// Frames whose Dolby Vision enhancement layer is missing or damaged, if
    /// it is merged.
    pub incomplete: u64,
}

/// What runs in front of the last FFmpeg process when the source's Dolby
/// Vision enhancement layer is merged into its picture; see [`LayeredDecode`].
struct Layers {
    base: Child,
    copy: Child,
    enhancement: Child,
    merge: Option<JoinHandle<fs_dovi::Result<Merged>>>,
    stop: Arc<AtomicBool>,
    log: Arc<Mutex<StderrLog>>,
}

impl Layers {
    /// Waits for the merge: the number of incomplete frames, or what failed.
    fn finish(mut self) -> Result<u64, String> {
        // It ends by itself, with its input or when the converter is gone.
        let result = match self.merge.take().map(JoinHandle::join) {
            // The converter has the frames it wants (a trim ends before the
            // source does), or it failed, which its own status tells.
            Some(Ok(Ok(m))) if m.end == MergeEnd::OutputClosed => Ok(m.incomplete),
            Some(Ok(Ok(m))) => match self.base.wait() {
                Ok(s) if s.success() => Ok(m.incomplete),
                _ => Err("the base layer couldn't be decoded to its end".into()),
            },
            Some(Ok(Err(e))) => Err(format!("merging the Dolby Vision layers failed: {e}")),
            Some(Err(_)) | None => Err("merging the Dolby Vision layers crashed".into()),
        };
        self.kill();
        result
    }

    fn kill(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for child in [&mut self.base, &mut self.copy, &mut self.enhancement] {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Read until `buf` is full or EOF; returns bytes read.
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// Starts an FFmpeg process whose output we read.
fn start(ffmpeg: &str, argv: &Argv, stdin: Stdio) -> std::io::Result<(Child, ChildStdout)> {
    let mut child = command(ffmpeg, argv)
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let out = child.stdout.take().ok_or_else(no_pipe)?;
    Ok((child, out))
}

fn no_pipe() -> std::io::Error {
    std::io::Error::other("no pipe to ffmpeg")
}

/// Threads for merging a frame's layers: enough to keep up with any model.
fn merge_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get().min(8))
}

impl Decoder {
    pub fn spawn(
        ffmpeg: &str,
        argv: &Argv,
        width: u32,
        height: u32,
        format: FrameFormat,
        ctrl: Arc<Control>,
    ) -> std::io::Result<Self> {
        let (mut child, out) = start(ffmpeg, argv, Stdio::null())?;
        let log = Arc::default();
        let stderr_threads = log_stderr(&mut child, &log).into_iter().collect();
        Ok(Self {
            child,
            layers: None,
            rx: read_frames(out, width, height, format, ctrl)?,
            stderr: log,
            stderr_threads,
        })
    }

    /// Like [`Decoder::spawn`], with the source's Dolby Vision enhancement
    /// layer merged into its picture.
    pub fn spawn_layered(
        ffmpeg: &str,
        argv: &LayeredDecode,
        width: u32,
        height: u32,
        format: FrameFormat,
        ctrl: Arc<Control>,
    ) -> std::io::Result<Self> {
        // If one of them can't start, the others end with their pipes.
        let (mut base, base_out) = start(ffmpeg, &argv.base, Stdio::null())?;
        let (mut copy, copy_out) = start(ffmpeg, &argv.copy, Stdio::null())?;
        let (mut enhancement, enhancement_out) = start(ffmpeg, &argv.enhancement, Stdio::piped())?;
        let (mut child, out) = start(ffmpeg, &argv.convert, Stdio::piped())?;
        let enhancement_in = enhancement.stdin.take().ok_or_else(no_pipe)?;
        let convert_in = child.stdin.take().ok_or_else(no_pipe)?;

        let log = Arc::default();
        // A damaged enhancement layer only costs itself, so what FFmpeg says
        // about it must not count as a problem of the picture.
        let layer_log: Arc<Mutex<StderrLog>> = Arc::default();
        let stderr_threads = [
            log_stderr(&mut base, &log),
            log_stderr(&mut child, &log),
            log_stderr(&mut copy, &layer_log),
            log_stderr(&mut enhancement, &layer_log),
        ]
        .into_iter()
        .flatten()
        .collect();

        let stop = Arc::new(AtomicBool::new(false));
        let (units_tx, units) = mpsc::channel();
        let cancel = stop.clone();
        std::thread::Builder::new()
            .name("split-layers".into())
            .spawn(move || {
                // Without it the merge goes on with what it has.
                if let Err(e) = fs_dovi::split_layers(copy_out, enhancement_in, &units_tx, &cancel)
                    && !cancel.load(Ordering::Relaxed)
                {
                    eprintln!("fs-worker: reading the enhancement layer: {e}");
                }
            })?;
        let cancel = stop.clone();
        let merge = std::thread::Builder::new()
            .name("merge-layers".into())
            .spawn(move || {
                fs_dovi::merge_layers(
                    base_out,
                    enhancement_out,
                    &units,
                    convert_in,
                    merge_threads(),
                    &cancel,
                )
            })?;
        Ok(Self {
            child,
            layers: Some(Layers {
                base,
                copy,
                enhancement,
                merge: Some(merge),
                stop,
                log: layer_log,
            }),
            rx: read_frames(out, width, height, format, ctrl)?,
            stderr: log,
            stderr_threads,
        })
    }

    pub fn recv(&self) -> DecodeMsg {
        self.rx.recv().unwrap_or(DecodeMsg::Eof)
    }

    pub fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(layers) = &mut self.layers {
            layers.kill();
        }
    }

    pub fn finish(mut self) -> DecodeEnd {
        let mut ok = self.child.wait().is_ok_and(|s| s.success());
        let layer_log = self.layers.as_ref().map(|l| l.log.clone());
        let merged = self.layers.take().map_or(Ok(0), Layers::finish);
        for t in self.stderr_threads.drain(..) {
            let _ = t.join();
        }
        let mut incomplete = merged.unwrap_or_else(|why| {
            ok = false;
            if let Ok(mut log) = self.stderr.lock() {
                log.tail.push_back(why);
            }
            0
        });
        if let Some(log) = layer_log
            && let Ok(log) = log.lock()
        {
            incomplete += log.corrupt;
        }
        DecodeEnd {
            ok,
            log: self.stderr.clone(),
            incomplete,
        }
    }
}

/// Reads frames ahead on a thread of its own.
fn read_frames(
    mut out: ChildStdout,
    width: u32,
    height: u32,
    format: FrameFormat,
    ctrl: Arc<Control>,
) -> std::io::Result<Receiver<DecodeMsg>> {
    // Small bound: backpressure reaches FFmpeg quickly (memory ≈ 3 frames).
    let (tx, rx) = bounded(3);
    let frame_bytes = format.frame_bytes(width, height);
    std::thread::Builder::new()
        .name("decode-reader".into())
        .spawn(move || {
            loop {
                ctrl.wait_if_paused();
                let mut buf = vec![0u8; frame_bytes];
                let msg = match read_full(&mut out, &mut buf) {
                    Ok(n) if n == frame_bytes => {
                        DecodeMsg::Frame(Frame::new(width, height, format, buf))
                    }
                    Ok(0) => DecodeMsg::Eof,
                    Ok(n) => DecodeMsg::Error(format!(
                        "decoder produced a partial frame ({n}/{frame_bytes} bytes)"
                    )),
                    Err(e) => DecodeMsg::Error(e.to_string()),
                };
                let last = !matches!(msg, DecodeMsg::Frame(_));
                if tx.send(msg).is_err() || last {
                    return;
                }
            }
        })?;
    Ok(rx)
}

/// One segment's encoder process.
pub struct SegmentEncoder {
    child: Child,
    stdin: Option<ChildStdin>,
    stderr: Arc<Mutex<StderrLog>>,
    stderr_thread: Option<JoinHandle<()>>,
}

impl SegmentEncoder {
    pub fn spawn(ffmpeg: &str, argv: &Argv) -> std::io::Result<Self> {
        let mut child = command(ffmpeg, argv)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdin = child.stdin.take();
        let (stderr, stderr_thread) = spawn_stderr(&mut child);
        Ok(Self {
            child,
            stdin,
            stderr,
            stderr_thread,
        })
    }

    pub fn write(&mut self, data: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        match &mut self.stdin {
            Some(s) => s.write_all(data),
            None => Err(std::io::Error::other("encoder stdin closed")),
        }
    }

    /// Close stdin (EOF → the encoder flushes and writes the trailer) and wait.
    pub fn finish(mut self) -> (Option<ExitStatus>, Arc<Mutex<StderrLog>>) {
        drop(self.stdin.take());
        let status = self.child.wait().ok();
        if let Some(t) = self.stderr_thread.take() {
            let _ = t.join();
        }
        (status, self.stderr.clone())
    }

    pub fn kill(mut self) {
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// fsync a file and (on Unix) its directory, so a committed rename survives power loss.
pub fn durable_rename(from: &Path, to: &Path) -> std::io::Result<()> {
    // Write access: on Windows, FlushFileBuffers on a read-only handle fails
    // with "Access is denied" (every segment commit did).
    std::fs::OpenOptions::new()
        .write(true)
        .open(from)?
        .sync_all()?;
    std::fs::rename(from, to)?;
    #[cfg(unix)]
    if let Some(dir) = to.parent() {
        std::fs::File::open(dir)?.sync_all()?;
    }
    Ok(())
}
