//! A typed argument vector, and the decode/encode/concat command builders.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::path::Path;

use fs_types::pipeline::Crop;
use fs_types::worker::{DecodePlan, EncodePlan, FrameFormat, HwDecode, StabilizePlan};

use crate::color;
use crate::seek::Seek;

/// An FFmpeg argument list (excluding the program name).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Argv(Vec<OsString>);

impl Argv {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn arg(&mut self, a: impl AsRef<OsStr>) -> &mut Self {
        self.0.push(a.as_ref().to_owned());
        self
    }
    pub fn args<I, S>(&mut self, it: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.0.extend(it.into_iter().map(|s| s.as_ref().to_owned()));
        self
    }
    pub fn as_slice(&self) -> &[OsString] {
        &self.0
    }
    pub fn into_vec(self) -> Vec<OsString> {
        self.0
    }
    /// True if `a` appears as a whole argument.
    pub fn contains(&self, a: &str) -> bool {
        self.0.iter().any(|x| x == a)
    }
    /// The argument following flag `flag`, if any.
    pub fn value_of(&self, flag: &str) -> Option<String> {
        let i = self.0.iter().position(|x| x == flag)?;
        self.0.get(i + 1).map(|v| v.to_string_lossy().into_owned())
    }
}

/// Shell-like rendering for logs only. Never pass this to a shell.
impl fmt::Display for Argv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, a) in self.0.iter().enumerate() {
            let s = a.to_string_lossy();
            let quote = s.is_empty() || s.contains([' ', '\'', '"', ';', '(', ')', ',']);
            if i > 0 {
                f.write_str(" ")?;
            }
            if quote {
                write!(f, "'{}'", s.replace('\'', r"'\''"))?
            } else {
                f.write_str(&s)?
            }
        }
        Ok(())
    }
}

/// Common prefix: no stdin, no banner, warnings only, no human stats line,
/// and `-y`. Every file we write is our own temp/segment/`.part` file, and a
/// leftover from a crashed run must never block the retry ("already exists").
fn base(level: &str) -> Argv {
    let mut a = Argv::new();
    a.args([
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-y",
        "-loglevel",
        level,
    ]);
    a
}

/// Hardware decode flags. Frames are downloaded to system memory: we don't set
/// `-hwaccel_output_format`, because the AI path needs raw frames on a pipe.
pub fn hwaccel_args(hw: &HwDecode) -> Vec<String> {
    let v = |xs: &[&str]| xs.iter().map(|s| (*s).to_owned()).collect();
    match hw {
        HwDecode::None => Vec::new(),
        HwDecode::Cuda => v(&["-hwaccel", "cuda"]),
        HwDecode::D3d11va => v(&["-hwaccel", "d3d11va"]),
        HwDecode::Qsv => v(&["-hwaccel", "qsv"]),
        HwDecode::VideoToolbox => v(&["-hwaccel", "videotoolbox"]),
        HwDecode::Vaapi { device } => {
            vec![
                "-hwaccel".into(),
                "vaapi".into(),
                "-hwaccel_device".into(),
                device.clone(),
            ]
        }
    }
}

/// A value for a filter option, escaped for both levels FFmpeg parses
/// (the option string, then the filtergraph), so any path survives.
pub fn filter_value(v: &str) -> String {
    let v = if cfg!(windows) {
        v.replace('\\', "/")
    } else {
        v.to_owned()
    };
    let escape = |s: &str, special: &[char]| {
        let mut out = String::with_capacity(s.len() + 8);
        for c in s.chars() {
            if special.contains(&c) {
                out.push('\\');
            }
            out.push(c);
        }
        out
    };
    let option = escape(&v, &['\\', '\'', ':']);
    escape(&option, &['\\', '\'', '[', ']', ',', ';'])
}

fn crop_filter(c: &Crop) -> String {
    format!(
        "crop=w={}:h={}:x={}:y={}:exact=1",
        c.width, c.height, c.x, c.y
    )
}

/// The decoder's filters up to (not including) the RGB conversion: the rest
/// of the seek, the conform, then crop. `vidstabdetect` runs on exactly these
/// frames.
fn conform_filters(plan: &DecodePlan, seek: &Seek) -> Vec<String> {
    let mut f = seek.filters();
    if let Some(send_field) = plan.deinterlace {
        f.push(format!(
            "bwdif=mode={}:parity=auto:deint=all",
            u8::from(send_field)
        ));
    }
    f.push("setpts=PTS-STARTPTS".into());
    f.push(format!("fps={}:round=near", plan.conform_rate));
    if let Some(c) = &plan.crop {
        f.push(crop_filter(c));
    }
    f
}

/// The filter chain from decoded source frames to raw RGB for the engine.
pub fn decode_filter(plan: &DecodePlan, seek: &Seek) -> String {
    let mut f = conform_filters(plan, seek);
    if let Some(s) = &plan.stabilize {
        f.push(stabilize_transform(s));
    }
    f.push(color::to_rgb_filter(
        &plan.color,
        plan.frame_format == FrameFormat::Rgb48,
    ));
    f.push(format!("format={}", plan.frame_format.pix_fmt()));
    f.join(",")
}

/// `vidstabtransform`: follow a smoothed camera path, with a fixed zoom that
/// hides the moving borders.
fn stabilize_transform(s: &StabilizePlan) -> String {
    format!(
        "vidstabtransform=input={}:smoothing={}:optzoom=1:interpol=bicubic",
        filter_value(&s.transforms),
        s.smoothing
    )
}

/// Input options shared by every pass over the plan's frames: hardware
/// decode, and the trim/resume seek.
fn plan_input(a: &mut Argv, plan: &DecodePlan, start_frame: u64, seek: &Seek) {
    a.args(hwaccel_args(&plan.hw));
    plan_source(a, plan, seek);
    limit_frames(a, plan, start_frame);
}

fn plan_source(a: &mut Argv, plan: &DecodePlan, seek: &Seek) {
    source(a, Path::new(&plan.input), plan.stream_index, seek);
}

/// Stops at the end of the trim, for a run from conformed frame `start_frame`.
fn limit_frames(a: &mut Argv, plan: &DecodePlan, start_frame: u64) {
    if let Some(limit) = plan.frame_limit {
        a.args([
            "-frames:v",
            &limit.saturating_sub(start_frame).max(1).to_string(),
        ]);
    }
}

/// One video stream of `input`, from `seek` on (which may also need filters).
fn source(a: &mut Argv, input: &Path, stream_index: u32, seek: &Seek) {
    seek.input(a);
    a.arg("-i").arg(input);
    a.args(["-map", &format!("0:{stream_index}")]);
}

/// Logs (with `showinfo`) the first frame that a pass with this seek gets.
pub fn first_frame(input: &Path, stream_index: u32, seek: &Seek) -> Argv {
    let mut a = base("info");
    source(&mut a, input, stream_index, seek);
    let mut f = seek.filters();
    f.push("showinfo".into());
    a.args(["-frames:v", "1", "-vf", &f.join(","), "-f", "null", "-"]);
    a
}

/// Decoder: source → conformed raw RGB frames on stdout, starting at conformed
/// frame `start_frame`, which is where `seek` leads (see
/// [`crate::seek::to_frame`]; the worker aligns exactly via hashes).
pub fn decode(plan: &DecodePlan, start_frame: u64, seek: &Seek) -> Argv {
    let mut a = base("warning");
    plan_input(&mut a, plan, start_frame, seek);
    rgb_output(&mut a, plan, seek);
    a
}

/// Conformed raw RGB frames on stdout.
fn rgb_output(a: &mut Argv, plan: &DecodePlan, seek: &Seek) {
    a.args(["-vf", &decode_filter(plan, seek)]);
    a.args([
        "-f",
        "rawvideo",
        "-pix_fmt",
        plan.frame_format.pix_fmt(),
        "pipe:1",
    ]);
}

/// What replaces [`decode`] when the source's Dolby Vision enhancement layer
/// is merged into its picture (`DecodePlan::enhancement`). The worker takes
/// the layer and the metadata out of `copy`'s packets, and connects the
/// commands with pipes: `copy` → `enhancement`, then `base` + `enhancement` →
/// `convert`, which gives the same frames as [`decode`], from the full picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayeredDecode {
    /// Source → base-layer frames, 10-bit 4:2:0 in Matroska.
    pub base: Argv,
    /// Source → the same packets, untouched, in Matroska.
    pub copy: Argv,
    /// Enhancement layer on stdin → its frames, like `base`.
    pub enhancement: Argv,
    /// Merged frames in Matroska on stdin → conformed raw RGB.
    pub convert: Argv,
}

/// See [`LayeredDecode`]. `start_frame` and `seek` are as for [`decode`].
pub fn decode_layers(plan: &DecodePlan, start_frame: u64, seek: &Seek) -> LayeredDecode {
    let mut base_layer = base("warning");
    base_layer.args(hwaccel_args(&plan.hw));
    base_layer.arg("-copyts");
    plan_source(&mut base_layer, plan, seek);
    raw_frames_output(&mut base_layer);

    let mut copy = base("error");
    copy.arg("-copyts");
    plan_source(&mut copy, plan, seek);
    copy.args(["-c:v", "copy"]);
    source_times_output(&mut copy);

    let mut enhancement = base("error");
    enhancement.args(["-copyts", "-f", "matroska", "-i", "pipe:0", "-map", "0:0"]);
    raw_frames_output(&mut enhancement);

    let mut convert = base("warning");
    convert.args(["-f", "matroska", "-i", "pipe:0", "-map", "0:0"]);
    limit_frames(&mut convert, plan, start_frame);
    // Three more processes hold frames already: don't also queue 8 large ones.
    convert.args(["-thread_queue_size", "1"]);
    rgb_output(&mut convert, plan, &seek.after_first_frame());
    LayeredDecode {
        base: base_layer,
        copy,
        enhancement,
        convert,
    }
}

/// Every decoded frame, as is, with the time of its packet: FFmpeg would
/// otherwise round video times to whole frames.
fn raw_frames_output(a: &mut Argv) {
    a.args(["-fps_mode", "passthrough", "-enc_time_base", "demux"]);
    a.args(["-vf", "format=yuv420p10le", "-c:v", "rawvideo"]);
    // Matroska has no name for raw 10-bit frames; the reader knows the format.
    a.args(["-allow_raw_vfw", "1"]);
    source_times_output(a);
}

/// Matroska on stdout with the source's own times (needs `-copyts`). By
/// default FFmpeg moves negative ones, such as an MP4 edit list's hidden
/// packets, to zero: packets and decoded frames would no longer line up.
fn source_times_output(a: &mut Argv) {
    a.args(["-avoid_negative_ts", "disabled", "-f", "matroska", "pipe:1"]);
}

/// The first `packets` packets of the video, untouched, in Matroska.
pub fn first_packets(input: &Path, stream_index: u32, packets: u32) -> Argv {
    let mut a = base("error");
    a.arg("-i").arg(input);
    a.args(["-map", &format!("0:{stream_index}"), "-c:v", "copy"]);
    a.args(["-frames:v", &packets.to_string()]);
    a.args(["-f", "matroska", "pipe:1"]);
    a
}

/// The motion-analysis pass for stabilization: the plan's frames from frame
/// 0, exactly as the decoder will see them, into `vidstabdetect`, which
/// writes the transforms file. `seek` leads to frame 0.
pub fn stabilize_detect(plan: &DecodePlan, s: &StabilizePlan, seek: &Seek) -> Argv {
    let mut a = base("warning");
    plan_input(&mut a, plan, 0, seek);
    let mut f = conform_filters(plan, seek);
    f.push(format!(
        "vidstabdetect=result={}:shakiness={}:accuracy=15",
        filter_value(&s.transforms),
        s.shakiness
    ));
    a.args(["-vf", &f.join(","), "-f", "null", "-"]);
    a
}

/// Black-bar detection: `frames` frames from `seek` on through `cropdetect`,
/// whose findings go to stderr at `info` level (`crop=w:h:x:y`).
pub fn crop_detect(input: &Path, stream_index: u32, seek: &Seek, frames: u32) -> Argv {
    let mut a = base("info");
    source(&mut a, input, stream_index, seek);
    let mut f = seek.filters();
    f.push("cropdetect=limit=0.094:round=2:reset=0".into());
    a.args([
        "-frames:v",
        &frames.to_string(),
        "-vf",
        &f.join(","),
        "-an",
        "-sn",
        "-f",
        "null",
        "-",
    ]);
    a
}

/// The last `crop=w:h:x:y` that `cropdetect` reported in `stderr`.
pub fn parse_crop_detect(stderr: &str) -> Option<Crop> {
    let line = stderr.lines().rev().find(|l| l.contains("crop="))?;
    let spec = line.rsplit("crop=").next()?.split_whitespace().next()?;
    let v: Vec<i64> = spec.split(':').filter_map(|x| x.parse().ok()).collect();
    let [w, h, x, y] = v[..] else { return None };
    let u = |n: i64| u32::try_from(n).ok();
    Some(Crop {
        x: u(x)?,
        y: u(y)?,
        width: u(w)?,
        height: u(h)?,
    })
}

/// Encoder for one segment: raw RGB on stdin → `<out>` (Matroska). Frames
/// that aren't the plan's size are resized to it (Lanczos): a target size
/// between the model's scales, or a model that can't make the asked scale.
pub fn encode_segment(
    plan: &EncodePlan,
    in_w: u32,
    in_h: u32,
    in_fmt: FrameFormat,
    out: &Path,
) -> Argv {
    let mut a = base("warning");
    if let Some(dev) = &plan.vaapi_device {
        a.args(["-vaapi_device", dev]);
    }
    a.args(["-f", "rawvideo", "-pix_fmt", in_fmt.pix_fmt()]);
    a.args([
        "-s",
        &format!("{in_w}x{in_h}"),
        "-framerate",
        &plan.rate.to_string(),
    ]);
    a.args(["-i", "pipe:0"]);

    let mut vf = Vec::new();
    let resized = (in_w, in_h) != (plan.width, plan.height) && plan.width > 0 && plan.height > 0;
    if resized {
        vf.push(format!(
            "scale={}:{}:flags=lanczos",
            plan.width, plan.height
        ));
    }
    let (w, h) = if resized {
        (plan.width, plan.height)
    } else {
        (in_w, in_h)
    };
    if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        // 4:2:0 / 4:2:2 need even dimensions; pad by one pixel, never crop.
        vf.push("pad=ceil(iw/2)*2:ceil(ih/2)*2".to_owned());
    }
    let sar = plan.sample_aspect;
    if sar.num > 0 && sar.den > 0 && sar.num != sar.den {
        // Raw frames carry no aspect: without this, anamorphic sources come
        // out squeezed or stretched (PAL 4:3 at 16:15 would play as 5:4).
        vf.push(format!("setsar={}/{}", sar.num, sar.den));
    } else if resized {
        vf.push("setsar=1".to_owned());
    }
    vf.push(color::from_rgb_filter(&plan.color, &plan.pix_fmt));
    vf.push(format!("format={}", plan.pix_fmt));
    if plan.vaapi_device.is_some() {
        vf.push("hwupload".into());
    }
    a.args(["-vf", &vf.join(",")]);
    a.args(["-c:v", &plan.encoder]).args(&plan.args);
    a.args(color::output_tags(&plan.color));
    a.args(["-an", "-sn", "-dn", "-f", "matroska"]).arg(out);
    a
}

/// Raw RGB frames on stdin → numbered JPEGs for display (`pattern` like
/// `…/%04d.jpg`), resized to `size` when given (as the encoder would).
pub fn jpeg_sequence(
    w: u32,
    h: u32,
    fmt: FrameFormat,
    color: &fs_types::media::ColorProfile,
    size: Option<(u32, u32)>,
    pattern: &Path,
) -> Argv {
    let mut a = base("warning");
    a.args([
        "-f",
        "rawvideo",
        "-pix_fmt",
        fmt.pix_fmt(),
        "-s",
        &format!("{w}x{h}"),
        "-i",
        "pipe:0",
    ]);
    let resize = match size {
        Some((sw, sh)) if (sw, sh) != (w, h) => format!("scale={sw}:{sh}:flags=lanczos,"),
        _ => String::new(),
    };
    a.args([
        "-vf",
        &format!("{resize}{}", color::display_jpeg_filter(color)),
    ]);
    a.args([
        "-c:v",
        "mjpeg",
        "-q:v",
        "2",
        "-start_number",
        "0",
        "-f",
        "image2",
    ])
    .arg(pattern);
    a
}

/// Compare player: `frames` frames of `input` on the output's frame grid,
/// starting at media time `at_s` (relative to the file start), as a stream of
/// concatenated JPEGs on stdout. Display-sized when `size` is given, native
/// resolution otherwise; HDR is tone-mapped for display.
///
/// `seek` has to lead a little further back, so that the frame on screen at
/// `at_s` is included.
///
/// The `fps` filter is anchored at `at_s` instead of the first decoded frame:
/// each output tick shows the latest input frame at or before it, so a seek
/// never shifts the result by one frame (millisecond container timestamps,
/// lower source frame rates).
#[allow(clippy::too_many_arguments)]
pub fn compare_frames(
    input: &Path,
    stream_index: u32,
    seek: &Seek,
    at_s: f64,
    frames: u64,
    fps: fs_types::Rational,
    crop: Option<&Crop>,
    size: Option<(u32, u32)>,
    color: &fs_types::media::ColorProfile,
    quality: u8,
) -> Argv {
    let mut a = base("error");
    source(&mut a, input, stream_index, seek);
    a.args(["-frames:v", &frames.to_string()]);
    let crop = crop.map_or_else(String::new, |c| format!(",{}", crop_filter(c)));
    let scale = size.map_or_else(String::new, |(w, h)| {
        format!(",scale={w}:{h}:flags=bicubic")
    });
    let mut f = seek.filters();
    f.push(format!(
        "fps=fps={fps}:start_time={:.6}:round=near{crop}{scale},{},{}",
        at_s - seek.origin_s(),
        color::to_rgb_filter(color, color.needs_high_precision()),
        color::display_jpeg_filter(color)
    ));
    a.args([
        "-vf",
        &f.join(","),
        "-c:v",
        "mjpeg",
        "-qmin",
        "1",
        "-q:v",
        &quality.to_string(),
    ]);
    a.args(["-f", "image2pipe", "pipe:1"]);
    a
}

/// One small JPEG thumbnail of the source's frame at `seek`.
pub fn thumbnail(
    input: &Path,
    stream_index: u32,
    seek: &Seek,
    color: &fs_types::media::ColorProfile,
    width: u32,
    out: &Path,
) -> Argv {
    let mut a = base("error");
    source(&mut a, input, stream_index, seek);
    a.args(["-frames:v", "1"]);
    let hp = color.needs_high_precision();
    let mut f = seek.filters();
    f.push(format!(
        "scale={width}:-2:flags=bicubic,{},{}",
        color::to_rgb_filter(color, hp),
        color::display_jpeg_filter(color)
    ));
    a.args(["-vf", &f.join(","), "-c:v", "mjpeg", "-q:v", "4"]);
    a.args(["-update", "1"]).arg(out);
    a
}

/// Concatenate committed segments losslessly (`-c copy`).
pub fn concat(list_file: &Path, out: &Path) -> Argv {
    let mut a = base("warning");
    a.args(["-progress", "pipe:1"]);
    a.args(["-f", "concat", "-safe", "0", "-i"]).arg(list_file);
    a.args(["-map", "0:v:0", "-c", "copy", "-f", "matroska"])
        .arg(out);
    a
}

/// The source's video stream, copied to Matroska on stdout: what the Dolby
/// Vision RPUs are read from.
pub fn dovi_extract(input: &Path, stream_index: u32) -> Argv {
    let mut a = base("error");
    a.arg("-i").arg(input);
    a.args(["-map", &format!("0:{stream_index}"), "-c:v", "copy"]);
    a.args(["-an", "-sn", "-dn", "-f", "matroska", "pipe:1"]);
    a
}

/// Contents of a concat-demuxer list. Names are relative to the list's
/// directory; single quotes are escaped per the concat demuxer's rules.
pub fn concat_list<'a>(files: impl IntoIterator<Item = &'a str>) -> String {
    files
        .into_iter()
        .map(|f| format!("file '{}'\n", f.replace('\'', r"'\''")))
        .collect()
}

/// Quick capability probe: can this machine actually open `encoder`?
/// (A build may list `av1_nvenc` on a GPU that can't encode AV1, and a distro
/// may ship VAAPI without H.264/HEVC.) 720p, because hardware encoders reject
/// tiny frames (RDNA4 AV1 fails at 256×256 with EINVAL).
pub fn encoder_probe(encoder: &str, pix_fmt: &str, vaapi_device: Option<&str>) -> Argv {
    let mut a = base("error");
    let vaapi = encoder.ends_with("_vaapi");
    if vaapi {
        a.args([
            "-vaapi_device",
            vaapi_device.unwrap_or("/dev/dri/renderD128"),
        ]);
    }
    a.args(["-f", "lavfi", "-i", "testsrc2=s=1280x720:r=24:d=0.25"]);
    let vf = if vaapi {
        format!("format={pix_fmt},hwupload")
    } else {
        format!("format={pix_fmt}")
    };
    a.args(["-vf", &vf, "-frames:v", "4", "-c:v", encoder]);
    a.args(["-f", "null", "-"]);
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_types::media::*;

    pub(crate) fn sdr() -> ColorProfile {
        ColorProfile {
            primaries: ColorPrimaries::Bt709,
            transfer: TransferCharacteristic::Bt709,
            matrix: MatrixCoefficients::Bt709,
            range: ColorRange::Limited,
            bit_depth: 8,
            mastering: None,
            content_light: None,
            inferred: false,
        }
    }

    fn dplan() -> DecodePlan {
        DecodePlan {
            input: "/media/my clip; rm -rf.mov".into(),
            stream_index: 0,
            hw: HwDecode::Cuda,
            conform_rate: Rational::new(24000, 1001),
            deinterlace: None,
            width: 1920,
            height: 1080,
            frame_format: FrameFormat::Rgb24,
            color: sdr(),
            seek_base_s: 0.5,
            loose_seek: false,
            trim_start_s: 0.0,
            frame_limit: None,
            crop: None,
            stabilize: None,
            enhancement: false,
        }
    }

    /// With an index in the container, a seek needs no FFmpeg.
    fn to_frame(p: &DecodePlan, n: u64) -> Seek {
        crate::seek::to_frame(Path::new("/no/ffmpeg"), p, n)
    }
    fn decode_from(p: &DecodePlan, n: u64) -> Argv {
        decode(p, n, &to_frame(p, n))
    }

    #[test]
    fn layers_share_the_seek_and_only_the_last_step_filters() {
        let mut p = dplan();
        p.trim_start_s = 10.0;
        p.frame_limit = Some(240);
        let l = decode_layers(&p, 96, &to_frame(&p, 96));
        // Both readers of the source start at the same packet, on its clock.
        let seek = decode_from(&p, 96).value_of("-ss");
        assert!(seek.is_some());
        for a in [&l.base, &l.copy] {
            assert_eq!(a.value_of("-ss"), seek);
            assert_eq!(a.value_of("-i").as_deref(), Some(p.input.as_str()));
        }
        for a in [&l.base, &l.copy, &l.enhancement] {
            assert!(a.contains("-copyts"));
            assert_eq!(
                a.value_of("-avoid_negative_ts").as_deref(),
                Some("disabled")
            );
            assert_eq!(a.value_of("-frames:v"), None);
        }
        for a in [&l.base, &l.enhancement] {
            assert_eq!(a.value_of("-vf").as_deref(), Some("format=yuv420p10le"));
            assert_eq!(a.value_of("-enc_time_base").as_deref(), Some("demux"));
        }
        // Only the base layer is worth decoding on the GPU.
        assert_eq!(l.base.value_of("-hwaccel").as_deref(), Some("cuda"));
        for a in [&l.copy, &l.enhancement, &l.convert] {
            assert!(!a.contains("-hwaccel"));
        }
        // The conform, crop and RGB steps, and the end of the trim, as in `decode`.
        for flag in ["-vf", "-frames:v", "-pix_fmt"] {
            assert_eq!(l.convert.value_of(flag), decode_from(&p, 96).value_of(flag));
        }
        assert_eq!(l.convert.value_of("-ss"), None);
    }

    #[test]
    fn trim_seeks_from_the_start_and_stops_on_time() {
        let mut p = dplan();
        p.trim_start_s = 10.0;
        p.frame_limit = Some(240);
        let a = decode_from(&p, 0);
        assert_eq!(a.value_of("-ss").as_deref(), Some("10.500000"));
        assert_eq!(a.value_of("-frames:v").as_deref(), Some("240"));
        let a = decode_from(&p, 96);
        assert_eq!(a.value_of("-frames:v").as_deref(), Some("144"));
        let a = first_frame(Path::new(&p.input), 0, &to_frame(&p, 0));
        assert_eq!(a.value_of("-ss").as_deref(), Some("10.500000"));
        assert_eq!(a.value_of("-frames:v").as_deref(), Some("1"));
        assert_eq!(a.value_of("-vf").as_deref(), Some("showinfo"));
    }

    #[test]
    fn a_loose_seek_drops_frames_before_any_other_filter() {
        let mut p = dplan();
        p.loose_seek = true;
        p.trim_start_s = 1.0;
        p.deinterlace = Some(false);
        // So near the start that no FFmpeg is asked for a place to start at.
        let seek = to_frame(&p, 0);
        let cut = "setpts=PTS-STARTPTS,trim=start=0.999000";
        let a = decode(&p, 0, &seek);
        assert_eq!(a.value_of("-ss"), None);
        let vf = a.value_of("-vf").expect("vf");
        assert!(vf.starts_with(&format!("{cut},bwdif=")), "{vf}");
        let s = StabilizePlan::for_strength(1, "/t.trf".into());
        let vf = stabilize_detect(&p, &s, &seek).value_of("-vf").expect("vf");
        assert!(vf.starts_with(&format!("{cut},bwdif=")), "{vf}");
        // The layers are merged from the first frame that's read on.
        let l = decode_layers(&p, 0, &seek);
        assert_eq!(
            l.base.value_of("-vf").as_deref(),
            Some("format=yuv420p10le")
        );
        assert_eq!(l.convert.value_of("-vf"), a.value_of("-vf"));

        let input = Path::new(&p.input);
        let first = first_frame(input, 0, &seek).value_of("-vf");
        assert_eq!(first, Some(format!("{cut},showinfo")));
        let vf = crop_detect(input, 0, &seek, 24)
            .value_of("-vf")
            .expect("vf");
        assert!(vf.starts_with(&format!("{cut},cropdetect=")), "{vf}");
        let vf = thumbnail(input, 0, &seek, &sdr(), 320, Path::new("/t.jpg"))
            .value_of("-vf")
            .expect("vf");
        assert!(vf.starts_with(&format!("{cut},scale=320")), "{vf}");
        // The grid begins at the wanted time on FFmpeg's clock: 0.5 s into the
        // file is its 0.
        let fps = Rational::new(25, 1);
        let vf = compare_frames(input, 0, &seek, 2.0, 1, fps, None, None, &sdr(), 3)
            .value_of("-vf")
            .expect("vf");
        assert!(
            vf.starts_with(&format!("{cut},fps=fps=25/1:start_time=1.500000:")),
            "{vf}"
        );
    }

    #[test]
    fn crop_and_stabilize_run_before_rgb() {
        let mut p = dplan();
        p.crop = Some(Crop {
            x: 0,
            y: 140,
            width: 1920,
            height: 800,
        });
        p.stabilize = Some(StabilizePlan::for_strength(
            1,
            "/work/it's: [odd], ok;.trf".into(),
        ));
        let vf = decode_filter(&p, &to_frame(&p, 0));
        assert!(
            vf.contains("fps=24000/1001:round=near,crop=w=1920:h=800:x=0:y=140:exact=1,vidstabtransform=input="),
            "{vf}"
        );
        // Escaped twice: `'` → `\'` → `\\\'`, `:` → `\:` → `\\:`.
        assert!(
            vf.contains(r"input=/work/it\\\'s\\: \[odd\]\, ok\;.trf:smoothing=20"),
            "{vf}"
        );
        let d = stabilize_detect(&p, p.stabilize.as_ref().expect("stab"), &to_frame(&p, 0));
        let dvf = d.value_of("-vf").expect("vf");
        assert!(dvf.contains("exact=1,vidstabdetect=result="), "{dvf}");
        assert!(!dvf.contains("zscale"), "{dvf}");
    }

    #[test]
    fn encoder_resizes_to_the_planned_size() {
        let plan = EncodePlan {
            encoder: "libsvtav1".into(),
            args: vec![],
            pix_fmt: "yuv420p10le".into(),
            vaapi_device: None,
            width: 2880,
            height: 2160,
            rate: Rational::new(30, 1),
            color: sdr(),
            hdr: fs_types::worker::HdrEmbedding::NotApplicable,
            sample_aspect: Rational::new(1, 1),
        };
        let a = encode_segment(&plan, 2560, 1920, FrameFormat::Rgb24, Path::new("/o.mkv"));
        let vf = a.value_of("-vf").expect("vf");
        assert!(
            vf.starts_with("scale=2880:2160:flags=lanczos,setsar=1,"),
            "{vf}"
        );
        let a = encode_segment(&plan, 2880, 2160, FrameFormat::Rgb24, Path::new("/o.mkv"));
        assert!(!a.value_of("-vf").expect("vf").contains("lanczos"));
    }

    #[test]
    fn reads_cropdetect_output() {
        let log = "[Parsed_cropdetect_0 @ 0x1] x1:0 x2:1919 y1:138 y2:941 w:1920 h:800 x:0 y:140 pts:1 t:0.04 limit:0.094 crop=1920:800:0:140\n\
                   [Parsed_cropdetect_0 @ 0x1] x1:0 x2:1919 y1:138 y2:941 w:1920 h:800 x:0 y:140 pts:2 t:0.08 limit:0.094 crop=1920:800:0:140\n";
        assert_eq!(
            parse_crop_detect(log),
            Some(Crop {
                x: 0,
                y: 140,
                width: 1920,
                height: 800
            })
        );
        assert_eq!(parse_crop_detect("nothing"), None);
    }

    #[test]
    fn decode_keeps_hostile_path_as_single_arg() {
        let a = decode_from(&dplan(), 0);
        assert_eq!(
            a.value_of("-i").as_deref(),
            Some("/media/my clip; rm -rf.mov")
        );
        assert_eq!(a.value_of("-hwaccel").as_deref(), Some("cuda"));
        assert!(!a.contains("-ss"));
        let vf = a.value_of("-vf").expect("vf");
        assert!(
            vf.starts_with("setpts=PTS-STARTPTS,fps=24000/1001:round=near,zscale="),
            "{vf}"
        );
        assert!(vf.ends_with("format=rgb24"));
    }

    #[test]
    fn decode_seek_is_relative_to_video_start() {
        let a = decode_from(&dplan(), 24_000);
        // 24000 frames at 23.976 = 1001 s, + 0.5 s video-vs-container start offset.
        assert_eq!(a.value_of("-ss").as_deref(), Some("1001.500000"));
    }

    #[test]
    fn deinterlace_precedes_conform() {
        let mut p = dplan();
        p.deinterlace = Some(true);
        let vf = decode_filter(&p, &to_frame(&p, 0));
        assert!(vf.starts_with("bwdif=mode=1"), "{vf}");
    }

    #[test]
    fn concat_list_escapes_quotes() {
        assert_eq!(
            concat_list(["a.mkv", "it's.mkv"]),
            "file 'a.mkv'\nfile 'it'\\''s.mkv'\n"
        );
    }
}
