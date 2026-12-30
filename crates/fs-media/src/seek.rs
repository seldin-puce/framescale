//! Starting to read a video at an exact time.
//!
//! FFmpeg's input `-ss` is exact where the container has an index: it decodes
//! from the keyframe before that time and drops the frames in between. MPEG
//! transport and program streams have none, so FFmpeg starts at any packet
//! near that time and the decoder has no picture before the next keyframe: up
//! to a whole group of pictures too late. There, we start reading earlier and
//! drop the frames before the wanted one with a filter.
//!
//! Times are in seconds from the start of the file, like `-ss`.

use std::path::Path;
use std::process::Stdio;

use fs_types::media::MediaInfo;
use fs_types::worker::DecodePlan;

use crate::argv::{self, Argv};
use crate::{mux, probe};

/// Whether `-ss` can land late in this container (ffprobe's `format_name`).
/// FFmpeg also keeps time differently in these (`AVFMT_TS_DISCONT`): without
/// `-ss`, its clock starts with the streams that are read, not with the file.
pub fn is_loose(format: &str) -> bool {
    matches!(format, "mpegts" | "mpeg")
}

/// How much earlier to start reading: the first of these that has a keyframe
/// in between, else from the start of the file.
const LEADS_S: [f64; 4] = [2.0, 10.0, 40.0, 160.0];

/// Containers round frame times, so a frame can show a little before the time
/// that's calculated for it.
const ROUNDING_S: f64 = 0.001;

/// One video stream of a file.
#[derive(Debug, Clone, Copy)]
pub struct Video<'a> {
    pub input: &'a Path,
    pub stream_index: u32,
    /// When its first frame shows.
    pub start_s: f64,
    /// See [`is_loose`].
    pub loose: bool,
}

impl<'a> Video<'a> {
    pub fn new(input: &'a Path, info: &MediaInfo) -> Self {
        Self {
            input,
            stream_index: info.video.index,
            start_s: mux::video_offset(info),
            loose: is_loose(&info.format),
        }
    }

    pub fn of_plan(plan: &'a DecodePlan) -> Self {
        Self {
            input: Path::new(&plan.input),
            stream_index: plan.stream_index,
            start_s: plan.seek_base_s,
            loose: plan.loose_seek,
        }
    }

    /// Reads from the frame at `at_s` on. In a loose format this asks FFmpeg
    /// where it would start (blocking, usually for less than 0.1 s).
    pub fn seek(&self, ffmpeg: &Path, at_s: f64) -> Seek {
        if !self.loose {
            return Seek::exact(at_s);
        }
        let cut = |ss, first_s| Seek {
            ss,
            cut: Some(Cut { at_s, first_s }),
            duration_s: None,
        };
        for lead in LEADS_S {
            let ss = at_s - lead;
            if ss <= self.start_s {
                break;
            }
            let first = first_frame_s(ffmpeg, self.input, self.stream_index, &Seek::exact(ss));
            if let Some(first) = first.filter(|f| *f <= lead) {
                return cut(Some(ss), ss + first);
            }
        }
        cut(None, self.start_s)
    }

    /// When FFmpeg's clock shows 0 if it reads this stream alone, from its
    /// start.
    pub fn clock_start_s(&self) -> f64 {
        if self.loose { self.start_s } else { 0.0 }
    }
}

/// Reads from conformed frame `n` of the plan on (frame 0 is the trim start,
/// if any). Blocking, see [`Video::seek`].
pub fn to_frame(ffmpeg: &Path, plan: &DecodePlan, n: u64) -> Seek {
    let at_s = if n == 0 && plan.trim_start_s <= 0.0 {
        0.0
    } else {
        plan.seek_base_s + plan.trim_start_s.max(0.0) + plan.conform_rate.frame_time(n)
    };
    Video::of_plan(plan).seek(ffmpeg, at_s)
}

/// When the first frame shows that FFmpeg gives after `seek`, on FFmpeg's
/// clock (see [`Seek::origin_s`]). Near frame boundaries only FFmpeg can tell
/// which frame that is. Blocking.
pub fn first_frame_s(ffmpeg: &Path, input: &Path, stream_index: u32, seek: &Seek) -> Option<f64> {
    let out = fs_proc::command(ffmpeg)
        .args(argv::first_frame(input, stream_index, seek).as_slice())
        .stdin(Stdio::null())
        .output()
        .ok()?;
    probe::showinfo_pts_time(&String::from_utf8_lossy(&out.stderr))
}

/// Where a pass starts to read a video: input options, and filters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seek {
    /// Input `-ss`, unless it reads from the start.
    ss: Option<f64>,
    /// In a loose format, what filters have to drop.
    cut: Option<Cut>,
    duration_s: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Cut {
    /// The time that was asked for.
    at_s: f64,
    /// When the first frame shows that is read.
    first_s: f64,
}

impl Seek {
    /// `-ss` alone.
    pub fn exact(at_s: f64) -> Self {
        Self {
            ss: (at_s > 0.0).then_some(at_s),
            cut: None,
            duration_s: None,
        }
    }

    /// Stops after `duration_s`.
    pub fn lasting(self, duration_s: f64) -> Self {
        Self {
            duration_s: Some(duration_s),
            ..self
        }
    }

    /// The same place in a stream that begins with the first frame that is
    /// read, such as the output of another pass with this seek.
    pub(crate) fn after_first_frame(self) -> Self {
        Self { ss: None, ..self }
    }

    /// When FFmpeg's clock shows 0, with these options and filters.
    pub fn origin_s(&self) -> f64 {
        self.ss.or(self.cut.map(|c| c.first_s)).unwrap_or(0.0)
    }

    /// The options before `-i`.
    pub(crate) fn input(&self, a: &mut Argv) {
        if let Some(ss) = self.ss {
            a.args(["-ss", &format!("{ss:.6}")]);
        }
        if let (None, Some(d)) = (self.cut, self.duration_s) {
            a.args(["-t", &format!("{d:.6}")]);
        }
    }

    /// The filters that come before all others.
    pub(crate) fn filters(&self) -> Vec<String> {
        let Some(cut) = self.cut else {
            return Vec::new();
        };
        let mut filters = Vec::new();
        if self.ss.is_none() {
            // A recording can begin with packets that no frame comes from.
            filters.push("setpts=PTS-STARTPTS".to_owned());
        }
        let mut trim = Vec::new();
        let start = cut.at_s - self.origin_s() - ROUNDING_S;
        if start > 0.0 {
            trim.push(format!("start={start:.6}"));
        }
        if let Some(d) = self.duration_s {
            trim.push(format!("duration={d:.6}"));
        }
        if !trim.is_empty() {
            filters.push(format!("trim={}", trim.join(":")));
        }
        filters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(s: &Seek) -> String {
        let mut a = Argv::new();
        s.input(&mut a);
        a.to_string()
    }

    fn loose(ss: Option<f64>, at_s: f64, first_s: f64) -> Seek {
        Seek {
            ss,
            cut: Some(Cut { at_s, first_s }),
            duration_s: None,
        }
    }

    #[test]
    fn an_exact_seek_needs_no_filter() {
        let s = Seek::exact(7.5);
        assert_eq!(input(&s), "-ss 7.500000");
        assert!(s.filters().is_empty());
        assert_eq!(s.origin_s(), 7.5);
        assert_eq!(input(&s.lasting(3.0)), "-ss 7.500000 -t 3.000000");
        assert!(s.lasting(3.0).filters().is_empty());
        assert_eq!(input(&Seek::exact(0.0)), "");
    }

    #[test]
    fn a_loose_seek_starts_early_and_drops_frames() {
        // Read from 5.5 s; the first keyframe after that shows at 6.1 s.
        let s = loose(Some(5.5), 7.5, 6.1);
        assert_eq!(input(&s), "-ss 5.500000");
        assert_eq!(s.filters(), ["trim=start=1.999000"]);
        assert_eq!(s.origin_s(), 5.5);
        let part = s.lasting(3.0);
        assert_eq!(input(&part), "-ss 5.500000");
        assert_eq!(part.filters(), ["trim=start=1.999000:duration=3.000000"]);
        // The next FFmpeg process only sees what starts at 6.1 s.
        let next = s.after_first_frame();
        assert_eq!(
            next.filters(),
            ["setpts=PTS-STARTPTS", "trim=start=1.399000"]
        );
    }

    #[test]
    fn near_the_start_a_loose_seek_reads_from_the_start() {
        let video = Video {
            input: Path::new("/in.ts"),
            stream_index: 0,
            start_s: 0.3,
            loose: true,
        };
        // No FFmpeg is asked: there's no earlier place to read from.
        let s = video.seek(Path::new("/no/ffmpeg"), 1.3);
        assert_eq!(s, loose(None, 1.3, 0.3));
        assert_eq!(input(&s), "");
        assert_eq!(s.filters(), ["setpts=PTS-STARTPTS", "trim=start=0.999000"]);
        assert_eq!(s.origin_s(), 0.3);
        let s = video.seek(Path::new("/no/ffmpeg"), 0.0);
        assert_eq!(s.filters(), ["setpts=PTS-STARTPTS"]);
        // The same if FFmpeg can't tell where it would start.
        let s = video.seek(Path::new("/no/ffmpeg"), 100.0);
        assert_eq!(s, loose(None, 100.0, 0.3));

        let indexed = Video {
            loose: false,
            ..video
        };
        assert_eq!(indexed.seek(Path::new("/no/ffmpeg"), 1.3), Seek::exact(1.3));
        assert_eq!((video.clock_start_s(), indexed.clock_start_s()), (0.3, 0.0));
    }

    #[test]
    fn only_mpeg_streams_seek_loosely() {
        assert!(is_loose("mpegts") && is_loose("mpeg"));
        for f in ["matroska,webm", "mov,mp4,m4a,3gp,3g2,mj2", "avi", "mxf"] {
            assert!(!is_loose(f), "{f}");
        }
    }
}
