//! Takes a profile 7 stream apart and merges its layers again.

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufReader, Read, Write};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use dolby_vision::rpu::extension_metadata::blocks::ExtMetadataBlock;
use dolby_vision::utils::pq_to_nits;

use crate::compose::{Composer, PictureSize, parse_rpu};
use crate::ebml::{self, Reader, children, invalid, uint};
use crate::mkv::{self, VideoTrack};
use crate::rawvideo::{RawFrame, RawReader, RawWriter};
use crate::{Error, LightLevel, Result};

/// Timestamps of the three decoding paths may be rounded differently.
const TOLERANCE_NS: i64 = 2_000_000;
/// Added to the enhancement layer's timestamps on the way through its decoder.
/// Hidden lead-in frames can start before zero, where FFmpeg makes up others.
const EL_SHIFT_NS: i64 = 60_000_000_000;
/// The timestamp scale of the enhancement layer's stream.
const EL_SCALE: i64 = 1_000_000;
/// EL frames read ahead while waiting for a unit; more than a decoder reorders.
const MAX_QUEUED: usize = 24;
/// How often a wait for a unit looks at the cancel flag.
const CANCEL_POLL: Duration = Duration::from_millis(100);

/// One source frame's metadata, sent in decoding order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceUnit {
    pub pts_ns: i64,
    pub rpu: Option<Vec<u8>>,
}

/// A block of the source's video track.
struct SourceBlock<'a> {
    pts_ns: i64,
    keyframe: bool,
    nals: Vec<&'a [u8]>,
}

impl SourceBlock<'_> {
    fn rpu(&self) -> Option<&[u8]> {
        self.nals
            .iter()
            .rev()
            .find(|n| mkv::nal_type(n) == Some(mkv::NAL_DV_RPU))
            .copied()
    }

    fn has_el(&self) -> bool {
        self.nals
            .iter()
            .any(|n| mkv::nal_type(n) == Some(mkv::NAL_DV_EL))
    }

    /// The enhancement layer in Annex B form.
    fn el(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for nal in &self.nals {
            if mkv::nal_type(nal) == Some(mkv::NAL_DV_EL) && nal.len() > 2 {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(&nal[2..]);
            }
        }
        out
    }
}

/// What the walk over a source reports.
enum Item<'a> {
    Track(mkv::Picture),
    Block(SourceBlock<'a>),
}

/// Walks the HEVC track of a Matroska stream in stream order, until `visit`
/// returns `false`.
fn walk(
    source: impl Read,
    cancel: &AtomicBool,
    mut visit: impl FnMut(Item<'_>) -> Result<bool>,
) -> Result<()> {
    let mut r = Reader::new(BufReader::new(source));
    let (_, segment) = mkv::open_segment(&mut r)?;
    let end = segment.size.map(|s| r.pos.saturating_add(s));
    let mut scale = 1_000_000;
    let mut track: Option<VideoTrack> = None;
    while let Some(h) = mkv::next_in_segment(&mut r, end)? {
        mkv::check_cancel(cancel)?;
        match h.id {
            mkv::INFO => scale = mkv::timestamp_scale(&r.body(h)?)?,
            mkv::TRACKS => {
                let body = r.body(h)?;
                for (id, entry) in children(&body)? {
                    if id == mkv::TRACK_ENTRY && track.is_none() {
                        track = mkv::video_track(entry)?;
                        if let Some(track) = track {
                            track.nal_len()?;
                            if !visit(Item::Track(mkv::picture(entry)?))? {
                                return Ok(());
                            }
                        }
                    }
                }
            }
            mkv::CLUSTER => {
                let track = track.ok_or_else(|| invalid("Cluster before the video track"))?;
                let mut cluster_ts = 0;
                for (id, body) in mkv::read_cluster(&mut r, h, cancel)? {
                    let (block, keyframe) = match id {
                        mkv::CLUSTER_TIMESTAMP => {
                            cluster_ts = uint(&body)?;
                            continue;
                        }
                        mkv::SIMPLE_BLOCK => (Some(&body[..]), None),
                        mkv::BLOCK_GROUP => {
                            let group = children(&body)?;
                            let has = |id| group.iter().find(|c| c.0 == id).map(|c| c.1);
                            (has(mkv::BLOCK), Some(has(mkv::REFERENCE_BLOCK).is_none()))
                        }
                        _ => continue,
                    };
                    let Some(block) = block else { continue };
                    let block = mkv::parse_block(block)?;
                    if block.track != track.number {
                        continue;
                    }
                    let flags = block.head.last().copied().unwrap_or(0);
                    let found = SourceBlock {
                        pts_ns: mkv::pts_ns(cluster_ts, block.relative, scale)?,
                        keyframe: keyframe.unwrap_or(flags & 0x80 != 0),
                        nals: mkv::nals(block.data, track.nal_len()?)?,
                    };
                    if !visit(Item::Block(found))? {
                        return Ok(());
                    }
                }
            }
            _ => r.skip(h)?,
        }
    }
    if track.is_none() {
        return Err(Error::Unsupported("no video track".into()));
    }
    Ok(())
}

/// The headers of the enhancement-layer stream. There is no CodecPrivate: the
/// parameter sets are in band, and FFmpeg takes the real size from them.
fn el_start(source: &mkv::Picture) -> Vec<u8> {
    let mut video = Vec::new();
    mkv::push_uint(&mut video, mkv::PIXEL_WIDTH, source.width / 2);
    mkv::push_uint(&mut video, mkv::PIXEL_HEIGHT, source.height / 2);
    let mut entry = Vec::new();
    mkv::push_uint(&mut entry, mkv::TRACK_NUMBER, 1);
    mkv::push_uint(&mut entry, mkv::TRACK_UID, 1);
    mkv::push_uint(&mut entry, mkv::TRACK_TYPE, 1);
    ebml::push_element(&mut entry, mkv::CODEC_ID, b"V_MPEGH/ISO/HEVC");
    if let Some(duration) = source.default_duration {
        mkv::push_uint(&mut entry, mkv::DEFAULT_DURATION, duration);
    }
    ebml::push_element(&mut entry, mkv::VIDEO, &video);
    mkv::stream_start(EL_SCALE as u64, &entry)
}

/// One access unit of the enhancement layer, in its own Cluster.
fn write_el(out: &mut impl Write, block: &SourceBlock<'_>, data: &[u8]) -> std::io::Result<()> {
    let shifted = block.pts_ns.saturating_add(EL_SHIFT_NS + EL_SCALE / 2);
    let ticks = u64::try_from(shifted / EL_SCALE).unwrap_or(0);
    let head = mkv::cluster_start(ticks, 0, block.keyframe, data.len() as u64);
    out.write_all(&head)?;
    out.write_all(data)?;
    out.flush()
}

/// Separates the layers of a video-only HEVC Matroska stream: every frame's RPU
/// goes to `units`, always before the frame's enhancement layer goes to `el`.
/// A failing `el` (its decoder died) only stops the writing.
pub fn split_layers(
    source: impl Read,
    el: impl Write,
    units: &Sender<SourceUnit>,
    cancel: &AtomicBool,
) -> Result<()> {
    let mut el = Some(el);
    walk(source, cancel, |item| {
        match item {
            Item::Track(picture) => {
                if let Some(out) = &mut el
                    && out.write_all(&el_start(&picture)).is_err()
                {
                    el = None;
                }
            }
            Item::Block(block) => {
                let unit = SourceUnit {
                    pts_ns: block.pts_ns,
                    rpu: block.rpu().map(<[u8]>::to_vec),
                };
                if units.send(unit).is_err() {
                    return Ok(false);
                }
                let data = block.el();
                if let Some(out) = &mut el
                    && !data.is_empty()
                    && write_el(out, &block, &data).is_err()
                {
                    el = None;
                }
            }
        }
        Ok(true)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeEnd {
    BaseEnded,
    OutputClosed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Merged {
    pub end: MergeEnd,
    pub frames: u64,
    /// Frames without a usable EL frame or RPU of their own.
    pub incomplete: u64,
}

/// The enhancement-layer frames that were decoded but not used yet.
struct ElQueue<R> {
    /// `None` once the stream ended or broke off. Dropping it then ends a
    /// decoder that would otherwise block, and with it the splitter.
    reader: Option<RawReader<R>>,
    size: PictureSize,
    frames: VecDeque<RawFrame>,
    spare: Vec<RawFrame>,
}

impl<R: Read> ElQueue<R> {
    /// A stream that cannot be opened, or has no usable size, counts as ended.
    fn open(el: R, base: PictureSize) -> Self {
        let reader = RawReader::open(el).ok().filter(|r| r.track.size.fits(base));
        Self {
            size: reader.as_ref().map_or(base, |r| r.track.size),
            reader,
            frames: VecDeque::new(),
            spare: Vec::new(),
        }
    }

    fn ended(&self) -> bool {
        self.reader.is_none()
    }

    fn read(&mut self) {
        let Some(reader) = &mut self.reader else {
            return;
        };
        let mut frame = self.spare.pop().unwrap_or_default();
        if matches!(reader.next_frame(&mut frame), Ok(true)) {
            frame.pts_ns = frame.pts_ns.saturating_sub(EL_SHIFT_NS);
            self.frames.push_back(frame);
        } else {
            self.reader = None;
        }
    }

    fn drop_before(&mut self, pts: i64) {
        while self
            .frames
            .front()
            .is_some_and(|f| f.pts_ns < pts.saturating_sub(TOLERANCE_NS))
        {
            self.spare.extend(self.frames.pop_front());
        }
    }

    /// The frame shown at `pts`, reading up to it and dropping earlier ones.
    fn find(&mut self, pts: i64) -> Option<(PictureSize, &[u8])> {
        loop {
            self.drop_before(pts);
            if !self.frames.is_empty() || self.ended() {
                break;
            }
            self.read();
        }
        let size = self.size;
        self.frames
            .front()
            .filter(|f| f.pts_ns <= pts.saturating_add(TOLERANCE_NS))
            .map(|f| (size, f.data()))
    }
}

/// The units received so far, by timestamp.
struct Units<'a> {
    receiver: &'a Receiver<SourceUnit>,
    rpus: BTreeMap<i64, Option<Vec<u8>>>,
    closed: bool,
}

impl Units<'_> {
    fn insert(&mut self, unit: SourceUnit) {
        let slot = self.rpus.entry(unit.pts_ns).or_default();
        if unit.rpu.is_some() {
            *slot = unit.rpu;
        }
    }

    fn drain(&mut self) {
        loop {
            match self.receiver.try_recv() {
                Ok(unit) => self.insert(unit),
                Err(e) => {
                    self.closed |= e == std::sync::mpsc::TryRecvError::Disconnected;
                    return;
                }
            }
        }
    }

    /// Blocks for one unit. Only safe once the EL stream has ended.
    fn wait(&mut self, cancel: &AtomicBool) -> Result<()> {
        loop {
            mkv::check_cancel(cancel)?;
            match self.receiver.recv_timeout(CANCEL_POLL) {
                Ok(unit) => {
                    self.insert(unit);
                    return Ok(());
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.closed = true;
                    return Ok(());
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }

    /// The unit of the frame shown at `pts`: `None` if it has not arrived,
    /// `Some(None)` if it has no RPU.
    fn own(&self, pts: i64) -> Option<Option<&[u8]>> {
        self.rpus
            .range(pts.saturating_sub(TOLERANCE_NS)..=pts.saturating_add(TOLERANCE_NS))
            .min_by_key(|(at, _)| at.abs_diff(pts))
            .map(|(_, rpu)| rpu.as_deref())
    }

    /// The composer of the closest unit that has a usable RPU. The search is
    /// bounded, so that a stream without any stays linear.
    fn nearest(&self, pts: i64) -> Option<Composer> {
        const REACH: usize = 2 * MAX_QUEUED;
        let mut near: Vec<_> = self
            .rpus
            .range(pts..)
            .take(REACH)
            .chain(self.rpus.range(..pts).rev().take(REACH))
            .collect();
        near.sort_by_key(|(at, _)| at.abs_diff(pts));
        near.into_iter()
            .find_map(|(_, rpu)| Composer::new(rpu.as_deref()?).ok())
    }

    fn forget_before(&mut self, pts: i64) {
        while self
            .rpus
            .first_key_value()
            .is_some_and(|(&at, _)| at < pts.saturating_sub(TOLERANCE_NS))
        {
            self.rpus.pop_first();
        }
    }
}

/// The frame's own composer, after receiving as much as it takes to find it.
///
/// The unit channel is only waited on once the EL stream has ended: before
/// that, the splitter may be blocked by the EL decoder, which waits for us to
/// read. Reading EL frames instead also makes the result reproducible.
fn own_composer<R: Read>(
    pts: i64,
    units: &mut Units<'_>,
    el: &mut ElQueue<R>,
    have_fallback: bool,
    cancel: &AtomicBool,
) -> Result<Option<Composer>> {
    loop {
        mkv::check_cancel(cancel)?;
        el.drop_before(pts);
        units.drain();
        let found = units.own(pts);
        let missing = found.is_none();
        let own = found.flatten().and_then(|rpu| Composer::new(rpu).ok());
        // Without an earlier composer, an unusable RPU needs a later unit too.
        if !missing && (own.is_some() || have_fallback) {
            return Ok(own);
        }
        if !el.ended() && el.frames.len() < MAX_QUEUED {
            el.read();
        } else if el.ended() && missing && !units.closed {
            units.wait(cancel)?;
        } else {
            return Ok(own);
        }
    }
}

/// The base picture alone, at 12 bits.
fn widen(base: &[u8], out: &mut [u8]) {
    for (&b, o) in base
        .as_chunks::<2>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<2>().0)
    {
        *o = (u16::from_le_bytes(b).min(1023) << 2).to_le_bytes();
    }
}

/// Merges decoded base-layer frames (`base`, 10-bit) with the decoded
/// enhancement layer (`el`) and the RPUs from [`split_layers`] (`units`), and
/// writes 12-bit frames to `out` until `base` ends or `out` is closed.
pub fn merge_layers(
    base: impl Read,
    el: impl Read,
    units: &Receiver<SourceUnit>,
    out: impl Write,
    threads: usize,
    cancel: &AtomicBool,
) -> Result<Merged> {
    let mut base = RawReader::open(base)?;
    let size = base.track.size;
    let mut el = ElQueue::open(el, size);
    let mut units = Units {
        receiver: units,
        rpus: BTreeMap::new(),
        closed: false,
    };
    let mut merged = Merged {
        end: MergeEnd::OutputClosed,
        frames: 0,
        incomplete: 0,
    };
    let Ok(mut out) = RawWriter::new(out, &base.track) else {
        return Ok(merged);
    };
    let mut frame = RawFrame::default();
    let mut picture = Vec::new();
    let mut last: Option<Composer> = None;
    loop {
        mkv::check_cancel(cancel)?;
        if !base.next_frame(&mut frame)? {
            merged.end = MergeEnd::BaseEnded;
            return Ok(merged);
        }
        let pts = frame.pts_ns;
        picture.resize(frame.data().len(), 0);

        let own = own_composer(pts, &mut units, &mut el, last.is_some(), cancel)?;
        let mut incomplete = own.is_none();
        if own.is_some() {
            last = own;
        } else if last.is_none() {
            last = units.nearest(pts);
        }
        match &last {
            Some(composer) => {
                let layer = if composer.has_residual() {
                    let layer = el.find(pts);
                    incomplete |= layer.is_none();
                    layer
                } else {
                    None
                };
                composer.compose(size, frame.data(), layer, &mut picture, threads)?;
            }
            None => widen(frame.data(), &mut picture),
        }
        units.forget_before(pts);

        if out.write_frame(pts, &picture).is_err() {
            return Ok(merged);
        }
        merged.frames += 1;
        merged.incomplete += u64::from(incomplete);
    }
}

/// What the first frames of a copied source say about its enhancement layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerInfo {
    /// The stream has type-63 NALs, and an RPU that `Composer` accepts. These
    /// frames' own layer may still be empty.
    pub mergeable: bool,
    /// Light levels of the merged picture's master.
    pub master: Option<MasterLight>,
}

/// Luminance x 10 000 (cd/m2), like `Mastering`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MasterLight {
    pub max_luminance: u32,
    pub min_luminance: u32,
    pub light: Option<LightLevel>,
}

/// From L6, else from the source's PQ range.
fn master_light(rpu: &dolby_vision::rpu::dovi_rpu::DoviRpu) -> Option<MasterLight> {
    let dm = rpu.vdr_dm_data.as_ref()?;
    let l6 = match dm.get_block(6) {
        Some(ExtMetadataBlock::Level6(b)) => Some(b),
        _ => None,
    };
    let from_pq = |code: u16| (pq_to_nits(f64::from(code) / 4095.0) * 10_000.0).round() as u32;
    let (max_luminance, min_luminance) = match l6 {
        Some(b) if b.max_display_mastering_luminance != 0 => (
            u32::from(b.max_display_mastering_luminance) * 10_000,
            u32::from(b.min_display_mastering_luminance),
        ),
        _ => (from_pq(dm.source_max_pq), from_pq(dm.source_min_pq)),
    };
    let light = l6
        .filter(|b| b.max_content_light_level != 0)
        .map(|b| LightLevel {
            max_cll: b.max_content_light_level,
            max_fall: b.max_frame_average_light_level,
        });
    Some(MasterLight {
        max_luminance,
        min_luminance,
        light,
    })
}

/// Reads a video-only HEVC Matroska stream holding the first frames of a source.
pub fn read_layer_info(source: impl Read) -> Result<LayerInfo> {
    let (mut frames, mut has_el, mut usable) = (0u64, false, false);
    let mut master = None;
    walk(source, &AtomicBool::new(false), |item| {
        if let Item::Block(block) = item {
            frames += 1;
            has_el |= block.has_el();
            if let Some(rpu) = block.rpu().and_then(|nal| parse_rpu(nal).ok()) {
                master = master.or_else(|| master_light(&rpu));
                usable = usable || Composer::from_rpu(&rpu).is_ok();
            }
        }
        Ok(true)
    })?;
    if frames == 0 {
        return Err(invalid("no video frames"));
    }
    Ok(LayerInfo {
        mergeable: has_el && usable,
        master,
    })
}

#[cfg(test)]
mod tests;
