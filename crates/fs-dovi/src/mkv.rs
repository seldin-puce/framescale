//! Matroska and length-prefixed HEVC structures shared by the reader and the rewriters.

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ebml::{self, Header, Reader, children, invalid, uint};
use crate::{Error, Result};

pub(crate) const SEGMENT: u32 = 0x1853_8067;
pub(crate) const SEEK_HEAD: u32 = 0x114D_9B74;
pub(crate) const INFO: u32 = 0x1549_A966;
pub(crate) const TRACKS: u32 = 0x1654_AE6B;
pub(crate) const TRACK_ENTRY: u32 = 0xAE;
pub(crate) const CLUSTER: u32 = 0x1F43_B675;
pub(crate) const CUES: u32 = 0x1C53_BB6B;
pub(crate) const CLUSTER_TIMESTAMP: u32 = 0xE7;
pub(crate) const SIMPLE_BLOCK: u32 = 0xA3;
pub(crate) const BLOCK_GROUP: u32 = 0xA0;
pub(crate) const BLOCK: u32 = 0xA1;
pub(crate) const REFERENCE_BLOCK: u32 = 0xFB;
pub(crate) const PREV_SIZE: u32 = 0xAB;
pub(crate) const POSITION: u32 = 0xA7;

pub(crate) const TIMESTAMP_SCALE: u32 = 0x2A_D7B1;
pub(crate) const TRACK_NUMBER: u32 = 0xD7;
pub(crate) const TRACK_TYPE: u32 = 0x83;
pub(crate) const CODEC_ID: u32 = 0x86;
pub(crate) const TRACK_UID: u32 = 0x73C5;
pub(crate) const DEFAULT_DURATION: u32 = 0x23_E383;
pub(crate) const VIDEO: u32 = 0xE0;
pub(crate) const PIXEL_WIDTH: u32 = 0xB0;
pub(crate) const PIXEL_HEIGHT: u32 = 0xBA;
pub(crate) const COLOUR: u32 = 0x55B0;
pub(crate) const COLOUR_SPACE: u32 = 0x2E_B524;
const CODEC_PRIVATE: u32 = 0x63A2;
const CONTENT_ENCODINGS: u32 = 0x6D80;

pub(crate) const NAL_EOS: u8 = 36;
pub(crate) const NAL_EOB: u8 = 37;
pub(crate) const NAL_DV_RPU: u8 = 62;
pub(crate) const NAL_DV_EL: u8 = 63;

/// SilentTracks, BlockGroup, SimpleBlock and the other elements a Cluster may hold.
const CLUSTER_CHILDREN: [u32; 9] = [
    CLUSTER_TIMESTAMP,
    SIMPLE_BLOCK,
    BLOCK_GROUP,
    PREV_SIZE,
    POSITION,
    ebml::VOID,
    ebml::CRC32,
    0x5854,
    0xAF,
];

pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

/// Reads up to the Segment; returns the EBML header body and the Segment header.
pub(crate) fn open_segment<R: Read>(r: &mut Reader<R>) -> Result<(Vec<u8>, Header)> {
    let head = r.next()?.ok_or_else(|| invalid("empty stream"))?;
    if head.id != ebml::EBML {
        return Err(invalid("missing EBML header"));
    }
    let head = r.body(head)?;
    loop {
        let h = r.next()?.ok_or_else(|| invalid("missing Segment"))?;
        match h.id {
            SEGMENT => return Ok((head, h)),
            ebml::VOID => r.skip(h)?,
            _ => return Err(invalid("missing Segment")),
        }
    }
}

/// The next child of the Segment, which ends at `end` (if its size is known).
pub(crate) fn next_in_segment<R: Read>(
    r: &mut Reader<R>,
    end: Option<u64>,
) -> Result<Option<Header>> {
    if end.is_some_and(|end| r.pos >= end) {
        return Ok(None);
    }
    match r.next()? {
        Some(h) if h.id == ebml::EBML || h.id == SEGMENT => Err(invalid("more than one Segment")),
        None if end.is_some() => Err(invalid("truncated Segment")),
        h => Ok(h),
    }
}

/// The children of a Cluster, without Void and CRC-32.
pub(crate) fn read_cluster<R: Read>(
    r: &mut Reader<R>,
    cluster: Header,
    cancel: &AtomicBool,
) -> Result<Vec<(u32, Vec<u8>)>> {
    let end = cluster.size.map(|s| r.pos.saturating_add(s));
    let mut out = Vec::new();
    loop {
        check_cancel(cancel)?;
        if end.is_some_and(|end| r.pos >= end) {
            break;
        }
        let Some(h) = r.next()? else {
            if end.is_some() {
                return Err(invalid("truncated Cluster"));
            }
            break;
        };
        if end.is_none() && !CLUSTER_CHILDREN.contains(&h.id) {
            r.push_back(h);
            break;
        }
        if h.id == ebml::VOID || h.id == ebml::CRC32 {
            r.skip(h)?;
        } else {
            out.push((h.id, r.body(h)?));
        }
    }
    Ok(out)
}

/// TimestampScale of an Info body, in nanoseconds per tick.
pub(crate) fn timestamp_scale(info: &[u8]) -> Result<u64> {
    for (id, body) in children(info)? {
        if id == TIMESTAMP_SCALE {
            return match uint(body)? {
                0 => Err(invalid("zero TimestampScale")),
                n => Ok(n),
            };
        }
    }
    Ok(1_000_000)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Codec {
    /// `nal_len`: bytes of each NAL length prefix.
    Hevc {
        nal_len: usize,
    },
    Av1,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoTrack {
    pub number: u64,
    pub codec: Codec,
}

impl VideoTrack {
    /// The NAL length size of an HEVC track; an error for any other.
    pub fn nal_len(self) -> Result<usize> {
        match self.codec {
            Codec::Hevc { nal_len } => Ok(nal_len),
            Codec::Av1 => Err(Error::Unsupported("expected HEVC, found V_AV1".into())),
        }
    }
}

/// Parses a TrackEntry body; `None` for tracks other than video.
pub(crate) fn video_track(entry: &[u8]) -> Result<Option<VideoTrack>> {
    let (mut number, mut kind, mut codec, mut private) = (0, 0, &[][..], &[][..]);
    let mut encoded = false;
    for (id, body) in children(entry)? {
        match id {
            TRACK_NUMBER => number = uint(body)?,
            TRACK_TYPE => kind = uint(body)?,
            CODEC_ID => codec = body,
            CODEC_PRIVATE => private = body,
            CONTENT_ENCODINGS => encoded = true,
            _ => {}
        }
    }
    if kind != 1 {
        return Ok(None);
    }
    let codec = codec.split(|&b| b == 0).next().unwrap_or_default();
    let av1 = codec == b"V_AV1";
    if !av1 && codec != b"V_MPEGH/ISO/HEVC" {
        return Err(Error::Unsupported(format!(
            "expected HEVC, found {}",
            String::from_utf8_lossy(codec)
        )));
    }
    if encoded {
        return Err(Error::Unsupported("compressed or encrypted track".into()));
    }
    if av1 {
        return Ok(Some(VideoTrack {
            number,
            codec: Codec::Av1,
        }));
    }
    // An hvcC record, not Annex B parameter sets (which start with a start code).
    if private.len() < 23 || private.starts_with(&[0, 0]) {
        return Err(Error::Unsupported("missing hvcC codec data".into()));
    }
    Ok(Some(VideoTrack {
        number,
        codec: Codec::Hevc {
            nal_len: usize::from(private[21] & 3) + 1,
        },
    }))
}

/// What a video TrackEntry says about its pictures.
#[derive(Debug, Clone, Default)]
pub(crate) struct Picture {
    pub width: u64,
    pub height: u64,
    /// Nanoseconds per frame.
    pub default_duration: Option<u64>,
    /// The body of the Colour element, as stored.
    pub colour: Option<Vec<u8>>,
}

pub(crate) fn picture(entry: &[u8]) -> Result<Picture> {
    let mut out = Picture::default();
    for (id, body) in children(entry)? {
        match id {
            DEFAULT_DURATION => out.default_duration = Some(uint(body)?),
            VIDEO => {
                for (id, body) in children(body)? {
                    match id {
                        PIXEL_WIDTH => out.width = uint(body)?,
                        PIXEL_HEIGHT => out.height = uint(body)?,
                        COLOUR => out.colour = Some(body.to_vec()),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// A Block or SimpleBlock body.
pub(crate) struct Block<'a> {
    pub track: u64,
    pub relative: i16,
    /// Track number, timestamp and flags, as stored.
    pub head: &'a [u8],
    pub data: &'a [u8],
}

pub(crate) fn parse_block(body: &[u8]) -> Result<Block<'_>> {
    let mut rest = body;
    let (track, len) = ebml::read_vint(&mut rest)?;
    let head_len = len as usize + 3;
    if body.len() < head_len {
        return Err(invalid("truncated block"));
    }
    let (head, data) = body.split_at(head_len);
    if head[head_len - 1] & 0x06 != 0 {
        return Err(Error::Unsupported("laced video blocks".into()));
    }
    Ok(Block {
        track,
        relative: i16::from_be_bytes([head[head_len - 3], head[head_len - 2]]),
        head,
        data,
    })
}

pub(crate) fn pts_ns(cluster_ts: u64, relative: i16, scale: u64) -> Result<i64> {
    let ticks = i128::from(cluster_ts) + i128::from(relative);
    ticks
        .checked_mul(i128::from(scale))
        .and_then(|ns| i64::try_from(ns).ok())
        .ok_or_else(|| invalid("timestamp out of range"))
}

/// Splits a length-prefixed access unit into NAL units.
pub(crate) fn nals(mut data: &[u8], nal_len: usize) -> Result<Vec<&[u8]>> {
    let mut out = Vec::new();
    while !data.is_empty() {
        if data.len() < nal_len {
            return Err(invalid("truncated NAL length"));
        }
        let (len, rest) = data.split_at(nal_len);
        let len = uint(len)?;
        if len > rest.len() as u64 {
            return Err(invalid("NAL unit overruns its block"));
        }
        let (nal, rest) = rest.split_at(len as usize);
        out.push(nal);
        data = rest;
    }
    Ok(out)
}

/// Appends NAL units, each with its length prefix.
pub(crate) fn push_nals(out: &mut Vec<u8>, nals: &[&[u8]], nal_len: usize) -> Result<()> {
    for nal in nals {
        let len = nal.len() as u64;
        if len >> (8 * nal_len) != 0 {
            return Err(Error::Unsupported(format!(
                "a {len}-byte NAL does not fit {nal_len}-byte lengths"
            )));
        }
        out.extend_from_slice(&len.to_be_bytes()[8 - nal_len..]);
        out.extend_from_slice(nal);
    }
    Ok(())
}

pub(crate) fn nal_type(nal: &[u8]) -> Option<u8> {
    nal.first().map(|b| (b >> 1) & 0x3f)
}

/// The EBML header of a Matroska stream, as FFmpeg writes it.
pub(crate) fn ebml_header() -> Vec<u8> {
    let mut body = Vec::new();
    // Version, read version, longest ID and longest size.
    for (id, value) in [(0x4286, 1), (0x42F7, 1), (0x42F2, 4), (0x42F3, 8)] {
        push_uint(&mut body, id, value);
    }
    ebml::push_element(&mut body, 0x4282, b"matroska");
    push_uint(&mut body, 0x4287, 4);
    push_uint(&mut body, 0x4285, 2);
    let mut out = Vec::new();
    ebml::push_element(&mut out, ebml::EBML, &body);
    out
}

/// An unsigned integer element.
pub(crate) fn push_uint(out: &mut Vec<u8>, id: u32, value: u64) {
    let skip = (value.leading_zeros() as usize / 8).min(7);
    ebml::push_element(out, id, &value.to_be_bytes()[skip..]);
}

/// The start of a live-written stream: EBML header, an unknown-size Segment,
/// Info and one video TrackEntry made of `entry`.
pub(crate) fn stream_start(scale: u64, entry: &[u8]) -> Vec<u8> {
    let mut out = ebml_header();
    ebml::push_id(&mut out, SEGMENT);
    out.extend_from_slice(&[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    let mut info = Vec::new();
    push_uint(&mut info, TIMESTAMP_SCALE, scale);
    // MuxingApp and WritingApp are mandatory.
    ebml::push_element(&mut info, 0x4D80, b"FrameScale");
    ebml::push_element(&mut info, 0x5741, b"FrameScale");
    ebml::push_element(&mut out, INFO, &info);
    let mut tracks = Vec::new();
    ebml::push_element(&mut tracks, TRACK_ENTRY, entry);
    ebml::push_element(&mut out, TRACKS, &tracks);
    out
}

/// A Cluster holding one SimpleBlock of track 1, up to the block's data, which
/// is `data_len` bytes long.
pub(crate) fn cluster_start(
    timestamp: u64,
    relative: i16,
    keyframe: bool,
    data_len: u64,
) -> Vec<u8> {
    let mut block = vec![0x81];
    block.extend_from_slice(&relative.to_be_bytes());
    block.push(if keyframe { 0x80 } else { 0 });
    let block_len = block.len() as u64 + data_len;
    let mut head = Vec::new();
    push_uint(&mut head, CLUSTER_TIMESTAMP, timestamp);
    ebml::push_id(&mut head, SIMPLE_BLOCK);
    ebml::push_size(&mut head, block_len);
    head.extend_from_slice(&block);
    let mut out = Vec::new();
    ebml::push_id(&mut out, CLUSTER);
    ebml::push_size(&mut out, head.len() as u64 + data_len);
    out.extend_from_slice(&head);
    out
}
