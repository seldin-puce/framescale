//! Raw planar 4:2:0 frames with 16-bit samples in Matroska, as FFmpeg reads and
//! writes them through a pipe.

use std::io::{BufReader, Read, Write};

use crate::compose::PictureSize;
use crate::ebml::{self, Reader, children, invalid, uint};
use crate::mkv;
use crate::{Error, Result};

/// FFmpeg's fourcc for yuv420p12le.
const YUV420P12LE: [u8; 4] = [0x59, 0x33, 0x0B, 0x0C];

/// What the track says about its frames.
#[derive(Debug, Clone)]
pub(crate) struct RawTrack {
    pub size: PictureSize,
    /// Nanoseconds per timestamp tick.
    pub scale: u64,
    pub default_duration: Option<u64>,
    pub colour: Option<Vec<u8>>,
}

/// A frame as read: its block, which starts with the block header.
#[derive(Debug, Default)]
pub(crate) struct RawFrame {
    pub pts_ns: i64,
    block: Vec<u8>,
    start: usize,
}

impl RawFrame {
    /// The planes.
    pub fn data(&self) -> &[u8] {
        &self.block[self.start..]
    }
}

pub(crate) struct RawReader<R> {
    reader: Reader<BufReader<R>>,
    pub track: RawTrack,
    number: u64,
    frame_len: usize,
    cluster_ts: u64,
    /// Where the Segment and the open masters of known size end.
    open_end: u64,
}

impl<R: Read> RawReader<R> {
    /// Reads up to the video track.
    pub fn open(inner: R) -> Result<Self> {
        let mut reader = Reader::new(BufReader::new(inner));
        let (_, segment) = mkv::open_segment(&mut reader)?;
        let open_end = segment.size.map_or(0, |s| reader.pos.saturating_add(s));
        let mut scale = 1_000_000;
        loop {
            let h = reader.next()?.ok_or_else(|| invalid("no video track"))?;
            match h.id {
                mkv::INFO => scale = mkv::timestamp_scale(&reader.body(h)?)?,
                mkv::TRACKS => {
                    let body = reader.body(h)?;
                    let (number, picture) = video_entry(&body)?;
                    let side = |v: u64| u32::try_from(v).map_err(|_| invalid("picture size"));
                    let size = PictureSize {
                        w: side(picture.width)?,
                        h: side(picture.height)?,
                    };
                    let frame_len = size.frame_len().ok_or_else(|| {
                        Error::Unsupported(format!("raw frames of {size:?} are not 4:2:0"))
                    })?;
                    let track = RawTrack {
                        size,
                        scale,
                        default_duration: picture.default_duration,
                        colour: picture.colour,
                    };
                    return Ok(Self {
                        reader,
                        track,
                        number,
                        frame_len,
                        cluster_ts: 0,
                        open_end,
                    });
                }
                mkv::CLUSTER => return Err(invalid("Cluster before the video track")),
                _ => reader.skip(h)?,
            }
        }
    }

    /// Reads the next frame into `frame`; `false` at a clean end.
    pub fn next_frame(&mut self, frame: &mut RawFrame) -> Result<bool> {
        loop {
            let Some(h) = self.reader.next()? else {
                if self.reader.pos < self.open_end {
                    return Err(invalid("truncated stream"));
                }
                return Ok(false);
            };
            match h.id {
                // Masters are entered: their children follow.
                mkv::CLUSTER | mkv::BLOCK_GROUP => {
                    if let Some(size) = h.size {
                        let end = self.reader.pos.saturating_add(size);
                        self.open_end = self.open_end.max(end);
                    }
                }
                mkv::CLUSTER_TIMESTAMP => self.cluster_ts = uint(&self.reader.body(h)?)?,
                mkv::SIMPLE_BLOCK | mkv::BLOCK => {
                    self.reader.body_into(h, &mut frame.block)?;
                    let block = mkv::parse_block(&frame.block)?;
                    if block.track != self.number {
                        continue;
                    }
                    if block.data.len() != self.frame_len {
                        return Err(invalid(format!(
                            "a raw frame has {} bytes instead of {}",
                            block.data.len(),
                            self.frame_len
                        )));
                    }
                    frame.pts_ns = mkv::pts_ns(self.cluster_ts, block.relative, self.track.scale)?;
                    frame.start = block.head.len();
                    return Ok(true);
                }
                ebml::EBML | mkv::SEGMENT => return Err(invalid("more than one Segment")),
                _ => self.reader.skip(h)?,
            }
        }
    }
}

/// The number and picture of the first video track of a Tracks body.
fn video_entry(tracks: &[u8]) -> Result<(u64, mkv::Picture)> {
    for (id, entry) in children(tracks)? {
        if id != mkv::TRACK_ENTRY {
            continue;
        }
        let (mut number, mut kind) = (0, 0);
        for (id, body) in children(entry)? {
            match id {
                mkv::TRACK_NUMBER => number = uint(body)?,
                mkv::TRACK_TYPE => kind = uint(body)?,
                _ => {}
            }
        }
        if kind == 1 {
            return Ok((number, mkv::picture(entry)?));
        }
    }
    Err(invalid("no video track"))
}

/// Writes 12-bit frames, one Cluster each.
#[derive(Debug)]
pub(crate) struct RawWriter<W> {
    out: W,
    scale: u64,
    /// Timestamp of the first frame, which becomes zero.
    pub first: Option<i64>,
}

impl<W: Write> RawWriter<W> {
    /// Writes the headers for frames like `track`'s.
    pub fn new(mut out: W, track: &RawTrack) -> std::io::Result<Self> {
        let mut video = Vec::new();
        mkv::push_uint(&mut video, mkv::PIXEL_WIDTH, track.size.w.into());
        mkv::push_uint(&mut video, mkv::PIXEL_HEIGHT, track.size.h.into());
        ebml::push_element(&mut video, mkv::COLOUR_SPACE, &YUV420P12LE);
        if let Some(colour) = &track.colour {
            ebml::push_element(&mut video, mkv::COLOUR, colour);
        }
        let mut entry = Vec::new();
        mkv::push_uint(&mut entry, mkv::TRACK_NUMBER, 1);
        mkv::push_uint(&mut entry, mkv::TRACK_UID, 1);
        mkv::push_uint(&mut entry, mkv::TRACK_TYPE, 1);
        ebml::push_element(&mut entry, mkv::CODEC_ID, b"V_UNCOMPRESSED");
        if let Some(duration) = track.default_duration {
            mkv::push_uint(&mut entry, mkv::DEFAULT_DURATION, duration);
        }
        ebml::push_element(&mut entry, mkv::VIDEO, &video);
        out.write_all(&mkv::stream_start(track.scale, &entry))?;
        Ok(Self {
            out,
            scale: track.scale,
            first: None,
        })
    }

    pub fn write_frame(&mut self, pts_ns: i64, data: &[u8]) -> std::io::Result<()> {
        let first = *self.first.get_or_insert(pts_ns);
        let ns = u64::try_from(pts_ns.saturating_sub(first)).unwrap_or(0);
        let ticks = ns.saturating_add(self.scale / 2) / self.scale;
        self.out
            .write_all(&mkv::cluster_start(ticks, 0, true, data.len() as u64))?;
        self.out.write_all(data)?;
        self.out.flush()
    }
}

#[cfg(test)]
mod tests;
