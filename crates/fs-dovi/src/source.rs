//! Collects the RPUs of the source video.

use std::io::{BufReader, Read};
use std::sync::atomic::AtomicBool;

use crate::ebml::{Reader, children, invalid, uint};
use crate::mkv::{self, VideoTrack};
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFrame {
    pub pts_ns: i64,
    /// The type-62 NAL: 2-byte header included, emulation-prevented, no length prefix.
    pub rpu: Option<Vec<u8>>,
}

/// Source frames in presentation order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceRpus {
    pub frames: Vec<SourceFrame>,
}

/// Reads the HEVC track of a Matroska stream. Enhancement-layer (type 63) NALs
/// of single-track profile 7 are ignored.
pub fn read_source_rpus(r: impl Read, cancel: &AtomicBool) -> Result<SourceRpus> {
    let mut r = Reader::new(BufReader::new(r));
    let (_, segment) = mkv::open_segment(&mut r)?;
    let end = segment.size.map(|s| r.pos.saturating_add(s));
    let mut scale = 1_000_000;
    let mut track: Option<VideoTrack> = None;
    let mut frames = Vec::new();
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
                        }
                    }
                }
            }
            mkv::CLUSTER => {
                let track = track.ok_or_else(|| invalid("Cluster before the video track"))?;
                let mut cluster_ts = 0;
                for (id, body) in mkv::read_cluster(&mut r, h, cancel)? {
                    match id {
                        mkv::CLUSTER_TIMESTAMP => cluster_ts = uint(&body)?,
                        mkv::SIMPLE_BLOCK => {
                            frames.extend(frame(&body, track, cluster_ts, scale)?);
                        }
                        mkv::BLOCK_GROUP => {
                            for (id, block) in children(&body)? {
                                if id == mkv::BLOCK {
                                    frames.extend(frame(block, track, cluster_ts, scale)?);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => r.skip(h)?,
        }
    }
    if track.is_none() {
        return Err(Error::Unsupported("no video track".into()));
    }
    if frames.is_empty() {
        return Err(invalid("no video frames"));
    }
    frames.sort_by_key(|f| f.pts_ns);
    Ok(SourceRpus { frames })
}

fn frame(
    body: &[u8],
    track: VideoTrack,
    cluster_ts: u64,
    scale: u64,
) -> Result<Option<SourceFrame>> {
    let block = mkv::parse_block(body)?;
    if block.track != track.number {
        return Ok(None);
    }
    let rpu = mkv::nals(block.data, track.nal_len()?)?
        .into_iter()
        .rev()
        .find(|n| mkv::nal_type(n) == Some(mkv::NAL_DV_RPU))
        .map(<[u8]>::to_vec);
    Ok(Some(SourceFrame {
        pts_ns: mkv::pts_ns(cluster_ts, block.relative, scale)?,
        rpu,
    }))
}
