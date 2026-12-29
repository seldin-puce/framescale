//! Rewrites the encoded Matroska file with the RPUs and the configuration record.

use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::sync::atomic::AtomicBool;

use crate::ebml::{self, Reader, children, invalid, push_element, push_id, uint};
use crate::mkv::{self, VideoTrack};
use crate::{DoviConfig, Error, Result};

const BLOCK_ADDITION_MAPPING: u32 = 0x41E4;
const BLOCK_ADD_ID_NAME: u32 = 0x41A4;
const BLOCK_ADD_ID_TYPE: u32 = 0x41E7;
const BLOCK_ADD_ID_EXTRA_DATA: u32 = 0x41ED;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InjectStats {
    pub frames: usize,
}

/// Matches blocks to presentation indices by timestamp.
struct Frames<'a> {
    rpus: &'a [Vec<u8>],
    fps_num: u32,
    fps_den: u32,
    /// Timestamp of the first block: the first displayed frame.
    base: Option<i64>,
    seen: Vec<bool>,
    count: usize,
}

impl<'a> Frames<'a> {
    /// The RPU of the frame shown at `pts_ns`; each frame can be taken once.
    fn take(&mut self, pts_ns: i64) -> Result<&'a [u8]> {
        let base = *self.base.get_or_insert(pts_ns);
        let num = (i128::from(pts_ns) - i128::from(base)) * i128::from(self.fps_num);
        let den = i128::from(self.fps_den) * 1_000_000_000;
        let index = (2 * num + den).div_euclid(2 * den);
        let j = usize::try_from(index)
            .ok()
            .filter(|&j| j < self.rpus.len())
            .ok_or_else(|| {
                Error::FrameMismatch(format!(
                    "a frame at index {index}, but {} were expected",
                    self.rpus.len()
                ))
            })?;
        if std::mem::replace(&mut self.seen[j], true) {
            return Err(Error::FrameMismatch(format!("two frames at index {j}")));
        }
        self.count += 1;
        Ok(&self.rpus[j])
    }
}

/// A block body with its RPU replaced.
fn rewrite_block(
    body: &[u8],
    track: VideoTrack,
    cluster_ts: u64,
    scale: u64,
    frames: &mut Frames<'_>,
) -> Result<Vec<u8>> {
    let block = mkv::parse_block(body)?;
    if block.track != track.number {
        return Err(invalid("block of an unknown track"));
    }
    let rpu = frames.take(mkv::pts_ns(cluster_ts, block.relative, scale)?)?;
    let mut nals = mkv::nals(block.data, track.nal_len)?;
    nals.retain(|n| mkv::nal_type(n) != Some(mkv::NAL_DV_RPU));
    // End of sequence / bitstream must stay last.
    let tail = nals
        .iter()
        .rev()
        .take_while(|n| matches!(mkv::nal_type(n), Some(mkv::NAL_EOS | mkv::NAL_EOB)))
        .count();
    nals.insert(nals.len() - tail, rpu);

    let mut out = block.head.to_vec();
    out.reserve(block.data.len() + rpu.len() + track.nal_len);
    for nal in nals {
        let len = nal.len() as u64;
        if len >> (8 * track.nal_len) != 0 {
            return Err(Error::Unsupported(format!(
                "a {len}-byte NAL does not fit {}-byte lengths",
                track.nal_len
            )));
        }
        out.extend_from_slice(&len.to_be_bytes()[8 - track.nal_len..]);
        out.extend_from_slice(nal);
    }
    Ok(out)
}

/// The Tracks body with the Dolby Vision mapping on its only (video) track.
fn rewrite_tracks(body: &[u8], config: &DoviConfig) -> Result<(Vec<u8>, VideoTrack)> {
    let mut out = Vec::new();
    let mut track = None;
    let mut entries = 0;
    for (id, child) in children(body)? {
        if id != mkv::TRACK_ENTRY {
            push_element(&mut out, id, child);
            continue;
        }
        entries += 1;
        track = mkv::video_track(child)?;
        let mut entry = Vec::new();
        for (id, field) in children(child)? {
            if id != BLOCK_ADDITION_MAPPING {
                push_element(&mut entry, id, field);
            }
        }
        let kind: &[u8; 4] = if config.profile >= 8 {
            b"dvvC"
        } else {
            b"dvcC"
        };
        let mut mapping = Vec::new();
        push_element(
            &mut mapping,
            BLOCK_ADD_ID_NAME,
            b"Dolby Vision configuration",
        );
        push_element(&mut mapping, BLOCK_ADD_ID_TYPE, kind);
        push_element(&mut mapping, BLOCK_ADD_ID_EXTRA_DATA, &config.to_bytes());
        push_element(&mut entry, BLOCK_ADDITION_MAPPING, &mapping);
        push_element(&mut out, mkv::TRACK_ENTRY, &entry);
    }
    match track {
        Some(track) if entries == 1 => Ok((out, track)),
        _ => Err(Error::Unsupported(
            "expected exactly one video track".into(),
        )),
    }
}

fn write_element(out: &mut impl Write, id: u32, body: &[u8]) -> Result<()> {
    let mut head = Vec::with_capacity(12);
    push_id(&mut head, id);
    ebml::push_size(&mut head, body.len() as u64);
    out.write_all(&head)?;
    out.write_all(body)?;
    Ok(())
}

/// Rewrites a video-only Matroska stream with exactly one HEVC track (as FFmpeg
/// writes it). `rpus` are in presentation order, one per frame. On error the
/// output is incomplete and must be discarded.
pub fn inject(
    input: impl Read,
    mut output: impl Write + Seek,
    rpus: &[Vec<u8>],
    config: &DoviConfig,
    fps_num: u32,
    fps_den: u32,
    cancel: &AtomicBool,
) -> Result<InjectStats> {
    if fps_num == 0 || fps_den == 0 {
        return Err(Error::InvalidArgument("zero frame rate".into()));
    }
    let mut frames = Frames {
        rpus,
        fps_num,
        fps_den,
        base: None,
        seen: vec![false; rpus.len()],
        count: 0,
    };
    let mut r = Reader::new(BufReader::new(input));
    let (head, segment) = mkv::open_segment(&mut r)?;
    let end = segment.size.map(|s| r.pos.saturating_add(s));

    write_element(&mut output, ebml::EBML, &head)?;
    let mut id = Vec::new();
    push_id(&mut id, mkv::SEGMENT);
    output.write_all(&id)?;
    let size_at = output.stream_position()?;
    // An 8-byte size, patched at the end.
    output.write_all(&[0x01, 0, 0, 0, 0, 0, 0, 0])?;

    let mut scale = 1_000_000;
    let mut track = None;
    while let Some(h) = mkv::next_in_segment(&mut r, end)? {
        mkv::check_cancel(cancel)?;
        match h.id {
            mkv::SEEK_HEAD | mkv::CUES | ebml::VOID | ebml::CRC32 => r.skip(h)?,
            mkv::INFO => {
                let body = r.body(h)?;
                scale = mkv::timestamp_scale(&body)?;
                let mut info = Vec::new();
                for (id, child) in children(&body)? {
                    push_element(&mut info, id, child);
                }
                write_element(&mut output, mkv::INFO, &info)?;
            }
            mkv::TRACKS => {
                let (tracks, video) = rewrite_tracks(&r.body(h)?, config)?;
                track = Some(video);
                write_element(&mut output, mkv::TRACKS, &tracks)?;
            }
            mkv::CLUSTER => {
                let track = track.ok_or_else(|| invalid("Cluster before the video track"))?;
                let mut cluster = Vec::new();
                let mut cluster_ts = 0;
                for (id, body) in mkv::read_cluster(&mut r, h, cancel)? {
                    match id {
                        mkv::PREV_SIZE | mkv::POSITION => {}
                        mkv::CLUSTER_TIMESTAMP => {
                            cluster_ts = uint(&body)?;
                            push_element(&mut cluster, id, &body);
                        }
                        mkv::SIMPLE_BLOCK => {
                            let block =
                                rewrite_block(&body, track, cluster_ts, scale, &mut frames)?;
                            push_element(&mut cluster, id, &block);
                        }
                        mkv::BLOCK_GROUP => {
                            let mut group = Vec::new();
                            for (id, child) in children(&body)? {
                                if id == mkv::BLOCK {
                                    let block = rewrite_block(
                                        child,
                                        track,
                                        cluster_ts,
                                        scale,
                                        &mut frames,
                                    )?;
                                    push_element(&mut group, id, &block);
                                } else {
                                    push_element(&mut group, id, child);
                                }
                            }
                            push_element(&mut cluster, mkv::BLOCK_GROUP, &group);
                        }
                        _ => push_element(&mut cluster, id, &body),
                    }
                }
                write_element(&mut output, mkv::CLUSTER, &cluster)?;
            }
            _ => {
                let body = r.body(h)?;
                write_element(&mut output, h.id, &body)?;
            }
        }
    }
    if track.is_none() {
        return Err(Error::Unsupported("no video track".into()));
    }
    if frames.count != rpus.len() {
        return Err(Error::FrameMismatch(format!(
            "{} frames were encoded, but {} were expected",
            frames.count,
            rpus.len()
        )));
    }

    let end_at = output.stream_position()?;
    let size = end_at - size_at - 8;
    output.seek(SeekFrom::Start(size_at))?;
    output.write_all(&(size | 1 << 56).to_be_bytes())?;
    output.seek(SeekFrom::Start(end_at))?;
    output.flush()?;
    Ok(InjectStats {
        frames: frames.count,
    })
}
