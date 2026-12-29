//! Rewrites the encoded Matroska file with the RPUs and the configuration record.

use std::io::{Read, Seek, Write};
use std::sync::atomic::AtomicBool;

use crate::ebml::{children, invalid, push_element};
use crate::mkv::{self, VideoTrack};
use crate::{DoviConfig, Error, Result, rewrite};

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
    let nal_len = track.nal_len()?;
    let block = mkv::parse_block(body)?;
    if block.track != track.number {
        return Err(invalid("block of an unknown track"));
    }
    let rpu = frames.take(mkv::pts_ns(cluster_ts, block.relative, scale)?)?;
    let mut nals = mkv::nals(block.data, nal_len)?;
    nals.retain(|n| mkv::nal_type(n) != Some(mkv::NAL_DV_RPU));
    // End of sequence / bitstream must stay last.
    let tail = nals
        .iter()
        .rev()
        .take_while(|n| matches!(mkv::nal_type(n), Some(mkv::NAL_EOS | mkv::NAL_EOB)))
        .count();
    nals.insert(nals.len() - tail, rpu);

    let mut out = block.head.to_vec();
    out.reserve(block.data.len() + rpu.len() + nal_len);
    mkv::push_nals(&mut out, &nals, nal_len)?;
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
        if let Some(track) = track {
            track.nal_len()?;
        }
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
    rewrite::rewrite(
        input,
        &mut output,
        cancel,
        |body| rewrite_tracks(body, config),
        |block| {
            rewrite_block(
                block.body,
                block.track,
                block.cluster_ts,
                block.scale,
                &mut frames,
            )
        },
    )?;
    if frames.count != rpus.len() {
        return Err(Error::FrameMismatch(format!(
            "{} frames were encoded, but {} were expected",
            frames.count,
            rpus.len()
        )));
    }
    output.flush()?;
    Ok(InjectStats {
        frames: frames.count,
    })
}
