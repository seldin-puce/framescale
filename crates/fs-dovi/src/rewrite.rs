//! Copies a video-only Matroska stream, rewriting its Tracks and video blocks.

use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::sync::atomic::AtomicBool;

use crate::ebml::{self, Reader, children, invalid, push_element, push_id, uint};
use crate::mkv::{self, VideoTrack};
use crate::{Error, Result};

/// A video block and where it sits.
pub(crate) struct VideoBlock<'a> {
    /// The body of a SimpleBlock or Block.
    pub body: &'a [u8],
    pub track: VideoTrack,
    pub cluster_ts: u64,
    /// Nanoseconds per timestamp tick.
    pub scale: u64,
    pub keyframe: bool,
}

fn write_element(out: &mut impl Write, id: u32, body: &[u8]) -> Result<()> {
    let mut head = Vec::with_capacity(12);
    push_id(&mut head, id);
    ebml::push_size(&mut head, body.len() as u64);
    out.write_all(&head)?;
    out.write_all(body)?;
    Ok(())
}

/// Rewrites a Matroska stream as FFmpeg writes it. `tracks_fn` turns the Tracks
/// body into the new one and names the video track; `block_fn` returns the new
/// body of each block. Indexes are dropped. On error the output is incomplete.
pub(crate) fn rewrite(
    input: impl Read,
    output: &mut (impl Write + Seek),
    cancel: &AtomicBool,
    mut tracks_fn: impl FnMut(&[u8]) -> Result<(Vec<u8>, VideoTrack)>,
    mut block_fn: impl FnMut(VideoBlock<'_>) -> Result<Vec<u8>>,
) -> Result<()> {
    let mut r = Reader::new(BufReader::new(input));
    let (head, segment) = mkv::open_segment(&mut r)?;
    let end = segment.size.map(|s| r.pos.saturating_add(s));

    write_element(output, ebml::EBML, &head)?;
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
                write_element(output, mkv::INFO, &info)?;
            }
            mkv::TRACKS => {
                let (tracks, video) = tracks_fn(&r.body(h)?)?;
                track = Some(video);
                write_element(output, mkv::TRACKS, &tracks)?;
            }
            mkv::CLUSTER => {
                let track = track.ok_or_else(|| invalid("Cluster before the video track"))?;
                let mut cluster = Vec::new();
                let mut cluster_ts = 0;
                for (id, body) in mkv::read_cluster(&mut r, h, cancel)? {
                    let mut block = |body: &[u8], keyframe: bool| {
                        block_fn(VideoBlock {
                            body,
                            track,
                            cluster_ts,
                            scale,
                            keyframe,
                        })
                    };
                    match id {
                        mkv::PREV_SIZE | mkv::POSITION => {}
                        mkv::CLUSTER_TIMESTAMP => {
                            cluster_ts = uint(&body)?;
                            push_element(&mut cluster, id, &body);
                        }
                        mkv::SIMPLE_BLOCK => {
                            // The last byte before the data holds the flags.
                            let flags = mkv::parse_block(&body)?.head.last().copied();
                            let new = block(&body, flags.is_some_and(|f| f & 0x80 != 0))?;
                            push_element(&mut cluster, id, &new);
                        }
                        mkv::BLOCK_GROUP => {
                            let fields = children(&body)?;
                            // A keyframe refers to no other block.
                            let keyframe =
                                !fields.iter().any(|&(id, _)| id == mkv::REFERENCE_BLOCK);
                            let mut group = Vec::new();
                            for (id, child) in fields {
                                if id == mkv::BLOCK {
                                    push_element(&mut group, id, &block(child, keyframe)?);
                                } else {
                                    push_element(&mut group, id, child);
                                }
                            }
                            push_element(&mut cluster, mkv::BLOCK_GROUP, &group);
                        }
                        _ => push_element(&mut cluster, id, &body),
                    }
                }
                write_element(output, mkv::CLUSTER, &cluster)?;
            }
            _ => {
                let body = r.body(h)?;
                write_element(output, h.id, &body)?;
            }
        }
    }
    if track.is_none() {
        return Err(Error::Unsupported("no video track".into()));
    }

    let end_at = output.stream_position()?;
    let size = end_at - size_at - 8;
    output.seek(SeekFrom::Start(size_at))?;
    output.write_all(&(size | 1 << 56).to_be_bytes())?;
    output.seek(SeekFrom::Start(end_at))?;
    Ok(())
}
