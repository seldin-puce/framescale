//! Adds HDR10 static metadata (SMPTE ST 2086 and CTA-861.3) to every keyframe:
//! HEVC prefix SEI NAL units, or AV1 metadata OBUs.

use std::io::{Read, Seek, Write};
use std::sync::atomic::AtomicBool;

use crate::ebml::{children, invalid, push_element};
use crate::mkv::{self, Codec, VideoTrack};
use crate::{Error, Result, rewrite};

/// Mastering display colour volume in HEVC SEI units: chromaticity × 50 000,
/// luminance × 10 000 (cd/m²).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mastering {
    pub red: [u16; 2],
    pub green: [u16; 2],
    pub blue: [u16; 2],
    pub white: [u16; 2],
    pub max_luminance: u32,
    pub min_luminance: u32,
}

/// Content light level (cd/m²).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LightLevel {
    pub max_cll: u16,
    pub max_fall: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Hdr10 {
    pub mastering: Option<Mastering>,
    pub light: Option<LightLevel>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hdr10Stats {
    pub frames: usize,
    pub keyframes: usize,
}

/// Adds the metadata to every keyframe of a video-only Matroska file with one
/// HEVC or AV1 track. On error the output is incomplete and must be discarded.
pub fn add_hdr10(
    input: impl Read,
    mut output: impl Write + Seek,
    meta: &Hdr10,
    cancel: &AtomicBool,
) -> Result<Hdr10Stats> {
    if meta.mastering.is_none() && meta.light.is_none() {
        return Err(Error::InvalidArgument("no HDR10 metadata".into()));
    }
    let sei = hevc_sei(meta);
    let obus = av1_obus(meta);
    let mut stats = Hdr10Stats {
        frames: 0,
        keyframes: 0,
    };
    rewrite::rewrite(input, &mut output, cancel, tracks, |b| {
        let block = mkv::parse_block(b.body)?;
        if block.track != b.track.number {
            return Err(invalid("block of an unknown track"));
        }
        stats.frames += 1;
        if !b.keyframe {
            return Ok(b.body.to_vec());
        }
        stats.keyframes += 1;
        let mut out = block.head.to_vec();
        match b.track.codec {
            Codec::Hevc { nal_len } => insert_sei(&mut out, block.data, nal_len, &sei)?,
            Codec::Av1 => insert_obus(&mut out, block.data, &obus)?,
        }
        Ok(out)
    })?;
    output.flush()?;
    Ok(stats)
}

/// The Tracks body, unchanged, and its only (video) track.
fn tracks(body: &[u8]) -> Result<(Vec<u8>, VideoTrack)> {
    let mut out = Vec::new();
    let mut track = None;
    let mut entries = 0;
    for (id, child) in children(body)? {
        if id == mkv::TRACK_ENTRY {
            entries += 1;
            track = mkv::video_track(child)?;
        }
        push_element(&mut out, id, child);
    }
    match track {
        Some(track) if entries == 1 => Ok((out, track)),
        _ => Err(Error::Unsupported(
            "expected exactly one video track".into(),
        )),
    }
}

/// Inserts `0x03` wherever the payload would look like a start code.
fn escape(out: &mut Vec<u8>, rbsp: &[u8]) {
    let mut zeros = 0;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
}

/// A prefix SEI NAL unit holding one message of under 255 bytes.
fn sei_nal(payload_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut rbsp = vec![payload_type, payload.len() as u8];
    rbsp.extend_from_slice(payload);
    rbsp.push(0x80);
    // nal_unit_type 39, layer 0, temporal_id_plus1 1.
    let mut nal = vec![0x4E, 0x01];
    escape(&mut nal, &rbsp);
    nal
}

fn hevc_sei(meta: &Hdr10) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if let Some(m) = meta.mastering {
        let mut p = Vec::with_capacity(24);
        for v in [m.green, m.blue, m.red, m.white].into_iter().flatten() {
            p.extend_from_slice(&v.to_be_bytes());
        }
        p.extend_from_slice(&m.max_luminance.to_be_bytes());
        p.extend_from_slice(&m.min_luminance.to_be_bytes());
        out.push(sei_nal(137, &p));
    }
    if let Some(l) = meta.light {
        let p = [l.max_cll.to_be_bytes(), l.max_fall.to_be_bytes()].concat();
        out.push(sei_nal(144, &p));
    }
    out
}

/// Appends the access unit with the SEI before its first VCL NAL.
fn insert_sei(out: &mut Vec<u8>, data: &[u8], nal_len: usize, sei: &[Vec<u8>]) -> Result<()> {
    let mut nals = mkv::nals(data, nal_len)?;
    let at = nals
        .iter()
        .position(|n| mkv::nal_type(n).is_some_and(|t| t < 32))
        .ok_or_else(|| Error::Unsupported("a keyframe without a picture".into()))?;
    nals.splice(at..at, sei.iter().map(Vec::as_slice));
    mkv::push_nals(out, &nals, nal_len)
}

const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_TEMPORAL_DELIMITER: u8 = 2;

fn push_leb128(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push((v & 0x7f) as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A metadata OBU; `body` is the metadata type and its fields.
fn metadata_obu(mut body: Vec<u8>) -> Vec<u8> {
    // Trailing bits.
    body.push(0x80);
    // obu_type 5, with a size field.
    let mut obu = vec![0x2A];
    push_leb128(&mut obu, body.len());
    obu.extend_from_slice(&body);
    obu
}

/// `value / from` as a fixed-point number of `1 / to` steps, rounded.
fn fixed(value: u32, from: u64, to: u64) -> u64 {
    (u64::from(value) * to + from / 2) / from
}

fn av1_obus(meta: &Hdr10) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some(m) = meta.mastering {
        // metadata_type HDR_MDCV; AV1 orders the primaries R, G, B.
        let mut p = vec![2];
        for v in [m.red, m.green, m.blue, m.white].into_iter().flatten() {
            // 0.16 fixed point.
            let v = u16::try_from(fixed(v.into(), 50_000, 1 << 16)).unwrap_or(u16::MAX);
            p.extend_from_slice(&v.to_be_bytes());
        }
        // 24.8 and 18.14 fixed point.
        for (v, steps) in [(m.max_luminance, 1 << 8), (m.min_luminance, 1 << 14)] {
            let v = u32::try_from(fixed(v, 10_000, steps)).unwrap_or(u32::MAX);
            p.extend_from_slice(&v.to_be_bytes());
        }
        out.extend(metadata_obu(p));
    }
    if let Some(l) = meta.light {
        // metadata_type HDR_CLL.
        let mut p = vec![1];
        p.extend_from_slice(&l.max_cll.to_be_bytes());
        p.extend_from_slice(&l.max_fall.to_be_bytes());
        out.extend(metadata_obu(p));
    }
    out
}

/// The type and whole length of the OBU at the start of `data`.
fn obu(data: &[u8]) -> Result<(u8, usize)> {
    let truncated = || invalid("truncated OBU");
    let header = *data.first().ok_or_else(truncated)?;
    let kind = (header >> 3) & 0x0f;
    let mut at = 1 + usize::from(header & 0x04 != 0);
    // Without a size field the OBU runs to the end of the block.
    if header & 0x02 == 0 {
        return Ok((kind, data.len()));
    }
    let mut size = 0u64;
    for i in 0..8 {
        let b = *data.get(at).ok_or_else(truncated)?;
        at += 1;
        size |= u64::from(b & 0x7f) << (7 * i);
        if b & 0x80 == 0 {
            break;
        }
    }
    usize::try_from(size)
        .ok()
        .and_then(|s| s.checked_add(at))
        .filter(|&len| len <= data.len())
        .map(|len| (kind, len))
        .ok_or_else(truncated)
}

/// Appends the temporal unit with the metadata after its sequence header, else
/// after a leading temporal delimiter, else first.
fn insert_obus(out: &mut Vec<u8>, data: &[u8], metadata: &[u8]) -> Result<()> {
    let (mut pos, mut at) = (0, 0);
    while pos < data.len() {
        let (kind, len) = obu(&data[pos..])?;
        let first = pos == 0;
        pos += len;
        if kind == OBU_SEQUENCE_HEADER {
            at = pos;
            break;
        }
        if first && kind == OBU_TEMPORAL_DELIMITER {
            at = pos;
        }
    }
    let (before, after) = data.split_at(at);
    out.extend_from_slice(before);
    out.extend_from_slice(metadata);
    out.extend_from_slice(after);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::ebml;

    const META: Hdr10 = Hdr10 {
        mastering: Some(Mastering {
            red: [34000, 16000],
            green: [13250, 34500],
            blue: [7500, 3000],
            white: [15635, 16450],
            max_luminance: 10_000_000,
            min_luminance: 50,
        }),
        light: Some(LightLevel {
            max_cll: 1000,
            max_fall: 400,
        }),
    };

    fn contains(hay: &[u8], needle: &[u8]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn sei_is_emulation_prevented() {
        let sei = hevc_sei(&META);
        assert_eq!(sei.len(), 2);
        assert_eq!(sei[0][..4], [0x4E, 0x01, 137, 24]);
        assert!(contains(&sei[0], &[0, 0, 3, 0, 0x32]), "{:x?}", sei[0]);
        assert_eq!(sei[1], [0x4E, 0x01, 144, 4, 0x03, 0xE8, 0x01, 0x90, 0x80]);
        let mut out = Vec::new();
        escape(&mut out, &[0, 0, 0, 0, 0, 1, 0, 0, 4]);
        assert_eq!(out, [0, 0, 3, 0, 0, 3, 0, 1, 0, 0, 4]);
    }

    fn access_unit(nals: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        mkv::push_nals(&mut out, nals, 4).expect("nals");
        out
    }

    #[test]
    fn sei_goes_before_the_first_picture_nal() {
        // AUD, SPS, a prefix SEI, then two IDR slices.
        let (aud, sps, other, idr): (&[u8], &[u8], &[u8], &[u8]) =
            (&[0x46, 1], &[0x42, 1], &[0x4E, 1, 5], &[0x26, 1, 0xAA]);
        let sei = hevc_sei(&META);
        let mut out = Vec::new();
        insert_sei(
            &mut out,
            &access_unit(&[aud, sps, other, idr, idr]),
            4,
            &sei,
        )
        .expect("insert");
        assert_eq!(
            mkv::nals(&out, 4).expect("split"),
            [aud, sps, other, &sei[0], &sei[1], idr, idr]
        );
        assert!(insert_sei(&mut Vec::new(), &access_unit(&[aud, sps]), 4, &sei).is_err());
    }

    #[test]
    fn obus_follow_the_sequence_header() {
        let (delimiter, sequence, frame): (&[u8], &[u8], &[u8]) =
            (&[0x12, 0], &[0x0A, 1, 0xAA], &[0x32, 2, 1, 2]);
        let insert = |parts: &[&[u8]]| {
            let mut out = Vec::new();
            insert_obus(&mut out, &parts.concat(), &[0xEE]).expect("insert");
            out
        };
        let added: &[u8] = &[0xEE];
        assert_eq!(
            insert(&[delimiter, sequence, frame]),
            [delimiter, sequence, added, frame].concat()
        );
        assert_eq!(
            insert(&[delimiter, frame]),
            [delimiter, added, frame].concat()
        );
        assert_eq!(insert(&[frame]), [added, frame].concat());
        assert!(insert_obus(&mut Vec::new(), &[0x32, 5, 1], added).is_err());
        let obus = av1_obus(&META);
        // Two metadata OBUs: MDCV (26 bytes) and CLL (6 bytes).
        assert_eq!(obus.len(), 2 + 26 + 2 + 6);
        assert_eq!(obus[..3], [0x2A, 26, 2]);
        assert_eq!(obus[28..], [0x2A, 6, 1, 0x03, 0xE8, 0x01, 0x90, 0x80]);
    }

    fn element(id: u32, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        push_element(&mut out, id, body);
        out
    }

    /// The bodies of the blocks of a Matroska file, in order.
    fn blocks(file: &[u8]) -> Vec<Vec<u8>> {
        let top = |data| children(data).expect("children");
        let segment = top(file)[1].1;
        let mut out = Vec::new();
        for (id, cluster) in top(segment) {
            if id != mkv::CLUSTER {
                continue;
            }
            for (id, body) in top(cluster) {
                match id {
                    mkv::SIMPLE_BLOCK => out.push(body.to_vec()),
                    mkv::BLOCK_GROUP => out.extend(
                        top(body)
                            .into_iter()
                            .filter(|c| c.0 == mkv::BLOCK)
                            .map(|c| c.1.to_vec()),
                    ),
                    _ => {}
                }
            }
        }
        out
    }

    #[test]
    fn only_keyframes_change() {
        let entry = [
            element(0xD7, &[1]),
            element(0x83, &[1]),
            element(0x86, b"V_AV1"),
        ]
        .concat();
        let block = |flags: u8| [&[0x81, 0, 0, flags][..], &[0x32, 1, 7]].concat();
        let reference = element(mkv::REFERENCE_BLOCK, &[0xFF]);
        let cluster = [
            element(mkv::CLUSTER_TIMESTAMP, &[0]),
            element(mkv::SIMPLE_BLOCK, &block(0x80)),
            element(mkv::SIMPLE_BLOCK, &block(0)),
            element(mkv::BLOCK_GROUP, &element(mkv::BLOCK, &block(0))),
            element(
                mkv::BLOCK_GROUP,
                &[element(mkv::BLOCK, &block(0)), reference].concat(),
            ),
        ]
        .concat();
        let segment = [
            element(mkv::TRACKS, &element(mkv::TRACK_ENTRY, &entry)),
            element(mkv::CLUSTER, &cluster),
        ]
        .concat();
        let file = [element(ebml::EBML, &[]), element(mkv::SEGMENT, &segment)].concat();

        let mut out = Cursor::new(Vec::new());
        let cancel = AtomicBool::new(false);
        let stats = add_hdr10(file.as_slice(), &mut out, &META, &cancel).expect("add");
        assert_eq!((stats.frames, stats.keyframes), (4, 2));
        let (before, after) = (blocks(&file), blocks(&out.into_inner()));
        for (i, keyframe) in [true, false, true, false].into_iter().enumerate() {
            assert_eq!(contains(&after[i], &av1_obus(&META)), keyframe, "block {i}");
            assert_eq!(after[i] == before[i], !keyframe, "block {i}");
        }
        let none = add_hdr10(
            file.as_slice(),
            Cursor::new(Vec::new()),
            &Hdr10::default(),
            &cancel,
        );
        assert!(matches!(none, Err(Error::InvalidArgument(_))));
    }
}
