//! Reading and rewriting the committed Dolby Vision sample (no FFmpeg).

use std::io::Cursor;
use std::sync::atomic::AtomicBool;

use fs_dovi::{DoviConfig, Error, SourceRpus, inject, read_source_rpus};

const SAMPLE: &[u8] = include_bytes!("fixtures/regular.mkv");

fn read(data: &[u8]) -> SourceRpus {
    read_source_rpus(data, &AtomicBool::new(false)).expect("read")
}

fn rpus(src: &SourceRpus) -> Vec<Vec<u8>> {
    src.frames
        .iter()
        .map(|f| f.rpu.clone().expect("rpu"))
        .collect()
}

/// The sample's `BlockAddIDExtraData` (id 0x41ED, 1-byte size 24).
fn record(data: &[u8]) -> &[u8] {
    let at = data
        .windows(3)
        .position(|w| w == [0x41, 0xED, 0x98])
        .expect("mapping");
    &data[at + 3..at + 27]
}

fn rewrite(rpus: &[Vec<u8>], fps: (u32, u32)) -> Result<Vec<u8>, Error> {
    let config = DoviConfig::from_bytes(record(SAMPLE)).expect("record");
    let mut out = Cursor::new(Vec::new());
    let stats = inject(
        SAMPLE,
        &mut out,
        rpus,
        &config,
        fps.0,
        fps.1,
        &AtomicBool::new(false),
    )?;
    assert_eq!(stats.frames, rpus.len());
    Ok(out.into_inner())
}

#[test]
fn reads_every_rpu_in_presentation_order() {
    let src = read(SAMPLE);
    assert_eq!(src.frames.len(), 259);
    assert!(
        src.frames
            .iter()
            .all(|f| f.rpu.as_ref().is_some_and(|r| r.starts_with(&[0x7C, 0x01])))
    );
    assert!(src.frames.windows(2).all(|w| w[0].pts_ns < w[1].pts_ns));
}

#[test]
fn record_is_reproduced_exactly() {
    let c = DoviConfig::from_bytes(record(SAMPLE)).expect("record");
    assert_eq!((c.profile, c.level, c.bl_compat_id), (8, 1, 1));
    assert!(c.rpu_present && c.bl_present && !c.el_present);
    assert_eq!(c.to_bytes(), record(SAMPLE));
}

#[test]
fn identity_inject_round_trips() {
    let src = read(SAMPLE);
    let out = rewrite(&rpus(&src), (24000, 1001)).expect("inject");
    assert_eq!(read(&out), src);
    assert_eq!(record(&out), record(SAMPLE));
}

#[test]
fn inject_replaces_rpus() {
    // Distinct payloads, assigned by presentation index rather than file order.
    let marked: Vec<Vec<u8>> = (0..259u16)
        .map(|i| vec![0x7C, 0x01, 25, (i >> 8) as u8 + 1, i as u8, 0x80])
        .collect();
    let out = rewrite(&marked, (24000, 1001)).expect("inject");
    assert_eq!(rpus(&read(&out)), marked);
}

#[test]
fn inject_refuses_mismatched_frames() {
    let all = rpus(&read(SAMPLE));
    let fps = (24000, 1001);
    assert!(matches!(
        rewrite(&all[..258], fps),
        Err(Error::FrameMismatch(_))
    ));
    let mut extra = all.clone();
    extra.push(all[0].clone());
    assert!(matches!(rewrite(&extra, fps), Err(Error::FrameMismatch(_))));
    // Half the frame rate puts two frames on one index.
    assert!(matches!(
        rewrite(&all, (12000, 1001)),
        Err(Error::FrameMismatch(_))
    ));
}

#[test]
fn cancel_and_truncation() {
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        read_source_rpus(SAMPLE, &cancelled),
        Err(Error::Cancelled)
    ));
    let go = AtomicBool::new(false);
    for len in [0, 10, 100, SAMPLE.len() / 2] {
        assert!(read_source_rpus(&SAMPLE[..len], &go).is_err(), "{len}");
    }
}

/// An element with a 2-byte size, or an unknown size for `None`.
fn element(id: &[u8], size: Option<usize>, body: &[u8]) -> Vec<u8> {
    let size = size.map_or(vec![0xFF], |n| (0x4000 | n as u16).to_be_bytes().to_vec());
    [id, &size, body].concat()
}

fn sized(id: &[u8], body: &[u8]) -> Vec<u8> {
    element(id, Some(body.len()), body)
}

/// What FFmpeg's output here does not contain: unknown-size clusters,
/// BlockGroups, end-of-sequence and enhancement-layer NALs.
#[test]
fn unknown_sizes_block_groups_and_trailing_nals() {
    let nals = |list: &[&[u8]]| -> Vec<u8> {
        list.iter()
            .flat_map(|n| [&(n.len() as u32).to_be_bytes()[..], n].concat())
            .collect()
    };
    let (slice, eos, el) = ([0x26, 1, 9], [0x48, 1], [0x7E, 1, 5]);
    let (old, new) = ([0x7C, 1, 25, 1], [0x7C, 1, 25, 2, 2]);
    // Track 1, relative timestamp 0, no lacing.
    let block = |data: Vec<u8>| [&[0x81, 0, 0, 0x80][..], &data].concat();

    let mut private = [0u8; 23];
    (private[0], private[21]) = (1, 3);
    let entry = [
        sized(&[0xD7], &[1]),
        sized(&[0x83], &[1]),
        sized(&[0x86], b"V_MPEGH/ISO/HEVC"),
        sized(&[0x63, 0xA2], &private),
    ]
    .concat();
    let first = [
        sized(&[0xE7], &[0]),
        sized(&[0xA3], &block(nals(&[&slice, &el, &old, &eos]))),
    ]
    .concat();
    let group = [
        sized(&[0xA1], &block(nals(&[&slice]))),
        sized(&[0x9B], &[40]),
    ]
    .concat();
    let second = [sized(&[0xE7], &[40]), sized(&[0xA0], &group)].concat();
    let cluster = [0x1F, 0x43, 0xB6, 0x75];
    let segment = [
        sized(&[0x16, 0x54, 0xAE, 0x6B], &sized(&[0xAE], &entry)),
        element(&cluster, None, &first),
        element(&cluster, None, &second),
    ]
    .concat();
    let stream = [
        sized(&[0x1A, 0x45, 0xDF, 0xA3], &[]),
        element(&[0x18, 0x53, 0x80, 0x67], None, &segment),
    ]
    .concat();

    let src = read(&stream);
    let got: Vec<_> = src
        .frames
        .iter()
        .map(|f| (f.pts_ns, f.rpu.clone()))
        .collect();
    assert_eq!(got, [(0, Some(old.to_vec())), (40_000_000, None)]);

    let mut out = Cursor::new(Vec::new());
    let rpus = [new.to_vec(), new.to_vec()];
    inject(
        stream.as_slice(),
        &mut out,
        &rpus,
        &DoviConfig::profile8(1, 256, 144, 25, 1),
        25,
        1,
        &AtomicBool::new(false),
    )
    .expect("inject");
    let out = out.into_inner();
    let contains = |want: &[u8]| out.windows(want.len()).any(|w| w == want);
    assert!(contains(&block(nals(&[&slice, &el, &new, &eos]))));
    assert!(contains(&block(nals(&[&slice, &new]))));
    // BlockDuration survives (re-encoded with a shortest-form size).
    assert!(contains(&[0x9B, 0x81, 40]));
    assert_eq!(read(&out).frames.len(), 2);
}
