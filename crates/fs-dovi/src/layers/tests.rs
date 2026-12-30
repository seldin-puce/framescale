use std::io::Cursor;
use std::sync::mpsc;

use dolby_vision::rpu::extension_metadata::blocks::ExtMetadataBlockLevel6;
use dolby_vision::rpu::rpu_data_nlq::RpuDataNlq;

use super::*;
use crate::compose::tests::{fel, identity, nal};
use crate::rawvideo::RawTrack;

const MS: i64 = 1_000_000;

fn go() -> AtomicBool {
    AtomicBool::new(false)
}

/// A length-prefixed NAL of the given type.
fn hevc_nal(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut nal = vec![kind << 1, 1];
    nal.extend_from_slice(payload);
    let mut out = (nal.len() as u32).to_be_bytes().to_vec();
    out.extend(nal);
    out
}

/// One access unit with an optional RPU and EL payload.
fn access_unit(rpu: Option<&[u8]>, el: Option<&[u8]>) -> Vec<u8> {
    let mut out = hevc_nal(1, b"base layer");
    if let Some(el) = el {
        out.extend(hevc_nal(mkv::NAL_DV_EL, el));
        out.extend(hevc_nal(mkv::NAL_DV_EL, b"slice"));
    }
    if let Some(rpu) = rpu {
        out.extend((rpu.len() as u32).to_be_bytes());
        out.extend(rpu);
    }
    out
}

struct Source(Vec<u8>);

impl Source {
    fn new() -> Self {
        let mut private = vec![1; 23];
        private[21] = 3;
        let mut video = Vec::new();
        mkv::push_uint(&mut video, mkv::PIXEL_WIDTH, 3840);
        mkv::push_uint(&mut video, mkv::PIXEL_HEIGHT, 2160);
        let mut entry = Vec::new();
        mkv::push_uint(&mut entry, mkv::TRACK_NUMBER, 1);
        mkv::push_uint(&mut entry, mkv::TRACK_TYPE, 1);
        ebml::push_element(&mut entry, mkv::CODEC_ID, b"V_MPEGH/ISO/HEVC");
        ebml::push_element(&mut entry, 0x63A2, &private);
        mkv::push_uint(&mut entry, mkv::DEFAULT_DURATION, 41_708_333);
        ebml::push_element(&mut entry, mkv::VIDEO, &video);
        Self(mkv::stream_start(1_000_000, &entry))
    }

    fn block(mut self, ticks: i16, keyframe: bool, data: &[u8]) -> Self {
        let (cluster, relative) = if ticks < 0 {
            (0, ticks)
        } else {
            (ticks as u64, 0)
        };
        self.0.extend(mkv::cluster_start(
            cluster,
            relative,
            keyframe,
            data.len() as u64,
        ));
        self.0.extend_from_slice(data);
        self
    }

    fn group(mut self, ticks: u64, reference: bool, data: &[u8]) -> Self {
        let mut block = vec![0x81, 0, 0, 0];
        block.extend_from_slice(data);
        let mut group = Vec::new();
        ebml::push_element(&mut group, mkv::BLOCK, &block);
        if reference {
            mkv::push_uint(&mut group, mkv::REFERENCE_BLOCK, 1);
        }
        let mut cluster = Vec::new();
        mkv::push_uint(&mut cluster, mkv::CLUSTER_TIMESTAMP, ticks);
        ebml::push_element(&mut cluster, mkv::BLOCK_GROUP, &group);
        ebml::push_element(&mut self.0, mkv::CLUSTER, &cluster);
        self
    }
}

/// The blocks of an EL stream: (the source's pts, keyframe, data).
fn el_blocks(stream: &[u8]) -> Vec<(i64, bool, Vec<u8>)> {
    let mut r = Reader::new(stream);
    let (_, _) = mkv::open_segment(&mut r).expect("segment");
    let mut out = Vec::new();
    while let Some(h) = r.next().expect("element") {
        if h.id != mkv::CLUSTER {
            r.skip(h).expect("skip");
            continue;
        }
        let mut ts = 0;
        for (id, body) in mkv::read_cluster(&mut r, h, &go()).expect("cluster") {
            if id == mkv::CLUSTER_TIMESTAMP {
                ts = uint(&body).expect("timestamp");
            } else {
                let b = mkv::parse_block(&body).expect("block");
                let pts = mkv::pts_ns(ts, b.relative, 1_000_000).expect("pts");
                assert!(pts >= 0, "FFmpeg drops a time before zero");
                let key = b.head.last().expect("flags") & 0x80 != 0;
                out.push((pts - EL_SHIFT_NS, key, b.data.to_vec()));
            }
        }
    }
    out
}

fn annex_b(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0, 0, 0, 1];
    out.extend_from_slice(payload);
    out.extend_from_slice(b"\0\0\0\x01slice");
    out
}

#[test]
fn split_unwraps_the_enhancement_layer() {
    let rpu = nal(&fel());
    let source = Source::new()
        .block(-83, true, &access_unit(Some(&rpu), Some(b"a")))
        .block(0, false, &access_unit(None, Some(b"b")))
        .block(42, false, &access_unit(Some(&rpu), None))
        .group(83, false, &access_unit(Some(&rpu), Some(b"c")))
        .group(125, true, &access_unit(Some(&rpu), Some(b"d")));
    let (tx, rx) = mpsc::channel();
    let mut el = Vec::new();
    split_layers(&source.0[..], &mut el, &tx, &go()).expect("split");
    drop(tx);
    let units: Vec<_> = rx.iter().map(|u| (u.pts_ns / MS, u.rpu)).collect();
    let with = Some(rpu.clone());
    assert_eq!(
        units,
        [
            (-83, with.clone()),
            (0, None),
            (42, with.clone()),
            (83, with.clone()),
            (125, with),
        ]
    );
    assert_eq!(
        el_blocks(&el),
        [
            (-83 * MS, true, annex_b(b"a")),
            (0, false, annex_b(b"b")),
            (83 * MS, true, annex_b(b"c")),
            (125 * MS, false, annex_b(b"d")),
        ]
    );
    let mut r = Reader::new(&el[..]);
    mkv::open_segment(&mut r).expect("segment");
    let info = r.next().expect("info").expect("some");
    r.skip(info).expect("skip");
    let tracks = r.next().expect("tracks").expect("some");
    let tracks = r.body(tracks).expect("body");
    let entry = children(&tracks).expect("tracks")[0].1;
    let picture = mkv::picture(entry).expect("picture");
    assert_eq!((picture.width, picture.height), (1920, 1080));
    assert_eq!(picture.default_duration, Some(41_708_333));
    assert!(
        children(entry)
            .expect("entry")
            .iter()
            .all(|c| c.0 != 0x63A2)
    );
}

/// Records each unit count at the time of a write, and fails after `left` writes.
struct Watch<'a> {
    units: &'a mpsc::Receiver<SourceUnit>,
    seen: Vec<usize>,
    received: usize,
    left: usize,
}

impl Write for Watch<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.left = self
            .left
            .checked_sub(1)
            .ok_or(std::io::ErrorKind::BrokenPipe)?;
        self.received += self.units.try_iter().count();
        self.seen.push(self.received);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn three_blocks() -> Source {
    let unit = access_unit(None, Some(b"x"));
    Source::new()
        .block(0, true, &unit)
        .block(42, false, &unit)
        .block(83, false, &unit)
}

#[test]
fn split_sends_units_before_data_and_outlives_the_decoder() {
    let (tx, rx) = mpsc::channel();
    // The header, then head and data of each block.
    let mut watch = Watch {
        units: &rx,
        seen: Vec::new(),
        received: 0,
        left: 5,
    };
    split_layers(&three_blocks().0[..], &mut watch, &tx, &go()).expect("split");
    assert_eq!(watch.seen, [0, 1, 1, 2, 2]);
    assert_eq!(watch.received + rx.try_iter().count(), 3);
}

#[test]
fn split_ends_when_the_receiver_is_gone() {
    let (tx, rx) = mpsc::channel();
    drop(rx);
    let mut el = Vec::new();
    split_layers(&three_blocks().0[..], &mut el, &tx, &go()).expect("split");
    assert!(el_blocks(&el).is_empty());
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        split_layers(&three_blocks().0[..], &mut el, &tx, &cancelled),
        Err(Error::Cancelled)
    ));
}

fn raw_track(w: u32, h: u32) -> RawTrack {
    RawTrack {
        size: PictureSize { w, h },
        scale: 1_000_000,
        default_duration: None,
        colour: None,
    }
}

/// Flat frames: (milliseconds, value of every sample).
fn raw(w: u32, h: u32, frames: &[(i64, u16)]) -> Vec<u8> {
    shifted(0, w, h, frames)
}

/// The same, as the EL's decoder returns them.
fn raw_el(w: u32, h: u32, frames: &[(i64, u16)]) -> Vec<u8> {
    shifted(EL_SHIFT_NS, w, h, frames)
}

fn shifted(by: i64, w: u32, h: u32, frames: &[(i64, u16)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut writer = RawWriter::new(&mut out, &raw_track(w, h)).expect("headers");
    writer.first = Some(-by);
    for &(ms, value) in frames {
        let data = value.to_le_bytes().repeat((w * h * 3 / 2) as usize);
        writer.write_frame(ms * MS, &data).expect("frame");
    }
    out
}

/// The first luma sample of every output frame.
fn first_samples(out: &[u8]) -> Vec<u16> {
    let mut r = RawReader::open(out).expect("output");
    let mut frame = RawFrame::default();
    let mut values = Vec::new();
    while r.next_frame(&mut frame).expect("frame") {
        values.push(u16::from_le_bytes([frame.data()[0], frame.data()[1]]));
    }
    values
}

fn units(list: &[(i64, Option<Vec<u8>>)]) -> mpsc::Receiver<SourceUnit> {
    let (tx, rx) = mpsc::channel();
    for (ms, rpu) in list {
        tx.send(SourceUnit {
            pts_ns: ms * MS,
            rpu: rpu.clone(),
        })
        .expect("send");
    }
    rx
}

const TIMES: [i64; 4] = [0, 42, 83, 125];

/// Four base frames of value 500 and an EL that adds 12 per step above 512.
fn merge(el: &[u8], list: &[(i64, Option<Vec<u8>>)]) -> (Merged, Vec<u16>) {
    let base = raw(8, 4, &TIMES.map(|t| (t, 500)));
    let mut out = Vec::new();
    let merged = merge_layers(&base[..], el, &units(list), &mut out, 2, &go()).expect("merge");
    (merged, first_samples(&out))
}

fn full_el() -> Vec<u8> {
    raw_el(4, 2, &TIMES.map(|t| (t, 513)))
}

fn all_units() -> Vec<(i64, Option<Vec<u8>>)> {
    TIMES.map(|t| (t, Some(nal(&fel())))).to_vec()
}

fn done(frames: u64, incomplete: u64) -> Merged {
    Merged {
        end: MergeEnd::BaseEnded,
        frames,
        incomplete,
    }
}

#[test]
fn merges_every_frame() {
    assert_eq!(merge(&full_el(), &all_units()), (done(4, 0), vec![2012; 4]));
}

#[test]
fn merge_with_a_missing_el_frame() {
    let el = raw_el(4, 2, &[(0, 513), (83, 514), (125, 513)]);
    assert_eq!(
        merge(&el, &all_units()),
        (done(4, 1), vec![2012, 2000, 2028, 2012])
    );
}

#[test]
fn merge_skips_hidden_lead_in_frames() {
    let el = raw_el(4, 2, &[(-83, 600), (-42, 600), (0, 513), (42, 514)]);
    let list = [-83, -42, 0, 42].map(|t| (t, Some(nal(&fel()))));
    let base = raw(8, 4, &[(0, 500), (42, 500)]);
    let mut out = Vec::new();
    let merged = merge_layers(&base[..], &el[..], &units(&list), &mut out, 1, &go());
    assert_eq!(merged.expect("merge"), done(2, 0));
    assert_eq!(first_samples(&out), [2012, 2028]);
}

#[test]
fn merge_without_an_el() {
    assert_eq!(merge(&[], &all_units()), (done(4, 4), vec![2000; 4]));
    // Broken off inside the last frame.
    let el = full_el();
    assert_eq!(
        merge(&el[..el.len() - 10], &all_units()),
        (done(4, 1), vec![2012, 2012, 2012, 2000])
    );
    // A size that fits no layer.
    let el = raw_el(2, 2, &TIMES.map(|t| (t, 513)));
    assert_eq!(merge(&el, &all_units()), (done(4, 4), vec![2000; 4]));
}

#[test]
fn merge_with_missing_and_unsupported_rpus() {
    let fel_rpu = Some(nal(&fel()));
    // The first and third frame use a neighbour's composer.
    let list = [
        (0, None),
        (42, fel_rpu.clone()),
        (83, Some(vec![0x7C, 0x01, 25])),
        (125, fel_rpu),
    ];
    assert_eq!(merge(&full_el(), &list), (done(4, 2), vec![2012; 4]));
    // No unit at all, or none usable: the base picture, widened.
    assert_eq!(merge(&full_el(), &[]), (done(4, 4), vec![2000; 4]));
    let list = TIMES.map(|t| (t, None));
    assert_eq!(merge(&full_el(), &list), (done(4, 4), vec![2000; 4]));
}

#[test]
fn merge_without_residual_needs_no_el() {
    let list = TIMES.map(|t| (t, Some(nal(&identity()))));
    assert_eq!(merge(&[], &list), (done(4, 0), vec![2000; 4]));
}

#[test]
fn merge_matches_rounded_timestamps() {
    let el = raw_el(4, 2, &[(0, 513), (43, 514), (82, 513), (127, 514)]);
    assert_eq!(
        merge(&el, &all_units()),
        (done(4, 0), vec![2012, 2028, 2012, 2028])
    );
}

struct Closing(usize);

impl Write for Closing {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(buf.len())
            .ok_or(std::io::ErrorKind::BrokenPipe)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn merge_ends_when_the_output_closes() {
    let base = raw(8, 4, &TIMES.map(|t| (t, 500)));
    for (room, frames) in [(0, 0), (400, 2)] {
        let merged = merge_layers(
            &base[..],
            &full_el()[..],
            &units(&all_units()),
            Closing(room),
            1,
            &go(),
        )
        .expect("merge");
        assert_eq!(
            (merged.end, merged.frames),
            (MergeEnd::OutputClosed, frames)
        );
    }
    let cut = merge_layers(
        &base[..base.len() - 1],
        &full_el()[..],
        &units(&all_units()),
        std::io::sink(),
        1,
        &go(),
    );
    assert!(matches!(cut, Err(Error::Matroska(_))));
}

/// Stands in for the EL decoder: emits one large frame per block, in display
/// order, holding back up to two blocks as a decoder with B-frames does.
fn decode(input: impl Read, output: impl Write) {
    let mut r = Reader::new(input);
    mkv::open_segment(&mut r).expect("segment");
    let mut writer = None;
    let mut held: BTreeMap<i64, ()> = BTreeMap::new();
    let mut output = Some(output);
    let data = 513u16.to_le_bytes().repeat(256 * 128 * 3 / 2);
    let mut emit = |pts: i64| {
        let writer = writer.get_or_insert_with(|| {
            let out = output.take().expect("output");
            let mut writer = RawWriter::new(out, &raw_track(256, 128)).expect("headers");
            writer.first = Some(0);
            writer
        });
        writer.write_frame(pts, &data).expect("frame");
    };
    while let Some(h) = r.next().expect("element") {
        if h.id != mkv::CLUSTER {
            r.skip(h).expect("skip");
            continue;
        }
        let mut ts = 0;
        for (id, body) in mkv::read_cluster(&mut r, h, &go()).expect("cluster") {
            if id == mkv::CLUSTER_TIMESTAMP {
                ts = uint(&body).expect("timestamp");
            } else {
                held.insert(ts as i64 * MS, ());
            }
        }
        if held.len() > 2 {
            emit(held.pop_first().expect("held").0);
        }
    }
    while let Some((pts, ())) = held.pop_first() {
        emit(pts);
    }
}

#[test]
fn merge_does_not_deadlock_on_real_pipes() {
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let rpu = nal(&fel());
        // Decoding order differs from display order, and every block is larger
        // than a pipe's buffer.
        let order = [0i16, 3, 1, 2, 6, 4, 5, 9, 7, 8];
        let unit = access_unit(Some(&rpu), Some(&vec![7; 200_000]));
        let source = order
            .iter()
            .fold(Source::new(), |s, &i| s.block(i * 42, false, &unit));
        let frames: Vec<_> = (0..10).map(|i| (i * 42, 500)).collect();
        let base = raw(512, 256, &frames);
        let (el_in, el_write) = std::io::pipe().expect("pipe");
        let (el_out, decoded) = std::io::pipe().expect("pipe");
        let (tx, rx) = mpsc::channel();
        let splitter = std::thread::spawn(move || {
            split_layers(Cursor::new(source.0), el_write, &tx, &go()).expect("split");
        });
        let decoder = std::thread::spawn(move || decode(el_in, decoded));
        let merged =
            merge_layers(&base[..], el_out, &rx, std::io::sink(), 2, &go()).expect("merge");
        splitter.join().expect("splitter");
        decoder.join().expect("decoder");
        done_tx.send(merged).expect("result");
    });
    let merged = done_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("merge finished");
    assert_eq!(merged, done(10, 0));
}

fn info_of(rpu: &[u8], el: bool) -> LayerInfo {
    let unit = access_unit(Some(rpu), el.then_some(b"x"));
    let source = Source::new().block(0, true, &unit).block(42, false, &unit);
    read_layer_info(&source.0[..]).expect("info")
}

fn with_l6(level6: Option<ExtMetadataBlockLevel6>) -> dolby_vision::rpu::dovi_rpu::DoviRpu {
    let mut rpu = fel();
    let dm = rpu.vdr_dm_data.as_mut().expect("dm");
    dm.remove_metadata_level(6);
    if let Some(b) = level6 {
        dm.add_metadata_block(ExtMetadataBlock::Level6(b))
            .expect("L6");
    }
    dm.source_min_pq = 0;
    dm.source_max_pq = 4095;
    rpu
}

#[test]
fn layer_info_from_l6() {
    let l6 = ExtMetadataBlockLevel6 {
        max_display_mastering_luminance: 4000,
        min_display_mastering_luminance: 50,
        max_content_light_level: 1200,
        max_frame_average_light_level: 300,
    };
    let info = info_of(&nal(&with_l6(Some(l6.clone()))), true);
    assert!(info.mergeable);
    assert_eq!(
        info.master,
        Some(MasterLight {
            max_luminance: 40_000_000,
            min_luminance: 50,
            light: Some(LightLevel {
                max_cll: 1200,
                max_fall: 300
            }),
        })
    );
    // Without a maximum the source range counts; PQ 1 is 10 000 cd/m2.
    let empty = ExtMetadataBlockLevel6 {
        max_display_mastering_luminance: 0,
        max_content_light_level: 0,
        ..l6
    };
    let want = Some(MasterLight {
        max_luminance: 100_000_000,
        min_luminance: 0,
        light: None,
    });
    assert_eq!(info_of(&nal(&with_l6(Some(empty))), true).master, want);
    assert_eq!(info_of(&nal(&with_l6(None)), true).master, want);
}

#[test]
fn layer_info_of_an_empty_start() {
    let mut mel = with_l6(None);
    mel.rpu_data_mapping.as_mut().expect("mapping").nlq = Some(RpuDataNlq::mel_default());
    let info = info_of(&nal(&mel), true);
    assert!(info.mergeable && info.master.is_some());
}

#[test]
fn layer_info_of_what_cannot_be_merged() {
    assert!(!info_of(&nal(&fel()), false).mergeable);
    let info = info_of(&[0x7C, 0x01, 25], true);
    assert_eq!((info.mergeable, info.master), (false, None));
    assert!(read_layer_info(&Source::new().0[..]).is_err());
}
