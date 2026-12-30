use super::*;

fn track() -> RawTrack {
    RawTrack {
        size: PictureSize { w: 4, h: 2 },
        scale: 1_000_000,
        default_duration: Some(41_708_333),
        colour: Some(vec![0x55, 0xB1, 0x81, 0x09]),
    }
}

fn frames() -> Vec<(i64, Vec<u8>)> {
    (0..3u8)
        .map(|i| (1_000_000_000 + i64::from(i) * 42_000_000, vec![i; 24]))
        .collect()
}

fn written() -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = RawWriter::new(&mut out, &track()).expect("headers");
    for (pts, data) in frames() {
        w.write_frame(pts, &data).expect("frame");
    }
    out
}

fn read_all(data: &[u8]) -> Result<Vec<(i64, Vec<u8>)>> {
    let mut r = RawReader::open(data)?;
    let mut frame = RawFrame::default();
    let mut out = Vec::new();
    while r.next_frame(&mut frame)? {
        out.push((frame.pts_ns, frame.data().to_vec()));
    }
    Ok(out)
}

#[test]
fn round_trip() {
    let data = written();
    let r = RawReader::open(&data[..]).expect("open");
    let t = track();
    assert_eq!((r.track.size, r.track.scale), (t.size, t.scale));
    assert_eq!(r.track.default_duration, t.default_duration);
    assert_eq!(r.track.colour, t.colour);
    // Timestamps start at zero.
    let want: Vec<_> = frames()
        .into_iter()
        .map(|(pts, d)| (pts - 1_000_000_000, d))
        .collect();
    assert_eq!(read_all(&data).expect("read"), want);
    assert!(data.windows(4).any(|w| w == YUV420P12LE));
}

#[test]
fn earlier_frames_are_not_negative() {
    let mut out = Vec::new();
    let mut w = RawWriter::new(&mut out, &track()).expect("headers");
    w.write_frame(5_000_000, &[0; 24]).expect("first");
    w.write_frame(0, &[0; 24]).expect("earlier");
    let pts: Vec<i64> = read_all(&out).expect("read").iter().map(|f| f.0).collect();
    assert_eq!(pts, [0, 0]);
}

/// A stream with the frames in BlockGroups, in one Cluster of known size.
fn grouped(payload: usize) -> Vec<u8> {
    let mut out = Vec::new();
    RawWriter::new(&mut out, &track()).expect("headers");
    let mut cluster = Vec::new();
    mkv::push_uint(&mut cluster, mkv::CLUSTER_TIMESTAMP, 7);
    for i in 0..2u8 {
        let mut block = vec![0x81, 0, i, 0];
        block.resize(4 + payload, i);
        let mut group = Vec::new();
        ebml::push_element(&mut group, mkv::BLOCK, &block);
        mkv::push_uint(&mut group, mkv::REFERENCE_BLOCK, 1);
        ebml::push_element(&mut cluster, mkv::BLOCK_GROUP, &group);
    }
    ebml::push_element(&mut out, mkv::CLUSTER, &cluster);
    out
}

#[test]
fn block_groups() {
    let got = read_all(&grouped(24)).expect("read");
    assert_eq!(got, [(7_000_000, vec![0; 24]), (8_000_000, vec![1; 24])]);
}

#[test]
fn wrong_frame_size() {
    assert!(matches!(read_all(&grouped(23)), Err(Error::Matroska(_))));
    assert!(matches!(read_all(&grouped(25)), Err(Error::Matroska(_))));
}

#[test]
fn truncated_input() {
    let data = written();
    let mut head = Vec::new();
    RawWriter::new(&mut head, &track()).expect("headers");
    let cluster = (data.len() - head.len()) / 3;
    for len in 0..data.len() {
        let got = read_all(&data[..len]);
        let at_boundary = len >= head.len() && (len - head.len()) % cluster == 0;
        // A cut right after the headers' elements is also clean.
        if at_boundary {
            assert_eq!(got.expect("clean").len(), (len - head.len()) / cluster);
        } else if len > head.len() {
            assert!(got.is_err(), "length {len}");
        }
    }
    let grouped = grouped(24);
    assert!(read_all(&grouped[..grouped.len() - 1]).is_err());
}
