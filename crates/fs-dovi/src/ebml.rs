//! The EBML subset needed for Matroska streams written by FFmpeg.

use std::io::Read;

use crate::{Error, Result};

pub(crate) const EBML: u32 = 0x1A45_DFA3;
pub(crate) const VOID: u32 = 0xEC;
pub(crate) const CRC32: u32 = 0xBF;

/// Upper bound for an element that is held in memory.
const MAX_BUFFERED: u64 = 1 << 29;

pub(crate) fn invalid(what: impl Into<String>) -> Error {
    Error::Matroska(what.into())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    pub id: u32,
    /// `None`: unknown size (a live-written master).
    pub size: Option<u64>,
}

impl Header {
    pub fn known_size(&self) -> Result<u64> {
        self.size
            .ok_or_else(|| invalid(format!("element {:#X} has an unknown size", self.id)))
    }
}

fn byte(r: &mut impl Read) -> Result<Option<u8>> {
    let mut b = [0u8];
    loop {
        match r.read(&mut b) {
            Ok(0) => return Ok(None),
            Ok(_) => return Ok(Some(b[0])),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
}

/// A variable-length integer: (value with the marker, without it, length).
fn vint(r: &mut impl Read, first: u8, max_len: u32) -> Result<(u64, u64, u32)> {
    let len = first.leading_zeros() + 1;
    if len > max_len {
        return Err(invalid("oversized variable-length integer"));
    }
    let mut raw = u64::from(first);
    for _ in 1..len {
        let b = byte(r)?.ok_or_else(|| invalid("truncated element header"))?;
        raw = raw << 8 | u64::from(b);
    }
    Ok((raw, raw & ((1u64 << (7 * len)) - 1), len))
}

/// Reads a size-style vint (marker stripped), returning (value, length).
pub(crate) fn read_vint(r: &mut impl Read) -> Result<(u64, u32)> {
    let first = byte(r)?.ok_or_else(|| invalid("truncated variable-length integer"))?;
    let (_, value, len) = vint(r, first, 8)?;
    Ok((value, len))
}

/// The next element header and its length in bytes; `None` at a clean end.
pub(crate) fn read_header(r: &mut impl Read) -> Result<Option<(Header, u64)>> {
    let Some(first) = byte(r)? else {
        return Ok(None);
    };
    let (id, _, id_len) = vint(r, first, 4)?;
    let first = byte(r)?.ok_or_else(|| invalid("truncated element header"))?;
    let (_, size, size_len) = vint(r, first, 8)?;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let header = Header {
        id: id as u32,
        size: (!unknown).then_some(size),
    };
    Ok(Some((header, u64::from(id_len + size_len))))
}

/// Sequential element reader with one header of push-back.
pub(crate) struct Reader<R> {
    inner: R,
    /// Bytes consumed, including a pushed-back header.
    pub pos: u64,
    peeked: Option<Header>,
}

impl<R: Read> Reader<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            pos: 0,
            peeked: None,
        }
    }

    pub fn next(&mut self) -> Result<Option<Header>> {
        if let Some(h) = self.peeked.take() {
            return Ok(Some(h));
        }
        Ok(read_header(&mut self.inner)?.map(|(h, len)| {
            self.pos += len;
            h
        }))
    }

    pub fn push_back(&mut self, h: Header) {
        self.peeked = Some(h);
    }

    pub fn body(&mut self, h: Header) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.body_into(h, &mut out)?;
        Ok(out)
    }

    /// Like [`Reader::body`], into a buffer that keeps its allocation.
    pub fn body_into(&mut self, h: Header, out: &mut Vec<u8>) -> Result<()> {
        let size = h.known_size()?;
        if size > MAX_BUFFERED {
            return Err(invalid(format!("element {:#X} is too large", h.id)));
        }
        out.clear();
        (&mut self.inner).take(size).read_to_end(out)?;
        if out.len() as u64 != size {
            return Err(invalid("truncated element"));
        }
        self.pos += size;
        Ok(())
    }

    pub fn skip(&mut self, h: Header) -> Result<()> {
        let size = h.known_size()?;
        let n = std::io::copy(&mut (&mut self.inner).take(size), &mut std::io::sink())?;
        if n != size {
            return Err(invalid("truncated element"));
        }
        self.pos += size;
        Ok(())
    }
}

/// Children of a master element held in memory, without Void and CRC-32.
pub(crate) fn children(mut data: &[u8]) -> Result<Vec<(u32, &[u8])>> {
    let mut out = Vec::new();
    while let Some((h, _)) = read_header(&mut data)? {
        let size = h.known_size()?;
        if size > data.len() as u64 {
            return Err(invalid("child element overruns its parent"));
        }
        let (body, rest) = data.split_at(size as usize);
        data = rest;
        if h.id != VOID && h.id != CRC32 {
            out.push((h.id, body));
        }
    }
    Ok(out)
}

/// An unsigned integer element body.
pub(crate) fn uint(data: &[u8]) -> Result<u64> {
    if data.len() > 8 {
        return Err(invalid("integer element is too long"));
    }
    Ok(data.iter().fold(0, |v, &b| v << 8 | u64::from(b)))
}

pub(crate) fn push_id(out: &mut Vec<u8>, id: u32) {
    let skip = id.leading_zeros() as usize / 8;
    out.extend_from_slice(&id.to_be_bytes()[skip..]);
}

/// A size vint in its shortest form.
pub(crate) fn push_size(out: &mut Vec<u8>, size: u64) {
    // All value bits set means "unknown", so the largest value of a length is skipped.
    let len = (1..8u32)
        .find(|&l| size < (1u64 << (7 * l)) - 1)
        .unwrap_or(8);
    let v = size | 1u64 << (7 * len);
    out.extend_from_slice(&v.to_be_bytes()[8 - len as usize..]);
}

pub(crate) fn push_element(out: &mut Vec<u8>, id: u32, body: &[u8]) {
    push_id(out, id);
    push_size(out, body.len() as u64);
    out.extend_from_slice(body);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_round_trip() {
        for v in [0, 1, 126, 127, 128, 16382, 16383, 1 << 20, (1 << 49) - 1] {
            let mut b = Vec::new();
            push_size(&mut b, v);
            let (got, len) = read_vint(&mut b.as_slice()).expect("vint");
            assert_eq!((got, len as usize), (v, b.len()));
        }
        let mut b = Vec::new();
        push_size(&mut b, 127);
        assert_eq!(b, [0x40, 0x7f]);
    }

    #[test]
    fn headers_and_unknown_sizes() {
        for unknown in [
            &[0xff][..],
            &[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
        ] {
            let mut b = Vec::new();
            push_id(&mut b, 0x1F43_B675);
            b.extend_from_slice(unknown);
            let (h, len) = read_header(&mut b.as_slice())
                .expect("header")
                .expect("some");
            assert_eq!((h.id, h.size, len), (0x1F43_B675, None, b.len() as u64));
        }
        assert!(read_header(&mut &[][..]).expect("eof").is_none());
        assert!(read_header(&mut &[0x1F, 0x43][..]).is_err());
        assert!(read_header(&mut &[0x00, 0x81][..]).is_err());
        assert!(children(&[0xA3, 0x85, 1]).is_err());
    }
}
