//! Read `.safetensors` checkpoints: an 8-byte header length, a JSON header
//! naming each tensor's dtype, shape and byte range, then the raw data.
//! Nothing in the file is executed. Tensors come out as f32.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::pth::{Tensor, f16_to_f32};

/// Headers are small; a huge one means a damaged or hostile file.
const MAX_HEADER: usize = 64 << 20;

pub fn load(path: &Path) -> Result<BTreeMap<String, Tensor>> {
    let bytes = std::fs::read(path).with_context(|| format!("open {}", path.display()))?;
    parse(&bytes).with_context(|| format!("{} isn't a safetensors file", path.display()))
}

pub fn parse(bytes: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    let len = bytes
        .first_chunk::<8>()
        .map(|b| u64::from_le_bytes(*b))
        .context("too short")?;
    let len = usize::try_from(len).context("header length")?;
    ensure!(
        len <= MAX_HEADER && 8 + len <= bytes.len(),
        "bad header length"
    );
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + len]).context("header isn't JSON")?;
    let data = &bytes[8 + len..];

    let mut out = BTreeMap::new();
    for (name, v) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().context("tensor without dtype")?;
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .context("tensor without shape")?
            .iter()
            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
            .collect::<Option<_>>()
            .context("bad shape")?;
        let range: Vec<usize> = v["data_offsets"]
            .as_array()
            .context("tensor without data_offsets")?
            .iter()
            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
            .collect::<Option<_>>()
            .context("bad data_offsets")?;
        let [begin, end] = range[..] else {
            bail!("{name}: data_offsets needs two values");
        };
        let raw = data
            .get(begin..end)
            .with_context(|| format!("{name}: data out of range"))?;
        let numel: usize = shape.iter().product();
        let values: Vec<f32> = match dtype {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect(),
            // Integer buffers (BatchNorm counters and the like) aren't weights.
            _ => continue,
        };
        ensure!(
            values.len() == numel,
            "{name}: {} values for shape {shape:?}",
            values.len()
        );
        out.insert(
            name,
            Tensor {
                shape,
                data: values,
            },
        );
    }
    ensure!(!out.is_empty(), "no tensors found");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_f32_and_f16() {
        let header = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F16","shape":[1],"data_offsets":[8,10]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&1.5f32.to_le_bytes());
        file.extend_from_slice(&(-2.0f32).to_le_bytes());
        file.extend_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
        let t = parse(&file).expect("parse");
        assert_eq!(t["a"].data, vec![1.5, -2.0]);
        assert_eq!(t["b"].data, vec![1.0]);
        assert!(parse(&file[..20]).is_err());
    }
}
