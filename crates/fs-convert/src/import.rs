//! Import a user's upscaling model: read the checkpoint (never executing it),
//! recognise the architecture and scale, and write an ncnn model.
//!
//! Supported: Real-ESRGAN's compact SRVGGNet ("Compact", ×1–×4), SPAN
//! (×1–×4) and ESRGAN's RRDBNet (×1, ×2, ×4), in both key layouts: Real-ESRGAN's
//! (`conv_first`, `body.N.rdbM`) and the original ESRGAN's (`model.0`,
//! `model.1.sub.N.RDBM`), which most community models use.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::convert;
use crate::pth::{self, Tensor};
use crate::safetensors;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// SRVGGNetCompact.
    Compact,
    /// RRDBNet.
    Esrgan,
    /// SPAN.
    Span,
}

impl Arch {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compact => "Compact",
            Self::Esrgan => "ESRGAN",
            Self::Span => "SPAN",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Imported {
    pub arch: Arch,
    /// Output size / input size.
    pub scale: u8,
}

/// Read a `.pth`/`.pt` (PyTorch zip) or `.safetensors` checkpoint.
pub fn load(path: &Path) -> Result<BTreeMap<String, Tensor>> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let tensors = if ext == "safetensors" {
        safetensors::load(path)?
    } else {
        pth::load(path).or_else(|e| safetensors::load(path).map_err(|_| e))?
    };
    // Weights saved from `nn.DataParallel` carry a `module.` prefix.
    Ok(tensors
        .into_iter()
        .map(|(k, v)| {
            (
                k.strip_prefix("module.").map_or(k.clone(), str::to_owned),
                v,
            )
        })
        .collect())
}

/// The original ESRGAN layout → Real-ESRGAN's names. `model.1.sub` holds
/// the RRDBs and then the trunk conv; the convs after it are the
/// upsamplers, then `conv_hr` and `conv_last`.
fn remap_old_esrgan(t: BTreeMap<String, Tensor>) -> Result<BTreeMap<String, Tensor>> {
    let tops: std::collections::BTreeSet<usize> = t
        .keys()
        .filter_map(|k| {
            let rest = k.strip_prefix("model.")?;
            let (n, tail) = rest.split_once('.')?;
            (tail == "weight").then(|| n.parse().ok())?
        })
        .filter(|&n| n >= 2)
        .collect();
    ensure!(tops.len() >= 2, "ESRGAN model without output convolutions");
    let tops: Vec<usize> = tops.into_iter().collect();
    let (ups, tail) = tops.split_at(tops.len() - 2);
    let blocks = (0..)
        .take_while(|i| t.contains_key(&format!("model.1.sub.{i}.RDB1.conv1.0.weight")))
        .count();
    ensure!(blocks > 0, "ESRGAN model without RRDB blocks");

    let mut names: BTreeMap<String, String> = BTreeMap::new();
    let mut map = |from: String, to: String| {
        for p in ["weight", "bias"] {
            names.insert(format!("{from}.{p}"), format!("{to}.{p}"));
        }
    };
    map("model.0".into(), "conv_first".into());
    for i in 0..blocks {
        for r in 1..=3 {
            for c in 1..=5 {
                map(
                    format!("model.1.sub.{i}.RDB{r}.conv{c}.0"),
                    format!("body.{i}.rdb{r}.conv{c}"),
                );
            }
        }
    }
    map(format!("model.1.sub.{blocks}"), "conv_body".into());
    for (k, n) in ups.iter().enumerate() {
        map(format!("model.{n}"), format!("conv_up{}", k + 1));
    }
    map(format!("model.{}", tail[0]), "conv_hr".into());
    map(format!("model.{}", tail[1]), "conv_last".into());

    t.into_iter()
        .map(|(k, v)| match names.get(&k) {
            Some(n) => Ok((n.clone(), v)),
            None => bail!("unexpected weight `{k}` for an ESRGAN model"),
        })
        .collect()
}

/// What `t` is, and its scale.
fn identify(t: &BTreeMap<String, Tensor>) -> Result<Imported> {
    if let Some(first) = t.get("conv_first.weight") {
        let unshuffle = match first.shape.get(1) {
            Some(3) => 1,
            Some(12) => 2,
            Some(48) => 4,
            _ => bail!("unusual ESRGAN input layer {:?}", first.shape),
        };
        let ups = (1..)
            .take_while(|k| t.contains_key(&format!("conv_up{k}.weight")))
            .count();
        let scale = (1usize << ups) / unshuffle;
        ensure!(
            scale * unshuffle == 1 << ups && (1..=4).contains(&scale),
            "×{} ESRGAN models aren't supported (×1, ×2 and ×4 are)",
            (1usize << ups) as f64 / unshuffle as f64
        );
        return Ok(Imported {
            arch: Arch::Esrgan,
            scale: scale as u8,
        });
    }
    if t.contains_key("block_1.c1_r.sk.weight") || t.contains_key("block_1.c1_r.eval_conv.weight") {
        let scale = convert::span_scale(t)
            .context("this SPAN model doesn't make 3-channel colour at ×1–×4")?;
        return Ok(Imported {
            arch: Arch::Span,
            scale: scale as u8,
        });
    }
    let prelu = t.get("body.1.weight").is_some_and(|w| w.shape.len() == 1);
    if t.contains_key("body.0.weight") && prelu {
        let convs = (0..)
            .take_while(|i| t.contains_key(&format!("body.{}.weight", 2 * i)))
            .count();
        let last = &t[&format!("body.{}.weight", 2 * (convs - 1))];
        let scale = (1..=4)
            .find(|s| last.shape.first() == Some(&(3 * s * s)))
            .context("this Compact model doesn't make 3-channel colour at ×1–×4")?;
        return Ok(Imported {
            arch: Arch::Compact,
            scale: scale as u8,
        });
    }
    let has = |p: &str| t.keys().any(|k| k.contains(p));
    let guess = if has("layers.0.residual_group") || has("residual_group.blocks") {
        Some("SwinIR or HAT")
    } else if has("layers.0.blocks") {
        Some("DAT")
    } else if has("residual_layer") {
        Some("OmniSR")
    } else {
        None
    };
    match guess {
        Some(g) => bail!(
            "this looks like a {g} model; FrameScale can import ESRGAN, Compact (SRVGG) and SPAN models"
        ),
        None => bail!(
            "this isn't a model FrameScale recognises; it can import ESRGAN, Compact (SRVGG) and SPAN models"
        ),
    }
}

/// Convert the checkpoint at `src` into `dir/model.param` + `dir/model.bin`.
pub fn import(src: &Path, dir: &Path) -> Result<Imported> {
    let mut t = load(src)?;
    if t.contains_key("model.0.weight") {
        t = remap_old_esrgan(t)?;
    }
    let found = identify(&t)?;
    match found.arch {
        Arch::Compact => convert::srvgg(&t, dir, "model"),
        Arch::Esrgan => convert::rrdb(&t, dir, "model"),
        Arch::Span => convert::span(&t, dir, "model"),
    }
    .context("converting the model")?;
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: &[usize]) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            data: vec![0.01; shape.iter().product()],
        }
    }

    /// A tiny RRDBNet in the original ESRGAN layout: 2 blocks, `ups` upsamplers.
    fn old_esrgan(ups: usize) -> BTreeMap<String, Tensor> {
        let (nf, gc) = (8, 4);
        let mut t = BTreeMap::new();
        let mut conv = |name: String, out: usize, inp: usize| {
            t.insert(format!("{name}.weight"), tensor(&[out, inp, 3, 3]));
            t.insert(format!("{name}.bias"), tensor(&[out]));
        };
        conv("model.0".into(), nf, 3);
        for i in 0..2 {
            for r in 1..=3 {
                for c in 1..=5 {
                    let inp = nf + (c - 1) * gc;
                    let out = if c == 5 { nf } else { gc };
                    conv(format!("model.1.sub.{i}.RDB{r}.conv{c}.0"), out, inp);
                }
            }
        }
        conv("model.1.sub.2".into(), nf, nf);
        // Upsample + conv + LeakyReLU per ×2, then HR conv, LeakyReLU, last conv.
        let mut n = 3;
        for _ in 0..ups {
            conv(format!("model.{n}"), nf, nf);
            n += 3;
        }
        let hr = if ups == 0 { 2 } else { n - 1 };
        conv(format!("model.{hr}"), nf, nf);
        conv(format!("model.{}", hr + 2), 3, nf);
        t
    }

    #[test]
    fn recognises_old_esrgan_models() {
        for (ups, scale) in [(2, 4), (1, 2), (0, 1)] {
            let t = remap_old_esrgan(old_esrgan(ups)).expect("remap");
            assert!(t.contains_key("body.1.rdb3.conv5.weight"));
            assert!(t.contains_key("conv_body.bias") && t.contains_key("conv_last.weight"));
            let found = identify(&t).expect("identify");
            assert_eq!(
                found,
                Imported {
                    arch: Arch::Esrgan,
                    scale
                },
                "{ups} upsamplers"
            );
            let dir =
                std::env::temp_dir().join(format!("fs-convert-test-{ups}-{}", std::process::id()));
            convert::rrdb(&t, &dir, "model").expect("convert");
            let param = std::fs::read_to_string(dir.join("model.param")).expect("param");
            assert_eq!(param.matches("Interp").count(), ups, "{param}");
            let _ = std::fs::remove_dir_all(&dir);
        }
        let mut too_big = remap_old_esrgan(old_esrgan(3)).expect("remap");
        assert!(identify(&too_big).is_err(), "×8");
        too_big.clear();
        assert!(identify(&too_big).is_err());
    }

    #[test]
    fn recognises_compact_models() {
        let mut t = BTreeMap::new();
        t.insert("body.0.weight".into(), tensor(&[16, 3, 3, 3]));
        t.insert("body.0.bias".into(), tensor(&[16]));
        t.insert("body.1.weight".into(), tensor(&[16]));
        t.insert("body.2.weight".into(), tensor(&[12, 16, 3, 3]));
        t.insert("body.2.bias".into(), tensor(&[12]));
        assert_eq!(
            identify(&t).expect("compact"),
            Imported {
                arch: Arch::Compact,
                scale: 2
            }
        );
    }

    #[test]
    fn recognises_span_models() {
        let ch = 4;
        let mut t = BTreeMap::new();
        let mut conv = |name: String, out: usize, inp: usize, k: usize| {
            t.insert(format!("{name}.weight"), tensor(&[out, inp, k, k]));
            t.insert(format!("{name}.bias"), tensor(&[out]));
        };
        let mut xc = |name: &str, out: usize, inp: usize| {
            conv(format!("{name}.sk"), out, inp, 1);
            conv(format!("{name}.conv.0"), 2 * inp, inp, 1);
            conv(format!("{name}.conv.1"), 2 * out, 2 * inp, 3);
            conv(format!("{name}.conv.2"), out, 2 * out, 1);
        };
        xc("conv_1", ch, 3);
        for b in 1..=6 {
            for c in 1..=3 {
                xc(&format!("block_{b}.c{c}_r"), ch, ch);
            }
        }
        xc("conv_2", ch, ch);
        conv("conv_cat".into(), ch, 4 * ch, 1);
        conv("upsampler.0".into(), 12, ch, 3);
        assert_eq!(
            identify(&t).expect("span"),
            Imported {
                arch: Arch::Span,
                scale: 2
            }
        );
        let dir = std::env::temp_dir().join(format!("fs-convert-span-{}", std::process::id()));
        convert::span(&t, &dir, "model").expect("convert");
        let param = std::fs::read_to_string(dir.join("model.param")).expect("param");
        // 1 + 6·3 + 1 three-by-threes, the 1×1 and the upsampler.
        assert_eq!(param.matches("Convolution ").count(), 22, "{param}");
        assert_eq!(param.matches("Swish").count(), 12);
        let _ = std::fs::remove_dir_all(&dir);
        t.insert("upsampler.0.weight".into(), tensor(&[16, ch, 3, 3]));
        assert!(identify(&t).is_err(), "not RGB");
    }

    #[test]
    fn names_architectures_it_cannot_import() {
        let mut t = BTreeMap::new();
        t.insert(
            "layers.0.residual_group.blocks.0.attn.qkv.weight".into(),
            tensor(&[3]),
        );
        let e = identify(&t).expect_err("swinir").to_string();
        assert!(e.contains("SwinIR"), "{e}");
    }
}
