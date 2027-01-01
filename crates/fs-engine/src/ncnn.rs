//! ncnn backend: Vulkan inference on every platform (MoltenVK on macOS), or
//! ncnn's CPU path when no usable GPU exists.
//!
//! Supported stages: Denoise (Real-CUGAN), Upscale (Real-ESRGAN family), Face
//! Fix (YuNet detection + CodeFormer restoration) and Interpolate (RIFE
//! v4.6). Anything else is rejected up front, never silently skipped.
#![allow(unsafe_code)] // cxx bridge

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cxx::UniquePtr;
use fs_types::pipeline::StageConfig;
use fs_types::worker::EnginePlan;

use crate::engine::{BackendKind, EngineStats, SideInputs, ThreadedEngine};
use crate::face;
use crate::planar::{self, Planar, Rect};
use crate::{EngineError, Frame, InferenceBackend};

#[cxx::bridge(namespace = "fsncnn")]
mod ffi {
    #[derive(Debug, Clone)]
    struct GpuEntry {
        index: i32,
        name: String,
        vendor_id: u32,
        device_id: u32,
        /// 0 discrete, 1 integrated, 2 virtual, 3 cpu (ncnn convention)
        kind: i32,
    }

    unsafe extern "C++" {
        include!("fs-engine/cpp/bridge.h");

        type Model;

        fn init_gpu(driver_path: &str) -> i32;
        fn destroy_gpu();
        fn gpu_list() -> Vec<GpuEntry>;
        fn model_new(gpu: i32, fp16: bool, threads: i32) -> Result<UniquePtr<Model>>;
        fn load(self: Pin<&mut Model>, param: &str, bin: &str) -> Result<()>;
        fn load_text(self: Pin<&mut Model>, param_text: &str, bin: &str) -> Result<()>;
        fn load_weights(self: Pin<&mut Model>, param: &str, bin: &[u8]) -> Result<()>;
        fn load_text_weights(self: Pin<&mut Model>, param_text: &str, bin: &[u8]) -> Result<()>;
        fn run_outputs(
            self: &Model,
            input: &[f32],
            w: i32,
            h: i32,
            shapes: &mut Vec<i32>,
        ) -> Result<Vec<f32>>;
        fn run_codeformer(
            self: &Model,
            generator: &Model,
            input: &[f32],
            output: &mut [f32],
        ) -> Result<()>;
        fn run_sr(
            self: &Model,
            input: &[f32],
            w: i32,
            h: i32,
            output: &mut [f32],
            out_w: i32,
            out_h: i32,
        ) -> Result<()>;
        fn run_rife(
            self: &Model,
            a: &[f32],
            b: &[f32],
            w: i32,
            h: i32,
            t: f32,
            output: &mut [f32],
        ) -> Result<()>;
        fn cugan_stats(
            self: &Model,
            input: &[f32],
            w: i32,
            h: i32,
            lens: &mut Vec<i32>,
        ) -> Result<Vec<f32>>;
        #[allow(clippy::too_many_arguments)]
        fn run_cugan(
            self: &Model,
            input: &[f32],
            w: i32,
            h: i32,
            gaps: &[f32],
            lens: &[i32],
            output: &mut [f32],
            out_w: i32,
            out_h: i32,
        ) -> Result<()>;
    }
}

pub use ffi::GpuEntry;

// SAFETY: after loading, a model is only used through `run_*`, which are
// `const` and create a fresh ncnn::Extractor per call. Concurrent extractors on
// one ncnn::Net are supported by ncnn. Loading takes `Pin<&mut>` (exclusive).
unsafe impl Send for ffi::Model {}
unsafe impl Sync for ffi::Model {}

/// Create ncnn's Vulkan instance (once per process). Returns the GPU count, or
/// a negative value when Vulkan is unavailable (the CPU path still works).
pub fn init(driver_path: Option<&Path>) -> i32 {
    ffi::init_gpu(
        &driver_path
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
    )
}

pub fn gpus() -> Vec<GpuEntry> {
    ffi::gpu_list()
}

/// Destroy the Vulkan instance. Call after every backend is dropped.
pub fn shutdown() {
    ffi::destroy_gpu();
}

/// Which device to run on.
#[derive(Debug, Clone)]
pub struct DeviceSel {
    /// ncnn GPU index, or -1 for ncnn's CPU path.
    pub index: i32,
    pub name: String,
    pub vram_bytes: Option<u64>,
}

/// Context pixels around each SR tile (Real-ESRGAN's own default).
const SR_PAD: usize = 10;
/// A RIFE flow network and the frame alignment it needs.
struct Rife {
    model: UniquePtr<ffi::Model>,
    align: usize,
}

/// RIFE model directory (`models/rife/<id>`) and alignment: frames are padded
/// to a multiple of the network's coarsest flow scale (32, or 64 for 4.25+).
fn resolve_rife(models: &Path, id: &str) -> Result<(PathBuf, usize), EngineError> {
    let align = match id {
        "rife-v4.6" | "rife-v4.22-lite" => 32,
        "rife-v4.25" | "rife-v4.26" => 64,
        _ => {
            return Err(EngineError::ModelNotFound(format!(
                "unknown interpolation model '{id}'"
            )));
        }
    };
    Ok((models.join("rife").join(id), align))
}

/// An upscale network, with the threads that keep its tiles in flight.
struct Sr {
    engine: ThreadedEngine<'static>,
    target: usize,
    /// Tile sides must be multiples of this (RRDBNet ×2 pixel-unshuffles by 2).
    align: usize,
}

/// The tile edge a padded tile came from, for error messages.
fn tile_of(t: &Planar, pad: usize) -> u32 {
    t.w.max(t.h).saturating_sub(2 * pad) as u32
}

impl Sr {
    /// `slots` tiles in flight: 2 on a GPU (one uploads and downloads while
    /// the other computes), one per CPU worker otherwise. `strength` below 1
    /// mixes the result with a plain Lanczos resize (AI strength).
    fn new(
        model: UniquePtr<ffi::Model>,
        native: usize,
        target: usize,
        align: usize,
        slots: usize,
        strength: f32,
    ) -> Result<Self, EngineError> {
        let model = Arc::new(model);
        let run = move |t: &Planar, _: Option<&SideInputs>| -> Result<Planar, EngineError> {
            if strength <= 0.0 {
                return Ok(planar::lanczos(t, target));
            }
            // Odd frame sizes: repeat the last row/column, crop it after.
            let (w, h) = (t.w.next_multiple_of(align), t.h.next_multiple_of(align));
            let padded;
            let src = if (w, h) == (t.w, t.h) {
                t
            } else {
                padded = t.region(0, 0, w, h);
                &padded
            };
            let mut o = Planar::zeros(w * native, h * native);
            model
                .run_sr(
                    &src.data,
                    w as i32,
                    h as i32,
                    &mut o.data,
                    o.w as i32,
                    o.h as i32,
                )
                .map_err(|e| map_err(&e, tile_of(t, SR_PAD)))?;
            let o = if (w, h) == (t.w, t.h) {
                o
            } else {
                o.region(0, 0, t.w * native, t.h * native)
            };
            // A native ×4 model asked for ×3 (×2 pools on the GPU):
            // area-downscale each tile here, on the tile's thread, while the
            // GPU runs the next tile. Whole input pixels map to whole output
            // pixels at both scales, so this equals downscaling the stitched
            // frame (which kept the GPU idle for a third of every frame).
            let mut o = if native == target {
                o
            } else {
                planar::area_resample(&o, t.w * target, t.h * target)
            };
            planar::mix_with_lanczos(t, &mut o, target, strength);
            Ok(o)
        };
        Ok(Self {
            engine: ThreadedEngine::spawn("upscale", slots, Arc::new(run))?,
            target,
            align,
        })
    }
}

/// Context Real-CUGAN ×2 consumes on each side (valid convolutions:
/// input w + 36 → output 2w), from the reference implementation.
const CUGAN_PAD: usize = 18;
/// The SE statistics pass runs on the whole frame, downscaled to about this
/// many pixels ("very rough" sync, realcugan-ncnn-vulkan's default). Measured
/// on a 1920×1028 photo against exact full-resolution statistics: mean Δ 2.8
/// levels at 512², 3.1 at 256². The CPU path uses 256²: the pass is serial
/// there and dominated the frame time.
const CUGAN_STATS_AREA_GPU: f64 = 512.0 * 512.0;
const CUGAN_STATS_AREA_CPU: f64 = 256.0 * 256.0;

/// Denoise stage: Real-CUGAN ×2 at the chosen denoise level, then an exact
/// area downscale back to the input size. (The ncnn Pro models take and give
/// plain 0–1 RGB like SE; measured, no extra normalization.)
struct Cugan {
    /// Also used directly, for the whole-frame statistics pass.
    model: Arc<UniquePtr<ffi::Model>>,
    engine: ThreadedEngine<'static>,
    stats_area: f64,
}

impl Cugan {
    fn new(
        model: UniquePtr<ffi::Model>,
        stats_area: f64,
        slots: usize,
    ) -> Result<Self, EngineError> {
        let model = Arc::new(model);
        let m = model.clone();
        // The frame's statistics come with every tile as side inputs.
        let run = move |t: &Planar, side: Option<&SideInputs>| -> Result<Planar, EngineError> {
            let side = side.ok_or_else(|| {
                EngineError::Internal("Real-CUGAN tile without frame statistics".into())
            })?;
            let lens: Vec<i32> = side.iter().map(|(_, v)| v.len() as i32).collect();
            let gaps: Vec<f32> = side.iter().flat_map(|(_, v)| v.iter().copied()).collect();
            cugan_tile(&m, t, &gaps, &lens, tile_of(t, CUGAN_PAD))
        };
        Ok(Self {
            model,
            engine: ThreadedEngine::spawn("denoise", slots, Arc::new(run))?,
            stats_area,
        })
    }

    /// SE statistics of the whole frame (from a downscaled copy).
    fn stats(&self, img: &Planar) -> Result<(Vec<f32>, Vec<i32>), EngineError> {
        let f = ((img.w * img.h) as f64 / self.stats_area).sqrt().max(1.0);
        let even = |v: f64| ((v / 2.0).round() as usize).max(1) * 2;
        let (sw, sh) = (
            even(img.w as f64 / f).min(img.w + img.w % 2),
            even(img.h as f64 / f).min(img.h + img.h % 2),
        );
        let small = if sw < img.w && sh < img.h {
            planar::area_resample(img, sw, sh)
        } else {
            img.region(0, 0, sw, sh)
        };
        let p = CUGAN_PAD as isize;
        let input = small.region(-p, -p, small.w + 2 * CUGAN_PAD, small.h + 2 * CUGAN_PAD);
        let mut lens = Vec::new();
        let gaps = self
            .model
            .cugan_stats(&input.data, input.w as i32, input.h as i32, &mut lens)
            .map_err(|e| map_err(&e, 0))?;
        Ok((gaps, lens))
    }

    fn denoise(
        &mut self,
        img: &Planar,
        tile: u32,
        scratch: &mut Planar,
    ) -> Result<Planar, EngineError> {
        let (gaps, lens) = self.stats(img)?;
        let mut side = Vec::with_capacity(lens.len());
        let mut off = 0usize;
        for (i, &n) in lens.iter().enumerate() {
            let n = usize::try_from(n).unwrap_or(0);
            let v = gaps.get(off..off + n).ok_or_else(|| {
                EngineError::Internal("Real-CUGAN statistics don't add up".into())
            })?;
            side.push((format!("gap{i}"), v.to_vec()));
            off += n;
        }
        let t = (tile as usize).max(16);
        let side: SideInputs = Arc::new(side);
        planar::run_tiled(
            &mut self.engine,
            img,
            (t, t),
            CUGAN_PAD,
            2,
            scratch,
            None,
            Some(&side),
        )?;
        Ok(planar::area_resample(scratch, img.w, img.h))
    }
}

/// One padded Real-CUGAN tile (`(w + 36) × (h + 36)`) → `2·(w + 36) × 2·(h + 36)`
/// as the tiler expects; only the interior (the network output) is used.
fn cugan_tile(
    model: &ffi::Model,
    t: &Planar,
    gaps: &[f32],
    lens: &[i32],
    tile: u32,
) -> Result<Planar, EngineError> {
    let (w, h) = (t.w - 2 * CUGAN_PAD, t.h - 2 * CUGAN_PAD);
    // The network needs even sizes: extend by one replicated column/row.
    let (ew, eh) = (w + w % 2, h + h % 2);
    let owned;
    let input = if (ew, eh) == (w, h) {
        t
    } else {
        owned = t.region(0, 0, ew + 2 * CUGAN_PAD, eh + 2 * CUGAN_PAD);
        &owned
    };
    let mut net = Planar::zeros(ew * 2, eh * 2);
    model
        .run_cugan(
            &input.data,
            input.w as i32,
            input.h as i32,
            gaps,
            lens,
            &mut net.data,
            net.w as i32,
            net.h as i32,
        )
        .map_err(|e| map_err(&e, tile))?;
    let mut out = Planar::zeros(t.w * 2, t.h * 2);
    let r = Rect {
        x: 0,
        y: 0,
        w: w * 2,
        h: h * 2,
    };
    out.blit(&net, r, CUGAN_PAD * 2, CUGAN_PAD * 2);
    Ok(out)
}

/// Context pixels around each NAFNet tile: its U-Net sees far.
const NAF_PAD: usize = 32;
/// NAFNet's sides must be multiples of 2^levels.
const NAF_ALIGN: usize = 16;

/// NAFNet (megvii; SIDD: real camera noise), a 1× restoration network. The
/// strength mixes its output with the input. Its channel attention averages
/// over each tile, which is close to the 256 px crops it was trained on.
struct Naf {
    engine: ThreadedEngine<'static>,
}

impl Naf {
    fn new(model: UniquePtr<ffi::Model>, strength: f32, slots: usize) -> Result<Self, EngineError> {
        let model = Arc::new(model);
        let run = move |t: &Planar, _: Option<&SideInputs>| -> Result<Planar, EngineError> {
            let p = planar::pad_to_multiple(t, NAF_ALIGN);
            let mut o = Planar::zeros(p.w, p.h);
            model
                .run_sr(
                    &p.data,
                    p.w as i32,
                    p.h as i32,
                    &mut o.data,
                    p.w as i32,
                    p.h as i32,
                )
                .map_err(|e| map_err(&e, tile_of(t, NAF_PAD)))?;
            let mut o = if (p.w, p.h) == (t.w, t.h) {
                o
            } else {
                o.region(0, 0, t.w, t.h)
            };
            if strength < 1.0 {
                for (v, s) in o.data.iter_mut().zip(&t.data) {
                    *v = s + strength * (*v - s);
                }
            }
            Ok(o)
        };
        Ok(Self {
            engine: ThreadedEngine::spawn("denoise", slots, Arc::new(run))?,
        })
    }

    fn denoise(
        &mut self,
        img: &Planar,
        tile: u32,
        scratch: &mut Planar,
        memory: Option<&mut planar::TileMemory>,
    ) -> Result<Planar, EngineError> {
        // Twice the SR tile (it still halves with the controller on OOM),
        // split evenly: each tile's channel attention then sees a similar
        // area. A NAFNet tile depends only on its padded input (its attention
        // averages within the tile), so unchanged tiles can keep their output.
        let grid = planar::even_grid(img, tile as usize * 2);
        planar::run_tiled(
            &mut self.engine,
            img,
            grid,
            NAF_PAD,
            1,
            scratch,
            memory,
            None,
        )?;
        Ok(scratch.clone())
    }
}

/// The Denoise stage's network.
enum Denoiser {
    Cugan(Cugan),
    Naf(Naf),
}

impl Denoiser {
    /// `memory`: reuse unchanged tiles (NAFNet; Real-CUGAN's tiles depend on
    /// whole-frame statistics, so it always runs).
    fn denoise(
        &mut self,
        img: &Planar,
        tile: u32,
        scratch: &mut Planar,
        memory: Option<&mut planar::TileMemory>,
    ) -> Result<Planar, EngineError> {
        match self {
            Self::Cugan(c) => c.denoise(img, tile, scratch),
            Self::Naf(n) => n.denoise(img, tile, scratch, memory),
        }
    }
}

/// NAFNet strength per Denoise level (Gentle, Low, Medium, Strong).
const NAF_STRENGTH: [f32; 4] = [0.4, 0.6, 0.8, 1.0];

/// Faces narrower than this (output pixels) are left alone: restoring them
/// would mostly invent detail.
const MIN_FACE: f32 = 24.0;
/// Bound the per-frame cost on crowd shots.
const MAX_FACES: usize = 12;
/// How far the nose may sit from the middle of the eyes (0.5) before a face
/// counts as turned away. Measured: faces looking at the camera 0.43–0.62;
/// a strong three-quarter view 1.09, a profile −0.33.
const MAX_TURN: f32 = 0.4;
/// YuNet confidence needed to restore a face.
const FACE_SCORE: f32 = 0.7;

/// Face Fix: YuNet finds faces and landmarks; each face is aligned to the
/// FFHQ template, restored by CodeFormer and feathered back in. Both models
/// are bundled (`models/yunet`, `models/codeformer`).
struct FaceFix {
    detector: UniquePtr<ffi::Model>,
    encoder: UniquePtr<ffi::Model>,
    generator: UniquePtr<ffi::Model>,
}

impl FaceFix {
    /// YuNet is bundled; CodeFormer is downloaded on demand into `downloads`
    /// (its license isn't OSI-approved), with `models` as a fallback.
    fn load(
        models: &Path,
        downloads: Option<&Path>,
        fidelity: f32,
        device: &DeviceSel,
        threads: i32,
    ) -> Result<Self, EngineError> {
        let yunet = models.join("yunet");
        let dir = downloads
            .map(|d| d.join("codeformer"))
            .filter(|d| d.join("generator.bin").exists())
            .unwrap_or_else(|| models.join("codeformer"));
        if !dir.join("generator.bin").exists() {
            return Err(EngineError::ModelNotFound(
                "CodeFormer isn't downloaded yet: turn Face Fix on in FrameScale to download it"
                    .into(),
            ));
        }
        let detector = load(
            device,
            threads,
            &yunet.join("yunet_2023mar.ncnn.param"),
            &yunet.join("yunet_2023mar.ncnn.bin"),
        )?;
        let encoder = load(
            device,
            threads,
            &dir.join("encoder.param"),
            &dir.join("encoder.bin"),
        )?;
        let gen_param = dir.join("generator.param");
        let gen_bin = dir.join("generator.bin");
        if !gen_bin.exists() {
            return Err(EngineError::ModelNotFound(gen_bin.display().to_string()));
        }
        let text = std::fs::read_to_string(&gen_param)
            .map_err(|e| EngineError::ModelNotFound(format!("{}: {e}", gen_param.display())))?;
        let (text, fused) = face::with_fidelity(&text, fidelity.clamp(0.0, 1.0));
        if fused == 0 {
            tracing::warn!("CodeFormer generator has no fuse blocks; fidelity setting ignored");
        }
        let mut generator =
            ffi::model_new(device.index, device.index >= 0, threads).map_err(|e| map_err(&e, 0))?;
        generator
            .pin_mut()
            .load_text(&text, &gen_bin.to_string_lossy())
            .map_err(|e| EngineError::ModelNotFound(e.what().to_owned()))?;
        Ok(Self {
            detector,
            encoder,
            generator,
        })
    }

    /// Detect and restore faces in place. Returns how many were restored.
    fn fix(&self, img: &mut Planar) -> Result<usize, EngineError> {
        let (input, scale) = face::letterbox_bgr(img);
        let mut shapes = Vec::new();
        let data = self
            .detector
            .run_outputs(&input.data, input.w as i32, input.h as i32, &mut shapes)
            .map_err(|e| map_err(&e, 0))?;
        let mut heads = Vec::new();
        let mut off = 0;
        for &[w, h, c] in shapes.as_chunks::<3>().0 {
            let (w, h, c) = (w as usize, h as usize, c as usize);
            let n = w * h * c;
            heads.push(face::Head {
                data: &data[off..off + n],
                w,
                h,
                c,
            });
            off += n;
        }
        let faces = face::decode_yunet(&heads, FACE_SCORE);
        let mut restored = 0;
        for f in faces
            .iter()
            .map(|f| f.scaled(scale))
            .filter(|f| f.bbox[2] >= MIN_FACE)
            // CodeFormer is trained on faces looking at the camera; it
            // distorts profiles and strongly turned heads, so leave them.
            .filter(|f| (f.nose_position() - 0.5).abs() <= MAX_TURN)
            .take(MAX_FACES)
        {
            let Some(to_face) = face::similarity(&f.kps, &face::TEMPLATE) else {
                continue;
            };
            let Some(to_img) = to_face.invert() else {
                continue;
            };
            let crop = face::warp(img, &to_img, face::FACE, face::FACE);
            let input: Vec<f32> = crop.data.iter().map(|v| v * 2.0 - 1.0).collect();
            let mut out = Planar::zeros(face::FACE, face::FACE);
            self.encoder
                .run_codeformer(&self.generator, &input, &mut out.data)
                .map_err(|e| map_err(&e, 0))?;
            for v in &mut out.data {
                *v = (v.clamp(-1.0, 1.0) + 1.0) * 0.5;
            }
            face::paste(img, &out, &to_face);
            restored += 1;
        }
        Ok(restored)
    }
}

pub struct NcnnBackend {
    denoise: Option<Denoiser>,
    face: Option<FaceFix>,
    /// Faces restored in the last processed frame.
    faces: usize,
    /// Tiles in flight on the CPU path: 1 when ncnn threads each layer itself
    /// (OpenMP), one per core when it can't (Windows/MSVC builds).
    cpu_workers: usize,
    /// Reused Real-CUGAN ×2 buffer.
    dn_scratch: Planar,
    sr: Option<Sr>,
    /// Reused SR output buffer (resized on demand).
    scratch: Planar,
    gpu: bool,
    rife: Option<Rife>,
    device_name: String,
    max_tile: u32,
    /// Device and model architectures, the key for a tuned tile size.
    profile: String,
    /// Upscale tiles carried over from the previous frame when unchanged.
    reuse: bool,
    sr_memory: planar::TileMemory,
    dn_memory: planar::TileMemory,
    /// Tile size of the last frame (for the progress reports).
    last_tile: Option<u32>,
}

/// `FS_TILE_REUSE=0` turns tile reuse off (comparisons, benchmarks).
fn reuse_disabled() -> bool {
    std::env::var("FS_TILE_REUSE").is_ok_and(|v| v == "0")
}

impl std::fmt::Debug for NcnnBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NcnnBackend")
            .field("device", &self.device_name)
            .finish_non_exhaustive()
    }
}

fn map_err(e: &cxx::Exception, tile: u32) -> EngineError {
    let m = e.what();
    if m.contains("(ncnn -100)") {
        EngineError::OutOfDeviceMemory { tile }
    } else if m.to_ascii_lowercase().contains("device lost") {
        EngineError::DeviceLost(m.to_owned())
    } else {
        EngineError::Internal(m.to_owned())
    }
}

/// `(param, bin)` for a Real-CUGAN denoise model at a strength 0–3:
/// 0 conservative (restore, keep grain), 1–3 denoise1x…3x. Pro only ships
/// conservative and denoise3x, so 1 → conservative and 2 → denoise3x.
fn resolve_cugan(models: &Path, id: &str, strength: u8) -> Result<(PathBuf, PathBuf), EngineError> {
    let pro = match id {
        "realcugan-se" => false,
        "realcugan-pro" => true,
        other => {
            return Err(EngineError::ModelNotFound(format!(
                "unknown denoise model '{other}'"
            )));
        }
    };
    let variant = match (pro, strength) {
        (false, 0) | (true, 0 | 1) => "up2x-conservative",
        (false, 1) => "up2x-denoise1x",
        (false, 2) => "up2x-denoise2x",
        _ => "up2x-denoise3x",
    };
    let dir = models
        .join("realcugan")
        .join(if pro { "models-pro" } else { "models-se" });
    Ok((
        dir.join(format!("{variant}.param")),
        dir.join(format!("{variant}.bin")),
    ))
}

/// `(param, bin, native_scale)` for an upscale model id at a requested scale.
/// Real-ESRGAN x4+ at ×2 runs its ×2 sibling (RealESRGAN_x2plus): the same
/// network on pixel-unshuffled input, about 4× less work than ×4 + downscale.
fn resolve_sr(
    models: &Path,
    id: &str,
    scale: usize,
) -> Result<(PathBuf, PathBuf, usize), EngineError> {
    let (name, native) = match id {
        "realesr-animevideov3" => (format!("realesr-animevideov3-x{scale}"), scale),
        "realesrgan-x4plus" if scale == 2 => (X2PLUS.to_owned(), 2),
        "realesrgan-x4plus" | "realesrgan-x4plus-anime" | GENERAL_V3 => (id.to_owned(), 4),
        other => {
            return Err(EngineError::ModelNotFound(format!(
                "unknown upscale model '{other}'"
            )));
        }
    };
    let dir = models.join("realesrgan").join("models");
    Ok((
        dir.join(format!("{name}.param")),
        dir.join(format!("{name}.bin")),
        native,
    ))
}

/// Tile sides an imported graph needs: its pixel-unshuffle factor
/// (`Reorg 0=n`, RRDBNet ×2 and ×1), else 1.
fn custom_align(param: &str) -> usize {
    param
        .lines()
        .filter(|l| l.starts_with("Reorg"))
        .filter_map(|l| {
            l.split_whitespace()
                .find_map(|t| t.strip_prefix("0="))
                .and_then(|v| v.parse::<usize>().ok())
        })
        .max()
        .unwrap_or(1)
        .clamp(1, 8)
}

/// RealESRGAN_x2plus, converted at build time (`cargo xtask models`).
const X2PLUS: &str = "realesrgan-x2plus";

/// Real-ESRGAN General v3 (live action): two checkpoints, blended by the
/// denoise strength like the official `--denoise_strength` (DNI).
const GENERAL_V3: &str = "realesr-general-x4v3";
/// Its weak-denoise twin (keeps grain).
const GENERAL_V3_WDN: &str = "realesr-general-wdn-x4v3";
/// Real-ESRGAN's default strength.
const GENERAL_V3_DENOISE: f32 = 0.5;

/// Deep network interpolation: weights = s·a + (1 − s)·b. Both bins must be our
/// fp32 conversions of one architecture (`cargo xtask models`): identical
/// layouts whose storage flags are 0, so a plain element-wise blend is exact.
fn dni(a: &[u8], b: &[u8], s: f32) -> Result<Vec<u8>, EngineError> {
    let fp32 = |x: &[u8]| x.len() >= 4 && x[..4] == [0, 0, 0, 0];
    if a.len() != b.len() || !a.len().is_multiple_of(4) || !fp32(a) || !fp32(b) {
        return Err(EngineError::ModelNotFound(
            "denoise blend needs two fp32 checkpoints of one model".into(),
        ));
    }
    let mut out = Vec::with_capacity(a.len());
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let (x, y) = (f32::from_le_bytes(*x), f32::from_le_bytes(*y));
        out.extend_from_slice(&(s * x + (1.0 - s) * y).to_le_bytes());
    }
    Ok(out)
}

/// Load `param` with the DNI blend `s·a + (1 − s)·b` of two weight files.
fn load_blended(
    device: &DeviceSel,
    threads: i32,
    param: &Path,
    (a, b, s): (&Path, &Path, f32),
    pool: usize,
) -> Result<UniquePtr<ffi::Model>, EngineError> {
    let read = |p: &Path| {
        std::fs::read(p).map_err(|e| EngineError::ModelNotFound(format!("{}: {e}", p.display())))
    };
    if !param.exists() {
        return Err(EngineError::ModelNotFound(param.display().to_string()));
    }
    let weights = dni(&read(a)?, &read(b)?, s)?;
    let fp16 = device.index >= 0;
    let mut m = ffi::model_new(device.index, fp16, threads).map_err(|e| map_err(&e, 0))?;
    let loaded = if pool > 1 {
        let text = pooled_param(param, pool)?;
        m.pin_mut().load_text_weights(&text, &weights)
    } else {
        m.pin_mut().load_weights(&param.to_string_lossy(), &weights)
    };
    loaded.map_err(|e| EngineError::ModelNotFound(e.what().to_owned()))?;
    Ok(m)
}

/// An SR model whose output is average-pooled by `pool` on the GPU (see
/// [`pool_output`]); `pool` 1 loads it as is.
fn load_sr(
    device: &DeviceSel,
    threads: i32,
    param: &Path,
    bin: &Path,
    pool: usize,
) -> Result<UniquePtr<ffi::Model>, EngineError> {
    if pool == 1 {
        return load(device, threads, param, bin);
    }
    if !bin.exists() {
        return Err(EngineError::ModelNotFound(bin.display().to_string()));
    }
    let text = pooled_param(param, pool)?;
    let fp16 = device.index >= 0;
    let mut m = ffi::model_new(device.index, fp16, threads).map_err(|e| map_err(&e, 0))?;
    m.pin_mut()
        .load_text(&text, &bin.to_string_lossy())
        .map_err(|e| EngineError::ModelNotFound(e.what().to_owned()))?;
    Ok(m)
}

fn pooled_param(param: &Path, pool: usize) -> Result<String, EngineError> {
    let text = std::fs::read_to_string(param)
        .map_err(|e| EngineError::ModelNotFound(format!("{}: {e}", param.display())))?;
    pool_output(&text, pool).ok_or_else(|| {
        EngineError::Internal(format!("{}: no single `output` blob", param.display()))
    })
}

/// Rename an SR graph's `output` blob and append a `pool`×`pool` average
/// pooling that produces `output` again. For a native ×4 network asked for
/// ×2 that's the exact area downscale, done on the GPU: a quarter of the data
/// comes back to the CPU and nothing is left to resample there.
fn pool_output(param: &str, pool: usize) -> Option<String> {
    let mut lines: Vec<String> = param.lines().map(str::to_owned).collect();
    let mut counts = lines.get(1)?.split_whitespace().map(str::parse::<usize>);
    let (layers, blobs) = (counts.next()?.ok()?, counts.next()?.ok()?);
    let mut renamed = 0;
    for line in lines.iter_mut().skip(2) {
        let mut t: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        let (Some(nb), Some(nt)) = (
            t.get(2).and_then(|v| v.parse::<usize>().ok()),
            t.get(3).and_then(|v| v.parse::<usize>().ok()),
        ) else {
            continue;
        };
        if t.get(4..4 + nb)?.iter().any(|b| b == "output") {
            return None; // `output` feeds another layer: not the final blob
        }
        let tops = t.get_mut(4 + nb..4 + nb + nt)?;
        if let Some(top) = tops.iter_mut().find(|b| *b == "output") {
            *top = "output_native".into();
            renamed += 1;
            *line = t.join(" ");
        }
    }
    if renamed != 1 {
        return None;
    }
    lines[1] = format!("{} {}", layers + 1, blobs + 1);
    // 0=1 average, 1/2 kernel and stride, 5=1 valid (no padding).
    lines.push(format!(
        "Pooling fs_area_downscale 1 1 output_native output 0=1 1={pool} 2={pool} 5=1"
    ));
    Some(lines.join("\n") + "\n")
}

fn load(
    device: &DeviceSel,
    threads: i32,
    param: &Path,
    bin: &Path,
) -> Result<UniquePtr<ffi::Model>, EngineError> {
    for p in [param, bin] {
        if !p.exists() {
            return Err(EngineError::ModelNotFound(p.display().to_string()));
        }
    }
    let fp16 = device.index >= 0;
    let mut m = ffi::model_new(device.index, fp16, threads).map_err(|e| map_err(&e, 0))?;
    m.pin_mut()
        .load(&param.to_string_lossy(), &bin.to_string_lossy())
        .map_err(|e| EngineError::ModelNotFound(e.what().to_owned()))?;
    Ok(m)
}

impl NcnnBackend {
    pub fn new(plan: &EnginePlan, device: DeviceSel, threads: i32) -> Result<Self, EngineError> {
        let models = Path::new(&plan.models_dir);
        let downloads = plan.downloads_dir.as_deref().map(Path::new);
        // CPU without ncnn-internal threading: single-threaded models, one tile
        // per core. FS_CPU_TILE_WORKERS forces it (benchmarks, any platform).
        let forced = std::env::var("FS_CPU_TILE_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let tile_parallel = device.index < 0 && (forced.is_some() || !cfg!(ncnn_omp));
        // Measured (24-thread Arrow Lake): 8 workers beat 16 and 24; convolution
        // is memory-bound and slow cores hold back the frame.
        let cpu_workers = match forced {
            Some(n) if tile_parallel => n.max(1),
            _ if tile_parallel => (usize::try_from(threads).unwrap_or(1) / 2).clamp(1, 8),
            _ => 1,
        };
        let threads = if tile_parallel { 1 } else { threads };
        // Tiles in flight per network: two on a GPU (one transfers while the
        // other computes; more was measured not to help), one per CPU worker.
        let slots = if device.index >= 0 { 2 } else { cpu_workers };
        let mut sr = None;
        let mut denoise = None;
        let mut face_fix = None;
        let mut rife = None;
        let mut heavy = false;
        // What the speed of a tile size depends on (strength and fidelity only
        // pick weights for the same network).
        let mut nets: Vec<String> = Vec::new();
        for stage in &plan.stages {
            match stage {
                // FFmpeg, in the decoder.
                StageConfig::Deinterlace { .. } | StageConfig::Stabilize { .. } => {}
                StageConfig::Denoise { model, strength } => {
                    if model.path.is_some() {
                        return Err(EngineError::Unsupported(
                            "custom denoise models are not supported yet".into(),
                        ));
                    }
                    nets.push(format!("denoise:{}", model.id));
                    if model.id == "nafnet-sidd" {
                        let dir = models.join("nafnet");
                        denoise = Some(Denoiser::Naf(Naf::new(
                            load(
                                &device,
                                threads,
                                &dir.join("NAFNet-SIDD-width32.param"),
                                &dir.join("NAFNet-SIDD-width32.bin"),
                            )?,
                            NAF_STRENGTH[usize::from((*strength).min(3))],
                            slots,
                        )?));
                    } else {
                        let (param, bin) = resolve_cugan(models, &model.id, *strength)?;
                        denoise = Some(Denoiser::Cugan(Cugan::new(
                            load(&device, threads, &param, &bin)?,
                            if device.index >= 0 {
                                CUGAN_STATS_AREA_GPU
                            } else {
                                CUGAN_STATS_AREA_CPU
                            },
                            slots,
                        )?));
                    }
                }
                StageConfig::FaceFix { model, fidelity } => {
                    if model.path.is_some() {
                        return Err(EngineError::Unsupported(
                            "custom face models are not supported yet".into(),
                        ));
                    }
                    if model.id != "codeformer" {
                        return Err(EngineError::ModelNotFound(format!(
                            "unknown face model '{}'",
                            model.id
                        )));
                    }
                    nets.push(format!("face:{}", model.id));
                    face_fix = Some(FaceFix::load(
                        models, downloads, *fidelity, &device, threads,
                    )?);
                }
                StageConfig::Upscale {
                    model,
                    scale,
                    ai_strength,
                    ..
                } if model.path.is_some() => {
                    let dir = Path::new(model.path.as_deref().unwrap_or_default());
                    let native = usize::from(model.native_scale.ok_or_else(|| {
                        EngineError::ModelNotFound(format!("{}: no scale recorded", model.id))
                    })?);
                    let target = usize::from(*scale);
                    if !(1..=4).contains(&native) || !(target == native || native == 4) {
                        return Err(EngineError::Unsupported(format!(
                            "{} makes ×{native}, not ×{target}",
                            model.id
                        )));
                    }
                    let (param, bin) = (dir.join("model.param"), dir.join("model.bin"));
                    let text = std::fs::read_to_string(&param).map_err(|e| {
                        EngineError::ModelNotFound(format!("{}: {e}", param.display()))
                    })?;
                    let align = custom_align(&text);
                    // RRDBNet (ESRGAN) is the heavy architecture: smaller tiles.
                    heavy = text.contains("rdb");
                    let pool = if native == 2 * target { 2 } else { 1 };
                    nets.push(format!("upscale:{}:x{target}", model.id));
                    let net = load_sr(&device, threads, &param, &bin, pool)?;
                    let strength = ai_strength.unwrap_or(1.0);
                    sr = Some(Sr::new(net, native / pool, target, align, slots, strength)?);
                }
                StageConfig::Upscale {
                    model,
                    scale,
                    denoise,
                    ai_strength,
                } => {
                    let target = usize::from(*scale);
                    let (param, bin, native) = resolve_sr(models, &model.id, target)?;
                    heavy = native == 4 && model.id.starts_with("realesrgan");
                    // A ×4 network asked for ×2 averages 2×2 on the GPU
                    // (exact area downscale); ×3 resamples per tile on the CPU.
                    let pool = if native == 2 * target { 2 } else { 1 };
                    let stem = param.file_stem().map(|s| s.to_string_lossy());
                    nets.push(format!("upscale:{}:x{target}", stem.unwrap_or_default()));
                    let net = if model.id == GENERAL_V3 {
                        let s = denoise.unwrap_or(GENERAL_V3_DENOISE).clamp(0.0, 1.0);
                        let wdn = bin.with_file_name(format!("{GENERAL_V3_WDN}.bin"));
                        load_blended(&device, threads, &param, (&bin, &wdn, s), pool)?
                    } else {
                        load_sr(&device, threads, &param, &bin, pool)?
                    };
                    let align = if param.ends_with(format!("{X2PLUS}.param")) {
                        2
                    } else {
                        1
                    };
                    let strength = ai_strength.unwrap_or(1.0);
                    sr = Some(Sr::new(net, native / pool, target, align, slots, strength)?);
                }
                StageConfig::Interpolate { model, .. } => {
                    if model.path.is_some() {
                        return Err(EngineError::Unsupported(
                            "custom interpolation models are not supported yet".into(),
                        ));
                    }
                    let (dir, align) = resolve_rife(models, &model.id)?;
                    rife = Some(Rife {
                        model: load(
                            &device,
                            threads,
                            &dir.join("flownet.param"),
                            &dir.join("flownet.bin"),
                        )?,
                        align,
                    });
                }
            }
        }
        // Starting tile; the TileController halves it on OOM and remembers.
        // Measured on RX 9070 XT (RADV): small tiles win. With two in-flight
        // tiles the working set stays cache-resident. AnimeVideo-v3 1080p→4K:
        // 512 px 6.9 fps → 256 px 10.8 fps; x4plus: 400 px 1.0 → 192 px 1.27 fps.
        // The worker then tunes it per device and models (tiling::TileTuner).
        // Unknown VRAM (no match in our own Vulkan enumeration) starts at
        // the normal size: an OOM halves it anyway, while starting small
        // would cost every frame up to a third more work in tile overlap.
        let gib = device
            .vram_bytes
            .filter(|&b| b > 0)
            .map_or(u64::MAX, |b| b >> 30);
        let max_tile = match (device.index >= 0, heavy, gib) {
            (false, _, _) => 128,
            (true, true, g) if g >= 4 => 192,
            (true, true, _) => 128,
            (true, false, g) if g >= 2 => 256,
            (true, false, _) => 192,
        };
        let profile = format!("{} | {}", device.name, nets.join(" + "));
        Ok(Self {
            denoise,
            face: face_fix,
            faces: 0,
            cpu_workers,
            dn_scratch: Planar::zeros(1, 1),
            sr,
            scratch: Planar::zeros(1, 1),
            gpu: device.index >= 0,
            rife,
            device_name: device.name,
            max_tile,
            profile,
            reuse: !reuse_disabled(),
            sr_memory: planar::TileMemory::default(),
            dn_memory: planar::TileMemory::default(),
            last_tile: None,
        })
    }
}

impl NcnnBackend {
    /// Faces restored in the last frame (Face Fix).
    pub fn last_faces(&self) -> usize {
        self.faces
    }
}

impl InferenceBackend for NcnnBackend {
    fn name(&self) -> &'static str {
        "ncnn"
    }

    fn device_name(&self) -> Option<String> {
        Some(self.device_name.clone())
    }

    fn max_tile(&self) -> u32 {
        self.max_tile
    }

    fn tune_profile(&self) -> Option<String> {
        self.gpu.then(|| self.profile.clone())
    }

    fn process(&mut self, input: &Frame, tile: u32) -> Result<Frame, EngineError> {
        if self.denoise.is_none() && self.sr.is_none() && self.face.is_none() {
            return Ok(input.clone());
        }
        // Each network keeps its tiles in flight on its own engine threads
        // (2 on a GPU); the output buffers are reused across frames (no
        // 100 MB page-faulting).
        let workers = if self.gpu { 2 } else { self.cpu_workers };
        // Tile-parallel CPU: about eight tiles per worker so slow cores don't
        // leave the rest idle at the end of a frame (measured: 640×360 at 8
        // workers, 64 px tiles 532 ms vs 80 px 641 ms).
        let tile = if workers > 2 {
            let balanced =
                ((input.width * input.height) as f64 / (workers * 8) as f64).sqrt() as u32;
            tile.min((balanced / 16 * 16).max(64))
        } else {
            tile
        };
        self.last_tile = Some(tile);
        let mut img = planar::from_frame(input);
        if let Some(dn) = self.denoise.as_mut() {
            let memory = self.reuse.then_some(&mut self.dn_memory);
            img = dn.denoise(&img, tile, &mut self.dn_scratch, memory)?;
        }
        let Some(sr) = self.sr.as_mut() else {
            if let Some(ff) = self.face.as_ref() {
                self.faces = ff.fix(&mut img)?;
            }
            return Ok(planar::to_frame(&img, input.format));
        };
        // Aligned tiles (SR_PAD is even) keep every tile's 2×2 unshuffle
        // grid in phase with the frame's, or neighbours disagree at seams.
        let sr_tile = (tile as usize / sr.align * sr.align).max(16);
        // Tiles whose input (context included) is unchanged since the last
        // frame keep their output: still parts of a shot cost nothing.
        let memory = self.reuse.then_some(&mut self.sr_memory);
        planar::run_tiled(
            &mut sr.engine,
            &img,
            (sr_tile, sr_tile),
            SR_PAD,
            sr.target,
            &mut self.scratch,
            memory,
            None,
        )?;
        // Face Fix works on the final (upscaled) pixels, on a copy when the
        // output buffer carries reused tiles into the next frame.
        let frame = match self.face.as_ref() {
            Some(ff) if self.reuse => {
                let mut out = self.scratch.clone();
                self.faces = ff.fix(&mut out)?;
                planar::to_frame(&out, input.format)
            }
            Some(ff) => {
                self.faces = ff.fix(&mut self.scratch)?;
                planar::to_frame(&self.scratch, input.format)
            }
            None => planar::to_frame(&self.scratch, input.format),
        };
        Ok(frame)
    }

    fn set_reuse(&mut self, on: bool) {
        self.reuse = on && !reuse_disabled();
        if !self.reuse {
            self.sr_memory.clear();
            self.dn_memory.clear();
        }
    }

    fn stats(&self) -> EngineStats {
        let (tiles, reused) = (
            self.sr_memory.tiles + self.dn_memory.tiles,
            self.sr_memory.reused + self.dn_memory.reused,
        );
        EngineStats {
            backend: Some(BackendKind::Ncnn),
            tile: self.last_tile,
            max_in_flight: Some(if self.gpu { 2 } else { self.cpu_workers as u32 }),
            reused_tiles_pct: (tiles > 0).then(|| (100.0 * reused as f64 / tiles as f64) as f32),
            ..EngineStats::default()
        }
    }

    fn report(&self) -> Option<String> {
        let line = |what: &str, m: &planar::TileMemory| {
            (m.tiles > 0).then(|| {
                format!(
                    "{what} tiles reused: {} of {} ({:.0}%)",
                    m.reused,
                    m.tiles,
                    100.0 * m.reused as f64 / m.tiles as f64
                )
            })
        };
        let parts: Vec<String> = [
            line("denoise", &self.dn_memory),
            line("upscale", &self.sr_memory),
        ]
        .into_iter()
        .flatten()
        .collect();
        (!parts.is_empty()).then(|| parts.join("; "))
    }

    fn interpolate(
        &mut self,
        a: &Frame,
        b: &Frame,
        t: f32,
        tile: u32,
    ) -> Result<Frame, EngineError> {
        let Some(rife) = self.rife.as_ref() else {
            return Err(EngineError::Internal(
                "interpolation requested but RIFE is not loaded".into(),
            ));
        };
        if (a.width, a.height) != (b.width, b.height) {
            return Err(EngineError::Internal(
                "interpolate: frame size mismatch".into(),
            ));
        }
        let pa = planar::pad_to_multiple(&planar::from_frame(a), rife.align);
        let pb = planar::pad_to_multiple(&planar::from_frame(b), rife.align);
        let mut o = Planar::zeros(pa.w, pa.h);
        rife.model
            .run_rife(&pa.data, &pb.data, pa.w as i32, pa.h as i32, t, &mut o.data)
            .map_err(|e| map_err(&e, tile))?;
        Ok(planar::to_frame(
            &o.region(0, 0, a.width as usize, a.height as usize),
            a.format,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dni_blends_fp32_weights() {
        let bin = |v: &[f32]| -> Vec<u8> {
            let mut b = vec![0u8; 4]; // storage flag: fp32
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let (a, b) = (bin(&[1.0, -2.0, 4.0]), bin(&[3.0, 2.0, 0.0]));
        let mix = dni(&a, &b, 0.25).expect("blend");
        assert_eq!(mix, bin(&[2.5, 1.0, 1.0]), "0.25·a + 0.75·b, flag kept 0");
        assert_eq!(dni(&a, &b, 1.0).expect("a"), a);
        let mut fp16 = a.clone();
        fp16[..4].copy_from_slice(&0x0130_6B47u32.to_le_bytes());
        assert!(
            dni(&fp16, &b, 0.5).is_err(),
            "fp16 bins can't be blended byte-wise"
        );
        assert!(dni(&a, &b[..8], 0.5).is_err(), "layouts must match");
    }

    #[test]
    fn pools_the_output_blob() {
        let param = "7767517\n3 4\nInput input 0 1 data\nConvolution conv 1 1 data up 0=48\n\
                     BinaryOp add 2 1 up data output 0=0\n";
        let p = pool_output(param, 2).expect("pooled");
        let lines: Vec<&str> = p.lines().collect();
        assert_eq!(lines[1], "4 5");
        assert_eq!(lines[4], "BinaryOp add 2 1 up data output_native 0=0");
        assert_eq!(
            lines[5],
            "Pooling fs_area_downscale 1 1 output_native output 0=1 1=2 2=2 5=1"
        );
        assert!(pool_output("7767517\n1 1\nInput input 0 1 data\n", 2).is_none());
        let feeds = "7767517\n2 2\nInput input 0 1 output\nReLU r 1 1 output out2\n";
        assert!(
            pool_output(feeds, 2).is_none(),
            "`output` isn't final there"
        );
    }

    #[test]
    fn model_resolution() {
        let m = Path::new("/m");
        let (p, _, n) = resolve_sr(m, "realesr-animevideov3", 3).expect("anime");
        assert!(p.ends_with("realesrgan/models/realesr-animevideov3-x3.param"));
        assert_eq!(n, 3);
        let (p, _, n) = resolve_sr(m, "realesrgan-x4plus", 2).expect("x2");
        assert!(p.ends_with("realesrgan/models/realesrgan-x2plus.param"));
        assert_eq!(n, 2, "×2 runs the native ×2 sibling");
        assert_eq!(
            resolve_sr(m, "realesrgan-x4plus", 3).expect("x3").2,
            4,
            "native ×4, area-downscaled"
        );
        assert!(matches!(
            resolve_sr(m, "nope", 2),
            Err(EngineError::ModelNotFound(_))
        ));
        let (p, _, n) = resolve_sr(m, "realesr-general-x4v3", 2).expect("general");
        assert!(p.ends_with("realesrgan/models/realesr-general-x4v3.param"));
        assert_eq!(n, 4, "native ×4, area-downscaled");
        let (dir, align) = resolve_rife(m, "rife-v4.25").expect("4.25");
        assert!(dir.ends_with("rife/rife-v4.25"));
        assert_eq!(align, 64);
        assert_eq!(resolve_rife(m, "rife-v4.6").expect("4.6").1, 32);
        assert!(resolve_rife(m, "rife-v9").is_err());
    }
}
