//! Upscaling models the user imports: an ESRGAN, Compact or SPAN checkpoint
//! (`.pth`, `.safetensors`) converted to ncnn by `fs-convert`, which reads
//! the file as data and never executes it. Each lives in
//! `<app data>/models/custom/<slug>/` as `model.param`, `model.bin` and
//! `model.json`. Jobs name them `custom:<slug>`.

use std::path::{Path, PathBuf};

use fs_types::{ModelRef, PipelineSpec, StageConfig};
use serde::{Deserialize, Serialize};

pub const PREFIX: &str = "custom:";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CustomModel {
    /// `custom:<slug>`.
    pub id: String,
    pub name: String,
    /// "ESRGAN", "Compact" or "SPAN".
    pub arch: String,
    pub scale: u8,
    /// The file it was imported from (name only).
    pub source: String,
    /// Size of the converted model.
    pub bytes: u64,
}

fn root(downloads: &Path) -> PathBuf {
    downloads.join("custom")
}

/// `4x-UltraSharp v2.pth` → `4x-ultrasharp-v2`.
fn slug(name: &str) -> String {
    let mut s = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
    }
    let s = s.trim_end_matches('-').chars().take(48).collect::<String>();
    if s.is_empty() { "model".into() } else { s }
}

fn read(dir: &Path) -> Option<CustomModel> {
    let meta: CustomModel =
        serde_json::from_slice(&std::fs::read(dir.join("model.json")).ok()?).ok()?;
    (dir.join("model.param").is_file() && dir.join("model.bin").is_file()).then_some(meta)
}

pub fn list(downloads: &Path) -> Vec<CustomModel> {
    let mut out: Vec<CustomModel> = std::fs::read_dir(root(downloads))
        .map(|rd| rd.flatten().filter_map(|e| read(&e.path())).collect())
        .unwrap_or_default();
    out.sort_by_key(|m| m.name.to_lowercase());
    out
}

/// Convert `src` and add it to the list. Runs the (CPU-heavy) conversion on
/// the caller's thread: call it from a blocking task.
pub fn import(downloads: &Path, src: &Path) -> Result<CustomModel, String> {
    let file = src
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or("not a file")?;
    let name = src
        .file_stem()
        .map_or_else(|| file.clone(), |n| n.to_string_lossy().into_owned());
    let base = slug(&name);
    let root = root(downloads);
    std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let slug = (1..)
        .map(|i| {
            if i == 1 {
                base.clone()
            } else {
                format!("{base}-{i}")
            }
        })
        .find(|s| !root.join(s).exists())
        .ok_or("no free folder name")?;
    // Convert into a temporary folder, then move it into place: a failed or
    // interrupted import never leaves a half-written model in the list.
    let tmp = root.join(format!(".{slug}.importing"));
    let _ = std::fs::remove_dir_all(&tmp);
    let result = fs_convert::import(src, &tmp).map_err(|e| format!("{e:#}"));
    let found = match result {
        Ok(f) => f,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            return Err(e);
        }
    };
    let bytes = ["model.param", "model.bin"]
        .iter()
        .filter_map(|f| std::fs::metadata(tmp.join(f)).ok())
        .map(|m| m.len())
        .sum();
    let model = CustomModel {
        id: format!("{PREFIX}{slug}"),
        name,
        arch: found.arch.label().into(),
        scale: found.scale,
        source: file,
        bytes,
    };
    let json = serde_json::to_vec_pretty(&model).map_err(|e| e.to_string())?;
    std::fs::write(tmp.join("model.json"), json).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, root.join(&slug)).map_err(|e| e.to_string())?;
    Ok(model)
}

pub fn remove(downloads: &Path, id: &str) -> Result<(), String> {
    let slug = id.strip_prefix(PREFIX).ok_or("not an imported model")?;
    if slug.is_empty() || slug.contains(['/', '\\', '.']) {
        return Err("not an imported model".into());
    }
    let dir = root(downloads).join(slug);
    if !dir.is_dir() {
        return Ok(());
    }
    std::fs::remove_dir_all(dir).map_err(|e| e.to_string())
}

/// Fill in where an imported or downloaded upscale model lives and its scale,
/// from our own records (never from the UI). Errors when one is missing.
pub fn resolve(downloads: &Path, pipeline: &mut PipelineSpec) -> Result<(), String> {
    for stage in &mut pipeline.stages {
        let model: &mut ModelRef = match stage {
            StageConfig::Upscale { model, .. } => model,
            other => match other.model() {
                Some(m) if m.id.starts_with(PREFIX) || m.path.is_some() => {
                    return Err("imported models can only upscale".into());
                }
                _ => continue,
            },
        };
        let Some(slug) = model.id.strip_prefix(PREFIX) else {
            let found = crate::downloads::upscaler(downloads, &model.id).transpose()?;
            (model.path, model.native_scale) = match found {
                Some((dir, scale)) => (Some(dir.to_string_lossy().into_owned()), Some(scale)),
                None => (None, None),
            };
            continue;
        };
        let dir = root(downloads).join(slug);
        let meta = (!slug.contains(['/', '\\', '.']))
            .then(|| read(&dir))
            .flatten()
            .ok_or_else(|| format!("the imported model {slug} isn't installed any more"))?;
        model.path = Some(dir.to_string_lossy().into_owned());
        model.native_scale = Some(meta.scale);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs_are_safe_folder_names() {
        assert_eq!(slug("4x-UltraSharp v2"), "4x-ultrasharp-v2");
        assert_eq!(slug("../../etc"), "etc");
        assert_eq!(slug("日本"), "model");
    }

    #[test]
    fn resolve_rejects_paths_from_the_ui() {
        let mut p = PipelineSpec {
            stages: vec![StageConfig::Upscale {
                model: ModelRef {
                    id: "realesrgan-x4plus".into(),
                    path: Some("/tmp/evil".into()),
                    native_scale: Some(2),
                },
                scale: 2,
                denoise: None,
                ai_strength: None,
            }],
            ..Default::default()
        };
        resolve(Path::new("/nonexistent"), &mut p).expect("bundled");
        let StageConfig::Upscale { model, .. } = &p.stages[0] else {
            unreachable!()
        };
        assert_eq!((model.path.as_deref(), model.native_scale), (None, None));
        // An imported model that's gone, and one that isn't downloaded.
        for id in ["custom:../x", "liveaction-v1"] {
            let mut p = PipelineSpec {
                stages: vec![StageConfig::Upscale {
                    model: ModelRef::bundled(id),
                    scale: 2,
                    denoise: None,
                    ai_strength: None,
                }],
                ..Default::default()
            };
            assert!(resolve(Path::new("/nonexistent"), &mut p).is_err(), "{id}");
        }
    }
}
