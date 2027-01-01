//! Filesystem layout of an installed app.

use std::path::{Path, PathBuf};

use tauri::Manager;

#[derive(Debug, Clone)]
pub struct Paths {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub worker: PathBuf,
    pub models: PathBuf,
    /// Models downloaded on demand (CodeFormer), `<app data>/models`.
    pub downloads: PathBuf,
    /// Tile sizes the worker tuned per GPU and models.
    pub tile_cache: PathBuf,
    pub journal: PathBuf,
    pub ledger: PathBuf,
    pub settings: PathBuf,
    pub work_root: PathBuf,
    pub previews: PathBuf,
    pub thumbs: PathBuf,
}

/// Tauri installs sidecars next to the main executable with the target-triple
/// suffix stripped (`binaries/ffmpeg-x86_64-…` → `ffmpeg`). `tauri dev` copies
/// them the same way into `target/<profile>/`.
fn sidecar(name: &str) -> PathBuf {
    let dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_default();
    sidecar_in(&dir, name)
}

/// On Linux that is /usr/bin for the .deb and .rpm, where `ffmpeg` is the
/// distribution's own, so ours carry the app's name. A build that installs the
/// sidecars itself, such as the Flatpak, may use their plain names.
fn sidecar_in(dir: &Path, name: &str) -> PathBuf {
    if cfg!(target_os = "linux") {
        let ours = dir.join(format!("framescale-{}", name.trim_start_matches("fs-")));
        if ours.exists() {
            return ours;
        }
    }
    dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

impl Paths {
    pub fn resolve(app: &tauri::AppHandle) -> tauri::Result<Self> {
        let data = app.path().app_data_dir()?;
        let cache = app.path().app_cache_dir()?;
        let resources = app.path().resource_dir()?;
        Ok(Self {
            ffmpeg: sidecar("ffmpeg"),
            ffprobe: sidecar("ffprobe"),
            worker: sidecar("fs-worker"),
            models: resources.join("models"),
            downloads: data.join("models"),
            journal: data.join("journal.sqlite3"),
            ledger: data.join("workers.jsonl"),
            settings: data.join("settings.json"),
            work_root: cache.join("jobs"),
            previews: cache.join("previews"),
            thumbs: cache.join("thumbs"),
            tile_cache: cache.join("tile-tuning.json"),
        })
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn linux_sidecars_carry_the_apps_name() {
        let dir = std::env::temp_dir().join(format!("fs-sidecars-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        for f in ["ffmpeg", "fs-worker"] {
            std::fs::write(dir.join(f), b"").expect("plain");
        }
        // The Flatpak's plain names.
        assert_eq!(sidecar_in(&dir, "ffmpeg"), dir.join("ffmpeg"));
        assert_eq!(sidecar_in(&dir, "fs-worker"), dir.join("fs-worker"));
        // A package: never the distribution's FFmpeg next to ours.
        for f in ["framescale-ffmpeg", "framescale-worker"] {
            std::fs::write(dir.join(f), b"").expect("ours");
        }
        assert_eq!(sidecar_in(&dir, "ffmpeg"), dir.join("framescale-ffmpeg"));
        assert_eq!(sidecar_in(&dir, "fs-worker"), dir.join("framescale-worker"));
        std::fs::remove_dir_all(&dir).expect("clean up");
    }
}
