//! Opt-in update checks. FrameScale contacts nothing unless the user turns
//! this on (asked once) or clicks "Check for updates". A check fetches the
//! signed `latest.json` of the newest GitHub release; installing downloads
//! the release's signed bundle and restarts the app.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tauri::ipc::Channel;
use tauri_plugin_updater::UpdaterExt;

/// Automatic checks happen at most this often.
const EVERY_S: u64 = 24 * 60 * 60;

pub const RELEASES: &str = "https://github.com/seldin-puce/framescale/releases";

/// Inside a Flatpak sandbox: its app ID (Flatpak sets `FLATPAK_ID`).
pub fn flatpak_id() -> Option<String> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    std::env::var("FLATPAK_ID").ok().filter(|id| !id.is_empty())
}

/// Who updates this copy, when it isn't the app itself. A Flatpak's files
/// are read-only and its software center (or `flatpak update`) updates it,
/// so the app's own updater stays off and never contacts GitHub.
pub fn managed_by() -> Option<&'static str> {
    let flatpak = flatpak_id().is_some()
        || (cfg!(target_os = "linux") && std::path::Path::new("/.flatpak-info").exists());
    flatpak.then_some("Flatpak")
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdatePrefs {
    /// `None`: the user hasn't been asked yet.
    pub auto: Option<bool>,
    /// Unix seconds of the last check.
    pub last_check: Option<u64>,
    pub current: String,
    /// Set when something else updates this copy (see [`managed_by`]).
    pub managed: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateInfo {
    pub version: String,
    pub current: String,
    pub notes: Option<String>,
    pub date: Option<String>,
    /// The release page, for reading the notes or downloading by hand.
    pub url: String,
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// An automatic check is due: allowed, and none in the last day.
pub fn due(auto: Option<bool>, last: Option<u64>, now: u64) -> bool {
    auto == Some(true) && last.is_none_or(|t| now.saturating_sub(t) >= EVERY_S)
}

pub async fn check(app: &tauri::AppHandle) -> Result<Option<UpdateInfo>, String> {
    let current = app.package_info().version.to_string();
    let update = app
        .updater()
        .map_err(|e| e.to_string())?
        .check()
        .await
        .map_err(|e| e.to_string())?;
    Ok(update.map(|u| UpdateInfo {
        url: format!("{RELEASES}/tag/v{}", u.version),
        version: u.version.clone(),
        current,
        notes: u.body.clone().filter(|b| !b.trim().is_empty()),
        date: u.date.map(|d| d.to_string()),
    }))
}

/// Download and install the newest release, then restart into it.
pub async fn install(
    app: &tauri::AppHandle,
    progress: Channel<fs_types::DownloadProgress>,
) -> Result<(), String> {
    let update = app
        .updater()
        .map_err(|e| e.to_string())?
        .check()
        .await
        .map_err(|e| e.to_string())?
        .ok_or("FrameScale is up to date")?;
    let mut done = 0u64;
    update
        .download_and_install(
            |chunk, total| {
                done += chunk as u64;
                let _ = progress.send(fs_types::DownloadProgress {
                    done,
                    total: total.unwrap_or(0),
                });
            },
            || {},
        )
        .await
        .map_err(|e| format!("{e}; you can download it from the release page instead"))?;
    app.restart();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_only_when_allowed_and_daily() {
        assert!(!due(None, None, 1_000_000), "never asked");
        assert!(!due(Some(false), None, 1_000_000), "declined");
        assert!(due(Some(true), None, 1_000_000));
        assert!(!due(Some(true), Some(1_000_000 - 3600), 1_000_000));
        assert!(due(Some(true), Some(1_000_000 - EVERY_S), 1_000_000));
    }
}
