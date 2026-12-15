//! Small persisted user settings (device override, Eco mode, update checks).

use std::path::Path;

use fs_types::{DeviceUuid, EcoMode};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub preferred_device: Option<DeviceUuid>,
    pub eco: EcoMode,
    /// Automatic update checks: `None` until the user is asked.
    pub update_checks: Option<bool>,
    /// Unix seconds of the last update check.
    pub last_update_check: Option<u64>,
}

impl Settings {
    pub fn load(path: &Path) -> Self {
        std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(
            &tmp,
            serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?,
        )?;
        std::fs::rename(tmp, path)
    }
}
