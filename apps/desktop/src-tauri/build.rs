/// On Linux the sidecars carry the app's name (tauri.linux.conf.json), because
/// `ffmpeg` in /usr/bin belongs to the distribution. A build that brings its
/// own, such as the Flatpak, may still provide them under their plain names.
#[cfg(target_os = "linux")]
fn accept_plain_sidecar_names() {
    use std::path::Path;
    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.contains("linux") {
        return;
    }
    for name in ["ffmpeg", "ffprobe", "fs-worker"] {
        let plain = format!("{name}-{target}");
        let ours = format!("binaries/framescale-{}", plain.trim_start_matches("fs-"));
        if !Path::new(&ours).exists() && Path::new("binaries").join(&plain).exists() {
            // If this fails, tauri-build names the file that is missing.
            let _ = std::os::unix::fs::symlink(&plain, &ours);
        }
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    accept_plain_sidecar_names();

    // Phase 3: switch to `tauri_build::try_build(Attributes::new().app_manifest(
    // AppManifest::new().commands(&[...])))` so every app command needs an
    // explicit grant in capabilities/main.json (deny-by-default IPC).
    tauri_build::build();
}
