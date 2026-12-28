//! Outputs for videos opened through the document portal.
//!
//! In a Flatpak, a video from outside the folders the sandbox can see (or one
//! dragged in from a sandboxed app) arrives as `…/doc/<id>/<file>`: a folder
//! holding just that file. The portal lets the app write that one file only.
//! Anything else created next to it is kept as a hidden `.xdp-…` temporary
//! file outside the sandbox and never appears under its own name, so a
//! render saved "next to the source" would seem to vanish. Such outputs go to
//! the Videos folder instead.
//!
//! A folder the user picks through the portal is exported whole
//! (`…/doc/<id>/<folder>/`), and saving inside it works as usual.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// The path is a file directly inside a portal document folder.
pub fn in_document_folder(path: &Path) -> bool {
    let Some(root) = path.parent().and_then(Path::parent) else {
        return false;
    };
    // Inside a sandbox, and the same mount as seen from the host.
    root == Path::new("/run/flatpak/doc")
        || (root.file_name() == Some(OsStr::new("doc"))
            && root.parent().and_then(Path::parent) == Some(Path::new("/run/user")))
}

/// Where to save `output`: unchanged, or in `videos` when it would land in a
/// portal document folder. `None` when there's nowhere it could go.
pub fn safe_output(output: &str, videos: Option<&Path>) -> Option<String> {
    let path = Path::new(output);
    if !in_document_folder(path) {
        return Some(output.to_owned());
    }
    let dir = videos.filter(|d| writable(d))?;
    let name = path.file_name()?;
    Some(dir.join(name).to_string_lossy().into_owned())
}

/// The sandbox may see a folder without being allowed to write to it.
fn writable(dir: &Path) -> bool {
    let probe: PathBuf = dir.join(format!(".framescale-write-test-{}", std::process::id()));
    let ok = std::fs::File::create(&probe).is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spots_files_directly_in_a_document_folder() {
        for p in [
            "/run/flatpak/doc/FmA8ChZl3f/clip_framescale_2x.mp4",
            "/run/user/1000/doc/FmA8ChZl3f/clip_framescale_2x.mp4",
        ] {
            assert!(in_document_folder(Path::new(p)), "{p}");
        }
        for p in [
            // A folder exported whole: writing inside it works.
            "/run/flatpak/doc/FmA8ChZl3f/Renders/clip_framescale_2x.mp4",
            "/run/user/1000/doc/FmA8ChZl3f/Renders/clip_framescale_2x.mp4",
            "/home/me/Videos/clip_framescale_2x.mp4",
            "/run/user/1000/clip_framescale_2x.mp4",
            "/run/flatpak/doc",
            "clip.mp4",
        ] {
            assert!(!in_document_folder(Path::new(p)), "{p}");
        }
    }

    #[test]
    fn moves_only_document_folder_outputs_to_videos() {
        let videos = std::env::temp_dir().join(format!("fs-portal-test-{}", std::process::id()));
        std::fs::create_dir_all(&videos).expect("test dir");

        let normal = "/home/me/Downloads/clip_framescale_2x.mp4";
        assert_eq!(safe_output(normal, Some(&videos)).as_deref(), Some(normal));
        assert_eq!(safe_output(normal, None).as_deref(), Some(normal));

        let portal = "/run/flatpak/doc/FmA8ChZl3f/clip_framescale_2x.mp4";
        let moved = videos.join("clip_framescale_2x.mp4");
        assert_eq!(
            safe_output(portal, Some(&videos)).as_deref(),
            Some(moved.to_string_lossy().as_ref())
        );
        assert_eq!(safe_output(portal, None), None);
        let missing = videos.join("not-there");
        assert_eq!(safe_output(portal, Some(&missing)), None);
        // The write test leaves nothing behind.
        assert_eq!(std::fs::read_dir(&videos).expect("read").count(), 0);

        std::fs::remove_dir_all(&videos).expect("clean up");
    }
}
