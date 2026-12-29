//! `cargo xtask <command>`: FrameScale build tooling.
//!
//! Every external artifact comes from `third_party/manifest.toml` and is
//! verified by SHA-256. Downloads use the system `curl` (present on all CI
//! runners and on Windows 10+), so this tool needs no TLS stack or C toolchain.
#![allow(clippy::disallowed_methods)] // dev tooling: no console windows to hide

mod archive;
mod fetch;
mod gate;
mod manifest;
mod models;
mod pin;
mod sidecars;
mod util;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use fs_convert::convert;

#[derive(Debug, Parser)]
#[command(name = "xtask", about = "FrameScale AI build tooling")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Everything a fresh checkout needs: sidecars + bundled models.
    Setup(TargetArgs),
    /// Assemble FFmpeg/ffprobe/fs-worker sidecars (+ MoltenVK on macOS) for a target.
    Sidecars {
        #[command(flatten)]
        target: TargetArgs,
        /// Write empty placeholder sidecars (CI lint jobs: tauri-build only checks they exist).
        #[arg(long)]
        stub: bool,
    },
    /// Download and extract the bundled models (CodeFormer's terms: THIRD_PARTY_NOTICES.md).
    Models {
        /// Skip the on-demand models (CodeFormer, ~189 MB), which the app
        /// downloads itself on first use; only tests and tools need them here.
        /// For builds without network access to those files, e.g. a Flatpak.
        #[arg(long)]
        bundled_only: bool,
    },
    /// Fetch + verify the pinned ncnn source into `.cache/ncnn/src` (used by fs-engine's build.rs).
    Ncnn,
    /// Fill in empty `sha256 = ""` entries in the manifest (trust-on-first-pin).
    Pin,
    /// Run the FFmpeg license/capability gate against an arbitrary ffmpeg binary.
    Gate {
        /// Path to the ffmpeg executable to check.
        ffmpeg: std::path::PathBuf,
        #[command(flatten)]
        target: TargetArgs,
    },
    /// Convert a PyTorch checkpoint to ncnn (`<dir>/<stem>.param` + `.bin`),
    /// as `models` does for entries with `convert`.
    Convert {
        /// Converter: `srvgg`, `nafnet` or `rrdb`.
        kind: String,
        pth: std::path::PathBuf,
        dir: std::path::PathBuf,
        stem: String,
    },
    /// Export ts-rs bindings from fs-types into packages/ipc-types.
    GenTypes,
    /// Check local prerequisites for building the desktop app.
    Doctor,
}

#[derive(Debug, Args)]
struct TargetArgs {
    /// Rust target triple, or `universal-apple-darwin`. Defaults to the host.
    #[arg(long)]
    target: Option<String>,
}

impl TargetArgs {
    fn resolve(&self) -> Result<String> {
        match &self.target {
            Some(t) => Ok(t.clone()),
            None => util::host_triple(),
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let m = manifest::Manifest::load()?;
    match cli.cmd {
        Cmd::Setup(t) => {
            sidecars::fetch_ncnn(&m)?;
            sidecars::run(&m, &t.resolve()?, false)?;
            models::run(&m, false)
        }
        Cmd::Sidecars { target, stub } => sidecars::run(&m, &target.resolve()?, stub),
        Cmd::Models { bundled_only } => models::run(&m, bundled_only),
        Cmd::Ncnn => {
            sidecars::fetch_ncnn(&m).map(|p| eprintln!("  ✓ ncnn source → {}", p.display()))
        }
        Cmd::Pin => pin::run(),
        Cmd::Convert {
            kind,
            pth,
            dir,
            stem,
        } => convert::run(&kind, &pth, &dir, &stem),
        Cmd::Gate { ffmpeg, target } => gate::check(&m.ffmpeg.gate, &ffmpeg, &target.resolve()?),
        Cmd::GenTypes => {
            // Start clean so types deleted on the Rust side disappear here too.
            let gen_dir = util::root().join("packages/ipc-types/src/generated");
            for e in std::fs::read_dir(&gen_dir)?.flatten() {
                if e.path().extension().is_some_and(|x| x == "ts") {
                    std::fs::remove_file(e.path())?;
                }
            }
            util::cargo(&["test", "--quiet", "-p", "fs-types", "export_bindings"])?;
            util::write_types_index()
        }
        Cmd::Doctor => util::doctor(),
    }
}
