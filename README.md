<div align="center">

<img src="apps/desktop/src-tauri/icons/128x128@2x.png" width="112" alt="FrameScale AI icon">

# FrameScale AI

**AI video upscaling, denoising, face restoration and frame interpolation,
on your own GPU.**

[![License: GPL v3+](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-informational)
![GPUs](https://img.shields.io/badge/GPU-NVIDIA%20%7C%20AMD%20%7C%20Intel%20%7C%20Apple-success)
![Built with Tauri](https://img.shields.io/badge/built%20with-Tauri%202%20%2B%20Rust-orange)
![Status](https://img.shields.io/badge/status-pre--release-yellow)
[![Website](https://img.shields.io/badge/website-framescale.org-4c8dff)](https://framescale.org)
[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-buy%20me%20a%20coffee-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/A4P429YUDG)

[Features](#features) ·
[Models](#models) ·
[Performance](#performance) ·
[Download](#download) ·
[Build from source](#build-from-source) ·
[Architecture](#architecture) ·
[Support](#support-the-project) ·
[License](#license)

</div>

<!-- Add a screenshot of the main window here, e.g.:
<p align="center"><img src="docs/images/screenshot.png" width="900" alt="FrameScale AI main window"></p>
-->

FrameScale AI is a free, open-source desktop app for restoring and enhancing
video. Drop in a clip, pick the stages you want, check a 2-second preview of
the real result, and render. Everything runs locally: no accounts, no uploads,
no watermarks, no limits.

It is built on [Tauri 2](https://tauri.app) (Rust + React), runs neural
networks through [ncnn](https://github.com/Tencent/ncnn) on Vulkan (MoltenVK on
macOS), and uses [FFmpeg](https://ffmpeg.org) for decoding and encoding.

> [!NOTE]
> FrameScale AI is early software (v0.1). Linux is the most tested platform;
> the Windows and macOS builds come from CI and have seen less real-world use.
> Bug reports are very welcome.

## Features

**Processing pipeline**, in a fixed, sensible order. Turn on any combination:

| Stage | What it does |
|---|---|
| **Deinterlace** | Motion-adaptive BWDIF, at the same or double frame rate. The app points it out when a clip is interlaced. |
| **Stabilize** | Removes camera shake with vid.stab: one pass measures the camera's motion, then the render follows a smoothed path. Light, medium or strong. |
| **Denoise** | NAFNet for camera noise in live action; Real-CUGAN for anime and line art. Four strength levels. |
| **Upscale** | ×2, ×3 or ×4, or to a target size (1080p, 1440p, 4K) that the picture fills while keeping its shape: a 4:3 clip at 4K is 2880×2160. The default model, 2xLiveAction V1 by jcj83429, is made for film and live action: it cleans up compression but keeps skin texture and light grain. Its license is non-commercial, so it isn't in the installer: the app asks to download it (9 MB) before your first render. Real-ESRGAN General v3 is included: it suits noisy clips and VHS better, has a noise-removal slider, and may be used for commercial work. x4+ is the heaviest, and runs its ×2 sibling at ×2. There are models for anime too, and you can import your own (see [Models](#models)). **AI strength** mixes the AI's result with a plain Lanczos resize, for more natural faces. |
| **Face Fix** | Finds faces (YuNet) and restores them with CodeFormer, with a fidelity slider. CodeFormer (189 MB, non-commercial license) isn't in the installer: the app downloads it the first time you turn Face Fix on. |
| **Interpolate** | RIFE, by ×2, ×3 or ×4, to a target rate (30, 50, 60 or 120 fps, e.g. 24 → 60; NTSC clips get 59.94), or as slow motion (2×, 4× or 8× slower, without the sound). Frames are held, not morphed, across detected scene cuts. |

**Workflow**

- **Presets**: Restore VHS, Make it 4K, Smooth 60 fps, Anime to 4K and Slow
  motion, plus your own. The pipeline and output settings are remembered
  between launches.
- **Trim and crop**: render only part of a clip, and detect and cut off black
  bars (letterbox or pillarbox) so they aren't upscaled.
- **Live preview**: render 2 seconds of your exact pipeline on the GPU, with a
  progress bar and time remaining, then play it back in a split or
  side-by-side view. Scrub the source to choose the scene.
- **Before/after player** for finished renders: frame-aligned playback of the
  original and the result, split or side by side, with full-resolution frames
  when paused.
- **Render queue** with pause, resume and reordering. Jobs are written in
  4-second segments and journaled, so a crash or reboot resumes where it
  stopped instead of starting over.
- **Eco mode**: cap GPU load to a fixed duty cycle or hold a target
  temperature.
- Desktop notifications when a render finishes, and one-click open or reveal.
- **Updates**: off unless you turn them on (the app asks once). Then it checks
  GitHub once a day and installs a new release with one click.

**Output quality**

- HEVC 10-bit, AV1 10-bit or H.264 in MP4, MKV or MOV; ProRes 422 HQ / 4444 on
  macOS. Uses hardware encoders where available (NVENC, AMF, Quick Sync, VAAPI,
  VideoToolbox), with software x265 / SVT-AV1 / x264 as fallback.
- HDR10 and HLG are carried through, including HDR10's mastering-display and
  light-level (MaxCLL/MaxFALL) values with HEVC and AV1 output, and anamorphic
  (non-square pixel) video keeps its aspect ratio.
- Dolby Vision profile 8 (8.1, 8.2, 8.4) is kept, and profile 7 is converted to
  8.1, with HEVC output in MP4 or MKV; not with frame interpolation or slow
  motion. Profile 5 isn't supported.
- The full enhancement layer (FEL) of profile 7 UHD Blu-ray rips is merged into
  the picture before the AI models see it, so its extra detail and brightness
  end up in the result, whatever the output format.
- Audio, subtitles, chapters and metadata are carried over. Audio is copied
  bit-exact whenever the container accepts it.
- Existing files are never overwritten.

## Models

The models run on the GPU (with a CPU fallback). All but two ship with the app:
2xLiveActionV1 and CodeFormer are [licensed for non-commercial use](#license),
so the app downloads them when you first need them. Every download is pinned by
URL and SHA-256 in [`third_party/manifest.toml`](third_party/manifest.toml).
Models without an official ncnn export are converted from the official PyTorch
weights. The checkpoint's pickle is interpreted with an allow-list and never
executed ([`crates/fs-convert/src/pth.rs`](crates/fs-convert/src/pth.rs)).

**Your own models.** Upscale → **Import a model…** takes ESRGAN (RRDBNet,
including the "old" layout), Compact (SRVGGNetCompact) and SPAN upscalers as
`.pth` or `.safetensors`, such as many on [OpenModelDB](https://openmodeldb.info).
They're converted to ncnn with the same reader, so nothing in the file runs.
Other architectures (SwinIR, HAT, DAT…) are refused with a clear
message.

| Stage | Model | License |
|---|---|---|
| Denoise | [NAFNet](https://github.com/megvii-research/NAFNet) SIDD width-32 (real camera noise) | MIT |
| Denoise | [Real-CUGAN](https://github.com/bilibili/ailab) SE and Pro (anime) | MIT |
| Upscale | [2xLiveActionV1](https://github.com/jcj83429/upscaling/tree/main/2xLiveActionV1_SPAN) by [jcj83429](https://github.com/jcj83429) (default; film and live action) | **CC BY-NC-SA 4.0, non-commercial** |
| Upscale | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) General v3, x4plus, x2plus, x4plus-anime, AnimeVideo-v3 | BSD-3-Clause |
| Face Fix | [YuNet](https://github.com/opencv/opencv_zoo) face detector | MIT |
| Face Fix | [CodeFormer](https://github.com/sczhou/CodeFormer) | **S-Lab License 1.0, non-commercial** |
| Interpolate | [RIFE](https://github.com/hzwer/Practical-RIFE) 4.25 (default), 4.26, 4.22 lite, 4.6 | MIT |

## Performance

Measured on an AMD Radeon RX 9070 XT (Fedora 45, Mesa 26.3.3 RADV). The figures
cover inference plus CPU-side conversion, excluding decode and encode, with
every part of the picture computed. Renders skip the parts that don't change
from one frame to the next, so still shots go faster. Run
`cargo run --release -p fs-engine --features ncnn --example bench` to measure
your own hardware.

| Workload | Speed |
|---|---|
| 2xLiveAction V1 ×2, 1920×1080 → 3840×2160 | 11.6 fps |
| Real-ESRGAN General v3 ×2, 1920×1080 → 3840×2160 | 6.9 fps |
| Real-ESRGAN General v3 ×4, 960×540 → 3840×2160 | 16.4 fps |
| Real-ESR AnimeVideo-v3 ×2, 1920×1080 → 3840×2160 | 11.8 fps |
| Real-ESRGAN x4plus ×4, 960×540 → 3840×2160 | 1.3 fps |
| NAFNet denoise, 720×576 / 1920×1080 | 28.2 / 7.5 fps |
| Real-CUGAN SE denoise, 720×576 / 1920×1080 | 20.0 / 5.3 fps |
| RIFE 4.25 / 4.6, 1920×1080 | 15.1 / 16.7 fps |
| Face Fix (CodeFormer) | ≈0.2 s per face |

More measurements and the engineering notes behind them are in
[`docs/architecture/phase-3.md`](docs/architecture/phase-3.md).

## Installation

### System requirements

- **OS:** Windows 10/11 (x64), macOS 12+ (Apple Silicon or Intel), or a recent
  64-bit Linux desktop.
- **GPU:** any Vulkan-capable NVIDIA, AMD or Intel GPU, or a Mac through
  MoltenVK. More VRAM allows bigger tiles; 4 GB is comfortable. The CPU fallback
  works everywhere but is much slower. Keep your GPU driver up to date.
- **Disk:** about 1 GB for the app with its models, plus room for your renders.

### Download

Ready-made installers are on the **[Releases page](../../releases/latest)**.
Pick the file for your system:

| System | File |
|---|---|
| Windows 10/11 (x64) | `…_x64-setup.exe` |
| macOS, Apple Silicon (M1 and later) | `…_aarch64.dmg` |
| macOS, Intel | `…_x64.dmg` |
| Linux, any distribution | `…_amd64.AppImage` |
| Linux, Debian / Ubuntu | `…_amd64.deb` |
| Linux, Fedora / openSUSE | `…x86_64.rpm` |

On Windows you can also install it with [winget](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install --id FrameScale.FrameScaleAI -e
```

Each release also carries `ffmpeg-gpl-sources.tar`, the source code of the
bundled FFmpeg (a GPL requirement). You don't need it to run the app. How
releases are built and signed, and what the app sends over the network
(nothing, unless you ask): [code signing policy](https://framescale.org/code-signing-policy/).

**First run**

<details>
<summary><b>Windows</b></summary>

Run the `setup.exe`. It installs for your user only and needs no admin rights.
If Windows SmartScreen says "Windows protected your PC", that's because the
installer isn't code-signed yet: click **More info → Run anyway**.
</details>

<details>
<summary><b>macOS</b></summary>

The easiest way: paste this into **Terminal**. It downloads the right build for
your Mac, installs it into Applications and opens it
([what it does](site/install.sh)):

```sh
curl -fsSL https://framescale.org/install.sh | bash
```

Or install by hand: open the `.dmg` and drag **FrameScale AI** into
**Applications**. FrameScale isn't notarized by Apple (that needs a paid
developer account), so the first launch says it "can't be verified" or "is
damaged". Open **System Settings → Privacy & Security** and click
**Open Anyway**, or run once:

```sh
xattr -dr com.apple.quarantine "/Applications/FrameScale AI.app"
```
</details>

<details>
<summary><b>Linux</b></summary>

The easiest way, on any distribution: paste this into a terminal. It installs
the AppImage for your user, without a password, adds it to your app menu and
opens it ([what it does](site/install.sh)):

```sh
wget -qO- https://framescale.org/install.sh | bash
# or, if you don't have wget:
curl -fsSL https://framescale.org/install.sh | bash
```

To remove it again:

```sh
rm ~/.local/bin/framescale ~/.local/share/applications/"FrameScale AI.desktop" \
  ~/.local/share/icons/hicolor/*/apps/framescale.png
```

Or install by hand:

```sh
# AppImage (any distribution)
chmod +x FrameScale*.AppImage && ./FrameScale*.AppImage

# Debian / Ubuntu
sudo apt install ./FrameScale*.deb

# Fedora
sudo dnf install ./FrameScale*.rpm

# openSUSE (the package isn't signed)
sudo zypper install --allow-unsigned-rpm ./FrameScale*.rpm
```

Up to version 0.2.6, the `.deb` and `.rpm` can't be installed next to your
distribution's own `ffmpeg` package, and the `.rpm` not at all on openSUSE. Use
the one-line install there.

FrameScale needs a Vulkan driver: Mesa (`mesa-vulkan-drivers`) for AMD and
Intel, or NVIDIA's proprietary driver.
</details>

### Build from source

**1. Install the tools**

Everyone needs [Rust](https://rustup.rs) (the exact toolchain in
`rust-toolchain.toml` installs itself), [Node.js](https://nodejs.org) 22.12 or
newer, CMake and Git. Then enable pnpm, which Node ships with:

```sh
corepack enable
```

Plus, for your system:

<details>
<summary><b>Debian / Ubuntu</b></summary>

```sh
sudo apt install build-essential cmake git curl libwebkit2gtk-4.1-dev \
  libsoup-3.0-dev librsvg2-dev libayatana-appindicator3-dev patchelf
```
</details>

<details>
<summary><b>Fedora</b></summary>

```sh
sudo dnf install gcc-c++ cmake git curl webkit2gtk4.1-devel libsoup3-devel \
  librsvg2-devel libappindicator-gtk3-devel
```

On Fedora Atomic (Silverblue, Kinoite, Bazzite…), build inside a `toolbox`.
</details>

<details>
<summary><b>macOS</b></summary>

```sh
xcode-select --install
brew install cmake meson ninja nasm autoconf automake libtool pkg-config
```

FFmpeg is compiled from source on macOS, which is what the Homebrew tools are for.
</details>

<details>
<summary><b>Windows</b></summary>

Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
with the **Desktop development with C++** workload (it includes CMake),
[Git](https://git-scm.com), Node.js and
[PowerShell 7](https://aka.ms/powershell). WebView2 comes with Windows 11; on
Windows 10 the installer fetches it.
</details>

`cargo xtask doctor` checks that everything is in place.

**2. Get the code and its dependencies**

```sh
git clone https://github.com/seldin-puce/framescale.git framescale
cd framescale
pnpm install
cargo xtask setup
```

`cargo xtask setup` downloads about 1 GB: FFmpeg, the ncnn source and every AI
model. Each file is checked against its SHA-256 in
[`third_party/manifest.toml`](third_party/manifest.toml), and models without
an ncnn export are converted on the spot.

**3. Run or build**

```sh
pnpm dev     # run the app in development mode
pnpm build   # build an installer for your system
```

The first build compiles ncnn and glslang (about a minute on 12 threads).
Installers land in `target/release/bundle/` (`nsis/`, `dmg/`, `deb/`, `rpm/`,
`appimage/`).

Maintainers: signing, notarization, the updater and publishing releases are
covered in [`docs/build-and-release.md`](docs/build-and-release.md).

## Development

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace          # unit + integration tests
pnpm typecheck                  # UI
cargo xtask gen-types           # regenerate TS types after changing crates/fs-types
```

The integration tests use real binaries and models and skip themselves when
those are missing. To run them, set:

| Variable | Points to |
|---|---|
| `FS_FFMPEG`, `FS_FFPROBE` | `apps/desktop/src-tauri/binaries/ffmpeg-<triple>` / `ffprobe-<triple>` (on Linux `framescale-ffmpeg-…` / `framescale-ffprobe-…`) |
| `FS_WORKER` | `target/debug/fs-worker` |
| `FS_FACE_IMAGE` | a photo with one frontal face (Face Fix check) |

## Architecture

```mermaid
flowchart LR
    UI["React UI<br/>(Tauri webview)"] <-->|IPC| Host["Rust host<br/>queue · journal · previews"]
    Host -->|job plan| Worker
    subgraph Worker["fs-worker (one per job)"]
        direction LR
        Dec["FFmpeg decode"] --> Eng["ncnn on Vulkan<br/>denoise → upscale → face fix → interpolate"]
        Eng --> Enc["FFmpeg encode<br/>4 s segments"]
    end
    Enc --> Mux["concat + mux<br/>audio · subtitles · chapters"]
    Mux --> Out[("output file")]
```

- The UI never touches the GPU or the disk directly. It sends typed commands
  to the Rust host (`crates/fs-types` defines the contract and generates the
  TypeScript types).
- Each job runs in a separate **fs-worker** process. Frames stream from
  FFmpeg through the ncnn engine into an FFmpeg encoder over pipes, with no
  intermediate image files. A crashed worker can't take the app down, and the
  journal lets the job resume from its last finished segment.
- Large frames are processed in tiles. The tile size adapts to available VRAM
  and shrinks automatically on out-of-memory.

```
framescale/
├── apps/desktop/          Tauri app: React 19 UI (src/) and the Rust host (src-tauri/)
├── crates/
│   ├── fs-types           IPC and worker contract types (→ packages/ipc-types)
│   ├── fs-hw              GPU discovery, ranking and telemetry
│   ├── fs-media           ffprobe, FFmpeg command builders, muxing
│   ├── fs-proc            child-process supervision
│   ├── fs-journal         SQLite job journal
│   ├── fs-core            job runner, previews, before/after comparison
│   ├── fs-convert         PyTorch checkpoint → ncnn conversion (bundled and imported models)
│   ├── fs-engine          ncnn backend (C++ bridge, custom Vulkan layers), tiler
│   └── fs-worker          the per-job render process
├── packages/ipc-types/    generated TypeScript types
├── xtask/                 build tooling: setup, sidecars, models (incl. conversion), pinning
├── third_party/           pinned artifact manifest, macOS FFmpeg build script
└── docs/                  architecture notes, build and release guide
```

## Privacy

Your videos never leave your computer. FrameScale has no accounts, does no
cloud processing and collects no analytics. It goes online only when you ask:
to download the 2xLiveAction V1 upscaler or CodeFormer (for Face Fix), and to
check for updates (once a day if you turned that on, or when you click **Check
for updates**). An update check fetches the newest release's `latest.json` from
GitHub and sends nothing about you or your videos.

## Contributing

Bug reports, ideas and pull requests are welcome. Before opening a pull
request, please make sure `cargo fmt`, `cargo clippy -D warnings`,
`cargo test --workspace` and `pnpm typecheck` all pass. New third-party
artifacts (models, binaries) must be pinned in
[`third_party/manifest.toml`](third_party/manifest.toml) with their license
and listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Support the project

FrameScale AI is free and stays fully featured for everyone. If it saves you
time, you can buy me a coffee. Tips help pay for GPU test hardware (NVIDIA,
AMD, Intel, Apple) and new model support. Donations are optional and never
unlock anything.

<a href="https://ko-fi.com/A4P429YUDG" target="_blank"><img height="36" style="border:0px;height:36px;" src="https://storage.ko-fi.com/cdn/kofi6.png?v=6" alt="Buy Me a Coffee at ko-fi.com"></a>

## License

FrameScale AI is free software, licensed under the
[GNU General Public License v3.0 or later](LICENSE). You may use, study, share
and modify it; distributed modifications must stay under the GPL.

Bundled components keep their own licenses (FFmpeg GPL, ncnn BSD-3-Clause,
Real-ESRGAN BSD-3-Clause, NAFNet, Real-CUGAN, RIFE and YuNet MIT, …). See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

> [!IMPORTANT]
> **Two models are licensed for non-commercial use only:** 2xLiveAction V1
> (CC BY-NC-SA 4.0), the default upscaler, and CodeFormer (S-Lab License 1.0),
> which Face Fix uses. The GPL doesn't extend to them. They aren't in the
> installers, which are entirely open source: the app downloads each from its
> original source when you first need it, after showing the license.
>
> **For commercial work,** upscale with Real-ESRGAN General v3 or another of the
> included models, and leave Face Fix off.

## Acknowledgements

The default upscaler, [2xLiveActionV1](https://github.com/jcj83429/upscaling/tree/main/2xLiveActionV1_SPAN),
is the work of [jcj83429](https://github.com/jcj83429).

FrameScale AI also stands on the work of these projects:
[ncnn](https://github.com/Tencent/ncnn) ·
[FFmpeg](https://ffmpeg.org) ·
[Tauri](https://tauri.app) ·
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) ·
[Real-CUGAN](https://github.com/bilibili/ailab) ·
[NAFNet](https://github.com/megvii-research/NAFNet) ·
[Practical-RIFE](https://github.com/hzwer/Practical-RIFE) ·
[CodeFormer](https://github.com/sczhou/CodeFormer) ·
[SPAN](https://github.com/hongyuanyu/SPAN) ·
[YuNet / OpenCV Zoo](https://github.com/opencv/opencv_zoo).
Thanks also to nihui's `*-ncnn-vulkan` ports, TNTwise's RIFE conversions, and
FeiGeChuanShu's CodeFormer conversion for ncnn. Dolby Vision support builds on
quietvoid's [dolby_vision](https://github.com/quietvoid/dovi_tool) library, and
merging the FEL is ported from Chire's
[felbaker](https://github.com/bbeny123/felbaker), which derives from
[DoViBaker](https://github.com/erazortt/DoViBaker) by erazortt.
