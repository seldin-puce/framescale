# Third-Party Notices — FrameScale AI

FrameScale AI itself is licensed under the GNU General Public License v3.0 or
later (see LICENSE). It bundles the following third-party components, whose
own licenses apply to those components. This file ships inside the application bundle.

> Before the first release, replace this hand-maintained list with generated
> output (`cargo about` for Rust crates plus a pnpm license report) and keep
> this header.

## Executables shipped as separate programs (not linked)

| Component | Version | License | Notes |
|---|---|---|---|
| FFmpeg (`ffmpeg`, `ffprobe`) | 8.1.3 (macOS); n8.1.4-49-gaa9f7a5289 (Windows, Linux) | GPL-3.0-or-later (built with `--enable-gpl --enable-version3`) | Unmodified upstream source: https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz. Build configuration is printed by `ffmpeg -buildconf`. Windows/Linux builds: FFmpeg-Builds by BtbN (GPL variant, `autobuild-2026-12-27-12-42`). macOS: `third_party/ffmpeg/build-macos.sh`. Corresponding source is attached to each release. |
| x265 (inside FFmpeg) | 4.2 (macOS); BtbN's pinned build elsewhere | GPL-2.0-or-later | https://download.videolan.org/videolan/x265/ |
| x264 (inside FFmpeg, Windows/Linux) | BtbN's pinned build | GPL-2.0-or-later | https://code.videolan.org/videolan/x264 |
| SVT-AV1 (inside FFmpeg) | 4.3.0 | BSD-3-Clause-Clear + AOM Patent License 1.0 | |
| dav1d (inside FFmpeg) | 1.5.4 | BSD-2-Clause | |
| zimg (inside FFmpeg) | 3.0.6 | WTFPL | |
| vid.stab (inside FFmpeg) | 1.1.1 (macOS); BtbN's pinned build elsewhere | GPL-2.0-or-later | https://github.com/georgmartius/vid.stab |

## Libraries linked into FrameScale binaries

| Component | Version | License |
|---|---|---|
| ncnn | 20261020 | BSD-3-Clause |
| MoltenVK (macOS) | 1.4.2 | Apache-2.0 |
| Tauri and its plugins | 2.x | Apache-2.0 OR MIT |
| SQLite (via rusqlite, bundled) | — | Public Domain |
| `rife.Warp` Vulkan shader (adapted, in fs-engine) | — | MIT, © 2020 nihui (rife-ncnn-vulkan) |
| `dolby_vision` | 3.5.0 | MIT, © quietvoid (https://github.com/quietvoid/dovi_tool) |
| Dolby Vision FEL composition (ported to Rust, in fs-dovi) | — | GPL-3.0-or-later, © 2026 Chire (https://github.com/bbeny123/felbaker), derived from DoViBaker by erazortt, GPL-3.0 (https://github.com/erazortt/DoViBaker) |

## Bundled AI models

| Model | License | Source |
|---|---|---|
| Real-ESRGAN (x4plus, x4plus-anime, animevideov3) | BSD-3-Clause | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN General v3 (realesr-general-x4v3 + wdn), converted to ncnn at build time from the official v0.2.5.0 weights | BSD-3-Clause, © 2021 Xintao Wang | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN x2plus (RealESRGAN_x2plus), converted to ncnn at build time from the official v0.2.1 weights | BSD-3-Clause, © 2021 Xintao Wang | https://github.com/xinntao/Real-ESRGAN |
| Real-CUGAN (se, pro) | MIT | https://github.com/bilibili/ailab / nihui/realcugan-ncnn-vulkan |
| NAFNet-SIDD-width32, converted to ncnn at build time | MIT, © 2022 megvii-model (its LICENSE, shipped in `models/nafnet/`, also carries BasicSR's Apache-2.0 notice) | https://github.com/megvii-research/NAFNet (weights via huggingface.co/nyanko7/nafnet-models, SHA-256 pinned) |
| RIFE 4.6, 4.22 lite, 4.25, 4.26 | MIT, © 2021 hzwer (weights); ncnn conversions MIT, © 2020 nihui | https://github.com/hzwer/Practical-RIFE / nihui/rife-ncnn-vulkan / TNTwise/rife-ncnn-vulkan (commit `13338e3`) |
| YuNet face detector (2023mar), ncnn conversion | MIT, © 2020 Shiqi Yu | https://github.com/opencv/opencv_zoo / huggingface.co/lightcella/face-pipeline-ncnn |
| CodeFormer (face restoration), ncnn conversion | **S-Lab License 1.0: non-commercial use only**, © 2022 S-Lab | https://github.com/sczhou/CodeFormer (weights) / https://github.com/FeiGeChuanShu/CodeFormer-ncnn (ncnn conversion, commit `cfe0fe2`) |
| 2xLiveActionV1 (default upscaler, SPAN architecture) | **CC BY-NC-SA 4.0: non-commercial use only**, by jcj83429 | https://github.com/jcj83429/upscaling (commit `f73a3a0`) |

### 2xLiveActionV1 is for non-commercial use only

Like CodeFormer (below), it is **not part of the installers**, although it is
the app's default upscaler. Before the first render that needs it, the app
shows the license and asks: if the user agrees, it downloads the author's
checkpoint and README from the original repository, pinned by URL and SHA-256 in
`third_party/manifest.toml`, into its data folder
(`models/liveaction-v1/`). There the app converts the checkpoint to ncnn's file
format; the weights' values don't change, apart from adding up the parts of
each convolution that training keeps separate. License:
https://creativecommons.org/licenses/by-nc-sa/4.0/

### CodeFormer is for non-commercial use only

CodeFormer isn't freely licensed either, so it is **not
part of the installers**. When the user first turns Face Fix on, the app shows
this license and, if they agree, downloads the weights (the ncnn conversion)
from their original repositories, pinned by URL and SHA-256 in
`third_party/manifest.toml`, into its data folder (`models/codeformer/`, with
the license as `LICENSE`). They may be used for non-commercial purposes only.
The GPL covers FrameScale's own code, not these weights. The conversion
repository states no license of its own. The license:

```text
S-Lab License 1.0

Copyright 2022 S-Lab

Redistribution and use for non-commercial purpose in source and 
binary forms, with or without modification, are permitted provided 
that the following conditions are met:

1. Redistributions of source code must retain the above copyright 
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright 
   notice, this list of conditions and the following disclaimer in 
   the documentation and/or other materials provided with the 
   distribution.

3. Neither the name of the copyright holder nor the names of its 
   contributors may be used to endorse or promote products derived 
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS 
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT 
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR 
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT 
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, 
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT 
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, 
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY 
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT 
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE 
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

In the event that redistribution and/or use for commercial purpose in 
source or binary forms, with or without modification is required, 
please contact the contributor(s) of the work.
```
