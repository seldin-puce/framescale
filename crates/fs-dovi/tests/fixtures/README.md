# Test fixtures

`fel.mkv`: a synthetic Dolby Vision profile 7 clip with a full enhancement
layer, made for these tests (72 frames, 24000/1001 fps, B-frames, a keyframe
every 24 frames, one track). The base layer is 256x144, the enhancement layer
128x72, both 10-bit HEVC (x265, CRF 4) showing 4x2 flat patches. Everything
changes from frame to frame, so a mismatch shows up. For frame `n`, 10-bit:

| | Patches, left to right, top row first |
|---|---|
| Base Y (`b` = 40 · (n mod 5)) | 200, 300 + b, 400, 700 / 600, 250 + b, 480, 850 |
| Base U | 512, 512, 512, 512 / 600, 512, 512, 440 |
| Base V | 512, 512, 512, 512 / 450, 512, 560, 512 |
| Enhancement Y − 512 (`r` = 32 · (n mod 7) − 96) | 0, 0, r, 0 / 0, r, 0, −100 |
| Enhancement U − 512 | 0, 0, 0, 0 / 0, 0, 60, 0 |
| Enhancement V − 512 | 0, 0, 0, 0 / 0, 0, 0, −60 |

The metadata's curves, with values from 0 to 1 and `o` = 12 · (n mod 3) / 1024:
Y' = o + Y below 0.5, else o − 0.075 + 1.15 Y; U' = U; V' = V + 0.1 Y − 0.05
(MMR). Dead zone 1/256; one enhancement-layer step adds 4112 / 2^23 to Y and
2056 / 2^23 to U and V. Level 1 `max_pq` is 2500 + n. The base layer's HDR10
values are 1000 nits, MaxCLL 1000 and MaxFALL 400; the metadata's (level 6)
4000 nits, 3200 and 640.

`regular.mkv`: HEVC Main10 256x144 PQ with Dolby Vision profile 8.1 RPUs
(259 frames, with B-frames), from dovi_tool:
<https://github.com/quietvoid/dovi_tool/blob/main/assets/hevc_tests/regular.mkv>

`regular.mkv` is distributed under dovi_tool's license:

```text
MIT License

Copyright (c) 2026 quietvoid

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
