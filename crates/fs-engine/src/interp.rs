//! Frame-rate conversion that never morphs across hard cuts.
//!
//! The output runs `p/q` times as many frames as the input (×2 is 2/1,
//! 23.976 → 59.94 is 5/2). Output frame `j` sits at input position
//! `j·q/p`; input frame `n` owns the output frames whose position falls in
//! `[n, n + 1)`, so each one is frame `n` itself (position exactly `n`) or a
//! blend of `n` and `n + 1` at `t` = position − `n`. The mapping depends only
//! on `n`, so a render resumed at any segment produces the same frames.
//!
//! At a cut the in-between frames are *copies of frame n*: RIFE would
//! otherwise hallucinate a cross-dissolve "morph" between two unrelated
//! shots. After the last frame the copies keep the count at
//! `ceil(N·p/q)`, so A/V sync holds.

use std::collections::BTreeSet;

/// Mean-luma-difference threshold for the fallback cut detector.
pub const FALLBACK_CUT_THRESHOLD: f32 = 0.30;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Synth {
    /// The input frame itself.
    Source,
    /// Interpolate at `t ∈ (0, 1)`.
    Blend(f32),
    /// Repeat the earlier frame (scene cut, or end of stream).
    Hold,
}

#[derive(Debug, Clone)]
pub struct Scheduler {
    /// Output frames per input frame: `p / q`.
    p: u64,
    q: u64,
    cuts: BTreeSet<u64>,
}

impl Scheduler {
    /// `cuts`: frame indices `j` where a cut lies between `j − 1` and `j`.
    pub fn new(factor: u32, cuts: impl IntoIterator<Item = u64>) -> Self {
        Self::ratio(u64::from(factor.max(1)), 1, cuts)
    }

    /// `p/q` output frames per input frame (`q` ≥ 1).
    pub fn ratio(p: u64, q: u64, cuts: impl IntoIterator<Item = u64>) -> Self {
        let (p, q) = (p.max(1), q.max(1));
        let g = gcd(p, q);
        Self {
            p: p / g,
            q: q / g,
            cuts: cuts.into_iter().collect(),
        }
    }

    /// Whether any output frame is made between two input frames.
    pub fn synthesizes(&self) -> bool {
        self.q != 1 || self.p > 1
    }

    pub fn is_cut(&self, next_index: u64) -> bool {
        self.cuts.contains(&next_index)
    }

    /// First output frame at or after input position `n`: ceil(n·p/q).
    fn first_out(&self, n: u64) -> u128 {
        (u128::from(n) * u128::from(self.p)).div_ceil(u128::from(self.q))
    }

    /// Output frames in total for `frames` input frames.
    pub fn output_frames(&self, frames: u64) -> u64 {
        self.first_out(frames) as u64
    }

    /// Positions `t ∈ [0, 1)` of the output frames input frame `n` owns.
    fn positions(&self, n: u64) -> impl Iterator<Item = f32> + '_ {
        let (p, q) = (u128::from(self.p), u128::from(self.q));
        let base = u128::from(n) * p;
        (self.first_out(n)..self.first_out(n + 1))
            .map(move |j| ((j * q - base) as f64 / p as f64) as f32)
    }

    /// The output frames input frame `n` owns. `next` is whether frame
    /// `n + 1` exists; `pixel_cut` is the fallback detector's verdict for
    /// the pair (only asked for when it matters).
    pub fn frames(&self, n: u64, next: bool, pixel_cut: impl FnOnce() -> bool) -> Vec<Synth> {
        let mut out: Vec<Synth> = self
            .positions(n)
            .map(|t| {
                if t == 0.0 {
                    Synth::Source
                } else {
                    Synth::Blend(t)
                }
            })
            .collect();
        let blends = out.iter().any(|s| matches!(s, Synth::Blend(_)));
        if blends && (!next || self.is_cut(n + 1) || pixel_cut()) {
            for s in &mut out {
                if matches!(s, Synth::Blend(_)) {
                    *s = Synth::Hold;
                }
            }
        }
        out
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Synth::*;

    #[test]
    fn never_blends_across_a_cut() {
        let s = Scheduler::new(4, [48]);
        assert_eq!(
            s.frames(10, true, || false),
            vec![Source, Blend(0.25), Blend(0.5), Blend(0.75)]
        );
        assert_eq!(
            s.frames(47, true, || false),
            vec![Source, Hold, Hold, Hold],
            "cut between 47 and 48"
        );
        assert_eq!(s.frames(48, true, || false).len(), 4);
        assert_eq!(
            s.frames(20, true, || true),
            vec![Source, Hold, Hold, Hold],
            "pixel-difference backstop"
        );
        assert_eq!(
            s.frames(99, false, || false),
            vec![Source, Hold, Hold, Hold]
        );
        assert_eq!(s.output_frames(100), 400);
    }

    #[test]
    fn factor_one_is_identity() {
        let s = Scheduler::new(1, []);
        assert!(!s.synthesizes());
        assert_eq!(s.frames(0, true, || unreachable!()), vec![Source]);
        assert_eq!(s.frames(7, false, || unreachable!()), vec![Source]);
    }

    #[test]
    fn fractional_ratios_resample_evenly() {
        // 23.976 → 59.94: ×5/2. Frame 0 owns 0, 0.4, 0.8; frame 1 owns 1.2, 1.6.
        let s = Scheduler::ratio(5, 2, []);
        let close = |got: Vec<Synth>, want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{got:?}");
            for (g, w) in got.iter().zip(want) {
                match g {
                    Source => assert_eq!(*w, 0.0),
                    Blend(t) => assert!((t - w).abs() < 1e-6, "{t} vs {w}"),
                    Hold => panic!("hold"),
                }
            }
        };
        close(s.frames(0, true, || false), &[0.0, 0.4, 0.8]);
        close(s.frames(1, true, || false), &[0.2, 0.6]);
        close(s.frames(2, true, || false), &[0.0, 0.4, 0.8]);
        // Every output frame is owned exactly once: 100 → 250.
        let total: usize = (0..100).map(|n| s.frames(n, true, || false).len()).sum();
        assert_eq!(total as u64, s.output_frames(100));
        assert_eq!(s.output_frames(100), 250);
        assert_eq!(s.output_frames(101), 253);
        // PAL 25 → 60: ×12/5, and 29.97 → 50: ×1001/600.
        let pal = Scheduler::ratio(60, 25, []);
        assert_eq!(pal.output_frames(25), 60);
        let odd = Scheduler::ratio(50 * 1001, 30_000, []);
        let total: usize = (0..30_000)
            .map(|n| odd.frames(n, true, || false).len())
            .sum();
        assert_eq!(total as u64, 50_050);
        // Resuming mid-clip gives the same frames: the mapping is per index.
        assert_eq!(
            s.frames(1, true, || false),
            Scheduler::ratio(10, 4, []).frames(1, true, || false)
        );
    }

    #[test]
    fn the_cut_detector_runs_only_when_a_blend_is_due() {
        // ×5/2: frame 1 owns no position 0 frame, frame 2 owns one plus blends.
        let s = Scheduler::ratio(5, 2, []);
        assert_eq!(s.frames(1, true, || true), vec![Hold, Hold]);
        let s = Scheduler::new(1, []);
        let mut asked = false;
        let _ = s.frames(3, true, || {
            asked = true;
            true
        });
        assert!(!asked);
    }
}
