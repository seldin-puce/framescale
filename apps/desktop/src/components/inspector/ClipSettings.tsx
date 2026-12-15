import { LoaderCircle, Scissors, ScanSearch, X } from "lucide-react";
import { useEffect, useState } from "react";
import { duration as fmtDuration, timecode } from "@/lib/format";
import { useApp } from "@/stores/app";

/** "1:05.5", "65.5", "1:02:03" → seconds; null if it isn't a time. */
export function parseTime(text: string): number | null {
  const parts = text.trim().split(":").map((p) => p.trim());
  if (parts.length === 0 || parts.length > 3 || parts.some((p) => !/^\d+(\.\d*)?$/.test(p))) return null;
  return parts.reduce((acc, p) => acc * 60 + Number(p), 0);
}

function TimeField({ label, value, min, max, onCommit }: { label: string; value: number; min: number; max: number; onCommit: (s: number) => void }) {
  const [text, setText] = useState(timecode(value));
  useEffect(() => setText(timecode(value)), [value]);
  const commit = () => {
    const v = parseTime(text);
    if (v == null) {
      setText(timecode(value));
      return;
    }
    const c = Math.min(max, Math.max(min, v));
    setText(timecode(c));
    if (Math.abs(c - value) > 1e-6) onCommit(c);
  };
  return (
    <label className="flex min-w-0 flex-1 flex-col gap-0.5">
      <span className="text-[10px] text-fg-subtle">{label}</span>
      <input
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
        aria-label={`${label} time`}
        className="w-full rounded-sm border border-border-strong bg-black/30 px-2 py-1 font-mono text-xs text-fg outline-none focus:border-accent"
      />
    </label>
  );
}

const smallBtn =
  "flex items-center gap-1 rounded-sm px-1.5 py-1 text-[11px] text-fg-muted ring-1 ring-border hover:bg-white/4 hover:text-fg disabled:opacity-40";

/** Trim and crop for the selected clip (before it's queued). */
export function ClipSettings() {
  const draft = useApp((s) => s.drafts.find((d) => d.path === s.selected));
  const marker = useApp((s) => s.marker);
  const setTrim = useApp((s) => s.setTrim);
  const detectCrop = useApp((s) => s.detectCrop);
  const setCrop = useApp((s) => s.setCrop);

  if (!draft) return <p className="text-[11px] leading-snug text-fg-subtle">Select a clip that isn't queued yet to trim or crop it.</p>;
  const info = draft.info;
  if (!info) return <p className="text-[11px] text-fg-subtle">{draft.error ? "FrameScale can't read this clip." : "Reading the clip…"}</p>;

  const dur = info.durationS;
  const start = draft.trim?.startS ?? 0;
  const end = draft.trim?.endS ?? dur;
  const commit = (a: number, b: number) => setTrim(draft.path, a <= 0.001 && b >= dur - 0.001 ? null : { startS: a, endS: b });
  const setIn = (a: number) => {
    const s = Math.min(Math.max(0, a), dur - 0.1);
    commit(s, end - s >= 0.1 ? end : dur);
  };
  const setOut = (b: number) => {
    const e = Math.min(Math.max(0.1, b), dur);
    commit(e - start >= 0.1 ? start : 0, e);
  };

  const v = info.video;
  const turned = v.rotation % 180 === 90;
  const fw = turned ? v.height : v.width;
  const fh = turned ? v.width : v.height;
  const crop = draft.crop ?? null;
  const bars = crop
    ? (
        [
          ["top", crop.y],
          ["bottom", fh - crop.y - crop.height],
          ["left", crop.x],
          ["right", fw - crop.x - crop.width],
        ] as const
      ).filter(([, px]) => px > 0)
    : [];

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1 text-[11px] text-fg-muted">
            <Scissors className="size-3" /> Trim
          </span>
          <span className="tabular font-mono text-[10px] text-fg-subtle">
            {draft.trim ? `${fmtDuration(end - start)} of ${fmtDuration(dur)}` : `Whole clip · ${fmtDuration(dur)}`}
          </span>
        </div>
        <div className="flex gap-1.5">
          <TimeField label="In" value={start} min={0} max={Math.max(0, dur - 0.1)} onCommit={setIn} />
          <TimeField label="Out" value={end} min={0.1} max={dur} onCommit={setOut} />
        </div>
        <div className="flex flex-wrap gap-1">
          <button type="button" className={smallBtn} onClick={() => setIn(marker)}>
            In at marker
          </button>
          <button type="button" className={smallBtn} onClick={() => setOut(marker)}>
            Out at marker
          </button>
          {draft.trim && (
            <button type="button" className={smallBtn} onClick={() => setTrim(draft.path, null)}>
              <X className="size-3" /> Whole clip
            </button>
          )}
        </div>
      </div>

      <div className="flex flex-col gap-1.5">
        <span className="text-[11px] text-fg-muted">Crop</span>
        {crop ? (
          <div className="flex items-start justify-between gap-2 rounded-sm bg-white/4 px-2 py-1.5 ring-1 ring-border">
            <span className="text-[11px] leading-snug text-fg-muted">
              <span className="font-mono text-fg">
                {fw}×{fh} → {crop.width}×{crop.height}
              </span>
              <span className="block text-[10px] text-fg-subtle">
                Black bars removed: {bars.map(([side, px]) => `${px} px ${side}`).join(", ")}. The upscale works on the picture only.
              </span>
            </span>
            <button type="button" className={smallBtn} onClick={() => setCrop(draft.path, null)}>
              <X className="size-3" /> Remove
            </button>
          </div>
        ) : (
          <div className="flex flex-col gap-1">
            <button
              type="button"
              className={`${smallBtn} self-start`}
              disabled={draft.cropState === "detecting"}
              onClick={() => void detectCrop(draft.path)}
            >
              {draft.cropState === "detecting" ? <LoaderCircle className="size-3 animate-spin" /> : <ScanSearch className="size-3" />}
              {draft.cropState === "detecting" ? "Looking for black bars…" : "Detect black bars"}
            </button>
            <span className="text-[10px] leading-snug text-fg-subtle">
              {draft.cropState === "none"
                ? "No black bars found: the picture fills the frame."
                : "Letterboxed and pillarboxed clips: samples five points of the clip and cuts the bars off, so they aren't upscaled."}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
