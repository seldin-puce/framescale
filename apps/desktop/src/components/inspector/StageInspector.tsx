import type { StageKind } from "@framescale/ipc-types";
import { ExternalLink, FileUp, LoaderCircle, Trash2 } from "lucide-react";
import { backend } from "@/ipc";
import { LINKS } from "@/lib/links";
import { COMING_SOON, CUSTOM_PREFIX, GENERAL_V3, MODELS, SIZE_PRESETS, useApp, type SizePreset, type StageState } from "@/stores/app";
import { Segmented } from "../ui/Segmented";
import { STAGE_META } from "./PipelineChain";

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-[11px] text-fg-muted">{label}</span>
      {children}
    </label>
  );
}

const selectCls =
  "w-full rounded-sm border border-border-strong bg-black/30 px-2 py-1.5 text-xs text-fg outline-none focus:border-accent";

export function StageInspector() {
  const kind = useApp((s) => s.selectedStage);
  const s = useApp((st) => st.stages[kind]);
  const setStage = useApp((st) => st.setStage);
  const set = (patch: Partial<StageState>) => setStage(kind, patch);
  const faceReady = useApp((st) => st.faceModel.status?.installed ?? false);
  const customModels = useApp((st) => st.customModels);
  const custom = customModels.find((m) => m.id === s.model);

  return (
    <div className="flex flex-col gap-2.5">
      <div className="text-[13px] font-medium">{STAGE_META[kind].label}</div>
      {COMING_SOON.has(kind) && (
        <p className="rounded-sm bg-white/4 px-2 py-1.5 text-[11px] leading-relaxed text-fg-muted ring-1 ring-border">
          Coming soon: this stage's model runtime ships in an upcoming update.
        </p>
      )}
      {kind !== "deinterlace" && kind !== "faceFix" && kind !== "stabilize" && !COMING_SOON.has(kind) && (
        <Field label="Model">
          <select className={selectCls} value={s.model} onChange={(e) => set({ model: e.target.value })}>
            {MODELS[kind as StageKind].map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
            {kind === "upscale" && customModels.length > 0 && (
              <optgroup label="Imported">
                {customModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.arch} ×{m.scale})
                  </option>
                ))}
              </optgroup>
            )}
          </select>
        </Field>
      )}
      {kind === "upscale" && <ImportModel />}
      {kind === "upscale" && custom && (
        <p className="text-[10px] leading-snug text-fg-subtle">
          Imported from {custom.source}. It makes ×{custom.scale}
          {custom.scale === 4 ? "; ×2 and ×3 are downscaled from it on the GPU" : "; other sizes are finished by ordinary resizing"}.
        </p>
      )}
      {kind === "upscale" && <UpscaleSize s={s} set={set} />}
      {kind === "upscale" && s.model === GENERAL_V3 && (
        <Field label={`Noise removal · ${Math.round(s.denoise * 100)}%`}>
          <input type="range" min={0} max={1} step={0.05} value={s.denoise} onChange={(e) => set({ denoise: Number(e.target.value) })}
            className="accent-accent" aria-describedby="general-denoise-help" />
          <span id="general-denoise-help" className="text-[10px] leading-snug text-fg-subtle">
            Lower keeps film grain and fine texture; higher cleans noise but smooths more. 50% is Real-ESRGAN's default.
          </span>
        </Field>
      )}
      {kind === "denoise" && (
        <Field label="Strength">
          {/* Real-CUGAN variants: SE has conservative + denoise 1x/2x/3x; Pro has conservative + 3x. */}
          {s.model === "realcugan-pro" ? (
            <Segmented ariaLabel="Denoise strength" value={s.strength >= 2 ? "3" : "0"} onChange={(v) => set({ strength: Number(v) as 0 | 3 })}
              options={[{ value: "0", label: "Gentle" }, { value: "3", label: "Strong" }]} />
          ) : (
            <Segmented ariaLabel="Denoise strength" value={String(s.strength)} onChange={(v) => set({ strength: Number(v) as 0 | 1 | 2 | 3 })}
              options={[{ value: "0", label: "Gentle" }, { value: "1", label: "Low" }, { value: "2", label: "Medium" }, { value: "3", label: "Strong" }]} />
          )}
          <span className="text-[10px] leading-snug text-fg-subtle">
            {s.model === "nafnet-sidd"
              ? "Trained on real camera noise. Lower levels mix back more of the original grain; Strong uses the network's full result."
              : "Gentle restores without smoothing grain. Real-CUGAN is trained on anime and line art; on live action, NAFNet usually fits better."}
          </span>
        </Field>
      )}
      {kind === "stabilize" && <StabilizeOptions s={s} set={set} />}
      {kind === "deinterlace" && (
        <Field label="Output">
          <Segmented ariaLabel="Deinterlace output" value={s.sendField ? "field" : "frame"} onChange={(v) => set({ sendField: v === "field" })}
            options={[{ value: "field", label: "Double rate" }, { value: "frame", label: "Same rate" }]} />
        </Field>
      )}
      {kind === "interpolate" && (
        <>
          <FrameRateOptions s={s} set={set} />
          <Field label={`Scene-cut sensitivity · ${s.sceneThreshold}`}>
            <input type="range" min={4} max={30} value={s.sceneThreshold} onChange={(e) => set({ sceneThreshold: Number(e.target.value) })}
              className="accent-accent" aria-describedby="scene-help" />
            <span id="scene-help" className="text-[10px] leading-snug text-fg-subtle">
              Frames are held, not morphed, across detected hard cuts. Lower values catch more cuts.
            </span>
          </Field>
        </>
      )}
      {kind === "faceFix" && <FaceModelPanel />}
      {kind === "faceFix" && faceReady && (
        <>
          <Field label={`Fidelity · ${s.fidelity.toFixed(2)}`}>
            <input type="range" min={0} max={1} step={0.05} value={s.fidelity} onChange={(e) => set({ fidelity: Number(e.target.value) })}
              className="accent-accent" aria-describedby="fidelity-help" />
            <span id="fidelity-help" className="text-[10px] leading-snug text-fg-subtle">
              Lower restores more strongly; higher stays closer to the original face. Faces are found automatically (YuNet).
            </span>
          </Field>
          <p className="text-[10px] leading-snug text-fg-subtle">
            CodeFormer is © S-Lab, NTU, licensed for non-commercial use only (S-Lab License 1.0).{" "}
            <button type="button" onClick={() => void backend.openExternal(LINKS.codeformer)} className="inline-flex items-center gap-0.5 text-accent hover:text-accent-hover">
              About CodeFormer <ExternalLink className="size-2.5" />
            </button>
          </p>
        </>
      )}
    </div>
  );
}

/** The size the selected clip would come out at, as the planner works it out (fs-media `fit_size`). */
function useTargetSummary(s: StageState): string | null {
  const info = useApp((st) => st.drafts.find((d) => d.path === st.selected)?.info ?? null);
  const crop = useApp((st) => st.drafts.find((d) => d.path === st.selected)?.crop ?? null);
  if (!info) return null;
  const v = info.video;
  const turned = v.rotation % 180 === 90;
  const w = crop?.width ?? (turned ? v.height : v.width);
  const h = crop?.height ?? (turned ? v.width : v.height);
  if (!s.size) return `${w}×${h} → ${w * s.scale}×${h * s.scale}`;
  const sar = v.sampleAspect.num > 0 && v.sampleAspect.den > 0 ? v.sampleAspect.num / v.sampleAspect.den : 1;
  const dw = w * sar;
  const t = SIZE_PRESETS[s.size];
  const [bw, bh] = dw >= h ? [t.width, t.height] : [t.height, t.width];
  const k = Math.min(bw / dw, bh / h);
  const even = (x: number, max: number) => Math.min(max, Math.max(2, Math.round(x / 2) * 2));
  const [ow, oh] = [even(dw * k, bw), even(h * k, bh)];
  if (ow * oh <= w * h) return `This clip is already ${w}×${h}: pick a bigger size.`;
  const need = Math.max(ow / w, oh / h);
  const ai = [2, 3, 4].find((x) => x * 1.03 >= need) ?? 4;
  return `${w}×${h} → AI ×${ai} → ${ow}×${oh}`;
}

function UpscaleSize({ s, set }: { s: StageState; set: (p: Partial<StageState>) => void }) {
  const summary = useTargetSummary(s);
  return (
    <Field label="Size">
      <Segmented
        ariaLabel="Scale or target size"
        value={s.size ? "size" : "scale"}
        onChange={(v) => set({ size: v === "size" ? "4k" : null })}
        options={[
          { value: "scale", label: "Multiply" },
          { value: "size", label: "Target size" },
        ]}
      />
      {s.size ? (
        <Segmented
          ariaLabel="Target size"
          value={s.size}
          onChange={(v) => set({ size: v as SizePreset })}
          options={(Object.keys(SIZE_PRESETS) as SizePreset[]).map((k) => ({ value: k, label: SIZE_PRESETS[k].label }))}
        />
      ) : (
        <Segmented
          ariaLabel="Upscale factor"
          value={String(s.scale)}
          onChange={(v) => set({ scale: Number(v) as 2 | 3 | 4 })}
          options={[
            { value: "2", label: "2×" },
            { value: "3", label: "3×" },
            { value: "4", label: "4×" },
          ]}
        />
      )}
      <span className="text-[10px] leading-snug text-fg-subtle">
        {s.size
          ? "The picture fills the size and keeps its shape: a 4:3 clip at 4K is 2880×2160. The AI picks ×2, ×3 or ×4; resizing finishes the exact size."
          : "Every side is multiplied."}
        {summary && <span className="mt-0.5 block font-mono text-fg-muted">{summary}</span>}
      </span>
    </Field>
  );
}

function FrameRateOptions({ s, set }: { s: StageState; set: (p: Partial<StageState>) => void }) {
  const info = useApp((st) => st.drafts.find((d) => d.path === st.selected)?.info ?? null);
  const src = info ? info.video.avgFrameRate.num / Math.max(1, info.video.avgFrameRate.den) : null;
  const ntsc = info ? info.video.avgFrameRate.den % 1001 === 0 : false;
  const out = src == null ? null : s.rateMode === "multiply" ? src * s.factor : s.rateMode === "fps" ? (ntsc ? (s.fps * 1000) / 1001 : s.fps) : src;
  const f = (x: number) => (Number.isInteger(x) ? String(x) : x.toFixed(2));
  return (
    <Field label="Frame rate">
      <Segmented
        ariaLabel="Frame-rate mode"
        value={s.rateMode}
        onChange={(v) => set({ rateMode: v })}
        options={[
          { value: "multiply", label: "Multiply" },
          { value: "fps", label: "Target fps" },
          { value: "slow", label: "Slow motion" },
        ]}
      />
      {s.rateMode === "multiply" && (
        <Segmented
          ariaLabel="Interpolation factor"
          value={String(s.factor)}
          onChange={(v) => set({ factor: Number(v) as 2 | 3 | 4 })}
          options={[
            { value: "2", label: "2×" },
            { value: "3", label: "3×" },
            { value: "4", label: "4×" },
          ]}
        />
      )}
      {s.rateMode === "fps" && (
        <Segmented
          ariaLabel="Target frame rate"
          value={String(s.fps)}
          onChange={(v) => set({ fps: Number(v) as 30 | 50 | 60 | 120 })}
          options={[30, 50, 60, 120].map((x) => ({ value: String(x), label: `${x}` }))}
        />
      )}
      {s.rateMode === "slow" && (
        <Segmented
          ariaLabel="Slow motion factor"
          value={String(s.slow)}
          onChange={(v) => set({ slow: Number(v) as 2 | 4 | 8 })}
          options={[2, 4, 8].map((x) => ({ value: String(x), label: `${x}× slower` }))}
        />
      )}
      <span className="text-[10px] leading-snug text-fg-subtle">
        {s.rateMode === "fps"
          ? "New frames are made between the originals to reach this rate. NTSC clips (23.976, 29.97) get the NTSC rate: 60 becomes 59.94."
          : s.rateMode === "slow"
            ? "The clip plays slower at its own frame rate, with new frames in between. The sound, subtitles and chapters are left out."
            : "Each second gets that many times the frames."}
        {src != null && out != null && (
          <span className="mt-0.5 block font-mono text-fg-muted">
            {f(src)} fps → {f(out)} fps{s.rateMode === "slow" ? `, ${s.slow}× longer` : ""}
            {s.rateMode === "fps" && out <= src + 0.01 ? " (not higher: pick another rate)" : ""}
          </span>
        )}
      </span>
    </Field>
  );
}

function StabilizeOptions({ s, set }: { s: StageState; set: (p: Partial<StageState>) => void }) {
  const available = useApp((st) => st.capabilities?.stabilize ?? true);
  if (!available) {
    return (
      <p className="rounded-sm bg-white/4 px-2 py-1.5 text-[11px] leading-relaxed text-fg-muted ring-1 ring-border">
        This copy of FrameScale's FFmpeg doesn't include vid.stab, so Stabilize isn't available here.
      </p>
    );
  }
  return (
    <Field label="Smoothing">
      <Segmented
        ariaLabel="Stabilization strength"
        value={String(Math.min(2, s.strength))}
        onChange={(v) => set({ strength: Number(v) as 0 | 1 | 2 })}
        options={[
          { value: "0", label: "Light" },
          { value: "1", label: "Medium" },
          { value: "2", label: "Strong" },
        ]}
      />
      <span className="text-[10px] leading-snug text-fg-subtle">
        Removes camera shake with vid.stab. FrameScale first measures the camera's motion through the clip (an extra pass), then
        follows a smoothed path, zooming in slightly to hide the moving edges. Stronger smoothing keeps intentional pans steadier but
        zooms more. Works in 8 bits, so it isn't meant for HDR clips.
      </span>
    </Field>
  );
}

/** Import an ESRGAN or Compact checkpoint, and remove the selected imported model. */
function ImportModel() {
  const importing = useApp((s) => s.importing);
  const importModel = useApp((s) => s.importModel);
  const model = useApp((s) => s.stages.upscale.model);
  const remove = useApp((s) => s.removeCustomModel);
  const desktop = backend.kind === "tauri";
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          disabled={importing != null}
          onClick={() => void importModel()}
          className="flex items-center gap-1 rounded-sm px-1.5 py-1 text-[11px] text-accent ring-1 ring-border hover:bg-white/4 hover:text-accent-hover disabled:opacity-60"
        >
          {importing ? <LoaderCircle className="size-3 animate-spin" /> : <FileUp className="size-3" />}
          {importing ? "Converting…" : "Import a model…"}
        </button>
        {model.startsWith(CUSTOM_PREFIX) && (
          <button
            type="button"
            onClick={() => void remove(model)}
            className="flex items-center gap-1 rounded-sm px-1.5 py-1 text-[11px] text-fg-muted hover:bg-white/4 hover:text-err"
          >
            <Trash2 className="size-3" /> Remove
          </button>
        )}
      </div>
      <span className="text-[10px] leading-snug text-fg-subtle">
        ESRGAN and Compact (SRVGG) models as .pth or .safetensors, e.g. from OpenModelDB. The file is read as data and never run
        {desktop ? "" : " (desktop app only)"}.
      </span>
    </div>
  );
}

const mb = (bytes: number) => Math.round(bytes / 1_000_000);

/** CodeFormer isn't in the installer (non-commercial license): ask, then download it once. */
function FaceModelPanel() {
  const { status, progress, error } = useApp((s) => s.faceModel);
  const download = useApp((s) => s.downloadFaceModel);
  const cancel = useApp((s) => s.cancelFaceModelDownload);
  if (status?.installed) return null;
  const size = status ? `${mb(status.bytes)} MB` : "about 190 MB";
  const licenseUrl = status?.licenseUrl || LINKS.codeformer;
  const pct = progress && progress.total > 0 ? Math.min(100, (progress.done / progress.total) * 100) : 0;
  return (
    <div className="flex flex-col gap-2 rounded-sm bg-white/4 p-2.5 ring-1 ring-border">
      <p className="text-[11px] leading-snug text-fg-muted">
        Face Fix uses <b className="text-fg">CodeFormer</b>, a separate {size} download. It's © S-Lab, NTU and free for{" "}
        <b className="text-fg">non-commercial use only</b> (S-Lab License 1.0), so it isn't part of the installer. It downloads
        once from GitHub and is checked against its published checksum.{" "}
        <button type="button" onClick={() => void backend.openExternal(licenseUrl)} className="inline-flex items-center gap-0.5 text-accent hover:text-accent-hover">
          License <ExternalLink className="size-2.5" />
        </button>
      </p>
      {progress ? (
        <div className="flex flex-col gap-1.5">
          <div className="h-1.5 overflow-hidden rounded-full bg-white/10" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}>
            <div className="h-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
          </div>
          <div className="flex items-center justify-between text-[10px] text-fg-subtle tabular">
            <span>
              Downloading · {mb(progress.done)} / {mb(progress.total)} MB
            </span>
            <button type="button" onClick={cancel} className="text-fg-muted hover:text-fg">
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => void download()}
          className="self-start rounded-sm bg-accent px-2.5 py-1 text-xs font-medium text-white hover:bg-accent-hover"
        >
          {error ? "Try again" : `Download CodeFormer (${size})`}
        </button>
      )}
      {error && <p className="text-[10px] leading-snug text-err">{error}</p>}
    </div>
  );
}
