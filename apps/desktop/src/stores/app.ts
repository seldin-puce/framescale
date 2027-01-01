import type {
  Container,
  Crop,
  EcoMode,
  FrameRate,
  JobEvent,
  JobId,
  JobProgress,
  JobSpec,
  JobSummary,
  MediaInfo,
  ModelStatus,
  DownloadProgress,
  OutputSize,
  PipelineSpec,
  PreviewProgress,
  PreviewResult,
  StageConfig,
  StageKind,
  Trim,
  VideoCodec,
} from "@framescale/ipc-types";
import { create } from "zustand";
import { backend, isCmdError, type Capabilities, type CustomModel, type HardwareInfo, type UpdateInfo } from "@/ipc";
import { outputPathFor } from "@/lib/format";
import { runPool } from "@/lib/pool";
import { loadPresets, savePresets, type Preset } from "@/lib/presets";
import { supportNudge } from "@/lib/support";

/* ------------------------------------------------------------------------- */
/* Pipeline model (UI-side); converted to the Rust `PipelineSpec` on submit.  */
/* ------------------------------------------------------------------------- */

export type SizePreset = "1080p" | "1440p" | "4k";

/** Target sizes: the picture is fitted inside, keeping its shape. */
export const SIZE_PRESETS: Record<SizePreset, OutputSize & { label: string }> = {
  "1080p": { width: 1920, height: 1080, label: "1080p" },
  "1440p": { width: 2560, height: 1440, label: "1440p" },
  "4k": { width: 3840, height: 2160, label: "4K" },
};

export interface StageState {
  enabled: boolean;
  model: string;
  scale: 2 | 3 | 4;
  /** Upscale to fit a size instead of by `scale`. */
  size: SizePreset | null;
  /** Upscale with Real-ESRGAN General v3: noise removal 0–1 (blends its two checkpoints). */
  denoise: number;
  /** Upscale: share of the AI's result 0–1; the rest is a plain Lanczos resize. */
  aiStrength: number;
  strength: 0 | 1 | 2 | 3;
  fidelity: number;
  factor: 2 | 3 | 4;
  /** Interpolate: multiply the rate by `factor`, reach `fps`, or slow down by `slow`. */
  rateMode: "multiply" | "fps" | "slow";
  fps: 30 | 50 | 60 | 120;
  slow: 2 | 4 | 8;
  sceneThreshold: number;
  sendField: boolean;
}

/** Stages shown but not runnable yet (none right now). */
export const COMING_SOON: ReadonlySet<StageKind> = new Set<StageKind>();

/** Mirrors `Container::accepts` in fs-types: what FFmpeg can mux. */
export function containerAccepts(container: Container, codec: VideoCodec): boolean {
  if (container === "mov") return codec !== "av1";
  if (container === "mp4") return codec !== "proRes422Hq" && codec !== "proRes4444";
  return true;
}

/** Upscale model with a noise-removal blend. */
export const GENERAL_V3 = "realesr-general-x4v3";

export const STAGE_ORDER: StageKind[] = ["deinterlace", "stabilize", "denoise", "upscale", "faceFix", "interpolate"];

/** Prefix of imported upscale models' ids (`custom:<slug>`). */
export const CUSTOM_PREFIX = "custom:";

export const MODELS: Record<StageKind, { id: string; label: string }[]> = {
  deinterlace: [{ id: "bwdif", label: "BWDIF (motion adaptive)" }],
  stabilize: [{ id: "vidstab", label: "vid.stab" }],
  denoise: [
    { id: "nafnet-sidd", label: "NAFNet (live action, camera noise)" },
    { id: "realcugan-se", label: "Real-CUGAN SE (4 levels)" },
    { id: "realcugan-pro", label: "Real-CUGAN Pro (finer detail)" },
  ],
  upscale: [
    { id: "liveaction-v1", label: "2xLiveAction V1 (live action, keeps grain)" },
    { id: "realesr-general-x4v3", label: "Real-ESRGAN General v3 (live action, fast)" },
    // ×2 runs RealESRGAN_x2plus, ×3/×4 run x4plus (fs-engine resolve_sr).
    { id: "realesrgan-x4plus", label: "Real-ESRGAN x4+/x2+ (live action, slow)" },
    { id: "realesrgan-x4plus-anime", label: "Real-ESRGAN x4+ Anime" },
    { id: "realesr-animevideov3", label: "Real-ESR AnimeVideo v3 (fast)" },
  ],
  faceFix: [{ id: "codeformer", label: "CodeFormer" }],
  interpolate: [
    { id: "rife-v4.25", label: "RIFE 4.25 (recommended)" },
    { id: "rife-v4.26", label: "RIFE 4.26 (newest)" },
    { id: "rife-v4.22-lite", label: "RIFE 4.22 lite (lighter)" },
    { id: "rife-v4.6", label: "RIFE 4.6 (classic)" },
  ],
};

/** On-demand model id of Face Fix's CodeFormer (third_party/manifest.toml). */
export const FACE_MODEL = "codeformer";
/** The default upscaler, for film and live action (SPAN, ×2). On demand too. */
export const FILM_MODEL = "liveaction-v1";
/** Models that aren't in the installer: downloaded after the user agrees to their license. */
export type OnDemandModel = typeof FACE_MODEL | typeof FILM_MODEL;

export interface DownloadState {
  /** Null until the first check. */
  status: ModelStatus | null;
  /** Set while downloading. */
  progress: DownloadProgress | null;
  error: string | null;
}

export const defaults = (enabled: boolean, model: string): StageState => ({
  enabled,
  model,
  scale: 2,
  size: null,
  denoise: 0.5,
  aiStrength: 1,
  strength: 1,
  fidelity: 0.7,
  factor: 2,
  rateMode: "multiply",
  fps: 60,
  slow: 4,
  sceneThreshold: 10,
  sendField: true,
});

export const DEFAULT_STAGES: Record<StageKind, StageState> = {
  deinterlace: defaults(false, "bwdif"),
  stabilize: defaults(false, "vidstab"),
  denoise: defaults(false, "nafnet-sidd"),
  // Not in the installer: the first render asks (`waitingRender`).
  upscale: defaults(true, FILM_MODEL),
  faceFix: defaults(false, "codeformer"),
  interpolate: defaults(false, "rife-v4.25"),
};

export function toStageConfigs(stages: Record<StageKind, StageState>): StageConfig[] {
  const out: StageConfig[] = [];
  for (const kind of STAGE_ORDER) {
    const s = stages[kind];
    if (!s.enabled) continue;
    // Imported models: the host fills in where they live and their scale.
    const model = { id: s.model, path: null };
    switch (kind) {
      case "deinterlace":
        out.push({ kind, sendField: s.sendField });
        break;
      case "stabilize":
        out.push({ kind, strength: Math.min(2, s.strength) });
        break;
      case "denoise":
        out.push({ kind, model, strength: s.strength });
        break;
      case "upscale":
        out.push({
          kind,
          model,
          scale: s.scale,
          denoise: s.model === GENERAL_V3 ? s.denoise : null,
          ...(s.aiStrength < 1 ? { aiStrength: s.aiStrength } : {}),
        });
        break;
      case "faceFix":
        out.push({ kind, model, fidelity: s.fidelity });
        break;
      case "interpolate":
        out.push({ kind, model, factor: s.factor, sceneThreshold: s.sceneThreshold });
        break;
    }
  }
  return out;
}

export function toPipeline(stages: Record<StageKind, StageState>): PipelineSpec {
  const up = stages.upscale;
  const it = stages.interpolate;
  const frameRate: FrameRate = !it.enabled
    ? { mode: "multiply" }
    : it.rateMode === "fps"
      ? { mode: "fps", fps: it.fps }
      : it.rateMode === "slow"
        ? { mode: "slowMotion", factor: it.slow }
        : { mode: "multiply" };
  const size = up.enabled && up.size ? SIZE_PRESETS[up.size] : null;
  return {
    stages: toStageConfigs(stages),
    frameRate,
    ...(size ? { outputSize: { width: size.width, height: size.height } } : {}),
  };
}

/** `clip_framescale_<tag>`: what the render does, e.g. `4k_60fps`. */
export function outputTag(stages: Record<StageKind, StageState>): string {
  const parts: string[] = [];
  const up = stages.upscale;
  if (up.enabled) parts.push(up.size ?? `${up.scale}x`);
  const it = stages.interpolate;
  if (it.enabled) {
    parts.push(it.rateMode === "fps" ? `${it.fps}fps` : it.rateMode === "slow" ? `slowmo${it.slow}x` : `${it.factor}xfps`);
  }
  if (stages.stabilize.enabled) parts.push("stable");
  return parts.join("_") || "enhanced";
}

/* ------------------------------------------------------------------------- */

/** Encoders per codec family, hardware first (mirrors fs-media::encoders). */
export const CODEC_ENCODERS: Record<"hevc10" | "av1" | "h264", string[]> = {
  hevc10: ["hevc_nvenc", "hevc_amf", "hevc_qsv", "hevc_vaapi", "hevc_videotoolbox", "libx265", "libkvazaar"],
  av1: ["av1_nvenc", "av1_amf", "av1_qsv", "av1_vaapi", "libsvtav1"],
  h264: ["h264_nvenc", "h264_amf", "h264_qsv", "h264_vaapi", "h264_videotoolbox", "libx264", "libopenh264"],
};

export const hasHardware = (codec: keyof typeof CODEC_ENCODERS, usable: string[]) =>
  CODEC_ENCODERS[codec].some((e) => !e.startsWith("lib") && usable.includes(e));

/**
 * Best default: a hardware encoder if there is one (HEVC first, for player
 * compatibility), else x265 HEVC (plays everywhere), else SVT-AV1.
 */
export function preferredCodec(usable: string[]): VideoCodec {
  if (hasHardware("hevc10", usable)) return "hevc10";
  if (hasHardware("av1", usable)) return "av1";
  if (usable.includes("libx265")) return "hevc10";
  return "av1";
}

export interface Draft {
  path: string;
  info: MediaInfo | null;
  error: string | null;
  /** Render only this part. */
  trim?: Trim | null;
  /** Keep only this part of the picture (black bars removed). */
  crop?: Crop | null;
  /** Black-bar detection: running, or found nothing. */
  cropState?: "detecting" | "none" | null;
}

export interface UpdateState {
  /** Automatic checks: null until the user has been asked. */
  auto: boolean | null;
  current: string | null;
  available: UpdateInfo | null;
  checking: boolean;
  /** The last manual check found nothing newer. */
  upToDate: boolean;
  installing: DownloadProgress | null;
  error: string | null;
  /** The banner for this version was closed. */
  dismissed: boolean;
  /** Something else updates this copy (e.g. "Flatpak"): no prompt, no checks. */
  managed: string | null;
}

/** A preview render in flight: first a single frame, then the full 2 s. */
export interface PreviewRun extends PreviewProgress {
  phase: "first" | "full";
}

export interface PreviewState {
  status: "idle" | "rendering" | "ready" | "error";
  /** Source the preview belongs to (stale once the selection changes). */
  path: string | null;
  result: PreviewResult | null;
  error: string | null;
  /** A single-frame still is shown while the full 2 s renders. */
  refining: boolean;
  /** Progress of the render in flight; null when none runs. */
  run: PreviewRun | null;
}

/** What the user asked to render while the chosen upscaler isn't downloaded. */
export type WaitingRender = { kind: "preview"; atS: number } | { kind: "queue" };

/** Does a render have to wait for the upscaler's download? */
export const needsUpscaler = (s: Pick<AppStore, "stages" | "onDemand">) =>
  s.stages.upscale.enabled && s.stages.upscale.model === FILM_MODEL && s.onDemand[FILM_MODEL].status?.installed === false;

let previewToken = 0;

const OUTPUT_DIR_KEY = "framescale.outputDir";

function loadOutputDir(): string | null {
  try {
    return localStorage.getItem(OUTPUT_DIR_KEY);
  } catch {
    return null;
  }
}

export type CompareMode = "split" | "side" | "before" | "after";

export interface OutputState {
  codec: VideoCodec;
  container: Container;
  quality: number;
}

interface AppStore {
  hardware: HardwareInfo | null;
  drafts: Draft[];
  /** Added files still being read (ffprobe); `null` when none are. */
  adding: { done: number; total: number } | null;
  jobs: Record<JobId, JobSummary>;
  progress: Record<JobId, JobProgress>;
  warnings: Record<JobId, string[]>;
  selected: string | null; // job id or draft path
  stages: Record<StageKind, StageState>;
  selectedStage: StageKind;
  output: OutputState;
  /** The user picked output settings themselves: never auto-change them. */
  outputTouched: boolean;
  eco: EcoMode;
  compareMode: CompareMode;
  /** About / support dialog. */
  aboutOpen: boolean;
  /** The occasional, dismissible "Enjoying FrameScale?" line after a render. */
  nudge: boolean;
  /** Most recently finished job: drives the completion card and status bar. */
  completed: JobId | null;
  /** Card dismissed (the status bar keeps the link). */
  completedDismissed: boolean;
  /** Output folder; null = next to each source file. */
  outputDir: string | null;
  /** Start in-app comparison playback once this job's comparison is open. */
  autoplay: JobId | null;
  toast: { kind: "error" | "info"; message: string } | null;
  preview: PreviewState;
  /** CodeFormer and 2xLiveAction aren't in the installer: downloaded on first use. */
  onDemand: Record<OnDemandModel, DownloadState>;
  /** Asking to download the upscaler, or to use another, before this render. */
  waitingRender: WaitingRender | null;
  /** The preview marker's time in the selected clip, seconds. */
  marker: number;
  /** Upscaling models the user imported. */
  customModels: CustomModel[];
  /** An import is converting this file. */
  importing: string | null;
  capabilities: Capabilities | null;
  /** The user's saved presets (built-ins are in `BUILTIN_PRESETS`). */
  presets: Preset[];
  update: UpdateState;

  init(): Promise<void>;
  renderPreview(atS: number): Promise<void>;
  /** Stop the preview render in flight (a first frame that already arrived stays). */
  cancelPreview(): void;
  selectedSource(): { path: string; info: MediaInfo | null } | null;
  addFiles(paths: string[]): Promise<void>;
  removeDraft(path: string): void;
  renderAll(): Promise<void>;
  select(id: string | null): void;
  setStage(kind: StageKind, patch: Partial<StageState>): void;
  /** The stage's on/off switch. Face Fix needs CodeFormer downloaded first. */
  toggleStage(kind: StageKind): void;
  selectStage(kind: StageKind): void;
  downloadModel(id: OnDemandModel): Promise<void>;
  cancelModelDownload(): void;
  /** Upscale with the bundled General v3 instead of the model to download. */
  useGeneralV3(): void;
  /** Forget the render that waits for the upscaler. */
  dropWaitingRender(): void;
  setOutput(patch: Partial<OutputState>): void;
  applyPreset(p: Preset): void;
  savePreset(name: string): void;
  deletePreset(name: string): void;
  importModel(): Promise<void>;
  removeCustomModel(id: string): Promise<void>;
  setMarker(t: number): void;
  setTrim(path: string, trim: Trim | null): void;
  detectCrop(path: string): Promise<void>;
  setCrop(path: string, crop: Crop | null): void;
  setAutoUpdate(enabled: boolean): Promise<void>;
  checkForUpdate(manual: boolean): Promise<void>;
  installUpdate(): Promise<void>;
  dismissUpdate(): void;
  setEco(mode: EcoMode): Promise<void>;
  setCompareMode(m: CompareMode): void;
  setAboutOpen(open: boolean): void;
  dismissNudge(): void;
  dismissCompleted(): void;
  setOutputDir(dir: string | null): void;
  /** Open / reveal / compare actions for finished jobs. */
  openOutput(id: JobId): Promise<void>;
  revealOutput(id: JobId): Promise<void>;
  openSource(id: JobId): Promise<void>;
  /** Show a finished job and play it against its source, in the app. */
  playCompare(id: JobId): void;
  clearAutoplay(): void;
  setDevice(uuid: string | null): Promise<void>;
  jobAction(id: JobId, action: "pause" | "hardPause" | "resume" | "cancel" | "remove"): Promise<void>;
  /** Stop a job now and put its clip back in "Ready to render". Asks first
   *  when more than a minute of rendering would be thrown away. */
  requestStop(id: JobId): void;
  /** The job a stop is waiting to be confirmed for. */
  confirmStop: JobId | null;
  setConfirmStop(id: JobId | null): void;
  stopJob(id: JobId): Promise<void>;
  /** Jobs being stopped → their input, to return to the drafts once cancelled. */
  stopping: Record<JobId, string>;
  /** When each job's first progress report arrived (ms), for the stop prompt. */
  renderStartedAt: Record<JobId, number>;
  handleEvent(e: JobEvent): void;
  fail(e: unknown): void;
}

/* ------------------------------------------------------------------------- */
/* Settings survive restarts: the pipeline and output choices.               */
/* ------------------------------------------------------------------------- */

const SETTINGS_KEY = "framescale.settings.v1";

const CODECS: VideoCodec[] = ["hevc10", "av1", "h264", "proRes422Hq", "proRes4444"];
const CONTAINERS: Container[] = ["mp4", "mov", "mkv"];

const oneOf = <T,>(v: unknown, allowed: readonly T[], fallback: T): T => (allowed.includes(v as T) ? (v as T) : fallback);
const within = (v: unknown, lo: number, hi: number, fallback: number) => (typeof v === "number" && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : fallback);

/** A stage's settings from storage or a preset, with anything unknown or out of range replaced by the default. */
export function sanitizeStage(kind: StageKind, raw: Partial<StageState> | undefined): StageState {
  const d = DEFAULT_STAGES[kind];
  const r = raw ?? {};
  const models = MODELS[kind].map((m) => m.id);
  const model = typeof r.model === "string" && (models.includes(r.model) || (kind === "upscale" && r.model.startsWith(CUSTOM_PREFIX))) ? r.model : d.model;
  return {
    enabled: typeof r.enabled === "boolean" ? r.enabled : d.enabled,
    model,
    scale: oneOf(r.scale, [2, 3, 4] as const, d.scale),
    size: oneOf(r.size, ["1080p", "1440p", "4k", null] as const, d.size),
    denoise: within(r.denoise, 0, 1, d.denoise),
    aiStrength: within(r.aiStrength, 0, 1, d.aiStrength),
    strength: oneOf(r.strength, [0, 1, 2, 3] as const, d.strength),
    fidelity: within(r.fidelity, 0, 1, d.fidelity),
    factor: oneOf(r.factor, [2, 3, 4] as const, d.factor),
    rateMode: oneOf(r.rateMode, ["multiply", "fps", "slow"] as const, d.rateMode),
    fps: oneOf(r.fps, [30, 50, 60, 120] as const, d.fps),
    slow: oneOf(r.slow, [2, 4, 8] as const, d.slow),
    sceneThreshold: within(r.sceneThreshold, 4, 30, d.sceneThreshold),
    sendField: typeof r.sendField === "boolean" ? r.sendField : d.sendField,
  };
}

interface SavedSettings {
  stages?: Partial<Record<StageKind, Partial<StageState>>>;
  selectedStage?: StageKind;
  output?: Partial<OutputState>;
  outputTouched?: boolean;
}

function loadSettings(): Pick<AppStore, "stages" | "selectedStage" | "output" | "outputTouched"> {
  let saved: SavedSettings = {};
  try {
    saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? "{}") as SavedSettings;
  } catch {
    saved = {};
  }
  const stages = Object.fromEntries(STAGE_ORDER.map((k) => [k, sanitizeStage(k, saved.stages?.[k])])) as Record<StageKind, StageState>;
  const codec = oneOf(saved.output?.codec, CODECS, "hevc10");
  let container = oneOf(saved.output?.container, CONTAINERS, "mp4");
  if (!containerAccepts(container, codec)) container = "mkv";
  return {
    stages,
    selectedStage: oneOf(saved.selectedStage, STAGE_ORDER, "upscale"),
    output: { codec, container, quality: Math.round(within(saved.output?.quality, 12, 34, 20)) },
    outputTouched: saved.outputTouched === true,
  };
}

function saveSettings(s: Pick<AppStore, "stages" | "selectedStage" | "output" | "outputTouched">) {
  const saved: SavedSettings = { stages: s.stages, selectedStage: s.selectedStage, output: s.output, outputTouched: s.outputTouched };
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(saved));
  } catch {
    // storage unavailable: settings last for this session
  }
}

const noDownload: DownloadState = { status: null, progress: null, error: null };

/** `onDemand` with one model's state patched. */
const withDownload = (s: Pick<AppStore, "onDemand">, id: OnDemandModel, patch: Partial<DownloadState>) => ({
  ...s.onDemand,
  [id]: { ...s.onDemand[id], ...patch },
});

export const useApp = create<AppStore>()((set, get) => ({
  hardware: null,
  drafts: [],
  adding: null,
  jobs: {},
  progress: {},
  confirmStop: null,
  stopping: {},
  renderStartedAt: {},
  warnings: {},
  selected: null,
  ...loadSettings(),
  eco: { mode: "off" },
  compareMode: "split",
  aboutOpen: false,
  nudge: false,
  completed: null,
  completedDismissed: false,
  outputDir: loadOutputDir(),
  autoplay: null,
  toast: null,
  preview: { status: "idle", path: null, result: null, error: null, refining: false, run: null },
  onDemand: { [FACE_MODEL]: noDownload, [FILM_MODEL]: noDownload },
  waitingRender: null,
  marker: 0,
  customModels: [],
  importing: null,
  capabilities: null,
  presets: loadPresets(),
  update: { auto: null, current: null, available: null, checking: false, upToDate: false, installing: null, error: null, dismissed: false, managed: null },

  selectedSource() {
    const { selected, drafts, jobs } = get();
    if (!selected) return null;
    const d = drafts.find((x) => x.path === selected);
    if (d) return { path: d.path, info: d.info };
    const j = jobs[selected as JobId];
    return j ? { path: j.spec.input, info: null } : null;
  },

  async renderPreview(atS) {
    const src = get().selectedSource();
    if (!src) return;
    if (needsUpscaler(get())) {
      set({ waitingRender: { kind: "preview", atS } });
      return;
    }
    // Heavy models take ~1 s/frame, so 2 s of video can take tens of seconds.
    // Show one frame almost immediately, then swap in the full clip.
    const token = ++previewToken;
    const pipeline = toPipeline(get().stages);
    const crop = get().drafts.find((d) => d.path === src.path)?.crop ?? null;
    const current = () => token === previewToken && get().preview.path === src.path;
    const report = (phase: PreviewRun["phase"]) => (p: PreviewProgress) => {
      if (current()) set((s) => ({ preview: { ...s.preview, run: { ...p, phase } } }));
    };
    const waiting = (phase: PreviewRun["phase"]): PreviewRun => ({ phase, started: false, done: 0, total: 0, fps: 0 });
    set({ preview: { status: "rendering", path: src.path, result: null, error: null, refining: false, run: waiting("first") } });
    try {
      const still = await backend.renderPreview(src.path, atS, 0, pipeline, crop, report("first"));
      if (!current()) return;
      set({ preview: { status: "ready", path: src.path, result: still, error: null, refining: true, run: waiting("full") } });
      const full = await backend.renderPreview(src.path, atS, 2, pipeline, crop, report("full"));
      if (!current()) return;
      set({ preview: { status: "ready", path: src.path, result: full, error: null, refining: false, run: null } });
    } catch (e) {
      if (!current()) return;
      const keep = get().preview.result;
      if (isCmdError(e) && e.code === "cancelled") {
        set({ preview: { status: keep ? "ready" : "idle", path: src.path, result: keep, error: null, refining: false, run: null } });
        return;
      }
      const message = isCmdError(e) ? e.message : String(e);
      set({ preview: { status: keep ? "ready" : "error", path: src.path, result: keep, error: message, refining: false, run: null } });
      get().fail(e);
    }
  },

  cancelPreview() {
    const p = get().preview;
    if (!p.run) return;
    previewToken++; // the pending render resolves into nothing
    set({ preview: { ...p, status: p.result ? "ready" : "idle", refining: false, run: null } });
    void backend.cancelPreview();
  },

  async init() {
    // Hardware discovery runs in the background on the Rust side; poll until
    // ready. Started first, and retried on errors, so nothing below can leave
    // the UI stuck on "Detecting GPUs…".
    const poll = async () => {
      const hw = await backend.hardwareInfo().catch(() => null);
      if (hw) set({ hardware: hw });
      if (!hw?.ready) {
        setTimeout(poll, 500);
        return;
      }
      // Don't leave a default the machine can't encode in hardware (e.g. Fedora's
      // Mesa ships VAAPI without H.264/HEVC, but AV1 works on RDNA3+).
      const { output, outputTouched } = get();
      if (!outputTouched && output.codec !== preferredCodec(hw.encoders)) {
        const codec = preferredCodec(hw.encoders);
        const container = containerAccepts(output.container, codec) ? output.container : codec === "av1" ? "mp4" : "mov";
        set({ output: { ...output, codec, container } });
      }
    };
    void poll();
    const jobs = await backend.listJobs();
    set({ jobs: Object.fromEntries(jobs.map((j) => [j.id, j])) });
    void backend
      .modelStatus(FACE_MODEL)
      .then((status) =>
        set((s) => ({
          onDemand: withDownload(s, FACE_MODEL, { status }),
          // Saved settings may have Face Fix on while CodeFormer is gone.
          stages: !status.installed && s.stages.faceFix.enabled ? { ...s.stages, faceFix: { ...s.stages.faceFix, enabled: false } } : s.stages,
        })),
      )
      .catch(() => {});
    void backend
      .modelStatus(FILM_MODEL)
      .then((status) => set((s) => ({ onDemand: withDownload(s, FILM_MODEL, { status }) })))
      .catch(() => {});
    void backend
      .listCustomModels()
      .then((customModels) =>
        set((s) => {
          // A saved setting may name an imported model that was removed.
          const up = s.stages.upscale;
          const gone = up.model.startsWith(CUSTOM_PREFIX) && !customModels.some((m) => m.id === up.model);
          return { customModels, stages: gone ? { ...s.stages, upscale: { ...up, model: DEFAULT_STAGES.upscale.model } } : s.stages };
        }),
      )
      .catch(() => {});
    void backend
      .capabilities()
      .then((capabilities) =>
        set((s) => ({
          capabilities,
          stages: !capabilities.stabilize && s.stages.stabilize.enabled ? { ...s.stages, stabilize: { ...s.stages.stabilize, enabled: false } } : s.stages,
        })),
      )
      .catch(() => {});
    void backend
      .updatePrefs()
      .then((p) => {
        set((s) => ({ update: { ...s.update, auto: p.auto, current: p.current, managed: p.managed } }));
        if (p.auto && !p.managed) void get().checkForUpdate(false);
      })
      .catch(() => {});
  },

  async addFiles(paths) {
    const known = new Set(get().drafts.map((d) => d.path));
    const fresh = [...new Set(paths)].filter((p) => !known.has(p));
    if (!fresh.length) return;
    set((s) => ({
      drafts: [...s.drafts, ...fresh.map((path) => ({ path, info: null, error: null }))],
      adding: { done: s.adding?.done ?? 0, total: (s.adding?.total ?? 0) + fresh.length },
    }));
    // Each file shows up as soon as it's read, a few at a time, so a big drop
    // fills in steadily with a progress bar instead of all at once at the end.
    const settle = (path: string, info: Draft["info"], error: string | null) =>
      set((s) => {
        const done = (s.adding?.done ?? 0) + 1;
        const total = s.adding?.total ?? done;
        return {
          drafts: s.drafts.map((d) => (d.path === path ? { ...d, info, error } : d)),
          selected: s.selected ?? (path === fresh[0] ? path : null),
          adding: done >= total ? null : { done, total },
        };
      });
    await runPool(fresh, 4, async (path) => {
      try {
        const [r] = await backend.probeMedia([path]);
        settle(path, r?.info ?? null, r ? r.error : "could not read this file");
      } catch (e) {
        settle(path, null, isCmdError(e) ? e.message : String(e));
      }
    });
  },

  removeDraft(path) {
    set((s) => ({ drafts: s.drafts.filter((d) => d.path !== path) }));
  },

  async renderAll() {
    const { drafts, stages, output } = get();
    const ready = drafts.filter((d) => d.info);
    if (!ready.length) return;
    if (needsUpscaler(get())) {
      set({ waitingRender: { kind: "queue" } });
      return;
    }
    const pipeline = toPipeline(stages);
    const tag = outputTag(stages);
    const specs: JobSpec[] = ready.map((d) => ({
      input: d.path,
      pipeline,
      output: {
        path: outputPathFor(d.path, tag, output.container, get().outputDir),
        codec: output.codec,
        container: output.container,
        quality: output.quality,
        encoder: "auto",
      },
      device: null,
      ...(d.trim ? { trim: d.trim } : {}),
      ...(d.crop ? { crop: d.crop } : {}),
    }));
    try {
      await backend.enqueueJobs(specs);
      const jobs = await backend.listJobs();
      set({
        drafts: drafts.filter((d) => !d.info),
        jobs: Object.fromEntries(jobs.map((j) => [j.id, j])),
      });
    } catch (e) {
      get().fail(e);
    }
  },

  select: (id) => set({ selected: id }),
  setStage: (kind, patch) => set((s) => ({ stages: { ...s.stages, [kind]: { ...s.stages[kind], ...patch } } })),
  selectStage: (kind) => set({ selectedStage: kind }),
  toggleStage: (kind) => {
    const s = get().stages[kind];
    // Face Fix without CodeFormer: show its download panel instead.
    if (kind === "faceFix" && !s.enabled && !get().onDemand[FACE_MODEL].status?.installed) {
      set({ selectedStage: kind });
      return;
    }
    get().setStage(kind, { enabled: !s.enabled });
  },

  async downloadModel(id) {
    if (get().onDemand[id].progress) return;
    const start: DownloadProgress = { done: 0, total: get().onDemand[id].status?.bytes ?? 0 };
    set((s) => ({ onDemand: withDownload(s, id, { progress: start, error: null }) }));
    try {
      await backend.downloadModel(id, (progress) => set((s) => ({ onDemand: withDownload(s, id, { progress }) })));
      const status = await backend.modelStatus(id);
      set((s) => ({
        onDemand: withDownload(s, id, { status, progress: null, error: null }),
        // Face Fix waited for its model; the film model is already chosen.
        stages: id === FACE_MODEL && status.installed ? { ...s.stages, faceFix: { ...s.stages.faceFix, enabled: true } } : s.stages,
      }));
      continueRender();
    } catch (e) {
      const cancelled = isCmdError(e) && e.code === "cancelled";
      const message = isCmdError(e) ? e.message : String(e);
      set((s) => ({ onDemand: withDownload(s, id, { progress: null, error: cancelled ? null : message }) }));
    }
  },

  cancelModelDownload: () => void backend.cancelModelDownload(),
  useGeneralV3() {
    get().setStage("upscale", { model: GENERAL_V3 });
    continueRender();
  },
  dropWaitingRender: () => set({ waitingRender: null }),

  applyPreset(p) {
    set((s) => {
      const stages = { ...s.stages };
      for (const kind of STAGE_ORDER) {
        const patch = p.stages[kind];
        let next: StageState = { ...stages[kind], enabled: false, ...patch };
        // Never switch on what this computer can't run yet.
        if (kind === "faceFix" && next.enabled && !s.onDemand[FACE_MODEL].status?.installed) next = { ...next, enabled: false };
        if (kind === "stabilize" && next.enabled && s.capabilities && !s.capabilities.stabilize) next = { ...next, enabled: false };
        if (next.model.startsWith(CUSTOM_PREFIX) && !s.customModels.some((m) => m.id === next.model)) next = { ...next, model: DEFAULT_STAGES[kind].model };
        stages[kind] = next;
      }
      const first = STAGE_ORDER.find((k) => stages[k].enabled) ?? s.selectedStage;
      return { stages, selectedStage: first, toast: { kind: "info", message: `Preset: ${p.name}` } };
    });
  },
  savePreset(name) {
    const clean = name.trim().slice(0, 40);
    if (!clean) return;
    const stages: Preset["stages"] = {};
    for (const kind of STAGE_ORDER) stages[kind] = { ...get().stages[kind] };
    const presets = [...get().presets.filter((x) => x.name !== clean), { name: clean, stages }];
    savePresets(presets);
    set({ presets, toast: { kind: "info", message: `Saved preset "${clean}"` } });
  },
  deletePreset(name) {
    const presets = get().presets.filter((x) => x.name !== name);
    savePresets(presets);
    set({ presets });
  },

  async importModel() {
    const path = await backend.pickModelFile();
    if (!path) return;
    set({ importing: path });
    try {
      const m = await backend.importModel(path);
      set((s) => ({
        customModels: [...s.customModels.filter((x) => x.id !== m.id), m].sort((a, b) => a.name.localeCompare(b.name)),
        stages: { ...s.stages, upscale: { ...s.stages.upscale, model: m.id } },
        toast: { kind: "info", message: `Imported ${m.name} (${m.arch} ×${m.scale})` },
      }));
    } catch (e) {
      get().fail(e);
    } finally {
      set({ importing: null });
    }
  },
  async removeCustomModel(id) {
    try {
      await backend.removeCustomModel(id);
      set((s) => ({
        customModels: s.customModels.filter((m) => m.id !== id),
        stages: s.stages.upscale.model === id ? { ...s.stages, upscale: { ...s.stages.upscale, model: DEFAULT_STAGES.upscale.model } } : s.stages,
      }));
    } catch (e) {
      get().fail(e);
    }
  },

  setMarker: (marker) => set({ marker }),
  setTrim(path, trim) {
    set((s) => ({ drafts: s.drafts.map((d) => (d.path === path ? { ...d, trim } : d)) }));
  },
  async detectCrop(path) {
    const patch = (p: Partial<Draft>) => set((s) => ({ drafts: s.drafts.map((d) => (d.path === path ? { ...d, ...p } : d)) }));
    patch({ cropState: "detecting" });
    try {
      const crop = await backend.detectCrop(path);
      patch({ crop, cropState: crop ? null : "none" });
    } catch (e) {
      patch({ cropState: null });
      get().fail(e);
    }
  },
  setCrop(path, crop) {
    set((s) => ({ drafts: s.drafts.map((d) => (d.path === path ? { ...d, crop, cropState: null } : d)) }));
  },

  async setAutoUpdate(enabled) {
    set((s) => ({ update: { ...s.update, auto: enabled } }));
    try {
      await backend.setUpdateChecks(enabled);
      if (enabled) await get().checkForUpdate(false);
    } catch (e) {
      get().fail(e);
    }
  },
  async checkForUpdate(manual) {
    set((s) => ({ update: { ...s.update, checking: true, error: null, upToDate: false } }));
    try {
      const available = await backend.checkForUpdate(manual);
      set((s) => ({
        update: {
          ...s.update,
          checking: false,
          available: available ?? s.update.available,
          upToDate: manual && !available,
          dismissed: manual ? false : s.update.dismissed,
        },
      }));
    } catch (e) {
      const message = isCmdError(e) ? e.message : String(e);
      set((s) => ({ update: { ...s.update, checking: false, error: manual ? message : null } }));
    }
  },
  async installUpdate() {
    set((s) => ({ update: { ...s.update, installing: { done: 0, total: 0 }, error: null } }));
    try {
      await backend.installUpdate((p) => set((s) => ({ update: { ...s.update, installing: p } })));
    } catch (e) {
      const message = isCmdError(e) ? e.message : String(e);
      set((s) => ({ update: { ...s.update, installing: null, error: message } }));
    }
  },
  dismissUpdate: () => set((s) => ({ update: { ...s.update, dismissed: true } })),
  setOutput: (patch) =>
    set((s) => {
      const next = { ...s.output, ...patch };
      // Keep codec and container compatible: a new codec moves the container.
      if (!containerAccepts(next.container, next.codec)) {
        next.container = patch.container && !patch.codec ? next.container : next.codec === "av1" ? "mp4" : "mov";
        if (!containerAccepts(next.container, next.codec)) next.container = "mkv";
      }
      return { output: next, outputTouched: true };
    }),
  async setEco(mode) {
    set({ eco: mode });
    await backend.setEcoMode(mode);
  },
  setCompareMode: (m) => set({ compareMode: m }),
  setAboutOpen: (open) => set({ aboutOpen: open }),
  dismissNudge: () => {
    supportNudge.dismissed();
    set({ nudge: false });
  },
  dismissCompleted: () => set({ completedDismissed: true, nudge: false }),
  playCompare: (id) => set({ selected: id, autoplay: id, completedDismissed: true }),
  clearAutoplay: () => set({ autoplay: null }),
  setOutputDir: (dir) => {
    try {
      if (dir) localStorage.setItem(OUTPUT_DIR_KEY, dir);
      else localStorage.removeItem(OUTPUT_DIR_KEY);
    } catch {
      // storage unavailable: the choice lasts for this session
    }
    set({ outputDir: dir });
  },
  async openOutput(id) {
    try {
      await backend.openOutput(id);
    } catch (e) {
      get().fail(e);
    }
  },
  async revealOutput(id) {
    try {
      await backend.revealOutput(id);
    } catch (e) {
      get().fail(e);
    }
  },
  async openSource(id) {
    try {
      await backend.openSource(id);
    } catch (e) {
      get().fail(e);
    }
  },

  async setDevice(uuid) {
    await backend.setPreferredDevice(uuid);
    set({ hardware: await backend.hardwareInfo() });
  },

  requestStop(id) {
    const started = get().renderStartedAt[id];
    if (started != null && Date.now() - started > STOP_CONFIRM_AFTER_MS) set({ confirmStop: id });
    else void get().stopJob(id);
  },

  setConfirmStop: (id) => set({ confirmStop: id }),

  async stopJob(id) {
    const job = get().jobs[id];
    if (!job) return;
    set((s) => ({ confirmStop: null, stopping: { ...s.stopping, [id]: job.spec.input } }));
    try {
      // Immediate: the worker drops the segment in progress (no checkpoint).
      await backend.cancelJob(id);
    } catch (e) {
      set((s) => {
        const { [id]: _, ...stopping } = s.stopping;
        return { stopping };
      });
      get().fail(e);
    }
  },

  async jobAction(id, action) {
    try {
      if (action === "pause") await backend.pauseJob(id, "soft");
      else if (action === "hardPause") await backend.pauseJob(id, "hard");
      else if (action === "resume") await backend.resumeJob(id);
      else if (action === "cancel") await backend.cancelJob(id);
      else {
        await backend.removeJob(id);
        set((s) => {
          const { [id]: _, ...jobs } = s.jobs;
          return { jobs, selected: s.selected === id ? null : s.selected };
        });
      }
    } catch (e) {
      get().fail(e);
    }
  },

  handleEvent(e) {
    set((s) => {
      const job = s.jobs[e.job];
      switch (e.type) {
        case "progress":
          return {
            progress: { ...s.progress, [e.job]: e },
            renderStartedAt: s.renderStartedAt[e.job] != null ? s.renderStartedAt : { ...s.renderStartedAt, [e.job]: Date.now() },
            jobs: job ? { ...s.jobs, [e.job]: { ...job, framesDone: e.framesDone, framesTotal: e.framesTotal } } : s.jobs,
          };
        case "stateChanged":
          if (!job) {
            void backend.listJobs().then((js) => set({ jobs: Object.fromEntries(js.map((j) => [j.id, j])) }));
            return {};
          }
          return {
            jobs: { ...s.jobs, [e.job]: { ...job, state: e.state, error: e.reason } },
            ...(e.state === "done" ? { completed: e.job, completedDismissed: false } : {}),
            // A finished render is the one moment a gentle "tip jar" note is welcome.
            nudge: s.nudge || (e.state === "done" && supportNudge.due()),
          };
        case "warning":
          return { warnings: { ...s.warnings, [e.job]: [...(s.warnings[e.job] ?? []), e.message] } };
        case "error":
          return { toast: { kind: "error", message: e.message } };
      }
    });
    // A stopped job leaves the list and its clip goes back to "Ready to render",
    // so the user can change the pipeline and render it again.
    if (e.type === "stateChanged" && e.state === "cancelled") {
      const input = get().stopping[e.job];
      if (input != null) void returnToDrafts(e.job, input);
    }
  },

  fail(e) {
    set({ toast: { kind: "error", message: isCmdError(e) ? e.message : String(e) } });
  },
}));

useApp.subscribe((s, prev) => {
  if (s.stages !== prev.stages || s.output !== prev.output || s.selectedStage !== prev.selectedStage || s.outputTouched !== prev.outputTouched) {
    saveSettings(s);
  }
});

/** Start the render that waited for its upscaler, once nothing is missing. */
function continueRender() {
  const s = useApp.getState();
  const waiting = s.waitingRender;
  if (!waiting || needsUpscaler(s)) return;
  s.dropWaitingRender();
  void (waiting.kind === "preview" ? s.renderPreview(waiting.atS) : s.renderAll());
}

/** Rendering this long (ms) before a stop asks for confirmation. */
const STOP_CONFIRM_AFTER_MS = 60_000;

async function returnToDrafts(id: JobId, input: string) {
  const { getState, setState } = useApp;
  // The queue releases a job just before it reports it cancelled; retry
  // briefly in case removal races that.
  for (let attempt = 0; ; attempt++) {
    try {
      await backend.removeJob(id);
      break;
    } catch (e) {
      if (attempt >= 5 || !(isCmdError(e) && e.code === "running")) {
        getState().fail(e);
        break;
      }
      await new Promise((r) => setTimeout(r, 200));
    }
  }
  setState((s) => {
    const { [id]: _j, ...jobs } = s.jobs;
    const { [id]: _p, ...progress } = s.progress;
    const { [id]: _s, ...stopping } = s.stopping;
    const { [id]: _r, ...renderStartedAt } = s.renderStartedAt;
    return { jobs, progress, stopping, renderStartedAt, selected: s.selected === id ? null : s.selected };
  });
  await getState().addFiles([input]);
}

// Dev only: App fills this store once at startup (GPUs, jobs, event
// subscriptions). A hot-swapped copy would start empty and stay that way, so
// reload the page instead.
if (import.meta.hot) import.meta.hot.accept(() => location.reload());
