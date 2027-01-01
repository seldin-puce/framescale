import type {
  CompareInfo,
  Crop,
  DeviceUuid,
  DownloadProgress,
  EcoMode,
  GpuDevice,
  JobEvent,
  JobId,
  JobSpec,
  JobSummary,
  MediaInfo,
  ModelStatus,
  PauseMode,
  PipelineSpec,
  PreviewProgress,
  PreviewResult,
  Telemetry,
} from "@framescale/ipc-types";

export interface HardwareInfo {
  ready: boolean;
  devices: GpuDevice[];
  selected: DeviceUuid | null;
  discoveryError: string | null;
  encoders: string[];
}

export interface ProbeResult {
  path: string;
  info: MediaInfo | null;
  error: string | null;
}

/** Mirrors `commands::Capabilities`: what this build's FFmpeg can do. */
export interface Capabilities {
  /** vid.stab, for the Stabilize stage. */
  stabilize: boolean;
}

/** Mirrors `custom_models::CustomModel`: an upscaling model the user imported. */
export interface CustomModel {
  /** `custom:<slug>`. */
  id: string;
  name: string;
  arch: string;
  scale: number;
  source: string;
  bytes: number;
}

/** Mirrors `updates::UpdatePrefs`. */
export interface UpdatePrefs {
  /** Automatic checks; null until the user has been asked. */
  auto: boolean | null;
  lastCheck: number | null;
  current: string;
  /** Who updates this copy when the app doesn't (e.g. "Flatpak"); its own updater is off. */
  managed: string | null;
}

/** Mirrors `updates::UpdateInfo`: a newer release. */
export interface UpdateInfo {
  version: string;
  current: string;
  notes: string | null;
  date: string | null;
  url: string;
}


/** Mirrors `commands::CmdError` in the Rust host. */
export interface CmdError {
  code: string;
  message: string;
}

export function isCmdError(e: unknown): e is CmdError {
  return typeof e === "object" && e !== null && "code" in e && "message" in e;
}

export type Unsubscribe = () => void;

/**
 * Everything the UI may ask of the host. The Tauri implementation talks to
 * Rust; the demo implementation simulates it for browser-only development.
 */
export interface Backend {
  readonly kind: "tauri" | "demo";
  hardwareInfo(): Promise<HardwareInfo>;
  setPreferredDevice(uuid: DeviceUuid | null): Promise<void>;
  probeMedia(paths: string[]): Promise<ProbeResult[]>;
  enqueueJobs(specs: JobSpec[]): Promise<JobId[]>;
  listJobs(): Promise<JobSummary[]>;
  pauseJob(id: JobId, mode: PauseMode): Promise<void>;
  resumeJob(id: JobId): Promise<void>;
  cancelJob(id: JobId): Promise<void>;
  removeJob(id: JobId): Promise<void>;
  reorderJobs(order: JobId[]): Promise<void>;
  setEcoMode(mode: EcoMode): Promise<void>;
  /**
   * Render `seconds` (0 = one frame, max 2) of `path` from `atS` through `pipeline` (real engine).
   * `onProgress` hears about frames as they're processed. Starting another preview stops this one.
   */
  renderPreview(
    path: string,
    atS: number,
    seconds: number,
    pipeline: PipelineSpec,
    crop: Crop | null,
    onProgress?: (p: PreviewProgress) => void,
  ): Promise<PreviewResult>;
  /** Stop the running preview; its promise rejects with code "cancelled". */
  cancelPreview(): Promise<void>;
  /** A model downloaded on first use (CodeFormer, 2xLiveAction): installed?, size, license. */
  modelStatus(id: string): Promise<ModelStatus>;
  /** Download it (the user agreed); rejects with code "cancelled" when stopped. */
  downloadModel(id: string, onProgress?: (p: DownloadProgress) => void): Promise<void>;
  cancelModelDownload(): Promise<void>;
  /** Cached JPEG thumbnail; resolves to an `fs://` path for `assetUrl`. */
  thumbnail(path: string): Promise<string>;
  /** URL for an `fs://` path (preview frames, thumbnails). */
  assetUrl(rel: string): string;
  /** Open an external link in the system browser (Ko-fi / GitHub only). */
  openExternal(url: string): Promise<void>;
  /** Play a finished job's output in the system player. */
  openOutput(id: JobId): Promise<void>;
  /** Show a finished job's output, selected, in the file manager. */
  revealOutput(id: JobId): Promise<void>;
  /** Play a job's original source in the system player. */
  openSource(id: JobId): Promise<void>;
  /** Start a source-vs-output comparison of a finished job. */
  compareOpen(id: JobId, maxWidth: number): Promise<CompareInfo>;
  /** Show a clip that isn't rendered: frame n is `compare/<session>/before/[full/]<n>.jpg`. Close with `compareClose`. */
  sourceOpen(path: string, maxWidth: number): Promise<CompareInfo>;
  /** Stop a comparison's decoders (frames: `compare/<session>/<side>/[full/]<n>.jpg`). */
  compareClose(session: string): Promise<void>;
  /** Folder picker for the output destination; null if cancelled. */
  pickFolder(): Promise<string | null>;
  subscribeJobs(cb: (e: JobEvent) => void): Promise<Unsubscribe>;
  subscribeTelemetry(cb: (t: Telemetry) => void): Promise<Unsubscribe>;
  pickFiles(): Promise<string[]>;
  onFileDrop(onDrop: (paths: string[]) => void, onHover: (over: boolean) => void): Promise<Unsubscribe>;
  showWindow(): Promise<void>;
  capabilities(): Promise<Capabilities>;
  /** Black bars at five points through the clip; null when there are none. */
  detectCrop(path: string): Promise<Crop | null>;
  listCustomModels(): Promise<CustomModel[]>;
  /** File picker for a `.pth`/`.safetensors` model; null if cancelled. */
  pickModelFile(): Promise<string | null>;
  /** Convert a checkpoint (read as data, never run) into an upscaling model. */
  importModel(path: string): Promise<CustomModel>;
  removeCustomModel(id: string): Promise<void>;
  updatePrefs(): Promise<UpdatePrefs>;
  setUpdateChecks(enabled: boolean): Promise<void>;
  /** `manual`: the user asked. Otherwise only when automatic checks are on and due. */
  checkForUpdate(manual: boolean): Promise<UpdateInfo | null>;
  /** Download, install and restart into the newest release. */
  installUpdate(onProgress?: (p: DownloadProgress) => void): Promise<void>;
}
