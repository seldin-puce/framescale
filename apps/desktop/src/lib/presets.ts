import type { StageKind } from "@framescale/ipc-types";
import type { StageState } from "@/stores/app";

/** Stages a preset sets; stages it leaves out are turned off. */
export interface Preset {
  name: string;
  description?: string;
  stages: Partial<Record<StageKind, Partial<StageState>>>;
}

/** Starting points for the common jobs. */
export const BUILTIN_PRESETS: Preset[] = [
  {
    name: "Restore VHS",
    description: "Deinterlace at double rate, remove tape noise, upscale to 1080p",
    stages: {
      deinterlace: { enabled: true, sendField: true },
      denoise: { enabled: true, model: "nafnet-sidd", strength: 2 },
      upscale: { enabled: true, model: "realesr-general-x4v3", size: "1080p", denoise: 0.6 },
    },
  },
  {
    name: "Make it 4K",
    description: "Real-ESRGAN General v3 to fit 3840×2160",
    stages: {
      upscale: { enabled: true, model: "realesr-general-x4v3", size: "4k", denoise: 0.5 },
    },
  },
  {
    name: "Smooth 60 fps",
    description: "RIFE to 60 fps (59.94 for NTSC clips)",
    stages: {
      interpolate: { enabled: true, model: "rife-v4.25", rateMode: "fps", fps: 60 },
    },
  },
  {
    name: "Anime to 4K",
    description: "Real-ESR AnimeVideo v3 to fit 3840×2160",
    stages: {
      upscale: { enabled: true, model: "realesr-animevideov3", size: "4k" },
    },
  },
  {
    name: "Slow motion ×4",
    description: "Four times slower with RIFE; the sound is left out",
    stages: {
      interpolate: { enabled: true, model: "rife-v4.25", rateMode: "slow", slow: 4 },
    },
  },
];

const KEY = "framescale.presets.v1";

export function loadPresets(): Preset[] {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? "[]") as unknown;
    return Array.isArray(raw)
      ? raw.filter((p): p is Preset => typeof p === "object" && p !== null && typeof (p as Preset).name === "string" && typeof (p as Preset).stages === "object")
      : [];
  } catch {
    return [];
  }
}

export function savePresets(presets: Preset[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(presets));
  } catch {
    // storage unavailable: presets last for this session
  }
}
