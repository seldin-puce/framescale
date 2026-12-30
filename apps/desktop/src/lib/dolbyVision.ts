import type { Container, DoviInfo, VideoCodec } from "@framescale/ipc-types";
import type { StageKind } from "@framescale/ipc-types";
import type { StageState } from "@/stores/app";

/** "8.1", "7", "7 FEL": how a Dolby Vision profile is written. */
export function dolbyVisionProfile(d: DoviInfo): string {
  if (d.profile === 8) return `8.${d.blCompatId}`;
  return d.fel ? `${d.profile} FEL` : `${d.profile}`;
}

/**
 * The line shown with the output settings. Mirrors the common rules of the
 * planner (fs-media `plan::dolby_vision`), which has the last word.
 */
export function dolbyVisionNote(d: DoviInfo, codec: VideoCodec, container: Container, stages: Record<StageKind, StageState>): string {
  const dropped = (why: string) => `Dolby Vision is dropped: ${why}${d.fel ? ". Its enhancement layer is still merged into the picture" : ""}`;
  const supported = d.profile === 7 || (d.profile === 8 && [1, 2, 4].includes(d.blCompatId));
  if (!d.rpuPresent || !d.blPresent || !supported) return dropped(`profile ${dolbyVisionProfile(d)} isn't supported`);
  if (codec !== "hevc10") return dropped("it needs HEVC output");
  if (container === "mov") return dropped("MOV can't store it; choose MP4 or MKV");
  const it = stages.interpolate;
  if (it.enabled) return dropped(it.rateMode === "slow" ? "not with slow motion" : "not with frame interpolation");
  if (stages.deinterlace.enabled && stages.deinterlace.sendField) return dropped("not when deinterlacing to one frame per field");
  if (d.fel) return "Dolby Vision is kept (Profile 7 becomes 8.1, its enhancement layer is merged into the picture)";
  return d.profile === 7 ? "Dolby Vision is kept (Profile 7 becomes 8.1)" : `Dolby Vision is kept (Profile ${dolbyVisionProfile(d)})`;
}
