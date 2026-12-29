import type { DoviInfo } from "@framescale/ipc-types";
import { describe, expect, it } from "vitest";
import { DEFAULT_STAGES } from "@/stores/app";
import { dolbyVisionNote } from "./dolbyVision";

const dv = (profile: number, blCompatId: number): DoviInfo => ({ profile, level: 6, rpuPresent: true, elPresent: profile === 7, blPresent: true, blCompatId });

describe("dolbyVisionNote", () => {
  it("says what is kept", () => {
    expect(dolbyVisionNote(dv(8, 1), "hevc10", "mkv", DEFAULT_STAGES)).toBe("Dolby Vision is kept (Profile 8.1)");
    expect(dolbyVisionNote(dv(7, 6), "hevc10", "mp4", DEFAULT_STAGES)).toBe("Dolby Vision is kept (Profile 7 becomes 8.1)");
    expect(dolbyVisionNote(dv(8, 4), "hevc10", "mp4", DEFAULT_STAGES)).toBe("Dolby Vision is kept (Profile 8.4)");
  });

  it("says why it is dropped", () => {
    const stages = { ...DEFAULT_STAGES, interpolate: { ...DEFAULT_STAGES.interpolate, enabled: true } };
    const slow = { ...stages, interpolate: { ...stages.interpolate, rateMode: "slow" as const } };
    const fields = { ...DEFAULT_STAGES, deinterlace: { ...DEFAULT_STAGES.deinterlace, enabled: true, sendField: true } };
    expect(dolbyVisionNote(dv(5, 0), "hevc10", "mkv", DEFAULT_STAGES)).toContain("profile 5");
    expect(dolbyVisionNote(dv(8, 1), "av1", "mkv", DEFAULT_STAGES)).toContain("HEVC");
    expect(dolbyVisionNote(dv(8, 1), "hevc10", "mov", DEFAULT_STAGES)).toContain("MOV");
    expect(dolbyVisionNote(dv(8, 1), "hevc10", "mkv", stages)).toContain("interpolation");
    expect(dolbyVisionNote(dv(8, 1), "hevc10", "mkv", slow)).toContain("slow motion");
    expect(dolbyVisionNote(dv(8, 1), "hevc10", "mkv", fields)).toContain("per field");
  });
});
