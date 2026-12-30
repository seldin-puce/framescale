import type { DoviInfo } from "@framescale/ipc-types";
import { describe, expect, it } from "vitest";
import { DEFAULT_STAGES } from "@/stores/app";
import { dolbyVisionNote, dolbyVisionProfile } from "./dolbyVision";

const dv = (profile: number, blCompatId: number, fel = false): DoviInfo => ({ profile, level: 6, rpuPresent: true, elPresent: profile === 7, blPresent: true, blCompatId, fel });

describe("dolbyVisionProfile", () => {
  it("names the profile", () => {
    expect([dv(8, 1), dv(7, 6), dv(7, 6, true), dv(5, 0)].map(dolbyVisionProfile)).toEqual(["8.1", "7", "7 FEL", "5"]);
  });
});

describe("dolbyVisionNote", () => {
  it("says what is kept", () => {
    expect(dolbyVisionNote(dv(8, 1), "hevc10", "mkv", DEFAULT_STAGES)).toBe("Dolby Vision is kept (Profile 8.1)");
    expect(dolbyVisionNote(dv(7, 6), "hevc10", "mp4", DEFAULT_STAGES)).toBe("Dolby Vision is kept (Profile 7 becomes 8.1)");
    expect(dolbyVisionNote(dv(8, 4), "hevc10", "mp4", DEFAULT_STAGES)).toBe("Dolby Vision is kept (Profile 8.4)");
  });

  it("says what happens to a full enhancement layer", () => {
    expect(dolbyVisionNote(dv(7, 6, true), "hevc10", "mkv", DEFAULT_STAGES)).toBe(
      "Dolby Vision is kept (Profile 7 becomes 8.1, its enhancement layer is merged into the picture)",
    );
    expect(dolbyVisionNote(dv(7, 6, true), "av1", "mkv", DEFAULT_STAGES)).toBe(
      "Dolby Vision is dropped: it needs HEVC output. Its enhancement layer is still merged into the picture",
    );
    expect(dolbyVisionNote(dv(7, 6), "av1", "mkv", DEFAULT_STAGES)).toBe("Dolby Vision is dropped: it needs HEVC output");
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
