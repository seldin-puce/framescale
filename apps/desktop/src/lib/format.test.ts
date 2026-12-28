import { describe, expect, it } from "vitest";
import { inPortalDocumentFolder } from "./format";

describe("inPortalDocumentFolder", () => {
  it("matches files directly in a portal document folder", () => {
    expect(inPortalDocumentFolder("/run/flatpak/doc/FmA8ChZl3f/test_5s.mpg")).toBe(true);
    expect(inPortalDocumentFolder("/run/user/1000/doc/FmA8ChZl3f/test_5s.mpg")).toBe(true);
  });

  it("leaves folders exported whole, and ordinary paths, alone", () => {
    expect(inPortalDocumentFolder("/run/flatpak/doc/FmA8ChZl3f/Renders/test_5s.mpg")).toBe(false);
    expect(inPortalDocumentFolder("/home/me/Videos/test_5s.mpg")).toBe(false);
    expect(inPortalDocumentFolder("C:\\Users\\me\\Videos\\test_5s.mpg")).toBe(false);
  });
});
