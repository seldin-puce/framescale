import { describe, expect, it } from "vitest";
import { runPool } from "./pool";

describe("runPool", () => {
  it("never runs more than the limit at once and keeps input order", async () => {
    let running = 0;
    let peak = 0;
    const out = await runPool([5, 1, 4, 2, 3, 0, 6], 3, async (n) => {
      running++;
      peak = Math.max(peak, running);
      await new Promise((r) => setTimeout(r, n * 3));
      running--;
      return n * 10;
    });
    expect(peak).toBe(3);
    expect(out).toEqual([50, 10, 40, 20, 30, 0, 60].map((value) => ({ value })));
  });

  it("reports a failing item without stopping the rest", async () => {
    const out = await runPool(["a", "bad", "c"], 2, async (s) => {
      if (s === "bad") throw new Error("nope");
      return s.toUpperCase();
    });
    expect(out[0]).toEqual({ value: "A" });
    expect((out[1] as { error: Error }).error.message).toBe("nope");
    expect(out[2]).toEqual({ value: "C" });
  });

  it("handles an empty list", async () => {
    expect(await runPool([], 4, async () => 1)).toEqual([]);
  });
});
