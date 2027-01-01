import { beforeEach, describe, expect, it, vi } from "vitest";
import { backend } from "@/ipc";
import { DEFAULT_STAGES, FILM_MODEL, GENERAL_V3, MODELS, sanitizeStage, useApp } from "./app";

// The store runs on the browser demo's backend here; its film model starts out
// not downloaded, like after a real install.
const initial = useApp.getState();
const status = (installed: boolean) => ({ id: FILM_MODEL, installed, bytes: 8_950_679, license: "", licenseUrl: "" });
const film = (installed: boolean) =>
  useApp.setState((s) => ({ onDemand: { ...s.onDemand, [FILM_MODEL]: { status: status(installed), progress: null, error: null } } }));
const upscaleModels = (specs: Parameters<typeof backend.enqueueJobs>[0]) =>
  specs.flatMap((j) => j.pipeline.stages).flatMap((s) => (s.kind === "upscale" ? [s.model.id] : []));

describe("the default upscaler", () => {
  let queued: string[][];

  beforeEach(async () => {
    vi.restoreAllMocks();
    useApp.setState({ ...initial, stages: structuredClone(DEFAULT_STAGES) }, true);
    queued = [];
    vi.spyOn(backend, "enqueueJobs").mockImplementation(async (specs) => {
      queued.push(upscaleModels(specs));
      return [];
    });
    await useApp.getState().addFiles(["/clips/a.mov"]);
    film(false);
  });

  it("is the film model, listed first", () => {
    expect(DEFAULT_STAGES.upscale).toMatchObject({ enabled: true, model: FILM_MODEL });
    expect(MODELS.upscale[0]?.id).toBe(FILM_MODEL);
  });

  it("leaves a choice made before it became the default alone", () => {
    expect(sanitizeStage("upscale", { model: GENERAL_V3 }).model).toBe(GENERAL_V3);
    expect(sanitizeStage("upscale", undefined).model).toBe(FILM_MODEL);
  });

  it("asks before the first render, then renders once it's downloaded", async () => {
    await useApp.getState().renderAll();
    expect(useApp.getState().waitingRender).toEqual({ kind: "queue" });
    expect(queued).toEqual([]);

    vi.spyOn(backend, "downloadModel").mockResolvedValue(undefined);
    vi.spyOn(backend, "modelStatus").mockResolvedValue(status(true));
    await useApp.getState().downloadModel(FILM_MODEL);
    await vi.waitFor(() => expect(queued).toEqual([[FILM_MODEL]]));
    expect(useApp.getState().waitingRender).toBeNull();
  });

  it("renders with the bundled model when the user prefers that", async () => {
    await useApp.getState().renderAll();
    useApp.getState().useGeneralV3();
    await vi.waitFor(() => expect(queued).toEqual([[GENERAL_V3]]));
    expect(useApp.getState().waitingRender).toBeNull();
  });

  it("keeps asking after a failed download, and renders nothing once closed", async () => {
    await useApp.getState().renderAll();
    vi.spyOn(backend, "downloadModel").mockRejectedValue(new Error("no network"));
    await useApp.getState().downloadModel(FILM_MODEL);
    expect(useApp.getState().waitingRender).toEqual({ kind: "queue" });
    expect(useApp.getState().onDemand[FILM_MODEL]).toMatchObject({ error: "Error: no network", progress: null });

    useApp.getState().dropWaitingRender();
    vi.spyOn(backend, "downloadModel").mockResolvedValue(undefined);
    vi.spyOn(backend, "modelStatus").mockResolvedValue(status(true));
    await useApp.getState().downloadModel(FILM_MODEL);
    expect(queued).toEqual([]);
  });

  it("asks before a preview too, and goes on from the same marker", async () => {
    useApp.setState({ selected: "/clips/a.mov" });
    const preview = vi.spyOn(backend, "renderPreview").mockRejectedValue(new Error("stop here"));
    await useApp.getState().renderPreview(3.5);
    expect(useApp.getState().waitingRender).toEqual({ kind: "preview", atS: 3.5 });
    expect(preview).not.toHaveBeenCalled();

    useApp.getState().useGeneralV3();
    await vi.waitFor(() => expect(preview).toHaveBeenCalledTimes(1));
    expect(preview.mock.calls[0]?.slice(0, 2)).toEqual(["/clips/a.mov", 3.5]);
  });

  it("doesn't ask when Upscale is off, another model is chosen, or it's there", async () => {
    const go = async () => {
      await useApp.getState().addFiles(["/clips/a.mov"]);
      await useApp.getState().renderAll();
      expect(useApp.getState().waitingRender).toBeNull();
    };
    useApp.getState().setStage("upscale", { enabled: false });
    await go();
    useApp.getState().setStage("upscale", { enabled: true, model: GENERAL_V3 });
    await go();
    useApp.getState().setStage("upscale", { model: FILM_MODEL });
    film(true);
    await go();
    expect(queued).toEqual([[], [GENERAL_V3], [FILM_MODEL]]);
  });
});
