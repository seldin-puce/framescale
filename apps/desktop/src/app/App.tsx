import { useEffect } from "react";
import { backend } from "@/ipc";
import { useApp } from "@/stores/app";
import { pushTelemetry } from "@/stores/telemetry";
import { AppShell } from "@/components/shell/AppShell";
import { TooltipProvider } from "@/components/ui/Tooltip";

// Dev builds only: expose the store for WebDriver end-to-end automation (native
// file dialogs can't be scripted). Stripped from production bundles.
if (import.meta.env.DEV) {
  (window as unknown as { __FS_STORE__: typeof useApp }).__FS_STORE__ = useApp;
}

// Module-level guard: StrictMode runs effects twice in development.
let seeded = false;

export function App() {
  // The window is created hidden; reveal it at the first paint (no white
  // flash). Not after startup: if a startup step fails or hangs, the app must
  // not run with no window at all. A hidden window may never get an animation
  // frame (WebKit can skip rendering for windows that aren't on screen), so a
  // timer backs it up, and the host shows the window itself if neither runs.
  useEffect(() => {
    let shown = false;
    const reveal = () => {
      if (shown) return;
      shown = true;
      void backend.showWindow().catch(() => {});
    };
    const frame = requestAnimationFrame(reveal);
    const timer = setTimeout(reveal, 300);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    const offs: (() => void)[] = [];
    let cancelled = false;
    void (async () => {
      // A failed start must still subscribe, and say why.
      await useApp
        .getState()
        .init()
        .catch((e: unknown) => useApp.getState().fail(e));
      try {
        const keep = (off: () => void) => (cancelled ? off() : offs.push(off));
        keep(await backend.subscribeJobs((e) => useApp.getState().handleEvent(e)));
        keep(await backend.subscribeTelemetry(pushTelemetry));
      } catch (e) {
        useApp.getState().fail(e);
      }
      // Demo-only: `?seed` pre-populates the queue for design review and screenshots.
      if (backend.kind === "demo" && !seeded && new URLSearchParams(location.search).has("seed")) {
        seeded = true;
        const [first, ...rest] = await backend.pickFiles();
        if (first) {
          await useApp.getState().addFiles([first]);
          await useApp.getState().renderAll();
        }
        await useApp.getState().addFiles(rest);
      }
    })();
    return () => {
      cancelled = true;
      offs.forEach((f) => f());
    };
  }, []);

  return (
    <TooltipProvider>
      <AppShell />
    </TooltipProvider>
  );
}
