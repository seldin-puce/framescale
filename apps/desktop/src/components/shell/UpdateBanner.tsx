import { CircleArrowUp, ExternalLink, LoaderCircle, X } from "lucide-react";
import { backend } from "@/ipc";
import { useApp } from "@/stores/app";

const mb = (bytes: number) => (bytes / 1_000_000).toFixed(0);

/** Asks once about automatic update checks; then says when a newer release is out. */
export function UpdateBanner() {
  const u = useApp((s) => s.update);
  const setAuto = useApp((s) => s.setAutoUpdate);
  const install = useApp((s) => s.installUpdate);
  const dismiss = useApp((s) => s.dismissUpdate);
  // A Flatpak is updated by the software center, never by the app.
  if (backend.kind !== "tauri" || u.managed) return null;

  const bar = "flex items-center gap-2 border-b border-border bg-accent/8 px-3 py-1.5 text-xs";
  const btn = "rounded-sm px-2 py-0.5 text-[11px] font-medium";

  if (u.installing) {
    const pct = u.installing.total > 0 ? Math.min(100, (u.installing.done / u.installing.total) * 100) : null;
    return (
      <div className={bar} role="status">
        <LoaderCircle className="size-3.5 shrink-0 animate-spin text-accent" />
        <span className="text-fg">
          {pct == null || pct < 100
            ? `Downloading FrameScale ${u.available?.version ?? ""}${pct == null ? "…" : ` · ${mb(u.installing.done)} / ${mb(u.installing.total)} MB`}`
            : "Installing… FrameScale restarts when it's done."}
        </span>
        {pct != null && (
          <div className="h-1 w-40 overflow-hidden rounded-full bg-white/10">
            <div className="h-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
          </div>
        )}
      </div>
    );
  }

  if (u.available && !u.dismissed) {
    const a = u.available;
    return (
      <div className={bar}>
        <CircleArrowUp className="size-3.5 shrink-0 text-accent" />
        <span className="min-w-0 flex-1 truncate text-fg">
          FrameScale {a.version} is out <span className="text-fg-muted">(you have {a.current}).</span>
          {u.error && <span className="ml-1 text-err">{u.error}</span>}
        </span>
        <button type="button" onClick={() => void backend.openExternal(a.url)} className={`${btn} flex items-center gap-1 text-fg-muted hover:text-fg`}>
          What's new <ExternalLink className="size-3" />
        </button>
        <button type="button" onClick={() => void install()} className={`${btn} bg-accent text-white hover:bg-accent-hover`}>
          {u.error ? "Try again" : "Update and restart"}
        </button>
        <button type="button" aria-label="Not now" onClick={dismiss} className="rounded-sm p-1 text-fg-subtle hover:bg-white/6 hover:text-fg">
          <X className="size-3.5" />
        </button>
      </div>
    );
  }

  if (u.auto === null && u.current) {
    return (
      <div className={bar}>
        <CircleArrowUp className="size-3.5 shrink-0 text-accent" />
        <span className="min-w-0 flex-1 text-fg">
          Check for new versions automatically?{" "}
          <span className="text-fg-muted">Once a day FrameScale asks GitHub for its latest release. Nothing about you or your videos is sent.</span>
        </span>
        <button type="button" onClick={() => void setAuto(false)} className={`${btn} text-fg-muted hover:text-fg`}>
          No thanks
        </button>
        <button type="button" onClick={() => void setAuto(true)} className={`${btn} bg-accent text-white hover:bg-accent-hover`}>
          Check daily
        </button>
      </div>
    );
  }
  return null;
}
