import * as Dialog from "@radix-ui/react-dialog";
import { ExternalLink, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { backend } from "@/ipc";
import { LINKS } from "@/lib/links";
import { FILM_MODEL, useApp, type OnDemandModel } from "@/stores/app";

const mb = (bytes: number) => Math.round(bytes / 1_000_000);

/** A model that isn't in the installer (non-commercial license): ask, then download it once. */
export function DownloadPanel({
  id,
  name,
  fallbackSize,
  homepage,
  children,
  alternative,
}: {
  id: OnDemandModel;
  name: string;
  fallbackSize: string;
  homepage: string;
  children: React.ReactNode;
  /** Shown next to the download button: what to use instead. */
  alternative?: React.ReactNode;
}) {
  const { status, progress, error } = useApp((s) => s.onDemand[id]);
  const download = useApp((s) => s.downloadModel);
  const cancel = useApp((s) => s.cancelModelDownload);
  if (status?.installed) return null;
  const size = status ? `${mb(status.bytes)} MB` : fallbackSize;
  const licenseUrl = status?.licenseUrl || homepage;
  const pct = progress && progress.total > 0 ? Math.min(100, (progress.done / progress.total) * 100) : 0;
  return (
    <div className="flex flex-col gap-2 rounded-sm bg-white/4 p-2.5 ring-1 ring-border">
      <p className="text-[11px] leading-snug text-fg-muted">
        {children} The {size} download happens once, from GitHub, and is checked against a fixed checksum.{" "}
        <button type="button" onClick={() => void backend.openExternal(licenseUrl)} className="inline-flex items-center gap-0.5 text-accent hover:text-accent-hover">
          License <ExternalLink className="size-2.5" />
        </button>
      </p>
      {progress ? (
        <div className="flex flex-col gap-1.5">
          <div className="h-1.5 overflow-hidden rounded-full bg-white/10" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}>
            <div className="h-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
          </div>
          <div className="flex items-center justify-between text-[10px] text-fg-subtle tabular">
            <span>
              Downloading · {mb(progress.done)} / {mb(progress.total)} MB
            </span>
            <button type="button" onClick={cancel} className="text-fg-muted hover:text-fg">
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void download(id)}
            className="rounded-sm bg-accent px-2.5 py-1 text-xs font-medium text-white hover:bg-accent-hover"
          >
            {error ? "Try again" : `Download ${name} (${size})`}
          </button>
          {alternative}
        </div>
      )}
      {error && <p className="text-[10px] leading-snug text-err">{error}</p>}
    </div>
  );
}

/** The default upscaler's download, or the bundled General v3 instead. */
export function UpscalerDownload() {
  const useGeneralV3 = useApp((s) => s.useGeneralV3);
  return (
    <DownloadPanel
      id={FILM_MODEL}
      name="2xLiveAction V1"
      fallbackSize="9 MB"
      homepage={LINKS.liveAction}
      alternative={
        <button type="button" onClick={useGeneralV3} className="rounded-sm px-2 py-1 text-xs text-fg-muted ring-1 ring-border hover:bg-white/6 hover:text-fg">
          Use General v3 instead
        </button>
      }
    >
      <b className="text-fg">2xLiveAction V1</b> by jcj83429 is made for film and live action: it cleans up compression and keeps skin texture and
      light grain. It's free for <b className="text-fg">non-commercial use only</b> (CC BY-NC-SA 4.0), so it isn't part of the installer. For
      commercial work, use Real-ESRGAN General v3, which is.
    </DownloadPanel>
  );
}

/** A render needs the upscaler and it isn't here yet: download it and go on, or use General v3. */
export function UpscalerPrompt() {
  const waiting = useApp((s) => s.waitingRender);
  const drop = useApp((s) => s.dropWaitingRender);
  return (
    <Dialog.Root open={waiting != null} onOpenChange={(o) => !o && drop()}>
      <AnimatePresence>
        {waiting && (
          <Dialog.Portal forceMount>
            <Dialog.Overlay asChild forceMount>
              <motion.div className="fixed inset-0 z-40 bg-black/50 backdrop-blur-[2px]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
            </Dialog.Overlay>
            <Dialog.Content asChild forceMount>
              <motion.div
                className="fixed top-1/2 left-1/2 z-50 w-[448px] max-w-[calc(100vw-32px)] rounded-lg border border-border-strong bg-surface p-5 shadow-2xl shadow-black/60"
                initial={{ opacity: 0, scale: 0.97, x: "-50%", y: "-48%" }}
                animate={{ opacity: 1, scale: 1, x: "-50%", y: "-50%" }}
                exit={{ opacity: 0, scale: 0.97, x: "-50%", y: "-48%" }}
                transition={{ duration: 0.18, ease: [0.1, 0.9, 0.2, 1] }}
              >
                <div className="mb-1 flex items-start justify-between">
                  <Dialog.Title className="text-[15px] font-semibold">Download the upscaling model?</Dialog.Title>
                  <Dialog.Close className="rounded-sm p-1 text-fg-muted hover:bg-white/6 hover:text-fg" aria-label="Close">
                    <X className="size-4" />
                  </Dialog.Close>
                </div>
                <Dialog.Description className="mb-3 text-xs leading-relaxed text-fg-muted">
                  {waiting.kind === "preview" ? "The preview" : "The render"} starts as soon as it's here.
                </Dialog.Description>
                <UpscalerDownload />
              </motion.div>
            </Dialog.Content>
          </Dialog.Portal>
        )}
      </AnimatePresence>
    </Dialog.Root>
  );
}
