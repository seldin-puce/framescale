import * as Dialog from "@radix-ui/react-dialog";
import { CircleArrowUp, CodeXml, Coffee, Heart, LoaderCircle, Scale, Sparkles, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { backend } from "@/ipc";
import { LINKS, hasDonationLinks } from "@/lib/links";
import { useApp } from "@/stores/app";

const VERSION = "0.2.6";

/** Who made the other AI models. THIRD_PARTY_NOTICES has every license. */
const MODELS = [
  { name: "Real-ESRGAN", by: "Xintao Wang", href: "https://github.com/xinntao/Real-ESRGAN" },
  { name: "Real-CUGAN", by: "bilibili", href: "https://github.com/bilibili/ailab" },
  { name: "NAFNet", by: "Megvii Research", href: "https://github.com/megvii-research/NAFNet" },
  { name: "RIFE", by: "hzwer", href: "https://github.com/hzwer/Practical-RIFE" },
  { name: "CodeFormer", by: "S-Lab", href: LINKS.codeformer },
  { name: "YuNet", by: "Shiqi Yu", href: "https://github.com/opencv/opencv_zoo" },
];

function TextLink({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <button type="button" onClick={() => void backend.openExternal(href)} className="text-accent hover:text-accent-hover">
      {children}
    </button>
  );
}

/** The people behind the models, the default upscaler's first. */
function Credits() {
  return (
    <div className="mt-4 rounded-md bg-black/20 p-3 text-[11px] leading-relaxed text-fg-muted ring-1 ring-border">
      <p className="mb-1.5 flex items-center gap-1.5 text-xs text-fg">
        <Sparkles className="size-3.5 text-accent" /> Credits
      </p>
      <p>
        The default upscaler, <TextLink href={LINKS.liveAction}>2xLiveAction V1</TextLink>, is the work of <b className="text-fg">jcj83429</b> (CC
        BY-NC-SA 4.0, for non-commercial use).
      </p>
      <p className="mt-1.5">
        The other AI models:{" "}
        {MODELS.map((m, i) => (
          <span key={m.name}>
            {i > 0 && ", "}
            <TextLink href={m.href}>{m.name}</TextLink> by {m.by}
          </span>
        ))}
        .
      </p>
    </div>
  );
}

/** Manual check, and the daily automatic one (off unless the user turned it on). */
function Updates() {
  const u = useApp((s) => s.update);
  const check = useApp((s) => s.checkForUpdate);
  const setAuto = useApp((s) => s.setAutoUpdate);
  const install = useApp((s) => s.installUpdate);
  if (backend.kind !== "tauri") return null;
  if (u.managed) {
    return (
      <div className="mt-4 flex flex-col gap-1 rounded-md bg-black/20 p-3 ring-1 ring-border">
        <span className="flex items-center gap-1.5 text-xs text-fg">
          <CircleArrowUp className="size-3.5 text-accent" /> Updates
        </span>
        <p className="text-[11px] text-fg-muted">
          This copy is installed as a {u.managed}, so your software center updates it (or run <code className="text-fg">flatpak update</code>).
        </p>
      </div>
    );
  }
  return (
    <div className="mt-4 flex flex-col gap-2 rounded-md bg-black/20 p-3 ring-1 ring-border">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-xs text-fg">
          <CircleArrowUp className="size-3.5 text-accent" /> Updates
        </span>
        {u.available ? (
          <button
            type="button"
            disabled={u.installing != null}
            onClick={() => void install()}
            className="rounded-sm bg-accent px-2 py-1 text-[11px] font-medium text-white hover:bg-accent-hover disabled:opacity-60"
          >
            {u.installing ? "Updating…" : `Update to ${u.available.version}`}
          </button>
        ) : (
          <button
            type="button"
            disabled={u.checking}
            onClick={() => void check(true)}
            className="flex items-center gap-1 rounded-sm px-2 py-1 text-[11px] text-fg-muted ring-1 ring-border hover:bg-white/4 hover:text-fg disabled:opacity-60"
          >
            {u.checking && <LoaderCircle className="size-3 animate-spin" />}
            Check for updates
          </button>
        )}
      </div>
      {(u.upToDate || u.error) && (
        <p className={`text-[11px] ${u.error ? "text-err" : "text-ok"}`}>{u.error ?? `You have the latest version (${u.current ?? VERSION}).`}</p>
      )}
      <label className="flex cursor-pointer items-center gap-2 text-[11px] text-fg-muted">
        <input type="checkbox" checked={u.auto === true} onChange={(e) => void setAuto(e.target.checked)} className="accent-accent" />
        Check automatically once a day (asks GitHub; nothing about you is sent)
      </label>
    </div>
  );
}

/** External link as a button: opened in the system browser via the opener plugin. */
function LinkButton({ href, icon: Icon, children, color }: { href: string; icon: typeof Heart; children: React.ReactNode; color: string }) {
  return (
    <button
      type="button"
      onClick={() => void backend.openExternal(href)}
      style={{ backgroundColor: color }}
      className="flex flex-1 items-center justify-center gap-1.5 rounded-sm px-3 py-2 text-xs font-semibold text-white transition-[filter] hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
    >
      <Icon className="size-3.5" /> {children}
    </button>
  );
}

/** About + support. Free software: donations are optional and unlock nothing. */
export function AboutDialog() {
  const open = useApp((s) => s.aboutOpen);
  const setOpen = useApp((s) => s.setAboutOpen);

  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <AnimatePresence>
        {open && (
          <Dialog.Portal forceMount>
            <Dialog.Overlay asChild forceMount>
              <motion.div className="fixed inset-0 z-40 bg-black/50 backdrop-blur-[2px]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
            </Dialog.Overlay>
            <Dialog.Content asChild forceMount aria-describedby={undefined}>
              <motion.div
                className="fixed top-1/2 left-1/2 z-50 max-h-[calc(100vh-32px)] w-[420px] max-w-[calc(100vw-32px)] overflow-y-auto rounded-lg border border-border-strong bg-surface p-5 shadow-2xl shadow-black/60"
                initial={{ opacity: 0, scale: 0.97, x: "-50%", y: "-48%" }}
                animate={{ opacity: 1, scale: 1, x: "-50%", y: "-50%" }}
                exit={{ opacity: 0, scale: 0.97, x: "-50%", y: "-48%" }}
                transition={{ duration: 0.18, ease: [0.1, 0.9, 0.2, 1] }}
              >
                <div className="mb-4 flex items-start justify-between">
                  <div className="flex items-center gap-2.5">
                    <span className="grid size-9 place-items-center rounded-md bg-gradient-to-br from-accent to-[#8fb8ff] text-sm font-black text-white">F</span>
                    <div>
                      <Dialog.Title className="text-[15px] font-semibold">FrameScale AI</Dialog.Title>
                      <p className="font-mono text-[11px] text-fg-muted">v{VERSION} · free &amp; open source</p>
                    </div>
                  </div>
                  <Dialog.Close className="rounded-sm p-1 text-fg-muted hover:bg-white/6 hover:text-fg" aria-label="Close">
                    <X className="size-4" />
                  </Dialog.Close>
                </div>

                <p className="text-xs leading-relaxed text-fg-muted">
                  Every feature is free, with no accounts, no watermarks and no limits. Your video never leaves this computer.
                </p>

                <Updates />

                {hasDonationLinks && (
                  <div className="mt-4 rounded-md bg-black/20 p-3 ring-1 ring-border">
                    <p className="mb-2.5 flex items-center gap-1.5 text-xs text-fg">
                      <Heart className="size-3.5 text-[#db61a2]" /> If FrameScale saves you time, you can chip in.
                    </p>
                    <p className="mb-3 text-[11px] leading-relaxed text-fg-muted">
                      Donations fund GPU test hardware (NVIDIA, AMD, Intel, Apple) and new model support. They never unlock anything.
                    </p>
                    <div className="flex gap-2">
                      {LINKS.sponsors && (
                        <LinkButton href={LINKS.sponsors} icon={Heart} color="#bf3989">
                          GitHub Sponsors
                        </LinkButton>
                      )}
                      {LINKS.kofi && (
                        <LinkButton href={LINKS.kofi} icon={Coffee} color="#ff5e5b">
                          Buy me a coffee on Ko-fi
                        </LinkButton>
                      )}
                    </div>
                  </div>
                )}

                <Credits />

                <div className="mt-4 flex items-start gap-2 text-[11px] leading-relaxed text-fg-subtle">
                  <Scale className="mt-0.5 size-3.5 shrink-0" />
                  <p>
                    Licensed under the GNU General Public License v3.0 or later. Bundled components (FFmpeg, ncnn, Real-ESRGAN, RIFE…)
                    keep their own licenses; see THIRD_PARTY_NOTICES.
                    {LINKS.repository && (
                      <>
                        {" "}
                        <button
                          type="button"
                          onClick={() => void backend.openExternal(LINKS.repository)}
                          className="inline-flex items-center gap-1 text-accent hover:text-accent-hover"
                        >
                          <CodeXml className="size-3" /> Source code
                        </button>
                      </>
                    )}
                  </p>
                </div>
              </motion.div>
            </Dialog.Content>
          </Dialog.Portal>
        )}
      </AnimatePresence>
    </Dialog.Root>
  );
}
