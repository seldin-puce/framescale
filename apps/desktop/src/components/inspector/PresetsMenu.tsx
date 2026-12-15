import { Bookmark, ChevronDown, Plus, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { cn } from "@/lib/cn";
import { BUILTIN_PRESETS, type Preset } from "@/lib/presets";
import { useApp } from "@/stores/app";

/** Built-in starting points and the user's saved pipelines. */
export function PresetsMenu() {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const presets = useApp((s) => s.presets);
  const apply = useApp((s) => s.applyPreset);
  const save = useApp((s) => s.savePreset);
  const remove = useApp((s) => s.deletePreset);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("pointerdown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const pick = (p: Preset) => {
    apply(p);
    setOpen(false);
  };
  const submit = () => {
    if (!name.trim()) return;
    save(name);
    setName("");
  };

  return (
    <div ref={root} className="relative">
      <button
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-1 rounded-sm px-1.5 py-0.5 text-[11px] text-fg-muted ring-1 ring-border hover:bg-white/4 hover:text-fg"
      >
        <Bookmark className="size-3" /> Presets <ChevronDown className={cn("size-3 transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <div role="menu" className="absolute top-full right-0 z-30 mt-1 w-72 rounded-md border border-border-strong bg-surface p-1 shadow-2xl shadow-black/60">
          {BUILTIN_PRESETS.map((p) => (
            <button
              key={p.name}
              type="button"
              role="menuitem"
              onClick={() => pick(p)}
              className="flex w-full flex-col rounded-sm px-2 py-1.5 text-left hover:bg-white/6 focus-visible:bg-white/6 focus-visible:outline-none"
            >
              <span className="text-xs text-fg">{p.name}</span>
              {p.description && <span className="text-[10px] leading-snug text-fg-subtle">{p.description}</span>}
            </button>
          ))}
          <div className="my-1 h-px bg-border" />
          {presets.length > 0 && (
            <>
              <div className="px-2 pt-1 pb-0.5 text-[10px] font-semibold tracking-wider text-fg-subtle uppercase">Yours</div>
              {presets.map((p) => (
                <div key={p.name} className="group flex items-center rounded-sm hover:bg-white/6">
                  <button type="button" role="menuitem" onClick={() => pick(p)} className="min-w-0 flex-1 truncate px-2 py-1.5 text-left text-xs text-fg focus-visible:outline-none">
                    {p.name}
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete preset ${p.name}`}
                    onClick={() => remove(p.name)}
                    className="mr-1 rounded-sm p-1 text-fg-subtle opacity-0 group-hover:opacity-100 hover:text-err focus-visible:opacity-100"
                  >
                    <Trash2 className="size-3" />
                  </button>
                </div>
              ))}
              <div className="my-1 h-px bg-border" />
            </>
          )}
          <form
            className="flex items-center gap-1 p-1"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Save the current pipeline as…"
              maxLength={40}
              aria-label="Preset name"
              className="min-w-0 flex-1 rounded-sm border border-border-strong bg-black/30 px-2 py-1 text-xs text-fg outline-none placeholder:text-fg-subtle focus:border-accent"
            />
            <button type="submit" disabled={!name.trim()} aria-label="Save preset" className="rounded-sm bg-accent p-1.5 text-white hover:bg-accent-hover disabled:opacity-40">
              <Plus className="size-3" />
            </button>
          </form>
        </div>
      )}
    </div>
  );
}
