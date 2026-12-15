import { TriangleAlert } from "lucide-react";
import { useApp } from "@/stores/app";

/** Interlaced clips need Deinterlace first, or the comb lines get upscaled too. */
export function InterlaceHint() {
  const order = useApp((s) => s.drafts.find((d) => d.path === s.selected)?.info?.video.fieldOrder);
  const on = useApp((s) => s.stages.deinterlace.enabled);
  const setStage = useApp((s) => s.setStage);
  const selectStage = useApp((s) => s.selectStage);
  if (on || (order !== "topFirst" && order !== "bottomFirst")) return null;
  return (
    <div className="mb-2 flex items-start gap-2 rounded-sm bg-warn/10 px-2 py-1.5 ring-1 ring-warn/30">
      <TriangleAlert className="mt-0.5 size-3.5 shrink-0 text-warn" />
      <p className="min-w-0 flex-1 text-[11px] leading-snug text-fg-muted">
        This clip is interlaced ({order === "topFirst" ? "top" : "bottom"} field first). Without Deinterlace, its comb lines get upscaled too.
      </p>
      <button
        type="button"
        onClick={() => {
          setStage("deinterlace", { enabled: true });
          selectStage("deinterlace");
        }}
        className="shrink-0 rounded-sm bg-warn/20 px-1.5 py-0.5 text-[11px] font-medium text-fg hover:bg-warn/30"
      >
        Turn on
      </button>
    </div>
  );
}
