import { Loader2 } from "lucide-react";
import type { Space } from "@/lib/api";
import { jobProgressLabel, spaceStatus, type SpaceStatus } from "@/lib/pipeline";
import { cn } from "@/lib/utils";

const TONE = {
  muted: "bg-muted text-muted-foreground border-border",
  ok: "bg-ok/14 text-ok border-transparent",
  run: "bg-route/14 text-route border-transparent",
  brand: "bg-primary/14 text-primary border-transparent",
  warn: "bg-warn/14 text-warn border-transparent",
  fail: "bg-destructive/14 text-destructive border-transparent",
} as const;

export function Pill({ tone = "muted", className, children }: { tone?: keyof typeof TONE; className?: string; children: React.ReactNode }) {
  return (
    <span className={cn("inline-flex h-6 items-center gap-1.5 rounded-full border px-2.5 text-xs font-semibold whitespace-nowrap", TONE[tone], className)}>
      {children}
    </span>
  );
}

export const STATUS_LABEL: Record<SpaceStatus, string> = {
  sample: "Sample", running: "Processing", queued: "Queued", review: "Review layout", failed: "Failed",
  cancelled: "Stopped", ready: "Ready", draft: "Draft",
};
const STATUS_TONE: Record<SpaceStatus, keyof typeof TONE> = {
  sample: "muted", running: "run", queued: "muted", review: "brand", failed: "fail", cancelled: "muted", ready: "ok", draft: "muted",
};

export function StatusPill({ space, className }: { space: Space; className?: string }) {
  const st = spaceStatus(space);
  if (st === "running" && space.job)
    return (
      <Pill tone="run" className={className}>
        <Loader2 className="size-3 animate-spin" />
        {jobProgressLabel(space.job)}
      </Pill>
    );
  return (
    <Pill tone={STATUS_TONE[st]} className={className}>
      {STATUS_LABEL[st]}
    </Pill>
  );
}

export function Bar({ value, className }: { value: number; className?: string }) {
  return (
    <div className={cn("h-1.5 overflow-hidden rounded-full bg-muted", className)}>
      <div className="h-full rounded-full bg-primary transition-[width] duration-300" style={{ width: `${Math.min(100, value * 100).toFixed(1)}%` }} />
    </div>
  );
}

export function Logo({ className }: { className?: string }) {
  return (
    <span className={cn("grid size-7 place-items-center rounded-lg bg-primary text-primary-foreground", className)}>
      <svg viewBox="0 0 24 24" className="size-[18px]">
        <path d="M5 16l7-9 7 9" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinejoin="round" />
        <path d="M8.5 19h7" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
      </svg>
    </span>
  );
}
