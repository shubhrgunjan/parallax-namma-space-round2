"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import { Box, Layers, Plus, Search } from "lucide-react";
import type { Space } from "@/lib/api";
import { api } from "@/lib/api";
import { ago, isBusy, jobLine, jobProgress, spaceStatus } from "@/lib/pipeline";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Bar, StatusPill } from "./status";
import { cn } from "@/lib/utils";

const FILTERS = [
  ["all", "All"],
  ["active", "Processing"],
  ["review", "Needs review"],
  ["ready", "Ready"],
  ["failed", "Failed"],
] as const;
type Filter = (typeof FILTERS)[number][0];

function matches(s: Space, f: Filter) {
  const st = spaceStatus(s);
  if (f === "all") return true;
  if (f === "active") return st === "running" || st === "queued";
  if (f === "ready") return st === "ready" || st === "sample";
  if (f === "failed") return st === "failed" || st === "cancelled";
  return st === f;
}

export function SpaceList({ spaces, loading, online, onOpen, onNew }: {
  spaces: Space[];
  loading: boolean;
  online: boolean;
  onOpen: (id: string) => void;
  onNew: () => void;
}) {
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const search = useRef<HTMLInputElement>(null);

  // "/" jumps to search
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "/" && !(e.target as HTMLElement).closest("input, textarea, [contenteditable=true]")) {
        e.preventDefault();
        search.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const counts = useMemo(() => Object.fromEntries(FILTERS.map(([k]) => [k, spaces.filter((s) => matches(s, k)).length])), [spaces]);
  const shown = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return spaces
      .filter((s) => matches(s, filter) && (!needle || s.name.toLowerCase().includes(needle)))
      .sort((a, b) => Number(!!a.sample) - Number(!!b.sample) || (b.created || 0) - (a.created || 0)); // samples last, newest first
  }, [spaces, q, filter]);

  return (
    <main className="mx-auto w-full max-w-[1320px] px-4 pt-8 pb-16 sm:px-6">
      <div className="mb-6 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Spaces</h1>
          <p className="mt-1.5 text-sm text-muted-foreground">Walkthrough video → an exact plan you can review and edit → a clean, simulation-ready 3D space.</p>
        </div>
        <div className="relative w-full sm:w-72">
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-faint" />
          <Input ref={search} type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search spaces" aria-label="Search spaces" className="h-9 pr-8 pl-9" />
          <kbd className="pointer-events-none absolute top-1/2 right-2.5 -translate-y-1/2 rounded border border-border px-1.5 font-mono text-[11px] text-faint">/</kbd>
        </div>
      </div>

      {!online && !loading && (
        <div className="mb-4 rounded-xl border bg-card px-4 py-3 text-sm text-muted-foreground">
          <b className="text-foreground">Static deployment.</b> Uploading and processing need the backend.
        </div>
      )}

      {spaces.length > 0 && (
        <div className="mb-5 flex gap-1.5 overflow-x-auto pb-1" role="tablist" aria-label="Filter spaces">
          {FILTERS.map(([k, label]) =>
            k === "all" || counts[k] ? (
              <button
                key={k}
                role="tab"
                aria-selected={filter === k}
                onClick={() => setFilter(k)}
                className={cn(
                  "inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full border px-3 text-[13px] text-muted-foreground transition-colors hover:text-foreground",
                  filter === k && "border-primary bg-primary/14 font-semibold text-primary hover:text-primary",
                )}
              >
                {label}
                <span className="font-mono text-[11px] tabular-nums opacity-70">{counts[k]}</span>
              </button>
            ) : null,
          )}
        </div>
      )}

      {loading ? (
        <Grid>
          {Array.from({ length: 6 }, (_, i) => (
            <div key={i} className="overflow-hidden rounded-2xl border bg-card">
              <Skeleton className="aspect-[16/10] rounded-none" />
              <div className="space-y-2 p-4">
                <Skeleton className="h-4 w-2/3" />
                <Skeleton className="h-3 w-1/3" />
              </div>
            </div>
          ))}
        </Grid>
      ) : !spaces.length ? (
        <div className="flex flex-col items-center rounded-2xl border border-dashed px-4 py-16 text-center">
          <span className="mb-4 grid size-12 place-items-center rounded-xl bg-primary/14 text-primary"><Layers className="size-6" /></span>
          <h3 className="font-semibold">No spaces yet</h3>
          <p className="mt-1.5 max-w-sm text-sm text-muted-foreground">Record a slow walkthrough of a room with your phone and upload the video.</p>
          <Button className="mt-5" onClick={onNew}><Plus /> New space</Button>
        </div>
      ) : !shown.length ? (
        <p className="rounded-2xl border border-dashed px-4 py-12 text-center text-sm text-muted-foreground">No space matches “{q}”.</p>
      ) : (
        <Grid>
          {shown.map((s, i) => (
            <motion.div key={s.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25, delay: Math.min(i, 10) * 0.03 }}>
              <SpaceCard space={s} onOpen={() => onOpen(s.id)} />
            </motion.div>
          ))}
        </Grid>
      )}
    </main>
  );
}

function Grid({ children }: { children: React.ReactNode }) {
  return <section className="grid grid-cols-[repeat(auto-fill,minmax(280px,1fr))] gap-4" aria-live="polite">{children}</section>;
}

function SpaceCard({ space: s, onOpen }: { space: Space; onOpen: () => void }) {
  const busy = isBusy(s.job);
  const meta: string[] = [];
  if (s.objects) meta.push(`${s.objects} objects`);
  if (s.verification?.objects) meta.push(`${s.verification.verified}/${s.verification.objects} verified`);
  if (s.area) meta.push(`${s.area} m²`);
  if (!meta.length && s.splats) meta.push(`${(s.splats / 1e6).toFixed(1)}M splats`);

  return (
    <article
      tabIndex={0}
      onClick={(e) => !(e.target as HTMLElement).closest("a") && onOpen()}
      onKeyDown={(e) => e.key === "Enter" && onOpen()}
      className="group cursor-pointer overflow-hidden rounded-2xl border bg-card outline-none transition hover:-translate-y-0.5 hover:border-[#363b47] hover:shadow-[0_6px_18px_rgba(0,0,0,.35)] focus-visible:ring-2 focus-visible:ring-ring"
    >
      <div className="relative grid aspect-[16/10] place-items-center overflow-hidden bg-[radial-gradient(120%_120%_at_30%_20%,#242833,#15171c)]">
        {s.ready ? (
          // eslint-disable-next-line @next/next/no-img-element -- served by the backend, not part of the build
          <img src={api.floorplanUrl(s.id, false, s.local)} alt="" loading="lazy" className="size-full bg-[#f2f2ef] object-contain p-2.5" />
        ) : (
          <Box className="size-11 text-faint" strokeWidth={1.5} />
        )}
        <StatusPill space={s} className="absolute top-2.5 left-2.5 shadow-sm backdrop-blur" />
      </div>
      <div className="flex flex-col gap-1.5 px-4 py-3.5">
        <h3 className="truncate text-[15px] font-semibold" title={s.name}>{s.name}</h3>
        <div className="min-h-[18px] text-[12.5px] text-muted-foreground">{meta.join(" · ") || (busy && s.job ? jobLine(s.job) : " ")}</div>
        {busy && s.job && (
          <>
            <Bar value={jobProgress(s.job)} />
            <div className="truncate text-xs text-faint">{jobLine(s.job)}</div>
          </>
        )}
        <div className="mt-1 flex items-center justify-between text-xs">
          <span className="text-muted-foreground">{ago(s.created)}</span>
          {s.ready && (
            <Button asChild size="sm" variant="outline" className="rounded-full">
              <a href={api.viewerHref(s.id)}>Open 3D</a>
            </Button>
          )}
        </div>
      </div>
    </article>
  );
}
