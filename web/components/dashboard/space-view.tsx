"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ArrowDownToLine, Box, Check, Copy, ExternalLink, Hammer, Loader2, Minus, PencilRuler, Play, RotateCw, Square, Trash2, X } from "lucide-react";
import { api, type Job, type Space, type Stage } from "@/lib/api";
import { LIVE, STAGES, dur, hasUnknownProgress, isBusy, jobProgress, jobProgressLabel, reviewStage, stagesOf, type StageKey } from "@/lib/pipeline";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter,
  AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Bar, StatusPill } from "./status";
import { cn } from "@/lib/utils";

const EMPTY_JOB = (s: Space): Job => ({ state: s.ready ? "done" : "draft", stages: {}, log: [] });

/** One space: pipeline timeline on the left, live view / plan / streaming log on the right. Polls while it runs. */
export function SpaceView({ id, onGone, onName }: { id: string; onGone: () => void; onName: (name: string) => void }) {
  const [space, setSpace] = useState<Space | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState("live");
  const [tick, setTick] = useState(0); // forces a refresh after an action
  const refresh = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      try {
        const s = await api.space(id);
        if (!alive) return;
        setSpace(s);
        setError(null);
        onName(s.name);
        const job = s.job;
        if (isBusy(job) || job?.state === "review") timer = setTimeout(load, isBusy(job) ? 1500 : 5000);
        else if (s.sample && job?.state === "failed") timer = setTimeout(load, 10000);
      } catch (e) {
        if (alive) {
          setError((e as Error).message);
          timer = setTimeout(load, 3000); // reconnect after a worker/server recovery
        }
      }
    };
    load();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [id, tick, onName]);

  if (error && !space)
    return (
      <div className="grid flex-1 place-items-center p-8 text-center">
        <div>
          <h1 className="text-lg font-semibold">Space not found</h1>
          <p className="mt-1 text-sm text-muted-foreground">{error}</p>
          <Button variant="outline" className="mt-4" onClick={onGone}>Back to spaces</Button>
        </div>
      </div>
    );
  if (!space)
    return (
      <div className="grid flex-1 place-items-center text-muted-foreground">
        <Loader2 className="size-5 animate-spin" />
      </div>
    );

  const job = space.job || EMPTY_JOB(space);
  const busy = isBusy(job);
  return (
    <div className="grid min-h-0 flex-1 grid-cols-1 lg:h-[calc(100dvh-56px)] lg:grid-cols-[360px_1fr]">
      <aside className="flex flex-col gap-5 overflow-auto border-b bg-card px-5 py-6 lg:border-r lg:border-b-0">
        <Title space={space} job={job} onRenamed={refresh} />
        <Banner space={space} job={job} onChange={refresh} showLog={() => setTab("log")} />
        {error && <p role="status" className="text-xs text-muted-foreground">Connection interrupted. Retrying; showing the last received status.</p>}
        {busy && <div className="space-y-2">
          <div className="text-xs text-muted-foreground">{jobProgressLabel(job)} · stage-weighted completion</div>
          <Bar value={jobProgress(job)} />
          {hasUnknownProgress(job) && <p className="text-xs text-muted-foreground">Completed work only. Camera reconstruction has no reliable percentage; live activity is shown below.</p>}
        </div>}
        <Timeline job={job} />
        <Stats space={space} />
        <Actions space={space} job={job} onChange={refresh} onGone={onGone} />
      </aside>
      <section className="flex min-h-[70vh] min-w-0 flex-col lg:min-h-0">
        <Tabs value={tab} onValueChange={setTab} className="flex min-h-0 flex-1 flex-col gap-0">
          <div className="flex items-center gap-3 border-b px-4 py-2.5">
            <TabsList>
              <TabsTrigger value="live">Live view</TabsTrigger>
              <TabsTrigger value="plan">Plan</TabsTrigger>
              <TabsTrigger value="log">
                Log {job.logCount ? <span className="font-mono text-[11px] text-faint tabular-nums">{job.logCount}</span> : null}
              </TabsTrigger>
            </TabsList>
            {busy && (
              <span className="ml-auto inline-flex items-center gap-1.5 text-xs text-faint">
                <span className="size-1.5 animate-pulse rounded-full bg-route" /> updates live
              </span>
            )}
          </div>
          <TabsContent value="live" className="flex min-h-0 flex-1 p-4"><LiveView space={space} job={job} /></TabsContent>
          <TabsContent value="plan" className="flex min-h-0 flex-1 p-4"><PlanView space={space} job={job} /></TabsContent>
          <TabsContent value="log" className="flex min-h-0 flex-1 p-4"><LogView job={job} /></TabsContent>
        </Tabs>
      </section>
    </div>
  );
}

function Title({ space, job, onRenamed }: { space: Space; job: Job; onRenamed: () => void }) {
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(space.name);
  const busy = isBusy(job);
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(t);
  }, [busy]);

  const save = async () => {
    setEditing(false);
    const n = name.trim();
    if (!n || n === space.name) return setName(space.name);
    try {
      await api.rename(space.id, n);
      toast.success("Renamed");
      onRenamed();
    } catch (e) {
      toast.error((e as Error).message);
      setName(space.name);
    }
  };

  return (
    <div>
      {editing ? (
        <input
          autoFocus
          value={name}
          maxLength={80}
          onChange={(e) => setName(e.target.value)}
          onFocus={(e) => e.target.select()}
          onBlur={save}
          onKeyDown={(e) => {
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") { setName(space.name); setEditing(false); }
          }}
          className="w-full rounded-md bg-transparent px-1 text-xl font-bold leading-tight outline-none ring-2 ring-primary"
        />
      ) : (
        <h1
          tabIndex={space.sample ? -1 : 0}
          title={space.sample ? undefined : "Click to rename"}
          onClick={() => !space.sample && (setName(space.name), setEditing(true))}
          onKeyDown={(e) => e.key === "Enter" && !space.sample && setEditing(true)}
          className={cn("rounded-md text-xl leading-tight font-bold break-words outline-none", !space.sample && "cursor-text hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-ring")}
        >
          {space.name}
        </h1>
      )}
      <div className="mt-2 flex flex-wrap items-center gap-2.5 text-[12.5px]">
        <StatusPill space={space} />
        {job.started ? (
          <span className="text-muted-foreground">
            {job.finished && !busy ? `took ${dur(job.finished - job.started)}` : `running ${dur(now - job.started)}`}
          </span>
        ) : null}
      </div>
    </div>
  );
}

function Banner({ space, job, onChange, showLog }: { space: Space; job: Job; onChange: () => void; showLog: () => void }) {
  if (job.state === "review")
    return (
      <div className="flex flex-col gap-1.5 rounded-xl border border-primary/35 bg-primary/14 p-3.5 text-[13px]">
        <b>The layout is ready for your review.</b>
        <span className="text-muted-foreground">Check every object against the video, fix anything wrong, then build. Nothing is generated until you approve.</span>
        <div className="mt-1.5 flex flex-wrap gap-2">
          <Button asChild size="sm"><a href={api.layoutHref(space.id)}><PencilRuler /> Open layout editor</a></Button>
          <Button size="sm" variant="outline" onClick={() => act(() => api.approveLayout(space.id), "Building from your layout", onChange)}>
            <Hammer /> Approve & build
          </Button>
        </div>
      </div>
    );
  if (job.state === "failed" && job.error)
    return (
      <div className="flex flex-col gap-1.5 rounded-xl border border-destructive/35 bg-destructive/14 p-3.5 text-[13px]">
        <b>Processing stopped</b>
        <span className="max-h-32 overflow-auto whitespace-pre-wrap">{job.error}</span>
        <div className="mt-1.5 flex flex-wrap gap-2">
          {!space.sample && <Button size="sm" variant="outline" onClick={() => act(() => api.start(space.id), "Resuming. Finished steps are reused", onChange)}><Play /> Resume</Button>}
          <Button size="sm" variant="ghost" onClick={showLog}>Show log</Button>
        </div>
      </div>
    );
  return null;
}

async function act(fn: () => Promise<unknown>, ok: string, then?: () => void) {
  try {
    await fn();
    toast.success(ok);
    then?.();
  } catch (e) {
    toast.error((e as Error).message);
  }
}

const NODE: Record<string, string> = {
  done: "bg-ok border-ok text-background",
  running: "border-route text-route bg-route/14",
  failed: "bg-destructive border-destructive text-background",
  skipped: "text-faint",
};

function Timeline({ job }: { job: Job }) {
  const shown = stagesOf(job);
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!isBusy(job)) return;
    const t = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(t);
  }, [job]);
  if (!shown.length) return null;
  return (
    <ol className="relative">
      {shown.map(([k, label, hint], i) => {
        const st: Stage = k === "review" ? reviewStage(job) : job.stages[k] || { state: "pending" };
        const t = st.ended && st.started ? dur(st.ended - st.started) : st.state === "running" && st.started ? dur(now - st.started) : "";
        const unknown = k === "poses" && st.state === "running";
        const pct = st.state === "running" && st.progress && !unknown ? `${Math.round(st.progress * 100)}%` : "";
        return (
          <li key={k} title={hint} className="relative pb-4 pl-9">
            {i < shown.length - 1 && <span className={cn("absolute top-6 bottom-0 left-[11px] w-0.5 bg-border", st.state === "done" && "bg-ok/45")} />}
            <span className={cn("absolute top-0 left-0 grid size-6 place-items-center rounded-full border-2 border-[#363b47] bg-muted text-faint", NODE[st.state])}>
              {st.state === "done" ? <Check className="size-3.5" strokeWidth={3} /> : st.state === "running" ? <Loader2 className="size-3 animate-spin" /> : st.state === "failed" ? <X className="size-3.5" strokeWidth={3} /> : st.state === "skipped" ? <Minus className="size-3" /> : null}
            </span>
            <div className="flex min-h-6 items-baseline justify-between gap-2 pt-0.5">
              <b className={cn("text-sm font-semibold", st.state === "pending" && "text-faint")}>{label}</b>
              <span className="font-mono text-[11px] whitespace-nowrap text-faint tabular-nums">{[pct, t].filter(Boolean).join(" · ")}</span>
            </div>
            {st.detail && <div className="mt-0.5 text-xs [overflow-wrap:anywhere] text-muted-foreground">{st.detail}</div>}
            {st.state === "running" && st.lastActivityAt && <div className="mt-1 text-[11px] text-faint">Last output {dur(Math.max(0, now - st.lastActivityAt))} ago{now - st.lastActivityAt > 90 ? " · no recent output; this alone does not mean the process stopped" : ""}</div>}
            {st.state === "running" && !!st.progress && !unknown && <Bar value={st.progress} className="mt-2 h-1" />}
          </li>
        );
      })}
    </ol>
  );
}

function Stats({ space: s }: { space: Space }) {
  const stats: [string, string | number][] = [];
  if (s.objects) stats.push(["Objects", s.objects]);
  if (s.verification?.objects) stats.push(["Verified", `${s.verification.verified}/${s.verification.objects}`]);
  if (s.verification?.mean_agreement != null) stats.push(["Agreement", s.verification.mean_agreement.toFixed(2)]);
  if (s.area) stats.push(["Floor", `${s.area} m²`]);
  if (s.pois) stats.push(["Places", s.pois]);
  if (!stats.length) return null;
  return (
    <div className="grid grid-cols-2 gap-2">
      {stats.map(([k, v]) => (
        <div key={k} className="flex flex-col gap-0.5 rounded-lg border bg-muted px-3 py-2">
          <span className="text-[11px] tracking-wide text-faint uppercase">{k}</span>
          <b className="text-base tabular-nums">{v}</b>
        </div>
      ))}
    </div>
  );
}

function Actions({ space: s, job, onChange, onGone }: { space: Space; job: Job; onChange: () => void; onGone: () => void }) {
  const busy = isBusy(job);
  return (
    <div className="mt-auto flex flex-wrap gap-2 border-t pt-3">
      {s.ready && <Button asChild><a href={api.viewerHref(s.id)}><Box /> Open 3D view</a></Button>}
      {s.hasLayout && job.state !== "review" && (
        <Button asChild variant="outline"><a href={api.layoutHref(s.id)}><PencilRuler /> Edit layout</a></Button>
      )}
      {s.hasLayout && !busy && job.state !== "review" && s.ready && (
        <Confirm
          title="Rebuild from the layout?"
          body="The 3D scene is built again from the current layout. Cached objects are reused; only changed or new objects are generated."
          action="Rebuild"
          onConfirm={() => act(() => api.rebuild(s.id), "Rebuilding from the layout", onChange)}
        >
          <Button variant="outline"><RotateCw /> Rebuild</Button>
        </Confirm>
      )}
      {!s.sample && busy && (
        <Button variant="outline" onClick={() => act(() => api.cancel(s.id), "Stopping. It can be resumed later", () => setTimeout(onChange, 1200))}>
          <Square /> Stop
        </Button>
      )}
      {!s.sample && (job.state === "failed" || job.state === "cancelled") && (
        <Button variant="outline" onClick={() => act(() => api.start(s.id), "Resuming. Finished steps are reused", onChange)}><Play /> Resume</Button>
      )}
      {!s.sample && (
        <Confirm
          title={`Delete “${s.name}”?`}
          body="The video, the plan and the built scene are removed from this machine. This cannot be undone."
          action="Delete"
          destructive
          onConfirm={() => act(() => api.remove(s.id), "Space deleted", onGone)}
        >
          <Button variant="ghost" className="ml-auto text-destructive hover:text-destructive"><Trash2 /> Delete</Button>
        </Confirm>
      )}
    </div>
  );
}

function Confirm({ title, body, action, destructive, onConfirm, children }: {
  title: string; body: string; action: string; destructive?: boolean; onConfirm: () => void; children: React.ReactNode;
}) {
  return (
    <AlertDialog>
      <AlertDialogTrigger asChild>{children}</AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription>{body}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction variant={destructive ? "destructive" : "default"} onClick={onConfirm}>{action}</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

// ── right side ────────────────────────────────────────────────────────────────

/** Loads the first url in `urls` that exists; keeps the previous image on screen until the next one has loaded. */
function useFirstImage(urls: string[], key: unknown) {
  const [src, setSrc] = useState<{ url: string; index: number } | null>(null);
  const [missing, setMissing] = useState(false);
  const joined = urls.join("\n");
  useEffect(() => {
    let alive = true;
    const list = joined ? joined.split("\n") : [];
    const tryAt = (i: number) => {
      if (i >= list.length) return alive && (setMissing(true), setSrc(null));
      const img = new Image();
      img.onload = () => alive && (setSrc({ url: list[i], index: i }), setMissing(false));
      img.onerror = () => tryAt(i + 1);
      img.src = list[i];
    };
    tryAt(0);
    return () => { alive = false; };
  }, [joined, key]);
  return { src, missing };
}

function Stage({ src, caption, empty, spinner }: { src?: string; caption?: string; empty: string; spinner?: boolean }) {
  return (
    <figure className="relative m-0 flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-2xl border bg-[#08090b]">
      {src ? (
        <>
          {/* eslint-disable-next-line @next/next/no-img-element -- live preview written by the pipeline */}
          <img src={src} alt={caption || ""} className="block max-h-full max-w-full object-contain" />
          {caption && (
            <figcaption className="absolute bottom-3 left-3 rounded-lg border bg-background/80 px-2.5 py-1.5 text-[12.5px] text-muted-foreground backdrop-blur">{caption}</figcaption>
          )}
          <Button asChild size="icon-sm" variant="outline" className="absolute top-3 right-3 bg-background/70 backdrop-blur">
            <a href={src} target="_blank" rel="noreferrer" aria-label="Open full size"><ExternalLink /></a>
          </Button>
        </>
      ) : (
        <div className="flex flex-col items-center gap-2.5 text-[13px] text-faint">
          {spinner && <Loader2 className="size-4 animate-spin" />}
          <span>{empty}</span>
        </div>
      )}
    </figure>
  );
}

function LiveView({ space, job }: { space: Space; job: Job }) {
  const active = STAGES.find(([k]) => job.stages[k]?.state === "running")?.[0];
  const key: StageKey | null = active || (job.state === "review" ? "review" : space.ready ? "space" : null);
  const live = key ? LIVE[key] : undefined;
  const urls: string[] = [];
  const captions: string[] = [];
  if (live) {
    urls.push(api.previewUrl(space.id, live[0]));
    captions.push(live[1]);
    if (live[0] === "build.jpg") { urls.push(api.previewUrl(space.id, "plan.jpg")); captions.push("The plan being built"); }
    if (space.ready) { urls.push(api.floorplanUrl(space.id, true, space.local)); captions.push("Built scene (top view)"); }
  }
  const { src } = useFirstImage(urls, job.logCount ?? job.state);
  return (
    <Stage
      src={src?.url}
      caption={src ? captions[src.index] : undefined}
      empty={isBusy(job) ? "Waiting for the first preview…" : "No preview yet"}
      spinner={isBusy(job)}
    />
  );
}

function PlanView({ space, job }: { space: Space; job: Job }) {
  const { src } = useFirstImage([api.previewUrl(space.id, "plan.jpg")], job.logCount ?? job.state);
  return <Stage src={src?.url} empty="The plan appears after the layout step." />;
}

function lineClass(l: string) {
  if (/❌|Error|Traceback|failed/i.test(l)) return "text-destructive";
  if (/^▸/.test(l)) return "font-medium text-primary";
  if (/⚠|warn/i.test(l)) return "text-warn";
  if (/^step \d+/.test(l)) return "text-foreground";
  return "";
}

function LogView({ job }: { job: Job }) {
  const box = useRef<HTMLPreElement>(null);
  const [follow, setFollow] = useState(true);
  const lines = job.log || [];

  // keep following the tail unless the reader scrolled up
  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [job.logCount, follow, lines.length]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      toast.success("Log copied");
    } catch {
      toast.error("Could not copy the log");
    }
  };

  return (
    <div className="relative flex min-h-0 flex-1">
      <pre
        ref={box}
        onScroll={(e) => {
          const el = e.currentTarget;
          setFollow(el.scrollTop + el.clientHeight >= el.scrollHeight - 30);
        }}
        className="m-0 min-h-0 flex-1 overflow-auto rounded-2xl border bg-[#08090b] px-4 py-3.5 font-mono text-xs leading-relaxed break-words whitespace-pre-wrap text-muted-foreground"
      >
        {lines.length ? lines.map((l, i) => <span key={i} className={lineClass(l)}>{l + "\n"}</span>) : <span className="text-faint">No log yet.</span>}
      </pre>
      <div className="absolute top-3 right-3 flex gap-1.5">
        {lines.length > 0 && (
          <Button size="icon-sm" variant="outline" className="bg-background/70 backdrop-blur" onClick={copy} aria-label="Copy log"><Copy /></Button>
        )}
      </div>
      {!follow && (
        <Button size="sm" variant="outline" className="absolute right-4 bottom-4 rounded-full bg-background/80 backdrop-blur" onClick={() => setFollow(true)}>
          <ArrowDownToLine /> Jump to latest
        </Button>
      )}
    </div>
  );
}
