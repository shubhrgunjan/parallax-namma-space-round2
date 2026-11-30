"use client";

import { useRef, useState } from "react";
import { toast } from "sonner";
import { ChevronRight, FileArchive, FileVideo, Upload } from "lucide-react";
import { api, rememberMine, type Health } from "@/lib/api";
import { mb } from "@/lib/pipeline";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Bar } from "./status";
import { cn } from "@/lib/utils";

// twin: photoreal splat over the measured plan (POIs, search, paths), minutes; replica: every object generated as a
// clean mesh with physics, ~35-80 min a room
const BUILDS = [
  { id: "twin", title: "Photoreal twin", note: "Walk the real video in 3D, with POIs and paths · about 8 min a room" },
  { id: "clean", title: "Clean replica", note: "Every object a clean mesh with physics · 35-80 min a room" },
] as const;

const nameFromFile = (f: File) =>
  f.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).slice(0, 80);

type Upload = { loaded: number; total: number; rate: number; eta: number } | "starting";

/** New space: pick a video (or a zip of photos), upload it with live progress, start the pipeline. */
export function NewSpaceDialog({ open, onOpenChange, health, onCreated }: {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  health: Health | null;
  onCreated: (id: string) => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [review, setReview] = useState(false);
  const [preset, setPreset] = useState<(typeof BUILDS)[number]["id"]>("twin");
  const [scale, setScale] = useState("");
  const [over, setOver] = useState(false);
  const [upload, setUpload] = useState<Upload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const noGpu = !!health && !health.capabilities.canReconstruct && !health.gpuWorker;

  const reset = () => {
    setFile(null); setName(""); setReview(false); setPreset("twin"); setScale(""); setUpload(null); setError(null);
  };
  const pick = (f?: File) => {
    if (!f) return;
    setFile(f);
    setName((n) => n || nameFromFile(f));
    setError(null);
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file || upload) return;
    setError(null);
    setUpload({ loaded: 0, total: file.size, rate: 0, eta: 0 });
    let id: string | undefined;
    try {
      ({ id } = await api.create({ name: name.trim() || nameFromFile(file), preset, review, scale: parseFloat(scale) || null }));
      rememberMine(id);               // shown on a public site's list even though it isn't one of the picked spaces
      const t0 = performance.now();
      await api.upload(id, file, (loaded, total) => {
        const rate = loaded / Math.max(0.001, (performance.now() - t0) / 1000);
        setUpload({ loaded, total, rate, eta: rate ? (total - loaded) / rate : 0 });
      });
      setUpload("starting");
      await api.start(id);
      toast.success("Upload complete. Processing has started");
      onOpenChange(false);
      reset();
      onCreated(id);
    } catch (err) {
      setError((err as Error).message);
      setUpload(null);
      if (id) api.remove(id).catch(() => {});
    }
  };

  const busy = !!upload;
  const zip = file?.name.toLowerCase().endsWith(".zip");
  return (
    <Dialog open={open} onOpenChange={(o) => { if (!busy) { onOpenChange(o); if (!o) reset(); } }}>
      <DialogContent className="sm:max-w-[540px]" showCloseButton={!busy}>
        <form onSubmit={submit} className="flex flex-col gap-4">
          <DialogHeader>
            <DialogTitle>New space</DialogTitle>
            <DialogDescription>A slow, steady walkthrough of the room works best. See docs/SOP.md for the capture guide.</DialogDescription>
          </DialogHeader>

          <button
            type="button"
            disabled={busy}
            onClick={() => input.current?.click()}
            onDragEnter={(e) => { e.preventDefault(); setOver(true); }}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={(e) => { e.preventDefault(); setOver(false); }}
            onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files[0]); }}
            className={cn(
              "flex flex-col items-center gap-1.5 rounded-xl border-[1.5px] border-dashed border-[#363b47] bg-muted px-4 py-7 text-center transition-colors hover:border-primary hover:bg-primary/14",
              over && "border-primary bg-primary/14",
              file && "border-solid border-primary",
            )}
          >
            {file ? (zip ? <FileArchive className="size-7 text-primary" /> : <FileVideo className="size-7 text-primary" />) : <Upload className="size-7 text-faint" />}
            <b className="text-sm">{file ? file.name : "Drop a walkthrough video, or click to browse"}</b>
            <small className="text-xs text-muted-foreground">{file ? `${mb(file.size)} MB · ${zip ? "zip of photos" : "walkthrough video"}` : ".mp4 / .mov · or a .zip of photos"}</small>
          </button>
          <input ref={input} type="file" accept="video/*,.mov,.mp4,.zip" hidden onChange={(e) => pick(e.target.files?.[0])} />

          <div className="grid gap-2">
            <Label htmlFor="space-name">Name</Label>
            <Input id="space-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Robotics lab, my flat" maxLength={80} disabled={busy} />
          </div>

          <div className="grid grid-cols-2 gap-2" role="radiogroup" aria-label="Build">
            {BUILDS.map((b) => (
              <button
                key={b.id}
                type="button"
                role="radio"
                aria-checked={preset === b.id}
                disabled={busy}
                onClick={() => setPreset(b.id)}
                className={cn(
                  "flex flex-col gap-0.5 rounded-xl border bg-muted p-3 text-left transition-colors hover:border-primary",
                  preset === b.id && "border-primary bg-primary/14",
                )}
              >
                <b className="text-sm font-semibold">{b.title}</b>
                <small className="text-xs text-muted-foreground">{b.note}</small>
              </button>
            ))}
          </div>

          <label className="flex cursor-pointer items-start gap-3 rounded-xl border bg-muted p-3">
            <Checkbox checked={review} onCheckedChange={(v) => setReview(v === true)} disabled={busy} className="mt-0.5" />
            <span className="flex flex-col gap-0.5">
              <b className="text-sm font-semibold">Let me review the layout before building</b>
              <small className="text-xs text-muted-foreground">Pauses after the plan is made so you can fix anything in the layout editor first.</small>
            </span>
          </label>

          <Collapsible>
            <CollapsibleTrigger className="group inline-flex items-center gap-1 text-[13px] text-muted-foreground hover:text-foreground">
              <ChevronRight className="size-3.5 transition-transform group-data-[state=open]:rotate-90" /> Advanced
            </CollapsibleTrigger>
            <CollapsibleContent className="mt-3 grid gap-2">
              <Label htmlFor="space-scale">Scale override (metres per unit)</Label>
              <Input id="space-scale" type="number" step="any" min="0" value={scale} onChange={(e) => setScale(e.target.value)} placeholder="auto (metric)" disabled={busy} />
              <small className="text-xs text-faint">Leave empty: scale is measured (metric depth + standard sizes).</small>
            </CollapsibleContent>
          </Collapsible>

          {file && noGpu && <p className="text-[13px] text-warn">This machine has no GPU and no GPU worker is linked (Settings).</p>}
          {upload && (
            <div className="grid gap-1.5">
              <Bar value={upload === "starting" ? 1 : upload.loaded / upload.total} />
              <small className="font-mono text-xs text-muted-foreground tabular-nums">
                {upload === "starting"
                  ? "Starting…"
                  : `Uploading ${mb(upload.loaded)} / ${mb(upload.total)} MB · ${(upload.rate / 1e6).toFixed(1)} MB/s${upload.eta > 1 ? ` · ${Math.ceil(upload.eta)}s left` : ""}`}
              </small>
            </div>
          )}
          {error && <p className="text-[13px] text-destructive">{error}</p>}

          <DialogFooter>
            <Button type="button" variant="outline" disabled={busy} onClick={() => { onOpenChange(false); reset(); }}>Cancel</Button>
            <Button type="submit" disabled={!file || busy}>Create space</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

/** Where processing runs: this machine's GPU, or another Parallax server reached by URL + token. */
export function SettingsDialog({ open, onOpenChange, onSaved }: { open: boolean; onOpenChange: (o: boolean) => void; onSaved: () => void }) {
  const [url, setUrl] = useState("");
  const [token, setToken] = useState("");
  const [hasToken, setHasToken] = useState(false);
  const [status, setStatus] = useState<{ tone: "ok" | "warn" | "muted"; text: string } | null>(null);
  const [saving, setSaving] = useState(false);

  const load = async () => {
    setStatus(null);
    setToken("");
    try {
      const s = await api.settings();
      setUrl(s.gpuWorkerUrl || "");
      setHasToken(!!s.hasWorkerToken);
    } catch (e) {
      setStatus({ tone: "warn", text: (e as Error).message });
    }
  };

  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setStatus({ tone: "muted", text: "Testing connection…" });
    try {
      const body: { gpuWorkerUrl: string; gpuWorkerToken?: string } = { gpuWorkerUrl: url };
      if (token) body.gpuWorkerToken = token;
      const r = await api.saveSettings(body);
      if (!r.worker) setStatus({ tone: "muted", text: "Processing will run on this machine." });
      else if (!r.worker.reachable) setStatus({ tone: "warn", text: `Saved, but not reachable: ${r.worker.error}` });
      else if (!r.worker.canReconstruct) setStatus({ tone: "warn", text: "Reachable, but that machine reports no GPU." });
      else setStatus({ tone: "ok", text: "Connected. New uploads will be processed there." });
      if (token) setHasToken(true);
      setToken("");
      onSaved();
    } catch (err) {
      setStatus({ tone: "warn", text: (err as Error).message });
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(o) => { onOpenChange(o); if (o) load(); }}>
      <DialogContent className="sm:max-w-[500px]">
        <form onSubmit={save} className="flex flex-col gap-4">
          <DialogHeader>
            <DialogTitle>GPU worker</DialogTitle>
            <DialogDescription>Processing runs on this machine&apos;s GPU. To process on another GPU machine running Parallax instead, paste its worker URL and token.</DialogDescription>
          </DialogHeader>
          <div className="grid gap-2">
            <Label htmlFor="worker-url">Worker URL</Label>
            <Input id="worker-url" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://… (empty = this machine)" />
          </div>
          <div className="grid gap-2">
            <Label htmlFor="worker-token">Worker token</Label>
            <Input id="worker-token" type="password" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)}
              placeholder={hasToken ? "saved, leave blank to keep" : "token of the other machine"} />
          </div>
          {status && <p className={cn("text-[13px]", status.tone === "ok" ? "text-ok" : status.tone === "warn" ? "text-warn" : "text-muted-foreground")}>{status.text}</p>}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>Close</Button>
            <Button type="submit" disabled={saving}>Save & test</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
