"use client";

import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { Cpu, Plus, Settings } from "lucide-react";
import { api, captureToken, type Health, type Space } from "@/lib/api";
import { isBusy } from "@/lib/pipeline";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { NewSpaceDialog, SettingsDialog } from "./dialogs";
import { SpaceList } from "./space-list";
import { SpaceView } from "./space-view";
import { Logo, Pill } from "./status";

// Two views on one page, routed by the hash so links from the viewer and layout editor keep working:
// the space list (#) and a space page (#space=<id>).
function readHash() {
  const m = location.hash.match(/space=([^&]+)/);
  return m ? decodeURIComponent(m[1]) : null;
}

export function Dashboard() {
  const [health, setHealth] = useState<Health | null>(null);
  const [online, setOnline] = useState(false);
  const [spaces, setSpaces] = useState<Space[]>([]);
  const [loading, setLoading] = useState(true);
  const [current, setCurrent] = useState<string | null>(null);
  const [currentName, setCurrentName] = useState("");
  const [newOpen, setNewOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [listTick, setListTick] = useState(0);

  const checkHealth = useCallback(async () => {
    const h = await api.health();
    setHealth(h);
    setOnline(!!h);
    return h;
  }, []);

  // boot: token from the URL, backend health, hash route
  useEffect(() => {
    captureToken();
    const route = () => setCurrent(readHash());
    route();
    window.addEventListener("hashchange", route);
    return () => window.removeEventListener("hashchange", route);
  }, [checkHealth]);

  // the list polls quickly while something is processing, slowly otherwise
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      let list: Space[] | null = null;
      try {
        list = (await checkHealth()) ? await api.spaces() : await api.staticSpaces(); // also keeps the engine pill current
      } catch {
        /* keep the last list */
      }
      if (!alive) return;
      if (list) setSpaces(list);
      setLoading(false);
      timer = setTimeout(load, (list || []).some((s) => isBusy(s.job)) ? 3000 : 15000);
    };
    load();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [listTick, checkHealth]);

  const go = (id: string | null) => {
    location.hash = id ? `space=${encodeURIComponent(id)}` : "";
  };
  const onName = useCallback((n: string) => setCurrentName(n), []);

  useEffect(() => {
    document.title = current && currentName ? `${currentName} · Parallax` : "Parallax";
  }, [current, currentName]);

  const newSpace = useCallback(() => {
    if (!online) return toast.error("Uploading needs the backend");
    setNewOpen(true);
  }, [online]);

  // "n" starts a new space from anywhere outside a text field
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "n" && !e.metaKey && !e.ctrlKey && !(e.target as HTMLElement).closest("input, textarea, [contenteditable=true], [role=dialog], [role=alertdialog]")) newSpace();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [newSpace]);

  return (
    <div className="flex min-h-dvh flex-col">
      <header className="sticky top-0 z-50 flex h-14 items-center gap-3.5 border-b bg-background/85 px-4 backdrop-blur-md sm:px-5">
        <a href="#" onClick={(e) => { e.preventDefault(); go(null); }} className="flex items-center gap-2.5 text-base font-bold" aria-label="Parallax home">
          <Logo /> Parallax
        </a>
        {current && (
          <nav className="hidden min-w-0 items-center gap-2 text-sm text-muted-foreground sm:flex">
            <span className="text-faint">/</span>
            <a href="#" onClick={(e) => { e.preventDefault(); go(null); }} className="hover:text-foreground">Spaces</a>
            <span className="text-faint">/</span>
            <span className="max-w-[40vw] truncate font-semibold text-foreground">{currentName}</span>
          </nav>
        )}
        <div className="ml-auto flex items-center gap-2">
          <EnginePill health={health} online={online} loading={loading} />
          <Tooltip>
            <TooltipTrigger asChild>
              <Button variant="ghost" size="icon" aria-label="GPU worker settings" onClick={() => (online ? setSettingsOpen(true) : toast.error("Settings need the backend"))}>
                <Settings />
              </Button>
            </TooltipTrigger>
            <TooltipContent>GPU worker settings</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button onClick={newSpace} className="rounded-full px-3.5"><Plus /> New space</Button>
            </TooltipTrigger>
            <TooltipContent>Shortcut: N</TooltipContent>
          </Tooltip>
        </div>
      </header>

      {current ? (
        <SpaceView key={current} id={current} onName={onName} onGone={() => { go(null); setListTick((t) => t + 1); }} />
      ) : (
        <SpaceList spaces={spaces} loading={loading} online={online} onOpen={go} onNew={newSpace} />
      )}

      <NewSpaceDialog open={newOpen} onOpenChange={setNewOpen} health={health} onCreated={(id) => { setListTick((t) => t + 1); go(id); }} />
      <SettingsDialog open={settingsOpen} onOpenChange={setSettingsOpen} onSaved={checkHealth} />
    </div>
  );
}

function EnginePill({ health, online, loading }: { health: Health | null; online: boolean; loading: boolean }) {
  if (loading && !health) return <Pill>Checking…</Pill>;
  if (!online) return <Pill>Static site</Pill>;
  if (health?.capabilities.canReconstruct) return <Pill tone="ok"><span className="size-1.5 rounded-full bg-current" />GPU ready</Pill>;
  if (health?.gpuWorker) return <Pill tone="ok"><Cpu className="size-3" />Remote GPU linked</Pill>;
  return <Pill tone="warn">No GPU</Pill>;
}
