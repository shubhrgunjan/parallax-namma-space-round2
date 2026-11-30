// Typed client for the Parallax backend (server/app.py), used by the dashboard.
// The viewer and layout editor keep their own copy (engine/api.js); both share the token in localStorage.
// On a static deployment (no backend) `online` stays false and the list falls back to scenes/index.json.

import { formatColmapActivity } from "./colmap-activity.js";

const TOKEN_KEY = "namma-space:token";

export type StageState = "pending" | "running" | "done" | "skipped" | "failed";
export type Stage = { state: StageState; detail?: string; progress?: number; started?: number; ended?: number; lastActivityAt?: number };
export type JobState = "draft" | "queued" | "running" | "review" | "done" | "failed" | "cancelled";
export type Job = {
  state: JobState;
  stages: Record<string, Stage>;
  log?: string[];
  logCount?: number;
  started?: number;
  finished?: number;
  error?: string;
};
export type Verification = { objects?: number; verified?: number; mean_agreement?: number | null };
export type Space = {
  id: string;
  name: string;
  sample?: boolean;
  /** bundled with this static site (scenes/index.json), so its files are here, not on the backend */
  local?: boolean;
  created?: number | null;
  ready?: boolean;
  objects?: number;
  splats?: number;
  area?: number;
  pois?: number;
  verification?: Verification | null;
  hasLayout?: boolean;
  job?: Job | null;
};
export type Health = {
  ok: boolean;
  capabilities: { canReconstruct: boolean; canBuildSpace?: boolean; remoteRender?: boolean };
  tokenRequired?: boolean;
  gpuWorker?: string | null;
};
export type Settings = { gpuWorkerUrl?: string; hasWorkerToken?: boolean };
export type SettingsResult = { worker?: { reachable: boolean; canReconstruct?: boolean; error?: string } | null };

function token() {
  try {
    return localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

/** ?token=… in the URL (printed by the Colab notebook / `parallax url`) is remembered for writes, then removed. */
export function captureToken() {
  const t = new URLSearchParams(location.search).get("token");
  if (!t) return;
  try {
    localStorage.setItem(TOKEN_KEY, t);
  } catch {
    /* private mode */
  }
  const url = new URL(location.href);
  url.searchParams.delete("token");
  history.replaceState(null, "", url);
}

// The backend's address: "" when the Thor serves this site, else /config.json's "api" (the public static export,
// scripts/export_static.py). Loaded by health(), which the dashboard calls first.
let BASE = "";
// the public site lists only these spaces (config.json "spaces") plus any made from this browser, not every space
// on the backend (test runs, half-built jobs)
let LISTED: string[] | null = null;
const MINE_KEY = "parallax:my-spaces";
const mine = (): string[] => {
  try {
    return JSON.parse(localStorage.getItem(MINE_KEY) || "[]");
  } catch {
    return [];
  }
};
export function rememberMine(id: string) {
  try {
    localStorage.setItem(MINE_KEY, JSON.stringify([...new Set([...mine(), id])]));
  } catch {
    /* private mode */
  }
}
let configLoaded: Promise<void> | null = null;
function loadConfig() {
  configLoaded ??= fetch("/config.json", { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : {}))
    .then((c: { api?: string; spaces?: string[] }) => {
      BASE = (c.api || "").replace(/\/$/, "");
      LISTED = Array.isArray(c.spaces) ? c.spaces : null;
    })
    .catch(() => {});
  return configLoaded;
}
const at = (path: string) => BASE + path;

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "X-Namma-Token": token() };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  await loadConfig();
  const r = await fetch(at(path), { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      msg = (await r.json()).detail || msg;
    } catch {
      /* not json */
    }
    throw new Error(msg);
  }
  return r.json();
}

const enc = encodeURIComponent;

export const api = {
  async health(): Promise<Health | null> {
    try {
      await loadConfig();
      const r = await fetch(at("/api/health"), { cache: "no-store" });
      if (r.ok && (r.headers.get("content-type") || "").includes("json")) return await r.json();
    } catch {
      /* static deployment */
    }
    return null;
  },
  spaces: async () => {
    const all = await req<Space[]>("GET", "/api/spaces");
    if (!LISTED) return all;
    const keep = new Set([...LISTED, ...mine()]);
    return all.filter((s) => keep.has(s.id));
  },
  staticSpaces: async (): Promise<Space[]> =>
    ((await (await fetch("/scenes/index.json")).json()) as Space[]).map((s) => ({ ...s, local: true })),
  space: async (id: string) => {
    const space = await req<Space>("GET", `/api/spaces/${enc(id)}`);
    const poses = space.job?.stages.poses;
    if (poses?.state === "running") {
      const activity = await fetch(at(`/api/spaces/${enc(id)}/preview/train.json`), { cache: "no-store" })
        .then((r) => r.ok ? r.json() : null).catch(() => null);
      const detail = formatColmapActivity(activity, poses.started);
      if (detail) poses.detail = detail;
    }
    return space;
  },
  create: (meta: { name: string; preset: string; review: boolean; scale: number | null }) =>
    req<{ id: string }>("POST", "/api/spaces", meta),
  start: (id: string) => req("POST", `/api/spaces/${enc(id)}/start`),
  cancel: (id: string) => req("POST", `/api/spaces/${enc(id)}/cancel`),
  rename: (id: string, name: string) => req("PATCH", `/api/spaces/${enc(id)}`, { name }),
  remove: (id: string) => req("DELETE", `/api/spaces/${enc(id)}`),
  approveLayout: (id: string) => req("POST", `/api/spaces/${enc(id)}/layout/approve`),
  rebuild: (id: string) => req("POST", `/api/spaces/${enc(id)}/rebuild`),
  settings: () => req<Settings>("GET", "/api/settings"),
  saveSettings: (s: { gpuWorkerUrl: string; gpuWorkerToken?: string }) => req<SettingsResult>("PUT", "/api/settings", s),

  /** Raw streaming upload with progress (XHR: fetch has no upload progress). */
  upload(id: string, file: File, onProgress?: (loaded: number, total: number) => void) {
    return new Promise<void>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", at(`/api/spaces/${enc(id)}/upload?filename=${enc(file.name)}`));
      xhr.setRequestHeader("X-Namma-Token", token());
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded, e.total);
      xhr.onload = () => {
        let data: { detail?: string } = {};
        try {
          data = JSON.parse(xhr.responseText);
        } catch {
          /* ignore */
        }
        if (xhr.status < 300) resolve();
        else reject(new Error(data.detail || `Upload failed (${xhr.status})`));
      };
      xhr.onerror = () => reject(new Error("Network error during upload"));
      xhr.send(file);
    });
  },

  previewUrl: (id: string, file: string) => at(`/api/spaces/${enc(id)}/preview/${file}?t=${Date.now()}`),
  floorplanUrl: (id: string, bust = false, local = false) =>
    (local ? "" : BASE) + `/scenes/${enc(id)}/floorplan.png${bust ? `?t=${Date.now()}` : ""}`,
  viewerHref: (id: string) => `/spaces/${enc(id)}`,
  layoutHref: (id: string) => `/spaces/${enc(id)}/layout`,
};
