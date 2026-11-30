// api.js — thin client for the Parallax backend (server/app.py).
// When the site is deployed statically (no backend), `online` is false and pages
// fall back to scenes bundled under ./scenes/.

const TOKEN_KEY = "namma-space:token";

// ?token=… in the URL (printed by the Colab notebook) is remembered for writes.
(() => {
  const t = new URLSearchParams(location.search).get("token");
  if (t) {
    try { localStorage.setItem(TOKEN_KEY, t); } catch { /* ignore */ }
    const url = new URL(location.href);
    url.searchParams.delete("token");
    history.replaceState(null, "", url);
  }
})();

export function token() {
  try { return localStorage.getItem(TOKEN_KEY) || ""; } catch { return ""; }
}

// The backend's address. The Thor serves the site itself (same origin, ""); the public static site names it in
// /config.json, written by scripts/export_static.py ({"api": "https://<thor>.ts.net:8443"}).
let BASE = "";
let configLoaded = null;
export function loadConfig() {
  configLoaded ||= fetch("/config.json", { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : {})).then((c) => { BASE = (c.api || "").replace(/\/$/, ""); }).catch(() => {});
  return configLoaded;
}
/** A backend path (/api/..., /scenes/...) as a URL the browser can fetch. */
export const backend = (path) => (path.startsWith("/") ? BASE + path : path);

async function req(method, path, body, { raw = false } = {}) {
  const headers = { "X-Namma-Token": token() };
  if (body !== undefined && !raw) headers["Content-Type"] = "application/json";
  const r = await fetch(backend(path), { method, headers, body: body === undefined ? undefined : raw ? body : JSON.stringify(body) });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return r.json();
}

// The space a page shows: /spaces/<id> (and /spaces/<id>/layout), or the older ?scene=<id>.
export function sceneIdFromUrl() {
  const m = location.pathname.match(/^\/spaces\/([^/]+)/);
  if (m && m[1] !== "_") return decodeURIComponent(m[1]);
  return new URLSearchParams(location.search).get("scene");
}

export const spaceHref = (id) => `/spaces/${encodeURIComponent(id)}`;
export const layoutHref = (id) => `/spaces/${encodeURIComponent(id)}/layout`;

export const api = {
  online: false,
  health: null,

  async init() {
    await loadConfig();
    try {
      const r = await fetch(backend("/api/health"), { cache: "no-store" });
      const ct = r.headers.get("content-type") || "";
      if (r.ok && ct.includes("json")) { this.health = await r.json(); this.online = true; }
    } catch { /* static deployment */ }
    return this.online;
  },

  spaces: () => req("GET", "/api/spaces"),
  space: (id) => req("GET", `/api/spaces/${id}`),
  create: (meta) => req("POST", "/api/spaces", meta),
  start: (id) => req("POST", `/api/spaces/${id}/start`),
  cancel: (id) => req("POST", `/api/spaces/${id}/cancel`),
  rename: (id, name) => req("PATCH", `/api/spaces/${id}`, { name }),
  remove: (id) => req("DELETE", `/api/spaces/${id}`),
  savePois: (id, pois) => req("PUT", `/api/spaces/${id}/pois`, pois),

  // ── editable steps ──────────────────────────────────────────────────────────
  // Layout (the plan from gen/layout.py, scene_graph.json v2; older v1 plans are upgraded on read):
  //   {graph, background: {url, bounds: [minX, minZ, maxX, maxZ]} | null, editable, viewsBase, state}
  layout: (id) => req("GET", `/api/spaces/${id}/layout`),
  saveLayout: (id, graph) => req("PUT", `/api/spaces/${id}/layout`, graph),
  // continue a job paused for layout review, or (re)build a finished space from its (edited) plan
  approveLayout: (id) => req("POST", `/api/spaces/${id}/layout/approve`),
  rebuild: (id) => req("POST", `/api/spaces/${id}/rebuild`),
  // 3D edits made in the viewer, applied on top of scene.glb: {version: 1, nodes: {name: {matrix: [16], hidden}}, added: [...]}
  edits: (id) => fetch(backend(`/scenes/${id}/edits.json`), { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
  saveEdits: (id, edits) => req("PUT", `/api/spaces/${id}/edits`, edits),
  settings: () => req("GET", "/api/settings"),
  saveSettings: (s) => req("PUT", "/api/settings", s),
  setToken(t) { try { localStorage.setItem(TOKEN_KEY, t); } catch { /* ignore */ } },

  // Raw streaming upload with progress (XHR: fetch has no upload progress).
  upload(id, file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", backend(`/api/spaces/${id}/upload?filename=${encodeURIComponent(file.name)}`));
      xhr.setRequestHeader("X-Namma-Token", token());
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total, e.loaded, e.total);
      xhr.onload = () => {
        let data = {};
        try { data = JSON.parse(xhr.responseText); } catch { /* ignore */ }
        xhr.status < 300 ? resolve(data) : reject(new Error(data.detail || `Upload failed (${xhr.status})`));
      };
      xhr.onerror = () => reject(new Error("Network error during upload"));
      xhr.send(file);
    });
  },
};
