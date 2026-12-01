// viewer.js — Parallax viewer: orbit or walk through a space, find objects and places, get directions, and edit
// generated scenes in 3D.

import * as THREE from "three";
import { CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { GTAOPass } from "three/addons/postprocessing/GTAOPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import RAPIER from "@dimforge/rapier3d-compat";
import { api, sceneIdFromUrl, layoutHref, backend, token } from "./api.js";
import { NavGrid, pointInPolygon } from "./navgrid.js";
import { WalkControls } from "./controls.js";
import { PoiLayer, PoiStore, searchPois, CATEGORY_COLORS, CATEGORY_LABELS, CATEGORY_GLYPH } from "./pois.js";
import { Guide, formatDistance, formatEta } from "./guide.js";
import { Minimap } from "./minimap.js";
import { SceneEditor, captureOriginals, applyEdits, repivot } from "./viewer-edit.js";
import { LightRig, loadSettings, saveSettings } from "./viewer-ui.js";
import { Joystick } from "./viewer-play.js";
import { renderConnection } from "./render-connection.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const params = new URLSearchParams(location.search);
const sceneId = sceneIdFromUrl() || "demo";
// a space bundled with the site (the public static export) loads from here; any other from the backend (/config.json)
let manifestUrl = params.get("src") || `/scenes/${encodeURIComponent(sceneId)}/scene.json`;
let baseUrl = new URL(".", new URL(manifestUrl, location.href)).href;
const isPhone = () => window.innerWidth <= 760;
// ?render=thor: the GPU server renders the splat and streams frames; this browser only draws the UI on top
let remote = ["thor", "auto"].includes(params.get("render"));
let embeddedVisible = true;
window.addEventListener("message", (event) => {
  if (event.source === window.parent && event.origin === location.origin && event.data?.type === "parallax-visibility") {
    embeddedVisible = event.data.visible !== false;
  }
});

const STEP_ICONS = {
  start: '<svg viewBox="0 0 24 24" fill="currentColor"><circle cx="12" cy="12" r="5"/></svg>',
  straight: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20V4M6 10l6-6 6 6"/></svg>',
  left: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M16 20v-8a3 3 0 0 0-3-3H5M9 5L5 9l4 4"/></svg>',
  right: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M8 20v-8a3 3 0 0 1 3-3h8M15 5l4 4-4 4"/></svg>',
  "slight-left": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M14 20v-7L8 6M8 12V6h6"/></svg>',
  "slight-right": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M10 20v-7l6-7M10 6h6v6"/></svg>',
  arrive: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2a7 7 0 0 0-7 7c0 5.3 7 13 7 13s7-7.7 7-13a7 7 0 0 0-7-7zm0 9.5A2.5 2.5 0 1 1 12 6a2.5 2.5 0 0 1 0 5.5z"/></svg>',
};

let toastTimer;
function toast(msg, ms = 2600) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}
function setLoading(frac, text) {
  $("loading").classList.toggle("preparing", frac === null);
  if (frac !== null) $("load-bar").style.width = `${Math.round(frac * 100)}%`;
  if (text) $("load-text").textContent = text;
}
let loadingClock;
function startLoadingClock() {
  const started = performance.now();
  const elapsed = $("load-time");
  elapsed.hidden = false;
  loadingClock = setInterval(() => {
    elapsed.textContent = `${Math.floor((performance.now() - started) / 1000)} seconds elapsed`;
  }, 1000);
}
function loadWatchdog() {
  let timer;
  let rejectDeadline;
  const deadline = new Promise((_, reject) => { rejectDeadline = reject; });
  return {
    deadline,
    arm(milliseconds, message) {
      clearTimeout(timer);
      timer = setTimeout(() => rejectDeadline(new Error(message)), milliseconds);
    },
    clear() { clearTimeout(timer); },
  };
}

// A WebGL draw can report active splats yet leave only the clear colour.
function hasVisibleSplatFrame(renderer) {
  const gl = renderer.getContext();
  const { drawingBufferWidth: width, drawingBufferHeight: height } = gl;
  if (gl.isContextLost() || width < 4 || height < 4) return false;
  const pixel = new Uint8Array(4);
  let firstColour;
  for (const y of [0.27, 0.5, 0.73]) {
    for (const x of [0.25, 0.5, 0.75]) {
      gl.readPixels(Math.floor(x * width), Math.floor(y * height), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
      const colour = pixel[0] * 65536 + pixel[1] * 256 + pixel[2];
      if (firstColour === undefined) firstColour = colour;
      else if (colour !== firstColour) return true;
    }
  }
  return false;
}

async function fetchJson(url) {
  const r = await fetch(url, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} — ${url}`);
  return r.json();
}
const shown = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };

// Frames rendered on the server (server/render.py). Sends the camera only when it changed and the previous
// frame has arrived, so there is never a backlog. Keep resolution and JPEG quality
// constant during movement; reducing them made camera motion visibly blurry.
function remoteStream(camera, endpoint, onUnavailable) {
  const canvas = document.createElement("canvas");
  canvas.id = "remote-view";
  $("viewport").prepend(canvas);
  const ctx = canvas.getContext("2d");
  const url = new URL(endpoint || `/api/render/${encodeURIComponent(sceneId)}`, location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : url.protocol === "http:" ? "ws:" : url.protocol;
  // Public gateways authenticate upstream privately; never send a saved admin
  // token to a cross-origin renderer.
  if (url.host === location.host && !endpoint) url.searchParams.set("token", token());
  let lastKey = "", frames = 0, sentAt = 0;
  const state = { ms: 0, takeFps: (dt) => { const f = Math.round(frames / dt); frames = 0; return f; } };
  let resolveReady, rejectReady;
  state.ready = new Promise((resolve, reject) => { resolveReady = resolve; rejectReady = reject; });
  const connection = renderConnection({ url: url.href,
    onFrame: async (data) => {
      const bmp = await createImageBitmap(data);
      if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
        canvas.width = bmp.width;
        canvas.height = bmp.height;
      }
      ctx.drawImage(bmp, 0, 0);
      bmp.close?.();
      frames++; state.ms = Math.round(performance.now() - sentAt);
      window.parent.postMessage({ type: "parallax-renderer", mode: "thor", state: "ready" }, location.origin);
      resolveReady?.(); resolveReady = null;
    },
    onFailure: (reason) => {
      canvas.remove();
      Promise.resolve().then(() => onUnavailable(reason)).then(() => resolveReady?.(), rejectReady);
    },
  });
  state.dispose = () => { connection.dispose(); canvas.remove(); };
  state.tick = (t) => {
    camera.updateMatrixWorld();
    const m = camera.matrixWorld.elements;
    const key = m.map((v) => v.toFixed(4)).join(",") + camera.fov + ":" + window.innerWidth + "x" + window.innerHeight;
    if (key === lastKey) return;
    // Fit the public renderer's 1080p limit without changing the aspect ratio.
    const s = Math.min(window.devicePixelRatio || 1, 1.5, 1920 / window.innerWidth, 1080 / window.innerHeight);
    if (connection.send({ m: Array.from(m), fov: camera.fov, w: Math.round(window.innerWidth * s),
                             h: Math.round(window.innerHeight * s), q: 88 })) {
      sentAt = performance.now(); lastKey = key;
    }
  };
  return state;
}

// Real physics for compositional scenes (physics.json from gen/physics.py): the room shell and fixtures are static
// colliders, movable objects are dynamic bodies, and the walker is a capsule character controller that collides with
// walls and furniture and pushes small things it walks into. Colliders follow the scene as it is now: objects moved,
// hidden or duplicated in the 3D editor carry their collision hulls with them (hull × current · original⁻¹).
async function setupPhysics(root, phys, eyeHeight, { fixedOnly = false } = {}) {
  await RAPIER.init();
  const world = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
  // stable resting contacts: more solver iterations, gentle depenetration (a slight overlap must not launch things)
  try {
    world.integrationParameters.numSolverIterations = 8;
    world.integrationParameters.maxCcdSubsteps = 0;
    if ("normalizedMaxCorrectiveVelocity" in world.integrationParameters) world.integrationParameters.normalizedMaxCorrectiveVelocity = 2;
  } catch { /* older rapier builds */ }
  root.updateMatrixWorld(true);
  const shell = root.getObjectByName("room_shell");
  if (shell && shown(shell)) {
    shell.traverse((m) => {
      if (!m.isMesh) return;
      // read through the attribute: published models store quantized (int16, normalized) positions (meshopt)
      const pos = m.geometry.attributes.position, v = new THREE.Vector3(), xyz = new Float32Array(pos.count * 3);
      for (let i = 0; i < pos.count; i++) v.fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld).toArray(xyz, i * 3);
      const idx = m.geometry.index ? new Uint32Array(m.geometry.index.array) : undefined;
      world.createCollider(RAPIER.ColliderDesc.trimesh(xyz, idx));
    });
  }
  world.createCollider(RAPIER.ColliderDesc.cuboid(60, 0.5, 60).setTranslation(0, -0.5, 0));
  const byNode = new Map(phys.bodies.map((b) => [b.node, b]));
  const entries = [];
  const delta = (node) => (node.userData.origWorld
    ? node.matrixWorld.clone().multiply(node.userData.origWorld.clone().invert()) : new THREE.Matrix4());
  for (const b of phys.bodies) {
    const node = root.getObjectByName(b.node);
    if (node && !shown(node)) continue;               // hidden in the editor: no collider
    entries.push({ b, node, d: node ? delta(node) : new THREE.Matrix4() });
  }
  for (const n of root.children) {                      // duplicates made in the editor get their source's hulls
    if (!n.userData.added || !shown(n)) continue;
    const b = byNode.get(n.userData.source);
    if (b) entries.push({ b, node: n, d: delta(n) });
  }
  const dynamic = [];
  const v = new THREE.Vector3();
  for (const { b: b0, node, d } of entries) {
    const b = fixedOnly && b0.dynamic ? { ...b0, dynamic: false } : b0;
    const hulls = b.hulls.map((h) => h.map((p) => v.set(p[0], p[1], p[2]).applyMatrix4(d).toArray()));
    const pts = hulls.flat();
    if (!pts.length) continue;
    const c = pts.reduce((a, p) => [a[0] + p[0], a[1] + p[1], a[2] + p[2]], [0, 0, 0]).map((x) => x / pts.length);
    // resting props start asleep (they wake when touched) and are well damped: no jitter at rest
    const body = world.createRigidBody((b.dynamic ? RAPIER.RigidBodyDesc.dynamic().setSleeping(true) : RAPIER.RigidBodyDesc.fixed())
      .setTranslation(c[0], c[1], c[2]).setLinearDamping(0.9).setAngularDamping(1.2).setCanSleep(true));
    for (const h of hulls) {
      const desc = RAPIER.ColliderDesc.convexHull(new Float32Array(h.flatMap((p) => [p[0] - c[0], p[1] - c[1], p[2] - c[2]])));
      if (!desc) continue;
      desc.setFriction(b.friction).setRestitution(b.restitution);
      if (b.dynamic) desc.setMass(Math.max(0.05, b.mass / b.hulls.length));
      world.createCollider(desc, body);
    }
    if (b.dynamic && node) {
      // the visual follows the body: world = body pose × offset (geometry stays untouched, so the node's matrix keeps
      // meaning "pose in the scene" for the editor and saved edits)
      const offset = new THREE.Matrix4().makeTranslation(-c[0], -c[1], -c[2]).multiply(node.matrixWorld);
      dynamic.push({ body, node, offset });
    }
  }
  const half = Math.max(0.3, (eyeHeight - 0.25 * 2) / 2);  // capsule from the floor to about eye height
  const player = world.createRigidBody(RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(0, half + 0.25, 0));
  const pcol = world.createCollider(RAPIER.ColliderDesc.capsule(half, 0.25).setFriction(0.0), player);
  const cc = world.createCharacterController(0.02);
  cc.setApplyImpulsesToDynamicBodies(true);
  cc.setCharacterMass(70);
  cc.enableAutostep(0.2, 0.15, true);
  cc.enableSnapToGround(0.3);
  const y0 = half + 0.25;
  const M = new THREE.Matrix4(), P = new THREE.Matrix4(), q = new THREE.Quaternion(), t = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1);
  return {
    world,
    count: dynamic.length,
    slide(p, dx, dz) {
      player.setTranslation({ x: p.x, y: y0, z: p.z }, true);
      cc.computeColliderMovement(pcol, { x: dx, y: 0, z: dz });
      const m = cc.computedMovement();
      player.setNextKinematicTranslation({ x: p.x + m.x, y: y0, z: p.z + m.z });
      return { x: p.x + m.x, z: p.z + m.z };
    },
    step(dt) {
      world.timestep = Math.min(dt, 1 / 30);
      world.step();
      for (const { body, node, offset } of dynamic) {
        if (body.isSleeping()) continue;
        const bt = body.translation(), br = body.rotation();
        M.compose(t.set(bt.x, bt.y, bt.z), q.set(br.x, br.y, br.z, br.w), one).multiply(offset);
        P.copy(node.parent.matrixWorld).invert();
        node.matrixAutoUpdate = false;
        node.matrix.copy(P.multiply(M));
        node.matrixWorldNeedsUpdate = true;
      }
    },
    /** The rigid body behind a scene node (null for fixed things). */
    bodyFor(node) { return dynamic.find((e) => e.node === node)?.body || null; },
    /** Shove the nearest movable object in front of `origin` along `dir`. */
    push(origin, dir) {
      let best = null, bs = Infinity;
      for (const { body } of dynamic) {
        const t = body.translation();
        const dx = t.x - origin.x, dz = t.z - origin.z, d = Math.hypot(dx, dz);
        if (d > 1.7 || d < 1e-3) continue;
        const cos = (dx * dir.x + dz * dir.z) / d;
        if (cos < 0.3) continue;
        const s = d * (1.6 - cos);
        if (s < bs) { bs = s; best = body; }
      }
      if (!best) return false;
      const m = Math.max(0.2, best.mass());
      best.wakeUp();
      best.applyImpulse({ x: dir.x * m * 2.4, y: m * 0.8, z: dir.z * m * 2.4 }, true);
      return true;
    },
    /** Hand the nodes back to normal transforms (for the editor) and free the world. */
    dispose() {
      for (const { node } of dynamic) {
        if (!node.matrixAutoUpdate) { node.matrix.decompose(node.position, node.quaternion, node.scale); node.matrixAutoUpdate = true; }
      }
      world.free();
    },
  };
}

async function main() {
  if (params.get("embed") === "1") {
    $("hud-back").href = "/";
    $("hud-back").target = "_top";
  }
  setLoading(0.03, "Loading space");
  let manifest;
  try { manifest = await fetchJson(manifestUrl); }
  catch (e) {
    await api.init();
    if (params.get("src") || !api.online || !backend("/").startsWith("http")) throw e;
    manifestUrl = backend(`/scenes/${encodeURIComponent(sceneId)}/scene.json`);
    baseUrl = new URL(".", manifestUrl).href;
    manifest = await fetchJson(manifestUrl);
  }
  const standalone = manifest.standalone === true;
  if (standalone) {
    remote = false;
    startLoadingClock();
    if (manifest.walkthroughPreview) {
      const preview = $("load-preview");
      preview.href = new URL(manifest.walkthroughPreview, baseUrl).href;
      preview.hidden = false;
      const menuPreview = $("menu-preview");
      menuPreview.href = preview.href;
      menuPreview.hidden = false;
      $("load-actions").hidden = false;
    }
    document.body.classList.add("standalone-viewer");
    $("hud-places").hidden = false;
    $("hud-map").hidden = false;
    $("btn-edit").hidden = true;
    $("tab-objects").hidden = true;
  } else if (!api.online) await api.init();
  if (!standalone && !params.has("render") && manifest.preferredRenderer === "thor"
      && (manifest.renderEndpoint || api.health?.capabilities?.remoteRender)) remote = true;
  document.title = `${manifest.name} · Parallax`;
  $("venue-name").textContent = manifest.name;
  const distanceLabel = manifest.units === "reconstruction"
    ? (distance) => `${distance.toFixed(1)} scene units`
    : formatDistance;

  const [navData, publishedPois, info] = await Promise.all([
    fetchJson(new URL(manifest.nav, baseUrl)),
    fetchJson(new URL(manifest.pois, baseUrl)).catch(() => []),
    api.online ? api.space(sceneId).catch(() => null) : null,
  ]);
  const grid = new NavGrid(navData);
  const serverPois = api.online && info && !info.sample && !params.get("src");
  const store = new PoiStore(sceneId, publishedPois, { local: !standalone && !serverPois });
  // the plan's measured floor first: the server's figure is the walkable floor for spaces without a plan
  const floorArea = manifest.room?.floor_area;
  const area = floorArea ? Math.round(floorArea * 10) / 10 : info?.area;
  const assets = Array.isArray(manifest.assets) ? manifest.assets.filter((a) => a.node) : [];
  // hybrid spaces (docs/fast-build-plan.md): the photo splat is what you see, the plan's objects and walls are an
  // invisible layer for physics, picking and labels. ?view=mesh shows the generated meshes instead.
  // (plan-only hybrid builds have no mesh at all; generated meshes are added later by "Rebuild from layout")
  // a space with both a generated model and a photo splat of the same plan opens on the model; ?view=splat (the
  // Model / Photo switch) shows the photo
  const both = !!manifest.splat && !!manifest.mesh;
  const hybrid = !!manifest.splat && !!(manifest.mesh || manifest.physics || manifest.assets?.length)
    && !(both && params.get("view") !== "splat");
  if (both) {
    $("look-seg").hidden = false;
    document.querySelectorAll("#look-seg button").forEach((btn) => {
      btn.setAttribute("aria-checked", String((btn.dataset.look === "photo") === hybrid));
      btn.addEventListener("click", () => {
        const u = new URL(location.href);
        if (btn.dataset.look === "photo") u.searchParams.set("view", "splat"); else u.searchParams.delete("view");
        if (u.href !== location.href) location.href = u.href;    // the two looks use different render pipelines
      });
    });
  }
  const isMesh = !!manifest.mesh && !hybrid;
  const isPbr = isMesh && manifest.materials === "pbr";
  const canWrite = api.online && info && !info.sample && !params.get("src");
  const updateMeta = () => {
    $("venue-meta").textContent = [area ? `${area} m²` : null, assets.length ? `${assets.length} objects` : null,
      `${store.items.length} places`].filter(Boolean).join(" · ");
  };
  updateMeta();
  const settings = loadSettings();
  // places auto-made from the object list (one per object) would just repeat the Objects tab as pins: labels off
  // unless the viewer turned them on; hand-made places show by default
  const assetIds = new Set((manifest.assets || []).map((a) => a.id));
  const mirrored = store.items.length > 0 && store.items.every((p) => assetIds.has(p.id) || p.id.startsWith("group-"));
  const showLabels = () => settings.labels ?? !mirrored;

  // ── renderer ────────────────────────────────────────────────────────────────
  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance", alpha: remote });
  renderer.domElement.addEventListener("webglcontextlost", () => {
    if (!remote) window.parent.postMessage({ type: "parallax-renderer", mode: "local", state: "failed" }, location.origin);
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight);
  $("viewport").appendChild(renderer.domElement);
  const labels = new CSS2DRenderer({ element: $("labels") });
  labels.setSize(window.innerWidth, window.innerHeight);
  const scene = new THREE.Scene();
  scene.background = remote ? null : new THREE.Color("#c8ccd2");
  const camera = new THREE.PerspectiveCamera(manifest.fov || 60, window.innerWidth / window.innerHeight, manifest.nearPlane || 0.05, 400);
  let splat = null, spark = null, stream = null, localReady = null, meshReady = null, composer = null, rig = null, ao = null;
  let localDirty = true, lastRenderKey = "", safetyFallback = false;
  let firstLocalFrame = !standalone, nextFrameCheck = 0;
  const highRenderDetail = () => (settings.renderDetail ?? (isPhone() ? "balanced" : "high")) === "high";
  // published models are meshopt + WebP compressed (scripts/export_static.py: ~7x smaller, 61 -> 8 MB for a home)
  const loadGlb = (prepare) => new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(new URL(manifest.mesh, baseUrl).href, (e) => {
    if (e.total) setLoading(0.1 + 0.85 * (e.loaded / e.total), `Loading the 3D scene · ${(e.loaded / 1e6).toFixed(1)} MB`);
  }).then((gltf) => {
    // compressed models store positions as normalized int16 (meshopt quantization); repivot, physics and editing
    // shift vertices in metres, which int16 in [-1, 1] would clip: back to float32, same frame
    gltf.scene.traverse((o) => {
      const pos = o.isMesh && o.geometry.attributes.position;
      if (!pos || (pos.array instanceof Float32Array && !pos.normalized && !pos.isInterleavedBufferAttribute)) return;
      const v = new THREE.Vector3(), xyz = new Float32Array(pos.count * 3);
      for (let i = 0; i < pos.count; i++) v.fromBufferAttribute(pos, i).toArray(xyz, i * 3);
      o.geometry.setAttribute("position", new THREE.BufferAttribute(xyz, 3));
      o.geometry.computeBoundingBox();
      o.geometry.computeBoundingSphere();
    });
    gltf.scene.traverse(prepare);
    scene.add(gltf.scene);
    window.parallaxScene = gltf.scene;
    return gltf.scene;
  });
  if (isPbr) {
    // Generated assets with their own PBR materials: image-based light, a key light with soft shadows, ACES, AO
    rig = new LightRig(renderer, scene, manifest.bounds, { lights: manifest.lights, ceiling: manifest.room?.ceiling_height });
    setLoading(0.1, "Loading the 3D scene");
    meshReady = loadGlb((o) => {
      if (!o.isMesh) return;
      if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
      const name = topName(o);
      o.castShadow = !name.startsWith("room_") && !/light/.test(name);
      o.receiveShadow = !name.startsWith("room_ceiling");
      for (const m of [o.material].flat()) {
        if (!m) continue;
        if (m.map) { m.map.anisotropy = 8; m.map.colorSpace = THREE.SRGBColorSpace; }
        if (name.startsWith("room_")) m.side = THREE.FrontSide;
        if (m.emissive && m.emissive.getHex() > 0) m.emissiveIntensity = /light/.test(name) ? 2.0 : 1.0;
      }
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.25));
    const pr = renderer.getPixelRatio();
    composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(window.innerWidth * pr, window.innerHeight * pr,
      { type: THREE.HalfFloatType, samples: 4 }));   // MSAA: the renderer itself has antialiasing off
    composer.addPass(new RenderPass(scene, camera));
    ao = new GTAOPass(scene, camera, window.innerWidth, window.innerHeight);
    ao.updateGtaoMaterial({ radius: 0.35, distanceExponent: 1.5, thickness: 1.0, scale: 1.0, samples: 8 });
    ao.blendIntensity = 0.85;
    composer.addPass(ao);
    composer.addPass(new OutputPass());
    rig.ao = ao;
    rig.apply(settings);
  } else if (isMesh) {
    // Older compositional scenes (photo-textured meshes): flat, even light so the baked photo colours read true
    scene.add(new THREE.HemisphereLight(0xffffff, 0xc8c2b8, 2.8));
    const sun = new THREE.DirectionalLight(0xffffff, 0.9);
    sun.position.set(3, 6, 2);
    scene.add(sun);
    setLoading(0.1, "Loading the 3D scene");
    meshReady = loadGlb((o) => {
      if (!o.isMesh) return;
      if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();  // lit materials need normals
      const map = o.material?.map || null;  // photo texture baked from the video (gen/texture.py)
      if (map) map.anisotropy = 4;
      o.material = new THREE.MeshStandardMaterial({ map, vertexColors: !map && !!o.geometry.attributes.color,
        roughness: 0.85, metalness: 0.0, side: topName(o).startsWith("room_shell") ? THREE.FrontSide : THREE.DoubleSide });
    });
  } else if (remote) {
    setLoading(0.3, "Connecting to Thor · local rendering is available as fallback");
    stream = remoteStream(camera, manifest.renderEndpoint, async (reason) => {
      setLoading(0.08, "Thor unavailable · loading the locally rendered scene");
      window.parent.postMessage({ type: "parallax-renderer", mode: "local", state: "loading", reason }, location.origin);
      remote = false;
      safetyFallback = true;
      await startLocalSplat();
      stream = null;
      toast("Rendering locally · Thor is unavailable", 5000);
    });
  } else {
    localReady = startLocalSplat();
    localReady.catch(() => {}); // final initialization below surfaces the error
  }

  async function startLocalSplat() {
    scene.background = new THREE.Color("#1a1c21");
    const lightweight = safetyFallback || !!manifest.fallbackEncoding;
    renderer.setPixelRatio(lightweight ? Math.min(window.devicePixelRatio || 1, 1, 1024 / window.innerWidth)
      : Math.min(window.devicePixelRatio || 1, 1.5));
    const antialiased = manifest.rasterizeMode === "antialiased";
    spark = new SparkRenderer({ renderer, maxPixelRadius: 128, enableLod: true,
      ...(antialiased && { preBlurAmount: 0, blurAmount: 0.3 }),
      lodSplatCount: lightweight ? (isPhone() ? 250_000 : 500_000)
        : (isPhone() ? 1_000_000 : Math.min(manifest.pipeline?.splats || 2_500_000, 4_000_000)),
      onDirty: () => { localDirty = true; } });
    scene.add(spark);
    if (standalone) {
      $("render-detail").hidden = false;
      $("set-render-detail").value = highRenderDetail() ? "high" : "balanced";
      applyRenderDetail();
    }
    const bytes = manifest.fallbackEncoding?.bytes;
    const formatMB = (amount) => `${(amount / 1e6).toFixed(1)} MB`;
    setLoading(0, bytes ? `Downloading the 3D model · 0 / ${formatMB(bytes)}` : "Downloading the 3D model");
    let reportingDownload = true;
    let receivedBytes = 0;
    const watchdog = standalone ? loadWatchdog() : null;
    const watchDownload = () => watchdog?.arm(45_000, "The model download stopped receiving data");
    watchDownload();
    splat = new SplatMesh({
      url: new URL(manifest.splat, baseUrl).href,
      lod: true,
      onProgress: (e) => {
        if (!reportingDownload || e.loaded <= receivedBytes) return;
        receivedBytes = e.loaded;
        watchDownload();
        const total = e.total || bytes;
        if (!total) return;
        if (e.loaded >= total) {
          watchdog?.arm(120_000, "Your device could not prepare the model in time");
          setLoading(null, "Download complete. Preparing the model on your device.");
        } else {
          setLoading(e.loaded / total, `Downloading the 3D model · ${formatMB(e.loaded)} / ${formatMB(total)}`);
        }
      },
    });
    if (manifest.splatTransform) {
      splat.matrix.fromArray(manifest.splatTransform.flat()).transpose();
      splat.matrix.decompose(splat.position, splat.quaternion, splat.scale);
    }
    scene.add(splat);
    try {
      if (watchdog) await Promise.race([splat.initialized, watchdog.deadline]);
      else await splat.initialized;
      reportingDownload = false;
      watchdog?.clear();
      if (standalone) {
        setLoading(null, "Drawing the first 3D frame on your device.");
        const deadline = performance.now() + 60_000;
        while (!firstLocalFrame && performance.now() < deadline) {
          await new Promise(requestAnimationFrame);
        }
        if (!firstLocalFrame) throw new Error("This browser could not draw the 3D scene");
      }
      window.parent.postMessage({ type: "parallax-renderer", mode: "local", state: "ready" }, location.origin);
    } catch (error) {
      reportingDownload = false;
      watchdog?.clear();
      window.parent.postMessage({ type: "parallax-renderer", mode: "local", state: "failed" }, location.origin);
      throw error;
    }
  }

  function applyRenderDetail() {
    if (!spark) return;
    const high = highRenderDetail();
    const cap = isPhone() ? (high ? 450_000 : 250_000) : (high ? 1_200_000 : 500_000);
    const width = high ? 1800 : 1120;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, high ? 1.4 : 1, width / window.innerWidth));
    spark.lodSplatCount = cap;
    spark.setDirty();
    localDirty = true;
  }
  let root = null;   // the loaded GLB scene (mesh spaces)

  // ── camera controllers: orbit (overview, default for mesh spaces) and walk (eye height, nav grid) ────────────
  const raycaster = new THREE.Raycaster();
  let grabTick = null;   // set by the grab tool, run by the render loop before each physics step
  const controls = new WalkControls(camera, renderer.domElement, grid, {
    eyeHeight: manifest.eyeHeight ?? 1.6,
    onPick: (x, y) => handlePick(x, y),
    onUserMove: () => $("hint").classList.add("gone"),
  });
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.dampingFactor = 0.09;
  orbit.screenSpacePanning = true;
  orbit.maxPolarAngle = Math.PI * 0.52;
  orbit.minDistance = 0.3;
  orbit.maxDistance = 80;
  orbit.enabled = false;
  orbit.addEventListener("start", () => { $("hint").classList.add("gone"); orbitAnim = null; });
  const b = manifest.bounds || { min: [-3, 0, -3], max: [3, 2.6, 3] };
  let bc = new THREE.Vector3((b.min[0] + b.max[0]) / 2, Math.min(0.8, (b.max[1] || 2.6) * 0.3), (b.min[2] + b.max[2]) / 2);
  let span = Math.max(b.max[0] - b.min[0], b.max[2] - b.min[2], 2);
  let yawOverview = (manifest.spawn?.yaw ?? 0) + Math.PI * 0.85;
  {
    // open on where the furniture is, not the whole outline (a long corridor shrank the living room to a corner):
    // aim at the objects' median, frame their central 80 %, and look across their long axis
    const pts = assets.filter((a) => Array.isArray(a.center)).map((a) => [a.center[0], a.center[2]]);
    if (pts.length >= 4) {
      const q = (arr, f) => { const s2 = [...arr].sort((x, y) => x - y); return s2[Math.min(s2.length - 1, Math.floor(f * s2.length))]; };
      const xs = pts.map((p) => p[0]), zs = pts.map((p) => p[1]);
      const mx = q(xs, 0.5), mz = q(zs, 0.5);
      bc = new THREE.Vector3(mx, bc.y, mz);
      span = Math.max(q(xs, 0.9) - q(xs, 0.1), q(zs, 0.9) - q(zs, 0.1), 3) + 1;
      let sxx = 0, szz = 0, sxz = 0;
      for (const [x, z] of pts) { sxx += (x - mx) ** 2; szz += (z - mz) ** 2; sxz += (x - mx) * (z - mz); }
      const ang = 0.5 * Math.atan2(2 * sxz, sxx - szz);          // long axis of the furniture
      yawOverview = Math.atan2(-Math.sin(ang), Math.cos(ang)) + 0.35;   // offset perpendicular to it, a little turned
    }
  }
  let orbitAnim = null;
  function overview() {
    if (manifest.initialView) return {
      target: new THREE.Vector3(...manifest.initialView.target),
      pos: new THREE.Vector3(...manifest.initialView.position),
    };
    // an angled three-quarter view from above with the furnished part in frame (walls in the way are cut away)
    const fov = THREE.MathUtils.degToRad(camera.fov);
    const dist = (span * 0.62) / Math.tan(fov / 2) / Math.min(1, camera.aspect) + 1;
    const yawA = yawOverview;
    return { target: bc.clone(), pos: bc.clone().add(new THREE.Vector3(Math.sin(yawA) * dist * 0.62, dist * 0.72, Math.cos(yawA) * dist * 0.62)) };
  }
  function flyOrbit(target, pos, dur = 0.8) {
    orbitAnim = { t: 0, dur, t0: orbit.target.clone(), t1: target.clone(), p0: camera.position.clone(), p1: pos.clone() };
  }
  const sp = manifest.spawn?.position || [bc.x, 1.6, bc.z];
  controls.setPose(sp[0], sp[1], sp[2], manifest.spawn?.yaw ?? 0, manifest.spawn?.pitch ?? -0.05);
  let viewMode = null;
  let shellMeshes = [];
  // dollhouse cutaway (orbit view): any wall standing between the camera and what it looks at drops to a low stub,
  // decided per pixel from the wall's plane, so it follows the camera as you orbit; walk view keeps every wall
  const cut = { on: { value: 0 }, target: { value: new THREE.Vector3() }, h: { value: 0.15 } };
  function addCutaway(mesh) {
    for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      m.onBeforeCompile = (sh) => {
        sh.uniforms.uCutOn = cut.on; sh.uniforms.uCutTarget = cut.target; sh.uniforms.uCutH = cut.h;
        sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vCutPos;")
          .replace("#include <project_vertex>", "#include <project_vertex>\nvCutPos = (modelMatrix * vec4(transformed, 1.0)).xyz;");
        sh.fragmentShader = sh.fragmentShader
          .replace("#include <common>", "#include <common>\nvarying vec3 vCutPos;\nuniform float uCutOn;\nuniform vec3 uCutTarget;\nuniform float uCutH;")
          .replace("void main() {", `void main() {
  if (uCutOn > 0.5 && vCutPos.y > uCutH) {
    vec3 n = cross(dFdx(vCutPos), dFdy(vCutPos));
    n.y = 0.0;
    if (dot(n, n) > 1e-12 && dot(cameraPosition - vCutPos, n) * dot(uCutTarget - vCutPos, n) < 0.0) discard;
  }`);
      };
      m.customProgramCacheKey = () => "cutaway";
      m.needsUpdate = true;
    }
  }
  const KEYBARS = {
    walk: "<span><b>WASD</b>walk</span><span><b>drag</b>look</span><span><b>shift-drag</b>grab</span><span><b>F</b>fly</span><span><b>V</b>orbit</span>",
    orbit: "<span><b>drag</b>orbit</span><span><b>right-drag</b>pan</span><span><b>shift-drag</b>grab</span><span><b>scroll</b>zoom</span><span><b>dbl-click</b>focus</span>",
  };
  function setViewMode(m, { quiet = false, initial = false, at = null, face = null } = {}) {
    if (m === viewMode) return;
    if (m === "walk" && edit3d) setEdit3d(false);
    document.body.classList.toggle("hide-joys", m === "orbit");
    $("lbl-move").textContent = "MOVE";
    $("keybar").innerHTML = KEYBARS[m] || "";
    if (initial && m === "orbit") {
      const o = overview();
      camera.position.copy(o.pos);
      orbit.target.copy(o.target);
      controls.enabled = false;
      orbit.enabled = true;
      orbit.update();
    } else if (initial) {
      orbit.enabled = false;
      controls.enabled = true;
    } else if (m === "orbit") {
      // keep the camera where it is; orbit around what it is looking at
      const dir = new THREE.Vector3();
      camera.getWorldDirection(dir);
      const hit = meshHit(new THREE.Vector2(0, 0));
      const d = hit ? Math.min(hit.distance, 8) : 3;
      orbit.target.copy(camera.position).addScaledVector(dir, d);
      controls.enabled = false;
      orbit.enabled = true;
      orbit.update();
    } else {
      const dir = new THREE.Vector3();
      camera.getWorldDirection(dir);
      let x = camera.position.x, z = camera.position.z;
      if (at) {                      // directions: stand where the route starts, facing its first leg
        x = at.x; z = at.z;
        if (face) dir.set(face.x - at.x, 0, face.z - at.z).normalize();
      } else if (!grid.isWalkable(x, z)) {
        // from an overview: stand at the walkable spot nearest to what the camera is looking at
        const tgt = orbit.target;
        const s = grid.nearestWalkable(tgt.x, tgt.z, 4) || grid.nearestWalkable(x, z, 6) || { x: sp[0], z: sp[2] };
        x = s.x; z = s.z;
      }
      const yaw = Math.atan2(-dir.x, -dir.z);
      if (manifest.navigationPhysics) controls.eyeHeight = manifest.eyeHeight ?? controls.eyeHeight;
      else if (manifest.units === "reconstruction" && !at) controls.eyeHeight = camera.position.y;
      orbit.enabled = false;
      controls.enabled = true;
      controls.flyTo({ x, y: controls.eyeHeight, z }, yaw, Math.max(-0.5, Math.min(0.3, Math.asin(dir.y) * 0.5)), quiet ? 0.01 : 0.9);
    }
    viewMode = m;
    document.querySelectorAll("#mode-seg button").forEach((btn) => btn.setAttribute("aria-checked", String(btn.dataset.mode === m)));
    $("hint").innerHTML = m === "orbit"
      ? "<span>drag to orbit</span><span>right-drag to pan</span><span>scroll to zoom</span><span>double-click to focus</span>"
      : "<span><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> walk</span><span>drag to look</span><span><kbd>F</kbd> fly</span>";
    $("hint").classList.remove("gone");
    clearTimeout(setViewMode.t);
    setViewMode.t = setTimeout(() => $("hint").classList.add("gone"), 7000);
    if (!quiet) toast(m === "orbit" ? "Orbit" : "Walk", 900);
  }
  document.querySelectorAll("#mode-seg button").forEach((btn) => btn.addEventListener("click", () => setViewMode(btn.dataset.mode)));

  // ── clean HUD: back, joysticks, menu ───────────────────────────────────────
  $("hud-back").href = canWrite ? `/#space=${encodeURIComponent(sceneId)}` : "/";
  const joyMove = new Joystick($("joy-move").querySelector(".ring"));
  const joyCam = new Joystick($("joy-cam").querySelector(".ring"));
  function setMenu(open) {
    document.body.classList.toggle("menu-open", open);
    if (open) setDrawer(!isPhone());
    else togglePop(null);
  }
  $("hud-menu").addEventListener("click", () => setMenu(!document.body.classList.contains("menu-open")));
  function pickAt(cx, cy) {
    const r = renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const { poi } = layer.pick(raycaster);
    if (poi) { openPlace(poi, { fly: false }); return; }
    const node = editor?.pick(cx, cy);
    selectObject(node, { fly: false });
  }
  function meshHit(ndc) {
    if (!root) return null;
    raycaster.setFromCamera(ndc, camera);
    return raycaster.intersectObject(root, true).find((h) => shown(h.object)) || null;
  }

  // ── act on the world: shift + drag picks up a movable object (a spring to the cursor, so it still collides on the
  // way), letting go keeps its velocity, so a quick flick throws it. Real masses: a sofa barely moves, a bottle flies.
  {
    const dom = renderer.domElement, ndc = new THREE.Vector2(), target = new THREE.Vector3();
    let grab = null;
    const toNdc = (e) => ndc.set((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
    const aim = (e) => { raycaster.setFromCamera(toNdc(e), camera); target.copy(raycaster.ray.origin).addScaledVector(raycaster.ray.direction, grab.dist); };
    dom.addEventListener("pointerdown", (e) => {
      if (!e.shiftKey || !physics || !root) return;
      const hit = meshHit(toNdc(e));
      if (!hit) return;
      let o = hit.object;
      while (o.parent && o.parent !== root) o = o.parent;
      e.stopImmediatePropagation();
      e.preventDefault();
      const body = physics.bodyFor(o);
      if (!body) { toast(`${assets.find((x) => x.node === o.name)?.label || "That"} is fixed in place`, 1400); return; }
      grab = { body, dist: Math.max(0.6, hit.distance), id: e.pointerId };
      aim(e);
      dom.setPointerCapture(e.pointerId);
      controls.enabled = orbit.enabled = false;
      body.wakeUp();
    }, true);
    dom.addEventListener("pointermove", (e) => { if (grab && e.pointerId === grab.id) { e.stopImmediatePropagation(); aim(e); } }, true);
    const drop = (e) => {
      if (!grab || e.pointerId !== grab.id) return;
      e.stopImmediatePropagation();
      grab = null;
      controls.enabled = viewMode === "walk";
      orbit.enabled = viewMode === "orbit";
    };
    dom.addEventListener("pointerup", drop, true);
    dom.addEventListener("pointercancel", drop, true);
    grabTick = () => {
      if (!grab) return;
      const p = grab.body.translation();
      const v = { x: (target.x - p.x) * 12, y: (target.y - p.y) * 12, z: (target.z - p.z) * 12 };
      const s = Math.hypot(v.x, v.y, v.z), max = 9;                        // a hand, not a teleport
      if (s > max) { v.x *= max / s; v.y *= max / s; v.z *= max / s; }
      grab.body.setLinvel(v, true);
      const w = grab.body.angvel();
      grab.body.setAngvel({ x: w.x * 0.8, y: w.y * 0.8, z: w.z * 0.8 }, true);   // steady in the hand
    };
  }

  // orbit-mode clicks (walk mode picks through WalkControls): a label/place first, otherwise the object under the cursor
  {
    const dom = renderer.domElement;
    let down = null;
    dom.addEventListener("pointerdown", (e) => { if (viewMode === "orbit") down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
    dom.addEventListener("pointerup", (e) => {
      if (viewMode !== "orbit" || !down) return;
      const click = Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5 && performance.now() - down.t < 500;
      down = null;
      if (!click || edit3d) return;
      pickAt(e.clientX, e.clientY);
    });
    dom.addEventListener("dblclick", (e) => {
      if (viewMode !== "orbit") return;
      const r = dom.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      let p = meshHit(ndc)?.point;
      if (!p) { raycaster.setFromCamera(ndc, camera); p = layer.rayHit(raycaster.ray); }
      if (!p) return;
      const off = camera.position.clone().sub(orbit.target);
      const len = Math.min(off.length(), Math.max(2.5, off.length() * 0.6));
      flyOrbit(p, p.clone().add(off.setLength(len)));
    });
  }

  // ── physics ─────────────────────────────────────────────────────────────────
  let physics = null, physData = null, physicsPaused = false;
  async function startPhysics(announce) {
    if (!physData || !root) return;
    try {
      physics?.dispose();
      physics = await setupPhysics(root, physData, manifest.eyeHeight ?? 1.6, { fixedOnly: hybrid });
      // walls and furniture are solid; the plan only has the walls the camera saw, so a step that would leave the
      // walkable floor (through a gap where a wall wasn't observed) falls back to the nav grid, which covers it all
      controls.grid = { slide: (p, dx, dz) => {
        const r = physics.slide(p, dx, dz);
        return grid.isWalkable(r.x, r.z) || !grid.isWalkable(p.x, p.z) ? r : grid.slide(p, dx, dz);
      } };
      physicsPaused = false;
      if (announce) toast(hybrid ? "Physics on · walls and furniture are solid"
        : `Physics on · ${physics.count} movable objects — walk into them`, 3500);
    } catch (e) { console.error("physics", e); }
  }

  // ── places layer + minimap ──────────────────────────────────────────────────
  if (manifest.objects?.length) {   // understood-object boxes (early compositional milestone)
    const boxes = new THREE.Group();
    for (const o of manifest.objects) {
      const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(...o.size));
      const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({
        color: o.arch ? 0x34a853 : 0xe8710a, transparent: true, opacity: 0.85, depthTest: false }));
      line.position.set(...o.center);
      line.rotation.y = -o.yaw;
      line.renderOrder = 10;
      boxes.add(line);
    }
    scene.add(boxes);
  }
  const here = () => ({ x: controls.position.x, z: controls.position.z });
  const target = (poi) => ({
    name: poi.name,
    x: poi.approach?.[0] ?? poi.position[0],
    z: poi.approach?.[1] ?? poi.position[2],
  });
  const walkPath = (poi) => grid.findPath(here(), target(poi));
  const walkDistance = (poi) => walkPath(poi)?.length;
  const layer = new PoiLayer(scene, grid, { onSelect: (poi) => openPlace(poi) });
  layer.setPois(store.items);
  const minimap = new Minimap($("minimap"), grid, {
    onClick: (x, z) => {
      const poi = layer.poiAt(x, z);
      if (poi) { openPlace(poi, { fly: false }); startRoute(poi); }
      else if (grid.nearestWalkable(x, z, 1.5)) {
        current = null;
        layer.select(null);
        guide.start({ name: "Dropped pin", x, z });
      }
    },
  });
  minimap.pois = store.items;
  const mapSize = () => (isPhone() ? 104 : 190);
  minimap.resize(mapSize());
  // minimap marker: the walker in walk mode, the orbit camera's ground position in orbit mode
  const mapCam = { position: new THREE.Vector3(), yaw: 0 };
  function mapPose() {
    if (viewMode === "walk") return controls;
    const d = new THREE.Vector3();
    camera.getWorldDirection(d);
    mapCam.position.copy(camera.position);
    mapCam.yaw = Math.atan2(-d.x, -d.z);
    return mapCam;
  }

  // ── drawer: tabs, objects, places ────────────────────────────────────────────
  let tab = assets.length ? "objects" : "places";
  function setTab(t) {
    tab = t;
    for (const k of ["objects", "places"]) {
      $(`pane-${k}`).hidden = k !== t;
      $(`tab-${k}`).setAttribute("aria-selected", String(k === t));
    }
  }
  document.querySelectorAll(".tabs button").forEach((btn) => btn.addEventListener("click", () => { setTab(btn.dataset.tab); setDrawer(true); }));
  function setDrawer(open) {
    document.body.classList.toggle("drawer-closed", !open);
    $("btn-drawer").classList.toggle("active", open);
  }
  $("btn-drawer").addEventListener("click", () => setDrawer(document.body.classList.contains("drawer-closed")));
  $("sheet-handle").addEventListener("click", () => setDrawer(document.body.classList.contains("drawer-closed")));
  setDrawer(!isPhone());
  setTab(tab);
  $("obj-count").textContent = assets.length || "";

  const collapsed = new Set();
  let selectedNode = null;
  function renderObjects() {
    const q = $("obj-search").value.trim().toLowerCase();
    if (!assets.length) {
      $("obj-list").innerHTML = `<li class="none">${isMesh ? "This space has no object list." : "Photo-splat spaces have no separate objects."}</li>`;
      $("obj-summary").textContent = "";
      return;
    }
    const nodes = new Map(root ? root.children.map((n) => [n.name, n]) : []);
    const extra = root ? root.children.filter((n) => n.userData.added).map((n) => ({ node: n.name, label: assets.find((a) => a.node === n.userData.source)?.label || "copy", name: `${n.userData.source} (copy)`, copy: true })) : [];
    const list = [...assets, ...extra].filter((a) => !q || `${a.name || ""} ${a.label} ${a.node}`.toLowerCase().includes(q));
    const groups = new Map();
    for (const a of list) groups.set(a.label, [...(groups.get(a.label) || []), a]);
    const verified = assets.filter((a) => a.verified === true).length;
    const scored = assets.filter((a) => typeof a.verified === "boolean").length;
    $("obj-summary").innerHTML = scored
      ? `<b>${verified}/${scored}</b> verified against the video${manifest.verification?.mean_agreement != null ? ` · agreement <b>${manifest.verification.mean_agreement}</b>` : ""}`
      : `${assets.length} objects`;
    let html = "";
    for (const [label, items] of [...groups.entries()].sort((x, y) => y[1].length - x[1].length || x[0].localeCompare(y[0]))) {
      const c = collapsed.has(label) && !q;
      html += `<li class="grp${c ? " collapsed" : ""}" data-grp="${esc(label)}"><span class="caret">▾</span>${esc(label)}<span class="n">${items.length}</span></li>`;
      if (c) continue;
      for (const a of items) {
        const n = nodes.get(a.node);
        const vb = typeof a.verified === "boolean"
          ? `<span class="vb ${a.verified ? "ok" : "no"}" title="${a.verified ? "Verified against the video" : "Did not match the video well"}${a.agreement != null ? ` · agreement ${a.agreement}` : ""}">${a.verified ? "✓" : "!"}</span>` : "";
        html += `<li class="row${n === selectedNode ? " sel" : ""}${n && !n.visible ? " hidden-node" : ""}" data-node="${esc(a.node)}">${vb}
          <span class="nm">${esc(a.name || a.label)}</span>${a.agreement != null ? `<span class="ag">${Number(a.agreement).toFixed(2)}</span>` : ""}</li>`;
      }
    }
    $("obj-list").innerHTML = html || `<li class="none">No objects match “${esc(q)}”</li>`;
  }
  $("obj-search").addEventListener("input", renderObjects);
  $("obj-list").addEventListener("click", (e) => {
    const g = e.target.closest("[data-grp]");
    if (g) { collapsed.has(g.dataset.grp) ? collapsed.delete(g.dataset.grp) : collapsed.add(g.dataset.grp); renderObjects(); return; }
    const row = e.target.closest("[data-node]");
    if (!row || !root) return;
    const n = root.getObjectByName(row.dataset.node);
    if (n) selectObject(n, { fly: true });
  });

  function selectObject(node, { fly = false } = {}) {
    selectedNode = node || null;
    if (edit3d) editor.select(node);
    else if (editor) editor.highlight(node);
    else outline(node);
    renderObjects();
    if (node) {
      const a = assets.find((x) => x.node === node.name);
      if (!edit3d && !fly) toast(a?.name || a?.label || node.name, 1200);
      if (fly) focusObject(node);
      $("obj-list").querySelector(".row.sel")?.scrollIntoView({ block: "nearest" });
    }
  }
  let outlineBox = null;
  function outline(node) {   // hybrid: the plan object's outline, drawn over the splat
    if (outlineBox) { scene.remove(outlineBox); outlineBox.geometry.dispose(); outlineBox = null; }
    if (!node) return;
    outlineBox = new THREE.Box3Helper(new THREE.Box3().setFromObject(node), 0x7b83ff);
    outlineBox.material.depthTest = false;
    outlineBox.renderOrder = 20;
    scene.add(outlineBox);
  }
  function focusObject(node) {
    const box = new THREE.Box3().setFromObject(node);
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3());
    const r = Math.max(0.25, box.getSize(new THREE.Vector3()).length() / 2);
    if (viewMode === "orbit") {
      const dir = camera.position.clone().sub(orbit.target).normalize();
      if (dir.y < 0.35) { dir.y = 0.35; dir.normalize(); }
      flyOrbit(c, c.clone().addScaledVector(dir, r * 2.6 + 0.8));
    } else jumpTo({ category: "item", name: node.name, position: [c.x, 0, c.z] });
  }

  // ── places panel views ──────────────────────────────────────────────────────
  const views = ["list", "place", "route", "editor"];
  let view = "list";
  function show(v) {
    view = v;
    for (const k of views) $(`view-${k}`).hidden = k !== v;
    setTab("places");
    if (isPhone()) setDrawer(true);
  }
  document.querySelectorAll("[data-back]").forEach((btn) => btn.addEventListener("click", () => { layer.select(null); show("list"); renderList(); }));

  let filter = "all", active = 0, listed = [];
  function renderChips() {
    const cats = [...new Set(store.items.map((p) => p.category))].filter((c) => CATEGORY_LABELS[c]);
    $("chips").innerHTML = cats.length > 1 ? ["all", ...cats].map((c) =>
      `<button class="chip" data-cat="${c}" aria-pressed="${filter === c}">${c === "all" ? "All" : `<span class="dot" style="background:${CATEGORY_COLORS[c]}"></span>${CATEGORY_LABELS[c]}`}</button>`).join("") : "";
    $("chips").querySelectorAll(".chip").forEach((btn) => btn.addEventListener("click", () => { filter = btn.dataset.cat; renderChips(); renderList(); }));
    $("place-count").textContent = store.items.length || "";
  }
  function renderList() {
    const q = $("search").value.trim();
    let items = q ? searchPois(store.items, q) : [...store.items];
    if (filter !== "all") items = items.filter((p) => p.category === filter);
    // walking distance (the same route the detail page and directions use), not a straight line through walls
    const walk = new Map(items.map((p) => [p, walkDistance(p)]));
    const dist = (p) => walk.get(p) ?? Infinity;
    listed = items;
    const row = (p, i) => `<li class="row" role="option" data-i="${i}" aria-selected="${i === active}">
        <span class="ico" style="background:${CATEGORY_COLORS[p.category] ?? "#5f6368"}">${CATEGORY_GLYPH[p.category] ?? "●"}</span>
        <span class="txt"><b>${esc(p.name)}</b><small>${esc(p.description || (p.tags || []).slice(0, 3).join(" · ") || CATEGORY_LABELS[p.category] || "")}</small></span>
        <span class="dist">${Number.isFinite(dist(p)) ? distanceLabel(dist(p)) : "no way on foot"}</span>
        <button class="btn sm route go" data-go="${i}" title="Directions"${Number.isFinite(dist(p)) ? "" : " disabled"}>Go</button></li>`;
    let html;
    if (!items.length) html = `<li class="none">${q ? `No places match “${esc(q)}”` : store.items.length ? "Nothing in this category" : "No places tagged yet — use the pencil to add some."}</li>`;
    else if (q) html = items.map(row).join("");
    else {
      const order = Object.keys(CATEGORY_LABELS);
      items.sort((x, y) => order.indexOf(x.category) - order.indexOf(y.category) || dist(x) - dist(y));
      listed = items;
      let last = null;
      html = items.map((p, i) => {
        const head = p.category !== last && filter === "all" ? `<li class="group">${CATEGORY_LABELS[p.category] ?? "Other"}</li>` : "";
        last = p.category;
        return head + row(p, i);
      }).join("");
    }
    $("places").innerHTML = html;
    $("places").querySelectorAll(".row").forEach((li) => li.addEventListener("click", (e) => {
      const p = listed[+li.dataset.i];
      if (e.target.closest("[data-go]")) { openPlace(p, { fly: false }); startRoute(p); }
      else openPlace(p);
    }));
  }
  const search = $("search");
  function findPlaces() {
    setMenu(true);
    setDrawer(true);
    show(guide.active ? view : "list");
    search.focus();
  }
  $("hud-places").addEventListener("click", findPlaces);
  search.addEventListener("input", () => { active = 0; if (view !== "list") show("list"); renderList(); });
  search.addEventListener("focus", () => { if (view !== "list" && view !== "editor" && !guide.active) show("list"); });
  search.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { active = Math.min(active + 1, listed.length - 1); renderList(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { active = Math.max(active - 1, 0); renderList(); e.preventDefault(); }
    else if (e.key === "Enter" && listed[active]) {
      const p = listed[active];
      search.blur();
      if (e.altKey || e.metaKey) { openPlace(p, { fly: false }); startRoute(p); } else openPlace(p);
    } else if (e.key === "Escape") { search.value = ""; renderList(); search.blur(); }
  });

  let current = null;
  function openPlace(poi, { fly = !standalone } = {}) {
    if (guide.active) guide.stop();
    current = poi;
    layer.select(poi);
    $("place-cat").textContent = CATEGORY_LABELS[poi.category]?.replace(/s$/, "") ?? poi.category;
    $("place-cat").style.color = CATEGORY_COLORS[poi.category] ?? "";
    $("place-name").textContent = poi.name;
    $("place-desc").textContent = poi.description || "";
    const reference = $("place-reference");
    reference.hidden = !poi.photo;
    if (poi.photo) {
      $("place-photo").src = new URL(poi.photo, baseUrl).href;
      $("place-photo").alt = poi.name + " in the original capture";
    } else $("place-photo").removeAttribute("src");
    const path = walkPath(poi), d = path?.length;
    $("place-dist").textContent = d != null
      ? `${distanceLabel(d)} walk${manifest.units === "reconstruction" ? "" : ` · ${formatEta(d)}`}${path.tight ? " · tight passage" : ""}` : "Not reachable on foot from here";
    $("place-nav").disabled = d == null;
    if (standalone) { setMenu(true); setDrawer(true); }
    show("place");
    if (fly) {
      if (viewMode === "orbit") {
        const c = new THREE.Vector3(poi.position[0], 0.5, poi.position[2]);
        const dir = camera.position.clone().sub(orbit.target).normalize();
        if (dir.y < 0.45) { dir.y = 0.45; dir.normalize(); }
        flyOrbit(c, c.clone().addScaledVector(dir, poi.category === "room" ? 6 : 3));
      } else jumpTo(poi);
    }
  }
  $("place-nav").addEventListener("click", () => current && startRoute(current));
  $("place-jump").addEventListener("click", () => { if (!current) return; setViewMode("walk", { quiet: true }); jumpTo(current); });
  $("place-share").addEventListener("click", async () => {
    const url = new URL(location.href);
    url.searchParams.set("poi", current.id);
    url.searchParams.set("nav", "1");
    try { await navigator.clipboard.writeText(url.href); toast("Link copied — it opens with directions to this place"); }
    catch { toast(url.href, 8000); }
  });

  // nothing between a standing spot and a place: every point of the line is bare floor or the place itself
  function clearView(c, t, poi) {
    const zone = poi.zone?.type === "polygon" ? poi.zone.points : null;
    const n = Math.ceil(Math.hypot(t.x - c.x, t.z - c.z) / 0.05);
    for (let i = 1; i < n; i++) {
      const x = c.x + (t.x - c.x) * (i / n), z = c.z + (t.z - c.z) * (i / n);
      if (grid.isFree(x, z)) continue;
      if (zone && pointInPolygon(x, z, zone)) return true;       // reached the place's own body
      if (Math.hypot(t.x - x, t.z - z) < 0.3) return true;       // or its centre (no outline)
      return false;
    }
    return true;
  }

  // Teleport next to a place, facing it ("jump straight to it").
  function jumpTo(poi) {
    const [x, , z] = poi.position;
    const t = { x, z };
    let stand = poi.approach ? grid.nearestWalkable(...poi.approach, grid.cell) : null;
    if (!stand && poi.category === "room") stand = grid.nearestWalkable(t.x, t.z);
    else if (!stand) {
      for (const r of [1.4, 2.0, 2.8]) {
        for (let k = 0; k < 24; k++) {
          const a = (k / 24) * Math.PI * 2;
          const c = { x: t.x + Math.cos(a) * r, z: t.z + Math.sin(a) * r };
          if (!grid.isWalkable(c.x, c.z)) continue;
          if (!clearView(c, t, poi)) continue;
          const d = Math.hypot(c.x - controls.position.x, c.z - controls.position.z);
          if (!stand || d < stand.d) stand = { ...c, d };
        }
        if (stand) break;
      }
    }
    stand ||= grid.nearestWalkable(t.x, t.z) || t;
    const { yaw, pitch } = facePlace(poi, stand);
    if (controls.mode === "fly") setFly(false);
    controls.flyTo({ x: stand.x, y: controls.eyeHeight, z: stand.z }, yaw, pitch, 1.2);
  }

  function facePlace(poi, from) {
    const dx = poi.position[0] - from.x, dz = poi.position[2] - from.z;
    const range = Math.hypot(dx, dz);
    return {
      yaw: poi.category === "room" || range < 0.01 ? controls.yaw : Math.atan2(-dx, -dz),
      pitch: poi.approach ? Math.atan2(poi.position[1] - controls.eyeHeight, Math.max(0.4, range)) : -0.15,
    };
  }

  // ── directions ──────────────────────────────────────────────────────────────
  const guide = new Guide(scene, grid, controls, {
    toast,
    distanceLabel,
    showEta: manifest.units !== "reconstruction",
    onStart: (dest, route, steps) => {
      // directions are followed on foot, from where the walker stood (the route's start), not where the camera was
      setViewMode("walk", { quiet: true, at: route.points[0], face: route.points[1] || route.goal });
      if (standalone) { setMenu(true); setDrawer(true); }
      renderRoute(dest, route, steps); document.body.classList.add("navigating"); $("banner").hidden = false; show("route");
    },
    onReroute: (route, steps) => renderRoute(guide.dest, route, steps),
    onStop: (reason) => {
      $("banner").hidden = true;
      document.body.classList.remove("navigating");
      $("route-auto").classList.remove("active");
      if (reason === "arrived" && current) {
        if (current.approach) {
          const { yaw, pitch } = facePlace(current, controls.position);
          controls.flyTo(controls.position, yaw, pitch, 0.4);
        }
        openPlace(current, { fly: false });
      }
      else if (view === "route") show(current ? "place" : "list");
    },
    onAutoWalk: (on) => {
      $("route-auto").classList.toggle("active", on);
      $("route-auto").lastChild.textContent = on ? " Pause" : " Walk me there";
    },
    onTick: ({ text, sub, relAngle, stepIndex }) => {
      $("banner-text").textContent = text;
      $("banner-sub").textContent = sub;
      $("banner-arrow").style.transform = `rotate(${(-relAngle * 180) / Math.PI}deg)`;
      $("route-steps").querySelectorAll("li").forEach((li, i) => {
        li.classList.toggle("current", i === stepIndex);
        li.classList.toggle("past", i < stepIndex);
      });
    },
  });
  function renderRoute(dest, route, steps) {
    $("route-to").textContent = dest.name;
    $("route-summary").textContent = manifest.units === "reconstruction" ? distanceLabel(route.length)
      : `${formatEta(route.length)} · ${distanceLabel(route.length)}`;
    $("route-steps").innerHTML = steps.map((s) =>
      `<li><span class="ic">${STEP_ICONS[s.type] ?? STEP_ICONS.straight}</span><b>${esc(s.text)}</b><small>${s.dist > 0.2 ? `then walk ${distanceLabel(s.dist)}` : "&nbsp;"}</small></li>`).join("");
  }
  function startRoute(poi) { guide.start(target(poi)); }
  $("route-auto").addEventListener("click", () => guide.autoWalk());
  $("route-end").addEventListener("click", () => guide.stop());

  // ── picking in walk mode ────────────────────────────────────────────────────
  let editing = false;   // place editing (2D places on the floor)
  let draft = null;
  function handlePick(ndcX, ndcY) {
    raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), camera);
    const { poi, point } = layer.pick(raycaster);
    if (editing) return editorPick(poi, point);
    if (poi) { openPlace(poi, { fly: false }); toast(poi.name, 1200); return; }
    const hit = meshHit(new THREE.Vector2(ndcX, ndcY));
    if (hit && (editor || hybrid)) {
      let o = hit.object;
      while (o.parent && o.parent !== root) o = o.parent;
      if (!o.name.startsWith("room_")) { selectObject(o); return; }
    }
    if (view === "place") { layer.select(null); show("list"); renderList(); }
  }

  // ── place editor ────────────────────────────────────────────────────────────
  const form = $("editor");
  const zoneFromForm = () => {
    if (form.zoneType.value === "polygon") {
      if (draft?.polygon?.length >= 3) return { type: "polygon", points: draft.polygon };
      if (draft?.poi.zone?.type === "polygon") return draft.poi.zone;
    }
    return { type: "circle", radius: parseFloat(form.radius.value) || 1 };
  };
  const previewZone = () => draft && layer.showZone({ ...draft.poi, zone: zoneFromForm() }, "#7b83ff");
  const round = (x) => +x.toFixed(3);
  function editorPick(poi, point) {
    if (!point) return toast("Click on the floor");
    if (draft && form.zoneType.value === "polygon") {
      draft.polygon = [...(draft.polygon || []), [round(point.x), round(point.z)]];
      layer.drawDraft(draft.polygon);
      $("editor-hint").textContent = `${draft.polygon.length} corner${draft.polygon.length > 1 ? "s" : ""} placed — keep clicking around the room, then Save.`;
      return;
    }
    if (draft) { draft.poi.position = [round(point.x), round(Math.max(0, point.y)), round(point.z)]; previewZone(); return; }
    if (poi) return openPlace(poi, { fly: false });
    openEditor({ id: null, name: "", category: "room", tags: [], description: "", position: [round(point.x), round(Math.max(0, point.y)), round(point.z)] });
  }
  function openEditor(poi) {
    draft = { poi: structuredClone(poi), polygon: null };
    $("editor-title").textContent = poi.id ? `Edit “${poi.name}”` : "New place";
    form.name.value = poi.name;
    form.category.value = poi.category || "room";
    form.tags.value = (poi.tags || []).join(", ");
    form.description.value = poi.description || "";
    form.zoneType.value = poi.zone?.type === "polygon" ? "polygon" : "circle";
    form.radius.value = poi.zone?.radius ?? 1;
    syncZone(false);
    show("editor");
    form.name.focus();
    previewZone();
  }
  function syncZone(reset = true) {
    const poly = form.zoneType.value === "polygon";
    form.querySelector(".radius").hidden = poly;
    $("radius-out").textContent = `${(+form.radius.value).toFixed(1)} m`;
    if (reset) { draft.polygon = poly ? [] : null; layer.drawDraft(null); }
    $("editor-hint").textContent = poly
      ? (draft.poi.zone?.type === "polygon" ? "Click the corners to redraw the outline, or keep the current one." : "Click the room’s corners on the floor, in order.")
      : "Click the floor to move the point. Drag the slider to size the area.";
    previewZone();
  }
  form.querySelectorAll('input[name="zoneType"]').forEach((r) => r.addEventListener("change", () => syncZone()));
  form.radius.addEventListener("input", () => { $("radius-out").textContent = `${(+form.radius.value).toFixed(1)} m`; previewZone(); });
  function closeEditor() { draft = null; layer.drawDraft(null); layer.showZone(layer.selected); }
  $("editor-cancel").addEventListener("click", () => { closeEditor(); show(current ? "place" : "list"); });

  async function persist(msg) {
    layer.setPois(store.items);
    minimap.pois = store.items;
    renderChips();
    renderList();
    updateMeta();
    if (!store.local) {
      try { await api.savePois(sceneId, store.items); toast(`${msg} · saved`); }
      catch (e) { toast(`Not saved to server: ${e.message}. Use Export.`, 5000); }
    } else toast(`${msg} · kept in this browser — Export to publish`);
  }
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const p = draft.poi;
    const poi = {
      id: p.id || store.newId(form.name.value),
      name: form.name.value.trim(),
      category: form.category.value,
      tags: form.tags.value.split(",").map((s) => s.trim()).filter(Boolean),
      description: form.description.value.trim(),
      position: p.position,
      zone: zoneFromForm(),
    };
    if (poi.zone.type === "polygon") {
      const pts = poi.zone.points;
      poi.position = [round(pts.reduce((s, q) => s + q[0], 0) / pts.length), 0, round(pts.reduce((s, q) => s + q[1], 0) / pts.length)];
    }
    store.upsert(poi);
    closeEditor();
    await persist(`Saved “${poi.name}”`);
    openPlace(store.get(poi.id), { fly: false });
  });
  $("place-edit").addEventListener("click", () => current && openEditor(current));
  $("place-delete").addEventListener("click", async () => {
    const btn = $("place-delete");
    if (btn.dataset.confirm !== "1") { btn.dataset.confirm = "1"; btn.textContent = "Confirm delete"; setTimeout(() => { btn.dataset.confirm = ""; btn.textContent = "Delete"; }, 3000); return; }
    btn.dataset.confirm = "";
    btn.textContent = "Delete";
    store.remove(current.id);
    const name = current.name;
    current = null;
    layer.select(null);
    show("list");
    await persist(`Deleted “${name}”`);
  });
  function setEditing(on) {
    editing = on;
    if (on && edit3d) setEdit3d(false);
    if (on) setViewMode("walk", { quiet: true });   // places are dropped on the floor from eye height
    document.body.classList.toggle("editing", on);
    $("btn-edit").classList.toggle("active", on);
    $("edit-foot").hidden = !on;
    if (on && guide.active) guide.stop();
    if (!on) { closeEditor(); if (view === "editor") show(current ? "place" : "list"); }
    else { show(view === "editor" ? "editor" : "list"); toast("Click the floor where a place is", 2000); }
  }
  $("btn-edit").addEventListener("click", () => setEditing(!editing));
  $("btn-done").addEventListener("click", () => setEditing(false));
  $("pois-export").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(store.items, null, 1)], { type: "application/json" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "pois.json" });
    a.click();
    URL.revokeObjectURL(a.href);
  });
  $("pois-import").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      const list = JSON.parse(await f.text());
      if (!Array.isArray(list)) throw new Error("expected a JSON array");
      store.replaceAll(list);
      await persist(`Imported ${list.length} places`);
    } catch (err) { toast(`Import failed: ${err.message}`); }
    e.target.value = "";
  });

  // ── 3D edit mode ────────────────────────────────────────────────────────────
  let editor = null, edit3d = false;
  const ins = $("inspector");
  const fields = [...ins.querySelectorAll("[data-f]")];
  const btnEdit3d = $("btn-edit3d");
  if (!isMesh) {
    btnEdit3d.setAttribute("aria-disabled", "true");
    btnEdit3d.title = "3D editing needs a generated (Clean 3D) space — photo splats are a single surface";
  } else if (!canWrite) {
    btnEdit3d.title = "Edit objects in 3D — changes can’t be saved here (read-only space)";
  }
  if (isMesh && canWrite) {
    $("lnk-layout").hidden = false;
    $("lnk-layout").href = layoutHref(sceneId);
  }
  function fillInspector(n) {
    ins.classList.toggle("empty", !n);
    $("ins-name").textContent = n ? (assets.find((a) => a.node === n.name)?.name || n.name) : "Click an object";
    if (!n) { fields.forEach((f) => { f.value = ""; f.disabled = true; }); $("ins-size").textContent = "—"; return; }
    const e = new THREE.Euler().setFromQuaternion(n.quaternion, "YXZ");
    const vals = { x: n.position.x.toFixed(3), y: n.position.y.toFixed(3), z: n.position.z.toFixed(3),
      yawDeg: THREE.MathUtils.radToDeg(e.y).toFixed(1), scale: ((n.scale.x + n.scale.y + n.scale.z) / 3).toFixed(3) };
    fields.forEach((f) => { f.disabled = false; if (document.activeElement !== f) f.value = vals[f.dataset.f]; });
    const s = new THREE.Box3().setFromObject(n).getSize(new THREE.Vector3());
    $("ins-size").textContent = `${s.x.toFixed(2)}×${s.z.toFixed(2)}×${s.y.toFixed(2)}`;
  }
  fields.forEach((f) => f.addEventListener("change", () => {
    const v = parseFloat(f.value);
    if (Number.isFinite(v)) editor?.setNumeric({ [f.dataset.f]: v });
  }));
  async function setEdit3d(on) {
    if (on === edit3d) return;
    if (on && (!isMesh || !editor)) { toast(isMesh ? "Still loading the scene…" : "3D editing works on generated (Clean 3D) spaces"); return; }
    if (on) {
      if (editing) setEditing(false);
      if (guide.active) guide.stop();
      setViewMode("orbit", { quiet: true });
      physicsPaused = true;
      physics?.dispose();            // nodes back to plain transforms for the gizmo
      physics = null;
      controls.grid = grid;
    }
    edit3d = on;
    editor.setActive(on);
    document.body.classList.toggle("edit3d", on);
    btnEdit3d.classList.toggle("active", on);
    ins.hidden = !on;
    if (on) {
      editor.select(selectedNode && editor.selectable(selectedNode) ? selectedNode : null);
      fillInspector(editor.selected);
      toast(canWrite ? "Edit mode · click an object · W move · E turn · R scale · Ctrl+S save" : "Edit mode · this space is read-only, changes won’t be saved", 3500);
    } else {
      editor.highlight(selectedNode);
      await startPhysics(false);    // colliders follow the edited scene
    }
  }
  btnEdit3d.addEventListener("click", () => { if (btnEdit3d.getAttribute("aria-disabled") !== "true") setEdit3d(!edit3d); });
  $("ins-close").addEventListener("click", () => setEdit3d(false));
  ins.querySelectorAll("#tool-seg button").forEach((btn) => btn.addEventListener("click", () => editor.setMode(btn.dataset.tool)));
  $("ins-dup").addEventListener("click", () => editor.duplicate());
  $("ins-reset").addEventListener("click", () => editor.reset());
  $("ins-hide").addEventListener("click", () => editor.hide());
  $("ins-undo").addEventListener("click", () => editor.undo());
  $("ins-redo").addEventListener("click", () => editor.redo());
  $("ins-snap").addEventListener("change", (e) => editor.setSnap(e.target.checked));
  $("ins-room").addEventListener("change", (e) => { editor.allowRoom = e.target.checked; });
  async function saveEdits() {
    if (!editor) return;
    if (!canWrite) { toast("This space is read-only here — open it from your Parallax server to save edits", 4000); return; }
    try {
      const e = await editor.save();
      const n = Object.keys(e.nodes).length + e.added.length;
      toast(n ? `Saved · ${n} change${n === 1 ? "" : "s"} applied whenever this space opens` : "Saved · scene back to as generated", 3200);
    } catch (err) { toast(`Couldn’t save: ${err.message}`, 5000); }
  }
  $("ins-save").addEventListener("click", saveEdits);

  // ── top bar tools ───────────────────────────────────────────────────────────
  function setFly(on) {
    if ((controls.mode === "fly") !== on) controls.toggleMode();
    toast(controls.mode === "fly" ? "Fly: walls don’t stop you · Space/C up/down" : "Walk", 1600);
  }
  function screenshot() {
    if (composer) composer.render(0); else renderer.render(scene, camera);
    renderer.domElement.toBlob((blob) => {
      if (!blob) return toast("Screenshot not available for this view");
      const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob),
        download: `${(manifest.name || "space").replace(/[^\w-]+/g, "_")}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.png` });
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      toast("Screenshot saved", 1400);
    }, "image/png");
  }
  $("btn-shot").addEventListener("click", screenshot);
  $("btn-full").addEventListener("click", () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.()));
  const pops = ["settings", "help"];
  function togglePop(id, force) {
    for (const p of pops) {
      const open = p === id ? (force ?? $(p).hidden) : false;
      $(p).hidden = !open;
      $(`btn-${p}`).classList.toggle("active", open);
    }
  }
  $("btn-settings").addEventListener("click", (e) => { e.stopPropagation(); togglePop("settings"); });
  $("btn-help").addEventListener("click", (e) => { e.stopPropagation(); togglePop("help"); });
  document.addEventListener("pointerdown", (e) => { if (!e.target.closest(".pop, #btn-settings, #btn-help")) togglePop(null); });

  // settings
  function applySettings() {
    rig?.apply(settings);
    document.body.classList.toggle("no-labels", !showLabels());
    layer.root.visible = showLabels();
    $("stats").hidden = !settings.stats;
    document.querySelectorAll("#preset-seg button").forEach((btn) => btn.classList.toggle("on", btn.dataset.preset === settings.preset));
    $("set-exposure").value = settings.exposure;
    $("exposure-out").textContent = `${(+settings.exposure).toFixed(2)}×`;
    $("set-ao").checked = settings.ao;
    $("set-shadows").checked = settings.shadows;
    $("set-labels").checked = showLabels();
    $("set-stats").checked = settings.stats;
    saveSettings(settings);
  }
  if (!rig) {
    for (const id of ["set-exposure", "set-ao", "set-shadows"]) $(id).disabled = true;
    document.querySelectorAll("#preset-seg button").forEach((btn) => (btn.disabled = true));
    $("settings-note").hidden = false;
    $("settings-note").textContent = isMesh ? "Lighting presets are for generated PBR spaces; this one keeps its photo colours."
      : "Photo-splat spaces carry their own lighting.";
  }
  document.querySelectorAll("#preset-seg button").forEach((btn) => btn.addEventListener("click", () => { settings.preset = btn.dataset.preset; applySettings(); }));
  $("set-exposure").addEventListener("input", (e) => { settings.exposure = +e.target.value; applySettings(); });
  $("set-render-detail").addEventListener("change", (e) => {
    settings.renderDetail = e.target.value;
    saveSettings(settings);
    applyRenderDetail();
  });
  for (const [id, k] of [["set-ao", "ao"], ["set-shadows", "shadows"], ["set-labels", "labels"], ["set-stats", "stats"]]) {
    $(id).addEventListener("change", (e) => { settings[k] = e.target.checked; applySettings(); });
  }
  applySettings();

  $("map-toggle").addEventListener("click", toggleMap);
  $("hud-map").addEventListener("click", toggleMap);
  function toggleMap() {
    const big = $("map-card").classList.toggle("expanded");
    $("hud-map").setAttribute("aria-pressed", String(big));
    $("map-toggle").setAttribute("aria-label", big ? "Collapse floor plan" : "Expand floor plan");
    minimap.resize(big ? Math.min(window.innerWidth - 80, window.innerHeight - 140) : mapSize());
  }

  window.addEventListener("keydown", (e) => {
    if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName)) return;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.code === "KeyS") { e.preventDefault(); if (edit3d || editor?.dirty) saveEdits(); return; }
    if (mod) return;
    if (edit3d) {  // W/E/R, Delete, undo… belong to the editor
      if (e.key === "Escape") { editor.selected ? editor.select(null) : setEdit3d(false); }
      return;
    }
    if (e.key === "/") { e.preventDefault(); findPlaces(); }
    else if (e.code === "KeyV") setViewMode(viewMode === "orbit" ? "walk" : "orbit");
    else if (e.code === "KeyE" && isMesh) { e.stopImmediatePropagation(); setEdit3d(true); }   // E isn't also "turn"
    else if (e.code === "KeyF" && viewMode === "walk") setFly(controls.mode !== "fly");
    else if (e.code === "KeyP") screenshot();
    else if (e.key === "?" || e.code === "KeyH") togglePop("help");
    else if (e.code === "KeyM") toggleMap();
    else if (e.code === "KeyG" && guide.active) guide.autoWalk();
    else if (e.key === "Escape") {
      if (!$("help").hidden || !$("settings").hidden) togglePop(null);
      else if (document.body.classList.contains("menu-open")) setMenu(false);
      else if (view === "editor") $("editor-cancel").click();
      else if (guide.active) guide.stop();
      else if (view === "place") { layer.select(null); show("list"); renderList(); }
      else if (editing) setEditing(false);
      else if (selectedNode) selectObject(null);
    }
  });
  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    if (standalone) applyRenderDetail();
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer?.setSize(window.innerWidth, window.innerHeight);
    labels.setSize(window.innerWidth, window.innerHeight);
    minimap.resize(mapSize());
  });

  // ── start ───────────────────────────────────────────────────────────────────
  renderChips();
  renderList();
  renderObjects();
  const wantMode = params.get("mode") || manifest.viewMode || (params.get("poi") || !isMesh ? "walk" : "orbit");
  setViewMode(wantMode === "walk" ? "walk" : "orbit", { quiet: true, initial: true });

  if (manifest.captureViews?.length > 1) {
    const views = manifest.captureViews;
    const reviewed = views.some((view) => view.label);
    let index = reviewed ? 0 : Math.floor(views.length / 2);
    const panel = document.createElement("div");
    panel.className = "capture-views";
    panel.setAttribute("role", "group");
    panel.setAttribute("aria-label", "Recorded camera views");
    const label = document.createElement("span");
    const update = () => {
      label.textContent = `${views[index].label || "Capture views"} · ${index + 1}/${views.length}`;
    };
    const jump = (delta) => {
      index = Math.max(0, Math.min(views.length - 1, index + delta));
      const view = views[index];
      setViewMode("orbit", { quiet: true });
      camera.fov = view.fov || manifest.fov || 60;
      camera.updateProjectionMatrix();
      flyOrbit(new THREE.Vector3(...view.target), new THREE.Vector3(...view.position), .6);
      update();
    };
    const previous = document.createElement("button");
    previous.textContent = "‹"; previous.setAttribute("aria-label", "Previous captured view");
    previous.addEventListener("click", () => jump(-1));
    const next = document.createElement("button");
    next.textContent = "›"; next.setAttribute("aria-label", "Next captured view");
    next.addEventListener("click", () => jump(1));
    update(); panel.append(previous, label, next); document.body.append(panel);
  }

  // ── loop ────────────────────────────────────────────────────────────────────
  const clock = new THREE.Clock();
  let frames = 0, fpsT = 0, listT = 0, slow = 0, fpsNow = 0, simTime = 0, simAcc = 0, realAcc = 0, simRate = 1;
  const lastCam = new THREE.Vector3(), lastYaw = { v: 0 };
  const JOYKEYS = [["KeyW", (v) => v.y > 0.3], ["KeyS", (v) => v.y < -0.3], ["KeyD", (v) => v.x > 0.3], ["KeyA", (v) => v.x < -0.3]];
  renderer.setAnimationLoop(() => {
    const dt = clock.getDelta();
    if (document.hidden || !embeddedVisible) return;
    const t = clock.elapsedTime;
    if (viewMode === "walk") {
      // on-screen sticks drive the walker too
      if (joyMove.active || controls.keys.has("_joy")) {
        for (const [k, test] of JOYKEYS) { if (joyMove.active && test(joyMove.value)) controls.keys.add(k); else if (controls.keys.has("_joy")) controls.keys.delete(k); }
        joyMove.active ? controls.keys.add("_joy") : controls.keys.delete("_joy");
      }
      if (joyCam.active) { controls.yaw -= joyCam.value.x * dt * 1.8; controls.pitch = Math.max(-1.4, Math.min(1.4, controls.pitch + joyCam.value.y * dt * 1.1)); }
      controls.update(dt);
    } else {
      if (orbitAnim) {
        orbitAnim.t = Math.min(1, orbitAnim.t + dt / orbitAnim.dur);
        const k = orbitAnim.t < 0.5 ? 2 * orbitAnim.t * orbitAnim.t : 1 - (-2 * orbitAnim.t + 2) ** 2 / 2;
        orbit.target.lerpVectors(orbitAnim.t0, orbitAnim.t1, k);
        camera.position.lerpVectors(orbitAnim.p0, orbitAnim.p1, k);
        if (orbitAnim.t >= 1) orbitAnim = null;
      }
      orbit.update();
    }
    guide.update(dt, t);
    stream?.tick(t);
    grabTick?.(dt);
    if (!physicsPaused && physics) { physics.step(dt); simTime += Math.min(dt, 1 / 30); simAcc += Math.min(dt, 1 / 30); }
    realAcc += dt;
    if (editor?.box.visible) editor.box.update();
    layer.updateVisibility(camera);
    cut.on.value = viewMode === "orbit" ? 1 : 0;
    cut.target.value.copy(orbit.target);
    minimap.draw(mapPose(), guide.route, layer.selected);
    camera.updateMatrixWorld();
    const renderKey = camera.matrixWorld.elements.map(v => v.toFixed(5)).join(",") + camera.aspect + camera.fov + window.innerWidth + "x" + window.innerHeight;
    // A static photographic scene needs new GPU work only after camera/LoD
    // changes. Avoid occupying a weak client continuously while judges read.
    if (remote || !splat || root || physics || !firstLocalFrame || localDirty || renderKey !== lastRenderKey) {
      localDirty = false;
      lastRenderKey = renderKey;
      if (composer) composer.render(dt); else renderer.render(scene, camera);
      if (!firstLocalFrame && spark?.activeSplats > 0 && t >= nextFrameCheck) {
        nextFrameCheck = t + 0.5;
        firstLocalFrame = !manifest.walkthroughPreview || hasVisibleSplatFrame(renderer);
      }
    }
    if (showLabels()) labels.render(scene, camera);
    frames++;
    if (t - fpsT > 1 && ao?.enabled && settings.ao) {
      // keep it smooth: on a slow GPU drop ambient occlusion, then render resolution
      const fps = frames / (t - fpsT);
      slow = fps < 30 ? slow + 1 : 0;
      if (slow >= 3) {
        rig.aoDisabledForSpeed = true;
        rig.apply(settings);
        renderer.setPixelRatio(1);
        composer.setPixelRatio?.(1);
        slow = 0;
        toast("Lowered quality to keep it smooth", 2000);
      }
    }
    if (t - fpsT > 1) {
      fpsNow = Math.round(frames / (t - fpsT));
      simRate = physics ? (physicsPaused ? 0 : simAcc / Math.max(realAcc, 1e-3)) : 1;
      simAcc = 0; realAcc = 0;
      if (settings.stats) $("stats").textContent = stream ? `Thor render · ${stream.takeFps(t - fpsT)} fps · ${stream.ms} ms` : `${Math.round(frames / (t - fpsT))} fps`;
      frames = 0; fpsT = t;
    }
    if (tab === "places" && view === "list" && t - listT > 3 && document.activeElement !== search) { listT = t; renderList(); }
  });

  if (meshReady) {
    root = await meshReady;
    root.traverse((o) => {
      if (!o.isMesh) return;
      let n = o;
      while (n.parent && n.parent !== root) n = n.parent;
      if (/^room_(shell|skirting)/.test(n.name || o.name)) shellMeshes.push(o);
    });
    shellMeshes.forEach(addCutaway);
    repivot(root);
    captureOriginals(root);
    const edits = await api.edits(sceneId);
    const nEdits = applyEdits(root, edits);
    editor = new SceneEditor({
      scene, camera, renderer, root, orbit, sceneId, api, toast,
      onChange: (dirty) => { $("dirty").hidden = !dirty; renderObjects(); },
      onSelect: (n) => { selectedNode = n; renderObjects(); },
      onMode: (m) => ins.querySelectorAll("#tool-seg button").forEach((btn) => btn.classList.toggle("on", btn.dataset.tool === m)),
    });
    editor.onInspector = fillInspector;
    editor.setMode("translate");
    renderObjects();
    if (nEdits) toast(`${nEdits} saved edit${nEdits === 1 ? "" : "s"} applied`, 2200);
    if (manifest.physics) {
      try { physData = await fetchJson(new URL(manifest.physics, baseUrl)); await startPhysics(viewMode === "walk"); }
      catch (e) { console.error("physics", e); }
    }
  } else {
    await (localReady || stream.ready);
    if (hybrid) {
      root = planProxies(manifest);
      scene.add(root);
      renderObjects();
      if (manifest.physics) {
        try { physData = await fetchJson(new URL(manifest.physics, baseUrl)); await startPhysics(viewMode === "walk"); }
        catch (e) { console.error("physics", e); }
      }
    }
  }
  clearInterval(loadingClock);
  setLoading(1, "Ready");
  $("loading").classList.add("done");
  if (manifest.quality?.warnings?.length) toast(`⚠️ ${manifest.quality.warnings[0]}`, 10000);

  const deep = params.get("poi") && store.get(params.get("poi"));
  if (deep) {
    openPlace(deep, { fly: !standalone && params.get("nav") !== "1" });
    if (params.get("nav") === "1") startRoute(deep);
  }
  window.parallax = { controls, orbit, guide, grid, store, layer, openPlace, camera, editor: () => editor, setViewMode, physics: () => physics };
}

/**
 * Hybrid spaces: the plan as invisible geometry under the photo splat. Each object is its footprint extruded from its
 * bottom to its top (named by its GLB node, so physics.json bodies, the object list and picking find it); the room
 * is a "room_shell" group of wall slabs, so setupPhysics makes them solid. Invisible means no colour or depth
 * writes: the meshes stay visible to raycasts and to shown().
 */
function planProxies(manifest) {
  const mat = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false });
  const root = new THREE.Group();
  root.name = "plan_proxies";
  for (const a of manifest.assets || []) {
    if (!a.node || !a.size) continue;
    const h = Math.max(a.size[1], 0.02);
    const bottom = a.bottom ?? a.center[1] - h / 2;
    let geo;
    if (Array.isArray(a.footprint) && a.footprint.length >= 3) {
      // shape in (x, -z), extruded along +z, turned so the extrusion points up: (x, h, z) in the plan frame
      const shape = new THREE.Shape(a.footprint.map(([x, z]) => new THREE.Vector2(x, -z)));
      geo = new THREE.ExtrudeGeometry(shape, { depth: h, bevelEnabled: false }).rotateX(-Math.PI / 2).translate(0, bottom, 0);
    } else {
      geo = new THREE.BoxGeometry(a.size[0], h, a.size[2]).rotateY(-(a.yaw || 0)).translate(a.center[0], bottom + h / 2, a.center[2]);
    }
    const m = new THREE.Mesh(geo, mat);
    m.name = a.node;
    root.add(m);
  }
  const shell = new THREE.Group();
  shell.name = "room_shell";
  const top = manifest.room?.ceiling_height || 2.6;
  for (const w of manifest.room?.walls || []) {
    const [ax, az] = w.a, [bx, bz] = w.b;
    const len = Math.hypot(bx - ax, bz - az);
    if (len < 0.05) continue;
    const slab = new THREE.Mesh(new THREE.BoxGeometry(len, top, 0.12), mat);
    slab.position.set((ax + bx) / 2, top / 2, (az + bz) / 2);
    slab.rotation.y = -Math.atan2(bz - az, bx - ax);
    shell.add(slab);
  }
  root.add(shell);
  return root;
}

/** Name of the top-level node a mesh belongs to (GLB nodes are often a group with mesh children). */
function topName(o) {
  let n = o;
  while (n.parent && n.parent.parent) n = n.parent;   // called while the GLB root is not yet in the scene
  return n.name || o.name || "";
}

main().catch((err) => {
  clearInterval(loadingClock);
  console.error(err);
  window.parent.postMessage({ type: "parallax-renderer", mode: "local", state: "failed" }, location.origin);
  setLoading(1, `Couldn’t load this space: ${err.message}`);
  $("load-actions").hidden = false;
  $("load-retry").hidden = false;
  $("load-retry").onclick = () => location.reload();
});
