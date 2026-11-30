// viewer-ui.js — lighting presets and viewer settings (persisted per browser).

import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { RectAreaLightUniformsLib } from "three/addons/lights/RectAreaLightUniformsLib.js";

const KEY = "parallax:viewer-settings:v2";
export const DEFAULTS = { preset: "interior", exposure: 1.0, ao: true, shadows: true, labels: null, stats: false };   // labels: null = automatic

export function loadSettings() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) || "{}") }; } catch { return { ...DEFAULTS }; }
}
export function saveSettings(s) {
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* private mode */ }
}

// Studio: neutral product-shot light. Daylight: warm low sun through the room with a cool sky fill. Soft: overcast —
// no hard shadows, more ambient occlusion.
// Interior (default): what a lit room looks like — warm ceiling downlights (from manifest.lights, or a grid over the
// space), a dim warm key for soft shadows and a low image-based fill.
const PRESETS = {
  interior: { bg: "#a29d95", env: 0.42, key: [0xffe4c8, 0.75], keyDir: [0.25, 1, 0.15], hemi: [0xfff1de, 0x5f564c, 0.28], exposure: 1.0, shadows: true, ao: 0.9, aoRadius: 0.4, downlights: 1 },
  studio: { bg: "#c8ccd2", env: 0.9, key: [0xfff4e8, 1.4], keyDir: [0.3, 1, 0.2], hemi: [0xffffff, 0xd9d2c5, 0.35], exposure: 1.0, shadows: true, ao: 0.85, aoRadius: 0.35 },
  daylight: { bg: "#b9cde0", env: 0.6, key: [0xffdcb0, 2.4], keyDir: [0.75, 0.75, 0.35], hemi: [0xbcd6ff, 0x8a7f70, 0.6], exposure: 1.12, shadows: true, ao: 0.8, aoRadius: 0.35 },
  soft: { bg: "#d4d3d0", env: 1.25, key: [0xffffff, 0.45], keyDir: [0.2, 1, 0.1], hemi: [0xffffff, 0xe6e1d8, 0.9], exposure: 1.05, shadows: false, ao: 1.0, aoRadius: 0.55 },
};

/** Lighting for PBR mesh scenes: image-based light + key + hemisphere, switchable presets. */
export class LightRig {
  constructor(renderer, scene, bounds, opts = {}) {
    this.renderer = renderer;
    this.scene = scene;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    const b = bounds;
    this.center = new THREE.Vector3((b.min[0] + b.max[0]) / 2, 0, (b.min[2] + b.max[2]) / 2);
    this.span = Math.max(b.max[0] - b.min[0], b.max[2] - b.min[2], 2);
    this.sizeX = Math.max(1, b.max[0] - b.min[0]);
    this.sizeZ = Math.max(1, b.max[2] - b.min[2]);
    this.height = b.max[1] || 2.6;
    this.key = new THREE.DirectionalLight(0xffffff, 1);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    const s = this.span;
    Object.assign(this.key.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 0.5, far: this.height + s * 2 + 12 });
    this.key.shadow.bias = -0.0004;
    this.key.shadow.normalBias = 0.02;
    this.key.shadow.radius = 4;
    this.key.target.position.copy(this.center);
    this.hemi = new THREE.HemisphereLight(0xffffff, 0xd9d2c5, 0.35);
    scene.add(this.key, this.key.target, this.hemi);
    this.downlights = this.#ceilingLights(opts.lights, opts.ceiling ?? this.height);
    scene.add(this.downlights);
    this.ao = null;
    this.exposureScale = 1;
  }

  /** Ceiling lights: the manifest's own (downlights / strips) or a warm grid of downlights over the space (≤ 8). */
  #ceilingLights(lights, ceiling) {
    const g = new THREE.Group();
    g.name = "parallax_lights";
    const warm = 0xffd6a8;                               // ~3600 K
    const y = Math.max(2.2, ceiling || 2.6) - 0.05;
    if (Array.isArray(lights) && lights.length) {
      let rectInit = false;
      for (const l of lights.slice(0, 16)) {
        const col = l.color != null ? new THREE.Color(l.color) : new THREE.Color(warm);
        if (l.type === "strip") {
          if (!rectInit) { RectAreaLightUniformsLib.init(); rectInit = true; }
          const r = new THREE.RectAreaLight(col, (l.intensity ?? 1) * 6, l.length ?? 1.2, l.width ?? 0.08);
          r.position.set(l.position[0], l.position[1] ?? y, l.position[2]);
          r.lookAt(r.position.x, 0, r.position.z);
          if (l.yaw) r.rotateZ(l.yaw);
          g.add(r);
        } else {
          const sp = new THREE.SpotLight(col, (l.intensity ?? 1) * 16, 0, Math.PI * 0.42, 1, 2);
          sp.position.set(l.position[0], l.position[1] ?? y, l.position[2]);
          sp.target.position.set(l.position[0], 0, l.position[2]);
          g.add(sp, sp.target);
        }
      }
      return g;
    }
    const b = this.span, c = this.center;
    const n = Math.max(1, Math.min(8, Math.round((b / 2.4) ** 2)));
    const cols = Math.max(1, Math.round(Math.sqrt(n)));
    const rows = Math.max(1, Math.ceil(n / cols));
    const sx = this.sizeX / cols, sz = this.sizeZ / rows;
    for (let i = 0; i < cols; i++) {
      for (let j = 0; j < rows; j++) {
        const x = c.x - this.sizeX / 2 + sx * (i + 0.5), z = c.z - this.sizeZ / 2 + sz * (j + 0.5);
        const sp = new THREE.SpotLight(warm, 15, 0, Math.PI * 0.44, 1, 2);
        sp.position.set(x, y, z);
        sp.target.position.set(x, 0, z);
        g.add(sp, sp.target);
      }
    }
    return g;
  }

  apply(settings) {
    const p = PRESETS[settings.preset] || PRESETS.interior;
    this.downlights.visible = !!p.downlights;
    this.scene.background = new THREE.Color(p.bg);
    this.scene.environmentIntensity = p.env;
    this.key.color.setHex(p.key[0]);
    this.key.intensity = p.key[1];
    const d = new THREE.Vector3(...p.keyDir).normalize();
    this.key.position.copy(this.center).addScaledVector(d, this.span + this.height + 4);
    this.hemi.color.setHex(p.hemi[0]);
    this.hemi.groundColor.setHex(p.hemi[1]);
    this.hemi.intensity = p.hemi[2];
    this.renderer.toneMappingExposure = p.exposure * settings.exposure;
    const shadows = settings.shadows && p.shadows;
    this.key.castShadow = shadows;
    if (this.ao) {
      this.ao.enabled = settings.ao && !this.aoDisabledForSpeed;
      this.ao.blendIntensity = p.ao;
      this.ao.updateGtaoMaterial({ radius: p.aoRadius });
    }
  }
}
