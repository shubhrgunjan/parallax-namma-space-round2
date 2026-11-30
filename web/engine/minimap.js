// minimap.js — 2-D floor plan generated from the walkability grid, with POIs,
// the active route and the visitor's position/heading. Click to route anywhere.

import { FREE, WALK } from "./navgrid.js";
import { CATEGORY_COLORS } from "./pois.js";

export class Minimap {
  constructor(canvas, grid, { onClick = () => {} } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.grid = grid;
    this.onClick = onClick;
    this.pois = [];
    this.base = this.#renderBase();
    canvas.addEventListener("click", (e) => {
      const r = canvas.getBoundingClientRect();
      const { x, z } = this.toWorld(((e.clientX - r.left) / r.width) * canvas.width, ((e.clientY - r.top) / r.height) * canvas.height);
      this.onClick(x, z);
    });
  }

  resize(px) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = this.canvas.height = Math.round(px * dpr);
    this.canvas.style.width = this.canvas.style.height = `${px}px`;
  }

  #renderBase() {
    const g = this.grid;
    const c = document.createElement("canvas");
    c.width = g.cols; c.height = g.rows;
    const ctx = c.getContext("2d");
    const img = ctx.createImageData(g.cols, g.rows);
    for (let i = 0; i < g.data.length; i++) {
      const f = g.data[i];
      const [r, gg, b, a] = f & WALK ? [255, 255, 255, 255] : f & FREE ? [232, 234, 237, 255] : [154, 160, 170, 255];
      img.data.set([r, gg, b, a], i * 4);
    }
    ctx.putImageData(img, 0, 0);
    return c;
  }

  // fit the grid into the canvas, preserving aspect ratio
  #fit() {
    const W = this.canvas.width, H = this.canvas.height;
    const s = Math.min(W / this.grid.cols, H / this.grid.rows);
    return { s, ox: (W - this.grid.cols * s) / 2, oy: (H - this.grid.rows * s) / 2 };
  }
  toCanvas(x, z) {
    const { s, ox, oy } = this.#fit();
    return [ox + ((x - this.grid.ox) / this.grid.cell) * s, oy + ((z - this.grid.oz) / this.grid.cell) * s];
  }
  toWorld(px, py) {
    const { s, ox, oy } = this.#fit();
    return { x: this.grid.ox + ((px - ox) / s) * this.grid.cell, z: this.grid.oz + ((py - oy) / s) * this.grid.cell };
  }

  draw(controls, route, selected) {
    const ctx = this.ctx, W = this.canvas.width, H = this.canvas.height;
    const { s, ox, oy } = this.#fit();
    const k = W / (this.canvas.clientWidth || W) ; // device pixels per CSS pixel
    ctx.clearRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#c9ced6";
    ctx.fillRect(0, 0, W, H);
    ctx.drawImage(this.base, ox, oy, this.grid.cols * s, this.grid.rows * s);

    if (route) {
      ctx.strokeStyle = "#1a73e8";
      ctx.lineWidth = 3 * k;
      ctx.lineJoin = ctx.lineCap = "round";
      ctx.beginPath();
      route.points.forEach((p, i) => { const [x, y] = this.toCanvas(p.x, p.z); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
    }
    for (const poi of this.pois) {
      const [x, y] = this.toCanvas(poi.position[0], poi.position[2]);
      ctx.fillStyle = CATEGORY_COLORS[poi.category] ?? "#e2e8f0";
      ctx.beginPath();
      ctx.arc(x, y, (poi === selected ? 5 : 3) * k, 0, Math.PI * 2);
      ctx.fill();
      if (poi === selected || this.canvas.clientWidth > 300) {
        ctx.font = `600 ${11 * k}px Inter, system-ui, sans-serif`;
        ctx.lineWidth = 3 * k;
        ctx.strokeStyle = "#ffffff";
        ctx.strokeText(poi.name, x + 6 * k, y + 4 * k);
        ctx.fillStyle = "#202124";
        ctx.fillText(poi.name, x + 6 * k, y + 4 * k);
      }
    }
    // visitor: view cone + dot
    const p = controls.position;
    const [x, y] = this.toCanvas(p.x, p.z);
    const dirX = -Math.sin(controls.yaw), dirY = -Math.cos(controls.yaw);
    const a = Math.atan2(dirY, dirX);
    const grad = ctx.createRadialGradient(x, y, 0, x, y, 34 * k);
    grad.addColorStop(0, "rgba(26,115,232,.45)");
    grad.addColorStop(1, "rgba(26,115,232,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.arc(x, y, 34 * k, a - 0.6, a + 0.6);
    ctx.fill();
    ctx.fillStyle = "#1a73e8";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2 * k;
    ctx.beginPath();
    ctx.arc(x, y, 5 * k, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}
