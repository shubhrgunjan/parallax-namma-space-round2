// viewer-play.js — on-screen joysticks for the viewer (MOVE drives the walker, CAMERA turns the view).

import * as THREE from "three";


/** A circular virtual joystick (mouse drag and touch; each stick captures its own pointer, so two thumbs work). */
export class Joystick {
  constructor(el) {
    this.el = el;
    this.knob = el.querySelector(".knob");
    this.value = { x: 0, y: 0 };
    this.active = false;
    let id = null;
    const set = (e) => {
      const r = el.getBoundingClientRect();
      const R = r.width / 2;
      let dx = e.clientX - (r.left + R), dy = e.clientY - (r.top + R);
      const d = Math.hypot(dx, dy), max = R * 0.62;
      if (d > max) { dx *= max / d; dy *= max / d; }
      this.knob.style.transform = `translate(${dx}px, ${dy}px)`;
      this.value = { x: dx / max, y: -dy / max };
    };
    el.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      id = e.pointerId;
      el.setPointerCapture(id);
      this.active = true;
      el.classList.add("on");
      set(e);
    });
    el.addEventListener("pointermove", (e) => { if (e.pointerId === id) set(e); });
    const end = (e) => {
      if (e.pointerId !== id) return;
      id = null;
      this.active = false;
      el.classList.remove("on");
      this.value = { x: 0, y: 0 };
      this.knob.style.transform = "";
    };
    el.addEventListener("pointerup", end);
    el.addEventListener("pointercancel", end);
  }
}

/**
 * Third-person robot: WASD / MOVE stick drive it relative to the camera, it turns to face where it goes; the camera
 * follows behind and above (IJKL / arrows / CAMERA stick / drag rotate, wheel zooms). Collisions go through `slide`
 * (the physics character controller or the nav grid).
 */
