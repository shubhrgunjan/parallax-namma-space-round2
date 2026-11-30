"use client";

import { useEffect } from "react";

// Hosts one of the vanilla three.js modules in engine/. The page markup is server-rendered from the old HTML
// (so ids exist before the module runs); the module is imported on the client only, because it reads `location`,
// `window` and WebGL at import time. ES modules evaluate once, so React's double effect in dev is harmless.
const modules = {
  viewer: () => import("@/engine/viewer.js"),
  layout: () => import("@/engine/layout-editor.js"),
};

export function EnginePage({ kind, bodyClass, markup }: { kind: keyof typeof modules; bodyClass: string; markup: string }) {
  useEffect(() => {
    document.body.classList.add(...bodyClass.split(/\s+/).filter(Boolean));
    modules[kind]().catch((err) => console.error(`[parallax] failed to load the ${kind}`, err));
  }, [kind, bodyClass]);
  return <div className="engine-root" dangerouslySetInnerHTML={{ __html: markup }} />;
}
