"use client";

import { useEffect } from "react";

// The old /viewer.html?scene=<id> and /layout.html?scene=<id> links (shared before the move to /spaces/<id>) land
// on the new route with their other parameters (view, poi, nav) kept.
export function LegacyRedirect({ suffix = "" }: { suffix?: string }) {
  useEffect(() => {
    const p = new URLSearchParams(location.search);
    const id = p.get("scene");
    p.delete("scene");
    const q = p.toString();
    location.replace(id ? `/spaces/${encodeURIComponent(id)}${suffix}${q ? `?${q}` : ""}${location.hash}` : "/");
  }, [suffix]);
  return null;
}
