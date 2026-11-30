import type { Metadata, Viewport } from "next";
import { EnginePage } from "@/components/engine-page";
import { bodyClass, markup } from "@/engine/viewer-markup";
import "@/engine/viewer.css";

// /spaces/<id>: the viewer. Spaces are made at runtime, so the static export builds one page (id "_") and the
// host serves it for every id (server/app.py, the exported vercel.json, the dev rewrite in next.config.ts); the
// engine reads the id from the path.
export const dynamicParams = false;
export function generateStaticParams() {
  return [{ id: "_" }];
}

export const metadata: Metadata = { title: "Parallax" };
export const viewport: Viewport = { width: "device-width", initialScale: 1, maximumScale: 1, userScalable: false, themeColor: "#0d0e11" };

export default function SpacePage() {
  return <EnginePage kind="viewer" bodyClass={bodyClass} markup={markup} />;
}
