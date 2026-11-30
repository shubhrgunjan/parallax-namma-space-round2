import type { Metadata } from "next";
import { EnginePage } from "@/components/engine-page";
import { bodyClass, markup } from "@/engine/layout-markup";
import "@/engine/layout.css";

// /spaces/<id>/layout: the layout editor (one exported page, served for every id; see ../page.tsx)
export const dynamicParams = false;
export function generateStaticParams() {
  return [{ id: "_" }];
}

export const metadata: Metadata = {
  title: "Layout · Parallax",
  description: "Review and edit the layout plan of a Parallax space before it is built in 3D.",
};

export default function SpaceLayoutPage() {
  return <EnginePage kind="layout" bodyClass={bodyClass} markup={markup} />;
}
