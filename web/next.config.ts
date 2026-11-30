import type { NextConfig } from "next";

// Build: a static export into web/dist, which server/app.py serves next to /api and /scenes.
// Dev (`npm run dev`, :3000): a normal Next server that proxies the API and scenes to the backend on :8000.
// Static exports reject rewrites, so the proxy only exists in dev.
const dev = process.env.NODE_ENV !== "production";
const backend = process.env.PARALLAX_BACKEND || process.env.NAMMA_BACKEND || "http://localhost:8000";

const nextConfig: NextConfig = {
  ...(dev
    ? {
        async rewrites() {
          return [
            { source: "/api/:path*", destination: `${backend}/api/:path*` },
            { source: "/scenes/:path*", destination: `${backend}/scenes/:path*` },
            // one page serves every space (as the hosts do for the export): /spaces/<id>[/layout] -> /spaces/_[/layout]
            { source: "/spaces/:id/layout", destination: "/spaces/_/layout" },
            { source: "/spaces/:id", destination: "/spaces/_" },
            // old links: /viewer.html?scene=<id> redirects to /spaces/<id>
            { source: "/viewer.html", destination: "/viewer" },
            { source: "/layout.html", destination: "/layout" },
          ];
        },
      }
    : { output: "export", distDir: "dist" }),
  images: { unoptimized: true },
  turbopack: {
    root: import.meta.dirname,
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
