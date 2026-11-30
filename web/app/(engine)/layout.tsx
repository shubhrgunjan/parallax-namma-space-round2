import { inter, jetbrains } from "@/lib/fonts";
import "@/engine/app.css";
import "./engine.css";

// Root layout for the three.js pages (viewer, layout editor). They keep their own design system (engine/app.css)
// and no Tailwind preflight, so the engine's hand-tuned styles render exactly as they did under Vite.
// The engine toggles classes on <body> itself, so React never sets them.
export default function EngineLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrains.variable}`}>
      <body>{children}</body>
    </html>
  );
}
