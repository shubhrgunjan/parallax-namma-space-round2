import { Inter, JetBrains_Mono } from "next/font/google";

// Self-hosted at build time, so the app needs no font CDN at runtime (the Thor is often on a closed network).
export const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
export const jetbrains = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains" });
