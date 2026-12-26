import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Lens — semantic photo search in your browser",
  description:
    "Search photos by meaning with CLIP running on-device (WebGPU/WASM). Text and image queries, zero-shot auto-tags and an interactive embedding map. No uploads.",
  openGraph: {
    title: "Lens — semantic photo search in your browser",
    description: "CLIP in a Web Worker. Search by text or image, auto-tags, embedding map. Your photos never leave your device.",
  },
};

export const viewport: Viewport = { themeColor: "#09090b", colorScheme: "dark" };

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full bg-zinc-950 text-zinc-100">{children}</body>
    </html>
  );
}
