import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono, Instrument_Serif } from "next/font/google";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });
// Display face for headlines; Geist handles everything else.
const display = Instrument_Serif({ variable: "--font-display", subsets: ["latin"], weight: "400", style: ["normal", "italic"] });

export const metadata: Metadata = {
  title: "Lens — semantic photo search in your browser",
  description:
    "Search photos by meaning with CLIP running on-device (WebGPU/WASM). Text and image queries, zero-shot auto-tags and an interactive embedding map. No uploads.",
  openGraph: {
    title: "Lens — semantic photo search in your browser",
    description: "CLIP in a Web Worker. Search by text or image, auto-tags, embedding map. Your photos never leave your device.",
  },
};

export const viewport: Viewport = { themeColor: "#07070c", colorScheme: "dark" };

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`dark ${geistSans.variable} ${geistMono.variable} ${display.variable} h-full antialiased`}>
      <body className="min-h-full">
        <TooltipProvider delay={200}>{children}</TooltipProvider>
        <Toaster position="bottom-right" richColors={false} />
      </body>
    </html>
  );
}
