import "@fontsource-variable/plus-jakarta-sans";
import "./globals.css";
import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import Shell from "@/components/Shell";
import { SessionProvider } from "@/lib/session";
import { DeskProvider } from "@/lib/store";

export const metadata: Metadata = {
  title: "Fraud Desk: fraud operations with explainable scoring",
  description: "Score payments, review cases, write rules, watch drift and connect your own system.",
};
export const viewport: Viewport = { width: "device-width", initialScale: 1, themeColor: "#f6f7fb" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <DeskProvider><SessionProvider><Shell>{children}</Shell></SessionProvider></DeskProvider>
      </body>
    </html>
  );
}
