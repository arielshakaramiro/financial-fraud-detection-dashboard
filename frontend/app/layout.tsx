import "@fontsource-variable/ibm-plex-sans";
import "@fontsource/ibm-plex-sans-condensed/600.css";
import "./globals.css";
import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import Shell from "@/components/Shell";
import { DeskProvider } from "@/lib/store";

export const metadata: Metadata = {
  title: "Fraud Desk: card fraud scoring with explanations",
  description: "Set an alert threshold by its cost, review flagged transactions and see why each one scored high.",
};
export const viewport: Viewport = { width: "device-width", initialScale: 1, themeColor: "#060a16" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <DeskProvider><Shell>{children}</Shell></DeskProvider>
      </body>
    </html>
  );
}
