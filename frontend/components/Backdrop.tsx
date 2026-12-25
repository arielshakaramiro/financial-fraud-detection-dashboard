"use client";
import { useEffect, useState } from "react";
import Radar from "@/components/reactbits/Radar";

/** Radar sweep behind every page. It holds still when reduced motion is requested. */
export default function Backdrop() {
  const [view, setView] = useState<{ narrow: boolean; still: boolean } | null>(null);
  useEffect(() => {
    const narrow = window.matchMedia("(max-width: 700px)");
    const still = window.matchMedia("(prefers-reduced-motion: reduce)");
    const read = () => setView({ narrow: narrow.matches, still: still.matches });
    read();
    narrow.addEventListener("change", read);
    still.addEventListener("change", read);
    return () => { narrow.removeEventListener("change", read); still.removeEventListener("change", read); };
  }, []);
  if (!view) return null;
  return (
    <div className="backdrop" aria-hidden="true">
      <Radar color="#4f8cff" centerX={view.narrow ? 0.8 : 0.78} centerY={view.narrow ? 0.14 : 0.3}
        scale={view.narrow ? 1.5 : 1.35} speed={0.7} targets={view.narrow ? 4 : 7} glow={1.1}
        paused={view.still} dpr={view.narrow ? 1 : 1.5} mouseInteraction={false} />
    </div>
  );
}
