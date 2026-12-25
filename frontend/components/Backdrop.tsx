"use client";
import { useEffect, useState } from "react";
import Grainient from "@/components/reactbits/Grainient";

/** Soft colour wash behind the top of each page, fading into the page colour. */
export default function Backdrop() {
  const [still, setStill] = useState<boolean | null>(null);
  useEffect(() => { setStill(window.matchMedia("(prefers-reduced-motion: reduce)").matches); }, []);
  return (
    <div className="backdrop" aria-hidden="true">
      {still !== null && (
        <Grainient colors={["#dfe4ff", "#a9b8ff", "#ffd3e2", "#bff0e4", "#f6f7fb"]} speed={still ? 0 : 0.6}
          grainAmount={0.03} grainAnimated={false} intro={!still} interactive={false} clickSwirl={false} lightMode dpr={1} />
      )}
    </div>
  );
}
