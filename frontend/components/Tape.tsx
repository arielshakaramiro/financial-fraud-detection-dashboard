"use client";
import { type PointerEvent, useRef } from "react";
import { fromAxis, percent, toAxis, type Txn } from "@/lib/api";
import { useDesk } from "@/lib/store";

const W = 1000, H = 260;

/** Every demo transaction placed by score (left to right) and time (top to bottom). */
export default function Tape({ rows }: { rows: Txn[] }) {
  const { threshold, setThreshold, t } = useDesk();
  const ref = useRef<SVGSVGElement>(null);
  const x = toAxis(threshold) * W;
  const first = rows[0]?.seconds ?? 0;
  const span = (rows.at(-1)?.seconds ?? 1) - first || 1;

  const drag = (e: PointerEvent) => {
    if (e.type === "pointermove" && e.buttons !== 1) return;
    const box = ref.current!.getBoundingClientRect();
    setThreshold(fromAxis(Math.min(Math.max((e.clientX - box.left) / box.width, 0.005), 0.995)));
  };

  return (
    <figure className="tape">
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" onPointerDown={drag} onPointerMove={drag}
        role="img" aria-label={t("Transactions by risk score", "Transaksi menurut skor risiko")}>
        <rect className="held" x={x} y={0} width={W - x} height={H} />
        {rows.map((r) => (
          <rect key={r.id} className={r.is_fraud ? "fraud" : "normal"}
            x={toAxis(r.score) * (W - 4)} y={6 + ((r.seconds - first) / span) * (H - 18)} width={4} height={6} />
        ))}
        <line x1={x} x2={x} y1={0} y2={H} className="cut" />
      </svg>
      <input type="range" min={0.005} max={0.995} step={0.001} value={toAxis(threshold)}
        onChange={(e) => setThreshold(fromAxis(Number(e.target.value)))}
        aria-label={t("Alert threshold", "Ambang peringatan")} aria-valuetext={percent(threshold)} />
      <figcaption>
        <span><i className="swatch fraud" />{t("Fraud", "Penipuan")}</span>
        <span><i className="swatch normal" />{t("Normal", "Normal")}</span>
        <span>{t("Left is low risk, right is high. Shaded area is sent to review. Demo sample with fraud over-represented.",
          "Kiri risiko rendah, kanan tinggi. Area berwarna dikirim ke peninjau. Sampel demo, porsi penipuan diperbesar.")}</span>
      </figcaption>
    </figure>
  );
}
