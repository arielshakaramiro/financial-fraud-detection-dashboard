"use client";
import { euro, nearest, toAxis, type Report } from "@/lib/api";
import { useDesk } from "@/lib/store";

const W = 1000, H = 220;

export default function CostChart({ report, reviewCost }: { report: Report; reviewCost: number }) {
  const { threshold, t } = useDesk();
  const cost = (c: Report["curve"][number]) => c.missed_amount + (c.tp + c.fp) * reviewCost;
  const points = report.curve.filter((c) => c.t >= 0.001);
  const top = Math.max(report.dataset.test_fraud_amount, ...points.map(cost).slice(10)) * 1.05;
  const y = (v: number) => H - (Math.min(v, top) / top) * (H - 10);
  const line = points.map((c) => `${toAxis(c.t) * W},${y(cost(c))}`).join(" ");
  const now = nearest(report.curve, threshold);
  const best = points.reduce((a, b) => (cost(b) < cost(a) ? b : a));
  return (
    <section className="card">
      <h2>{t("What each threshold costs", "Biaya di tiap ambang")}</h2>
      <p className="lede">
        {t(`Missed fraud plus review work, on ${report.dataset.test.toLocaleString("en-GB")} later transactions.`,
          `Penipuan yang lolos ditambah biaya tinjauan, pada ${report.dataset.test.toLocaleString("id-ID")} transaksi sesudahnya.`)}{" "}
        {t(`Lowest on this period: ${euro(cost(best))}. Now: ${euro(cost(now))}.`,
          `Termurah di periode ini: ${euro(cost(best))}. Sekarang: ${euro(cost(now))}.`)}
      </p>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img"
        aria-label={t("Cost by threshold", "Biaya menurut ambang")}>
        <defs>
          <linearGradient id="costFill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0" stopColor="#4a3df5" stopOpacity=".2" /><stop offset="1" stopColor="#4a3df5" stopOpacity="0" />
          </linearGradient>
        </defs>
        <polygon points={`${line} ${toAxis(points.at(-1)!.t) * W},${H} ${toAxis(points[0].t) * W},${H}`} />
        <polyline points={line} />
        <line className="cut" x1={toAxis(threshold) * W} x2={toAxis(threshold) * W} y1={0} y2={H} />
        <line className="chosen" x1={toAxis(report.threshold) * W} x2={toAxis(report.threshold) * W} y1={0} y2={H} />
      </svg>
      <p className="axis"><span>{t("Alert on almost everything", "Hampir semua diperingatkan")}</span><span>{t("Alert only when very sure", "Hanya saat sangat yakin")}</span></p>
      <p className="note">
        {t("Solid line: your threshold. Dashed line: the one picked on the validation period. They differ from the cheapest point here because fraud shifts over time.",
          "Garis penuh: ambang pilihanmu. Garis putus: ambang dari periode validasi. Keduanya berbeda dari titik termurah karena pola penipuan bergeser seiring waktu.")}
      </p>
    </section>
  );
}
