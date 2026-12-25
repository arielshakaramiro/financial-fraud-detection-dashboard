"use client";
import { useState } from "react";
import AiPanel from "@/components/AiPanel";
import Simulate from "@/components/Simulate";
import Stat from "@/components/Stat";
import Title from "@/components/Title";
import { percent } from "@/lib/api";
import { FIELD } from "@/lib/labels";
import { useLoad, useSession, type Workspace } from "@/lib/session";
import { useDesk } from "@/lib/store";

type Monitor = {
  total: number; flagged: number; decided: number; precision: number | null; simulated_fraud: number; simulated_caught: number;
  latency_p50: number; latency_p95: number; drift: { feature: string; psi: number }[]; drift_sample: number; drift_minimum: number;
  score_psi: number | null; trend: { flag_rate: number; new_device: number }[];
  calibration: { a: number; b: number } | null; labels: number; label_fraud: number;
};
type Learned = { applied: boolean; reason: string; labels: number; before?: number; after?: number };

export default function MonitoringPage() {
  const { t, lang } = useDesk();
  const { call, changed, setWorkspace } = useSession();
  const { data: m, failed } = useLoad<Monitor>("monitoring");
  const [message, setMessage] = useState("");
  const pick = (pair: [string, string]) => pair[lang === "en" ? 0 : 1];
  const run = async (work: () => Promise<void>) => {
    setMessage("");
    try { await work(); changed(); setWorkspace(await call<Workspace>("workspace")); } catch (e) { setMessage((e as Error).message); }
  };
  const level = (psi: number) => (psi > 0.2 ? "high" : psi > 0.1 ? "medium" : "low");
  const top = Math.max(0.05, ...(m?.trend.map((p) => p.flag_rate) ?? []));

  const learn = () => run(async () => {
    const r = await call<Learned>("learn", "POST");
    const why: Record<string, [string, string]> = {
      not_enough: ["Not enough decisions yet: 30 needed, with at least 8 of each kind.", "Keputusan belum cukup: perlu 30, minimal 8 untuk tiap jenis."],
      no_improvement: ["The new fit did not beat the current scores on held-back decisions, so nothing changed.", "Penyesuaian baru tidak lebih baik pada keputusan yang disisihkan, jadi tidak diubah."],
      unstable: ["Rejected: the fit would have changed how many payments are flagged far too much.", "Ditolak: penyesuaian ini akan mengubah jumlah transaksi yang ditandai terlalu jauh."],
      improved: [`Applied. Log loss ${r.before} to ${r.after} on held-back decisions.`, `Diterapkan. Log loss ${r.before} menjadi ${r.after} pada keputusan yang disisihkan.`],
    };
    setMessage(pick(why[r.reason]));
  });
  const download = () => run(async () => {
    const rows = await fetch("/api/labels.csv", { headers: {
      "x-workspace": localStorage.getItem("fd.workspace") ?? "",
      ...(localStorage.getItem("fd.login") && { authorization: `Bearer ${JSON.parse(localStorage.getItem("fd.login")!).access}` }),
    } });
    if (!rows.ok) throw new Error(`Request failed (${rows.status})`);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(await rows.blob());
    link.download = "labels.csv";
    link.click();
    URL.revokeObjectURL(link.href);
  });

  return (
    <>
      <Title text={t("Monitoring", "Pemantauan")} />
      <p className="lede">{t("Is the traffic still like what the model learned, and do analysts agree with it?",
        "Apakah transaksi masih seperti yang dipelajari model, dan apakah analis setuju dengannya?")}</p>
      <Simulate drift />
      {failed && <p role="alert" className="alert">{failed}</p>}
      {m && (
        <>
          <div className="stats">
            <Stat label={t("Flagged", "Ditandai")} value={m.flagged} suffix={` / ${m.total}`} />
            <Stat tone="clear" label={t("Analyst-confirmed precision (%)", "Precision menurut analis (%)")} value={Math.round((m.precision ?? 0) * 100)} hint={t(`${m.decided} decided`, `${m.decided} diputuskan`)} />
            <Stat label={t("Simulated fraud flagged", "Penipuan simulasi tertandai")} value={m.simulated_caught} suffix={` / ${m.simulated_fraud}`} />
            <Stat label={t("Scoring p50 / p95 (µs)", "Skor p50 / p95 (µs)")} value={Math.round(m.latency_p50 * 1000)} suffix={` / ${Math.round(m.latency_p95 * 1000)}`} />
          </div>

          <section className="card">
            <h2>{t("Data drift", "Pergeseran data")}</h2>
            {m.drift.length ? (
              <>
                <p className={`state-line ${m.drift[0].psi > 0.2 ? "blocked" : "approved"}`}>
                  {m.drift[0].psi > 0.2 ? t("Traffic has moved away from the training data.", "Transaksi sudah bergeser dari data latih.") : t("Traffic looks like the training data.", "Transaksi masih mirip data latih.")}
                </p>
                <ul className="bars wide">
                  {m.drift.slice(0, 7).map((d) => (
                    <li key={d.feature}>
                      <span>{pick(FIELD[d.feature])}</span>
                      <span className="track"><i className={`meter ${level(d.psi)}`} style={{ width: `${Math.min(d.psi / 0.5, 1) * 100}%` }} /></span>
                      <span className="num">{d.psi.toFixed(2)}</span>
                    </li>
                  ))}
                </ul>
                <p className="note">{t(`PSI over the last ${m.drift_sample} payments. Under 0.1 is stable, above 0.2 needs attention. Score PSI ${m.score_psi}.`,
                  `PSI dari ${m.drift_sample} transaksi terakhir. Di bawah 0,1 stabil, di atas 0,2 perlu dicek. PSI skor ${m.score_psi}.`)}</p>
              </>
            ) : (
              <p>{t(`Needs ${m.drift_minimum} payments; there are ${m.drift_sample}.`, `Perlu ${m.drift_minimum} transaksi; sekarang ada ${m.drift_sample}.`)}</p>
            )}
            {m.trend.length > 1 && (
              <>
                <h3>{t("Share flagged over time", "Porsi ditandai dari waktu ke waktu")}</h3>
                <div className="spark" role="img" aria-label={t("Share of payments flagged, oldest to newest", "Porsi transaksi ditandai, lama ke baru")}>
                  {m.trend.map((p, i) => <i key={i} style={{ height: `${(p.flag_rate / top) * 100}%` }} title={percent(p.flag_rate)} />)}
                </div>
              </>
            )}
          </section>

          <section className="card">
            <h2>{t("Learn from decisions", "Belajar dari keputusan")}</h2>
            <p>{t(`${m.labels} decisions so far, ${m.label_fraud} of them blocked. Calibration adjusts how scores map to risk; a new fraud pattern needs a rule now and a retrain later.`,
              `${m.labels} keputusan sejauh ini, ${m.label_fraud} diblokir. Kalibrasi menyesuaikan arti skor; pola penipuan baru perlu aturan dulu, lalu latih ulang.`)}</p>
            <div className="controls">
              <button className="primary" onClick={learn}>{t("Recalibrate", "Kalibrasi ulang")}</button>
              <button onClick={() => run(async () => { const r = await call<{ count: number }>("learn/demo-labels", "POST"); setMessage(t(`${r.count} cases decided from the simulated outcome.`, `${r.count} kasus diputuskan dari hasil simulasi.`)); })}>{t("Fill demo decisions", "Isi keputusan demo")}</button>
              <button onClick={download}>{t("Export for retraining", "Ekspor untuk latih ulang")}</button>
              {m.calibration && <button onClick={() => run(async () => { await call("learn", "DELETE"); })}>{t("Undo calibration", "Batalkan kalibrasi")}</button>}
            </div>
            <p role="status">{message}</p>
            <p className="note">{t("Only flagged payments get reviewed. For the fit, a sample of unreviewed ones is assumed honest; the comparison uses held-back decisions only.", "Hanya transaksi yang ditandai yang ditinjau. Saat penyesuaian, sebagian yang tidak ditinjau dianggap normal; pembandingnya hanya keputusan yang disisihkan.")}</p>
          </section>
        </>
      )}
      <AiPanel />
    </>
  );
}
