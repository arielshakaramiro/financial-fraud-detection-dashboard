"use client";
import { useState } from "react";
import { api, euro, percent, type Features, type Txn } from "@/lib/api";
import ModelTabs from "@/components/ModelTabs";
import { COLUMNS, MAX_ROWS, parse } from "@/lib/csv";
import Title from "@/components/Title";
import { useDesk } from "@/lib/store";

export default function ScorePage() {
  const { threshold, t } = useDesk();
  const [rows, setRows] = useState<{ line: number; amount: number; score: number }[]>([]);
  const [status, setStatus] = useState("");
  const [failed, setFailed] = useState("");

  const run = async (load: () => Promise<Features[]>) => {
    setFailed("");
    setRows([]);
    try {
      const features = await load();
      const scores: number[] = [];
      for (let i = 0; i < features.length; i += 500) {
        setStatus(t(`Scoring ${i} of ${features.length}…`, `Menilai ${i} dari ${features.length}…`));
        const body = { rows: features.slice(i, i + 500).map((f) => ({ features: f })) };
        scores.push(...(await api<{ scores: number[] }>("score", body)).scores);
      }
      setRows(scores.map((score, i) => ({ line: i + 1, amount: features[i].amount, score })));
    } catch (e) {
      setFailed((e as Error).message);
    } finally {
      setStatus("");
    }
  };

  const example = async () => (await api<Txn[]>("stream")).slice(0, 200).map((r) => r.features);

  const download = () => {
    const csv = ["row,amount,score,flagged", ...rows.map((r) => `${r.line},${r.amount},${r.score.toFixed(6)},${Number(r.score >= threshold)}`)].join("\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    link.download = "scored_transactions.csv";
    link.click();
    URL.revokeObjectURL(link.href);
  };

  const flagged = rows.filter((r) => r.score >= threshold).sort((a, b) => b.score - a.score);

  return (
    <>
      <ModelTabs />
      <Title text={t("Score your own file", "Nilai berkasmu sendiri")} />
      <p className="lede">
        {t(`A CSV with V1 to V28, Amount and Time, up to ${MAX_ROWS} rows. Nothing is stored.`,
          `CSV berisi V1 sampai V28, Amount, dan Time, maksimal ${MAX_ROWS} baris. Tidak ada yang disimpan.`)}
      </p>
      <div className="controls">
        <label className="file">
          {t("Choose CSV", "Pilih CSV")}
          <input type="file" accept=".csv,text/csv"
            onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ""; if (file) run(async () => parse(await file.text())); }} />
        </label>
        <button onClick={() => run(example)}>{t("Try 200 demo rows", "Coba 200 baris demo")}</button>
      </div>
      <details>
        <summary>{t("Expected columns", "Kolom yang dibutuhkan")}</summary>
        <p className="note">{COLUMNS.join(", ")}. {t("Time can replace hour.", "Time bisa menggantikan hour.")}</p>
      </details>
      {status && <p role="status">{status}</p>}
      {failed && <p role="alert" className="alert">{failed}</p>}
      {rows.length > 0 && (
        <section>
          <h2>{t(`${flagged.length} of ${rows.length} rows are above ${percent(threshold)}`, `${flagged.length} dari ${rows.length} baris di atas ${percent(threshold)}`)}</h2>
          <button onClick={download}>{t("Download all scores", "Unduh semua skor")}</button>
          <div className="scroll">
            <table>
              <thead><tr><th>{t("Row", "Baris")}</th><th className="num">{t("Amount", "Nilai")}</th><th className="num">{t("Risk", "Risiko")}</th></tr></thead>
              <tbody>
                {flagged.slice(0, 100).map((r) => (
                  <tr key={r.line}><td>{r.line}</td><td className="num">{euro(r.amount)}</td><td className="num">{percent(r.score)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
