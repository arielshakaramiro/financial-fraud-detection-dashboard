"use client";
import { OUTCOME } from "@/components/Investigator";
import { useLoad } from "@/lib/session";
import { useDesk } from "@/lib/store";

type Provider = {
  provider: string; model: string; attempts: number; ok: number; failures: Record<string, number>;
  retried: number; latency_p50: number | null; tokens_in: number; tokens_out: number;
};
type Usage = { runs: number; fallback: number; template: number; providers: Provider[]; available: string[] };

export default function AiPanel() {
  const { t, lang } = useDesk();
  const { data } = useLoad<Usage>("llm");
  if (!data) return null;
  const why = (code: string) => OUTCOME[code]?.[lang === "en" ? 0 : 1] ?? code.replace("http_", "HTTP ");
  const count = (n: number) => n.toLocaleString(lang === "id" ? "id-ID" : "en-GB");

  return (
    <section className="card">
      <h2>{t("AI investigator", "Investigator AI")}</h2>
      <p>{data.available.length
        ? t(`Models ready: ${data.available.join(", ")}.`, `Model siap: ${data.available.join(", ")}.`)
        : t("No model key is set, so fixed rules answer.", "Belum ada kunci model, jadi aturan tetap yang menjawab.")}</p>
      {data.runs === 0 ? (
        <p>{t("No investigations yet. Open a case and press Investigate.", "Belum ada penyelidikan. Buka satu kasus lalu tekan Selidiki.")}</p>
      ) : (
        <>
          <p>{t(`Investigations: ${data.runs}. Answered by the backup model: ${data.fallback}. By fixed rules: ${data.template}.`,
            `Penyelidikan: ${data.runs}. Dijawab model cadangan: ${data.fallback}. Oleh aturan tetap: ${data.template}.`)}</p>
          <div className="scroll">
            <table>
              <thead><tr>
                <th>{t("Model", "Model")}</th><th>{t("Answered", "Menjawab")}</th><th>{t("Median time", "Waktu median")}</th>
                <th>{t("Tokens in / out", "Token masuk / keluar")}</th><th>{t("Failures", "Kegagalan")}</th>
              </tr></thead>
              <tbody>
                {data.providers.map((p) => (
                  <tr key={p.provider}>
                    <td>{p.model}</td>
                    <td className="num">{p.ok} / {p.attempts}</td>
                    <td className="num">{p.latency_p50 === null ? "-" : `${(p.latency_p50 / 1000).toFixed(1)} s`}</td>
                    <td className="num">{count(p.tokens_in)} / {count(p.tokens_out)}</td>
                    <td>{Object.entries(p.failures).map(([code, n]) => `${n}× ${why(code)}`).join(", ") || "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
