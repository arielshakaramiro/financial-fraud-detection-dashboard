"use client";
import { useEffect, useState } from "react";
import { rupiah } from "@/lib/api";
import { FIELD } from "@/lib/labels";
import { useSession } from "@/lib/session";
import { useDesk } from "@/lib/store";

type Result = Record<string, unknown>;
type Step = { tool: string; args: Result; result: Result };
type Briefing = {
  summary: string; advice: string; source: string; recommendation: string; policy: string;
  findings: { level: string; text: string }[]; evidence: string[]; steps: Step[]; latency_ms: number;
  attempts: { provider: string; outcome: string; latency_ms: number }[];
};
type Pair = [string, string];

const PROVIDERS = [["auto", "Auto"], ["gemini", "Gemini"], ["groq", "Groq"]];
const TOOL: Record<string, Pair> = {
  customer_history: ["Customer history", "Riwayat nasabah"],
  merchant_activity: ["Merchant activity", "Aktivitas merchant"],
  similar_cases: ["Similar decided cases", "Kasus serupa yang sudah diputus"],
  matched_rules: ["Matched rules", "Aturan yang cocok"],
  what_if: ["What if", "Bagaimana jika"],
};
export const OUTCOME: Record<string, Pair> = {
  ok: ["answered", "menjawab"], rejected: ["failed the checks", "tidak lolos pemeriksaan"],
  timeout: ["timed out", "kehabisan waktu"], no_answer: ["gave no answer", "tidak memberi jawaban"],
  bad_response: ["unreadable reply", "balasan tidak terbaca"],
};
export const ADVISED: Record<string, Pair> = {
  approve: ["Release", "Loloskan"], verify: ["Check with the customer", "Cek ke nasabah"], block: ["Block", "Blokir"],
};

export default function Investigator({ id }: { id: number }) {
  const { call, config } = useSession();
  const { t, lang } = useDesk();
  const [brief, setBrief] = useState<Briefing | null>(null);
  const [provider, setProvider] = useState("auto");
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState("");
  const pick = (pair?: Pair) => (pair ? pair[lang === "en" ? 0 : 1] : "");
  useEffect(() => setBrief(null), [lang, id]);

  const investigate = async () => {
    setBusy(true);
    setFailed("");
    try { setBrief(await call<Briefing>(`cases/${id}/investigate?lang=${lang}&provider=${provider}`)); }
    catch (e) { setFailed((e as Error).message); }
    finally { setBusy(false); }
  };

  /** One line that says what a lookup found. */
  const found = ({ tool, result: r }: Step) => {
    if (r.error) return t("Nothing to look up.", "Tidak ada yang bisa dicari.");
    if (tool === "customer_history") return r.earlier_payments
      ? t(`${r.earlier_payments} earlier payments, median ${rupiah(Number(r.median_amount_idr))}, ${r.blocked} blocked, ${r.seen_this_device ? "device seen before" : "device not seen before"}.`,
        `${r.earlier_payments} transaksi sebelumnya, median ${rupiah(Number(r.median_amount_idr))}, ${r.blocked} diblokir, ${r.seen_this_device ? "perangkat pernah dipakai" : "perangkat belum pernah dipakai"}.`)
      : t("No earlier payments.", "Belum ada transaksi sebelumnya.");
    if (tool === "merchant_activity") return t(`${r.other_payments} other payments, ${r.flagged} flagged, ${r.blocked_by_analyst} blocked by an analyst.`,
      `${r.other_payments} transaksi lain, ${r.flagged} ditandai, ${r.blocked_by_analyst} diblokir analis.`);
    if (tool === "similar_cases") {
      const near = r.cases as { decision: string }[];
      const blocked = near.filter((c) => c.decision === "blocked").length;
      return near.length
        ? t(`Of the ${near.length} closest decided cases, ${blocked} were blocked.`, `Dari ${near.length} kasus terdekat yang sudah diputus, ${blocked} diblokir.`)
        : t("No decided cases yet.", "Belum ada kasus yang diputus.");
    }
    if (tool === "matched_rules") return (r.matched as { name: string }[]).map((m) => m.name).join(", ") || t("No rule matched.", "Tidak ada aturan yang cocok.");
    const name = pick(FIELD[String(r.feature)]) || String(r.feature);
    return t(`If "${name}" were ordinary, risk would be ${r.risk_percent_if_ordinary}% instead of ${r.risk_percent_now}%.`,
      `Jika "${name}" normal, risikonya ${r.risk_percent_if_ordinary}%, bukan ${r.risk_percent_now}%.`);
  };

  return (
    <section className="investigator">
      <div className="controls">
        <button className="primary" disabled={busy} onClick={investigate}>
          {busy ? t("Investigating…", "Menyelidiki…") : t("Investigate", "Selidiki")}
        </button>
        {config?.llm && (
          <label>{t("Model", "Model")}
            <select value={provider} onChange={(e) => setProvider(e.target.value)}>
              {PROVIDERS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
        )}
      </div>
      {failed && <p role="alert" className="alert">{failed}</p>}
      {brief && (
        <blockquote aria-live="polite">
          <p className={`verdict ${brief.recommendation}`}>{pick(ADVISED[brief.recommendation])}</p>
          <strong>{brief.summary}</strong>
          {brief.evidence.length > 0 && <ul>{brief.evidence.map((e, i) => <li key={i}>{e}</li>)}</ul>}
          {brief.steps.length > 0 && (
            <>
              <h4>{t("What the agent looked up", "Yang dicari oleh agen")}</h4>
              <ol className="trace">
                {brief.steps.map((s, i) => <li key={i}><b>{pick(TOOL[s.tool]) || s.tool}</b><span>{found(s)}</span></li>)}
              </ol>
            </>
          )}
          <h4>{t("Fixed checks", "Pemeriksaan tetap")}</h4>
          <ul className="findings">{brief.findings.map((f, i) => <li key={i} className={f.level}>{f.text}</li>)}</ul>
          <p>{brief.advice}</p>
          {brief.recommendation !== brief.policy && (
            <p>{t("The team's policy would say", "Menurut kebijakan tim")}: {pick(ADVISED[brief.policy])}.</p>
          )}
          <small>
            {brief.source === "template" ? t("Built from the data by fixed rules", "Disusun dari data dengan aturan tetap") : brief.source}
            {brief.attempts.map((a, i) => ` · ${a.provider} ${pick(OUTCOME[a.outcome]) || a.outcome} (${(a.latency_ms / 1000).toFixed(1)} s)`)}
          </small>
          <small>{t("The agent only reads. You decide.", "Agen hanya membaca. Keputusan tetap di tangan kamu.")}</small>
        </blockquote>
      )}
    </section>
  );
}
