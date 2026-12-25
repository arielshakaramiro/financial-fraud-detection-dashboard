"use client";
import { useEffect, useRef, useState } from "react";
import { percent, rupiah, type Features } from "@/lib/api";
import { CATEGORY, FIELD, STATUS, YES_NO } from "@/lib/labels";
import { useSession } from "@/lib/session";
import { useDesk } from "@/lib/store";

export type Case = {
  id: number; ref: string; at: string; customer: string; merchant: string; category: string; city: string;
  home_city: string; device: string; amount: number; online: boolean; usual_amount: number | null;
  features: Features; score: number; status: string; action: string; truth: number | null;
  decided_at: string | null; rule_hits: { id: number; name: string }[];
};
type Event = { id: number; actor: string; kind: string; created_at: string; detail: { note?: string; decision?: string } };
type Detail = { transaction: Case; history: Case[]; events: Event[]; contributions: Features };
type Briefing = { summary: string; advice: string; recommendation: string; source: string; findings: { level: string; text: string }[] };

export default function CaseDetail({ id }: { id: number }) {
  const { call, changed } = useSession();
  const { t, lang } = useDesk();
  const [detail, setDetail] = useState<Detail | null>(null);
  const [brief, setBrief] = useState<Briefing | null>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState("");
  const [failed, setFailed] = useState("");
  const ref = useRef<HTMLElement>(null);
  const pick = (pair?: [string, string]) => (pair ? pair[lang === "en" ? 0 : 1] : "");

  useEffect(() => {
    ref.current?.scrollIntoView({ block: "nearest" });
    call<Detail>(`cases/${id}`).then(setDetail).catch((e: Error) => setFailed(e.message));
  }, [id]);
  useEffect(() => setBrief(null), [lang]);

  const run = async (name: string, work: () => Promise<void>) => {
    setBusy(name);
    setFailed("");
    try { await work(); } catch (e) { setFailed((e as Error).message); } finally { setBusy(""); }
  };
  const decide = (decision: string) => run(decision, async () => {
    setDetail(await call<Detail>(`cases/${id}/decision`, "POST", { decision, note }));
    setNote("");
    changed();
  });

  if (!detail) return <article className="case" ref={ref}>{failed || t("Loading…", "Memuat…")}</article>;
  const { transaction: x, contributions } = detail;
  const top = Object.entries(contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 7);
  const widest = Math.max(1e-9, ...top.map(([, v]) => Math.abs(v)));
  const value = (name: string) => {
    const v = x.features[name];
    if (name === "category") return pick(CATEGORY[x.category]);
    if (name === "amount") return rupiah(v);
    if (YES_NO.includes(name)) return v ? t("yes", "ya") : t("no", "tidak");
    return v.toLocaleString(lang === "id" ? "id-ID" : "en-GB", { maximumFractionDigits: 1 });
  };
  const when = (iso: string) => new Date(iso).toLocaleString(lang === "id" ? "id-ID" : "en-GB", { dateStyle: "medium", timeStyle: "short" });
  const past = detail.history.filter((h) => h.id !== x.id);

  return (
    <article className="case" ref={ref}>
      <h2>{x.ref}</h2>
      <p className="amount">{rupiah(x.amount)} <span className="num risk">{percent(x.score)}</span></p>
      <p>{x.merchant}, {x.city}. {pick(CATEGORY[x.category])}, {x.online ? "online" : t("in store", "di toko")}. {when(x.at)}.</p>
      <p className="note">{x.customer}, {t("lives in", "tinggal di")} {x.home_city}. {t("Device", "Perangkat")} {x.device}.</p>
      {x.rule_hits.map((hit) => <p key={hit.id} className="chip">{t("Rule", "Aturan")}: {hit.name}</p>)}

      <p className={`state-line ${x.status}`} role="status">
        {pick(STATUS[x.status])}
        {x.truth !== null && ` · ${x.truth ? t("simulated outcome: fraud", "hasil simulasi: penipuan") : t("simulated outcome: normal", "hasil simulasi: normal")}`}
      </p>
      <label className="field">
        {t("Note for the record", "Catatan untuk riwayat")}
        <textarea value={note} maxLength={500} rows={2} onChange={(e) => setNote(e.target.value)} />
      </label>
      <div className="controls">
        <button className="danger" disabled={!!busy} onClick={() => decide("blocked")}>{t("Block", "Blokir")}</button>
        <button disabled={!!busy} onClick={() => decide("approved")}>{t("Release", "Loloskan")}</button>
        {x.decided_at && <button disabled={!!busy} onClick={() => decide("open")}>{t("Reopen", "Buka lagi")}</button>}
        {note.trim() && (
          <button disabled={!!busy} onClick={() => run("note", async () => {
            setDetail(await call<Detail>(`cases/${id}/notes`, "POST", { note }));
            setNote("");
          })}>{t("Save note only", "Simpan catatan saja")}</button>
        )}
      </div>

      <button className="primary" disabled={!!busy} onClick={() => run("brief", async () => setBrief(await call<Briefing>(`cases/${id}/investigate?lang=${lang}`)))}>
        {busy === "brief" ? t("Investigating…", "Menyelidiki…") : t("Investigate", "Selidiki")}
      </button>
      {brief && (
        <blockquote>
          <strong>{brief.summary}</strong>
          <ul className="findings">{brief.findings.map((f, i) => <li key={i} className={f.level}>{f.text}</li>)}</ul>
          <p>{brief.advice}</p>
          <small>{brief.source === "template" ? t("Built from the data by fixed rules", "Disusun dari data dengan aturan tetap") : brief.source}</small>
        </blockquote>
      )}
      {failed && <p role="alert" className="alert">{failed}</p>}

      <h3>{t("Why it scored this way", "Kenapa skornya begini")}</h3>
      <ul className="bars wide">
        {top.map(([name, v]) => (
          <li key={name}>
            <span>{pick(FIELD[name])}<small>{value(name)}</small></span>
            <span className="track"><i className={v > 0 ? "up" : "down"} style={{ width: `${(Math.abs(v) / widest) * 50}%` }} /></span>
            <span className="num">{v > 0 ? "+" : ""}{v.toFixed(2)}</span>
          </li>
        ))}
      </ul>
      <p className="note">{t("TreeSHAP in log-odds. Right raises the model's risk, left lowers it.", "TreeSHAP dalam log-odds. Kanan menaikkan risiko model, kiri menurunkan.")}</p>

      {past.length > 0 && (
        <>
          <h3>{t("Same customer here", "Nasabah yang sama di sini")}</h3>
          <ul className="plain">{past.slice(0, 6).map((h) => <li key={h.id}><span>{h.merchant}</span><span className="num">{rupiah(h.amount)}</span><span className="state">{pick(STATUS[h.status])}</span></li>)}</ul>
        </>
      )}
      {detail.events.length > 0 && (
        <>
          <h3>{t("Audit trail", "Riwayat audit")}</h3>
          <ol className="timeline">
            {detail.events.map((e) => (
              <li key={e.id}>
                <b>{e.actor}</b> {e.kind === "flagged" ? t("flagged it", "menandainya") : e.kind === "note" ? t("noted", "mencatat") : pick(STATUS[e.detail.decision ?? "open"])}
                {e.detail.note ? `: ${e.detail.note}` : ""} <small>{when(e.created_at)}</small>
              </li>
            ))}
          </ol>
        </>
      )}
    </article>
  );
}
