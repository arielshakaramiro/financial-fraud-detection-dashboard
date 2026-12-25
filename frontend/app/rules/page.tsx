"use client";
import { useEffect, useState } from "react";
import Title from "@/components/Title";
import { percent, rupiah } from "@/lib/api";
import { CATEGORY, FIELD, YES_NO } from "@/lib/labels";
import { useLoad, useSession, type Workspace } from "@/lib/session";
import { useDesk } from "@/lib/store";

type Condition = { field: string; op: string; value: number | string };
type Rule = { id?: number; name: string; conditions: Condition[]; action: "review" | "block"; enabled: boolean };
type Backtest = { rows: number; matched: number; matched_fraud: number; precision: number; new_alerts: number; new_fraud: number; new_amount: number; cost_change: number };

const EMPTY: Rule = { name: "", action: "review", enabled: true, conditions: [{ field: "amount", op: ">", value: 5_000_000 }] };

export default function RulesPage() {
  const { t, lang } = useDesk();
  const { call, config, workspace, setWorkspace, changed } = useSession();
  const { data: rules, setData: setRules, failed } = useLoad<Rule[]>("rules");
  const [draft, setDraft] = useState<Rule>(EMPTY);
  const [result, setResult] = useState<Backtest | null>(null);
  const [error, setError] = useState("");
  const [review, setReview] = useState("");
  const [block, setBlock] = useState("");
  const pick = (pair: [string, string]) => pair[lang === "en" ? 0 : 1];

  useEffect(() => {
    if (!workspace) return;
    setReview(String(+(workspace.review_at * 100).toFixed(2)));
    setBlock(String(+(workspace.block_at * 100).toFixed(2)));
  }, [workspace]);

  const run = async (work: () => Promise<void>) => {
    setError("");
    try { await work(); } catch (e) { setError((e as Error).message); }
  };
  const edit = (next: Rule) => { setDraft(next); setResult(null); };
  const condition = (i: number, patch: Partial<Condition>) =>
    edit({ ...draft, conditions: draft.conditions.map((c, k) => (k === i ? { ...c, ...patch } : c)) });
  const setField = (i: number, field: string) =>
    condition(i, field === "category" ? { field, op: "==", value: "crypto" }
      : YES_NO.includes(field) ? { field, op: "==", value: 1 } : { field, op: ">", value: 0 });
  const describe = (r: Rule) => r.conditions.map((c) => `${pick(FIELD[c.field])} ${c.op} ${c.field === "category" ? pick(CATEGORY[String(c.value)]) : Number(c.value).toLocaleString("id-ID")}`).join(t(" and ", " dan "));
  const save = (rule: Rule) => run(async () => { setRules(await call<Rule[]>("rules", "POST", rule)); changed(); edit(EMPTY); });

  return (
    <>
      <Title text={t("Rules", "Aturan")} />
      <p className="lede">{t("Rules run beside the model and can only make a decision stricter. Test one on held-out history before saving.",
        "Aturan berjalan di samping model dan hanya bisa memperketat keputusan. Uji pada data lama sebelum disimpan.")}</p>
      {(failed || error) && <p role="alert" className="alert">{error || failed}</p>}

      <section className="card">
        <h2>{draft.id ? t("Edit rule", "Ubah aturan") : t("New rule", "Aturan baru")}</h2>
        <form className="form" onSubmit={(e) => { e.preventDefault(); save(draft); }}>
          <label className="field">{t("Name", "Nama")}<input required maxLength={80} value={draft.name} placeholder={t("Large crypto at night", "Kripto besar malam hari")} onChange={(e) => edit({ ...draft, name: e.target.value })} /></label>
          {draft.conditions.map((c, i) => (
            <div className="row" key={i}>
              <select aria-label={t("Field", "Kolom")} value={c.field} onChange={(e) => setField(i, e.target.value)}>
                {config?.features.map((f) => <option key={f} value={f}>{pick(FIELD[f])}</option>)}
              </select>
              <select aria-label={t("Comparison", "Perbandingan")} value={c.op} onChange={(e) => condition(i, { op: e.target.value })}>
                {(c.field === "category" ? ["==", "!="] : [">", ">=", "<", "<=", "==", "!="]).map((op) => <option key={op}>{op}</option>)}
              </select>
              {c.field === "category" ? (
                <select aria-label={t("Value", "Nilai")} value={c.value} onChange={(e) => condition(i, { value: e.target.value })}>
                  {config?.categories.map((k) => <option key={k} value={k}>{pick(CATEGORY[k])}</option>)}
                </select>
              ) : (
                <input aria-label={t("Value", "Nilai")} type="number" step="any" required value={c.value} onChange={(e) => condition(i, { value: e.target.value === "" ? "" : Number(e.target.value) })} />
              )}
              {draft.conditions.length > 1 && <button type="button" onClick={() => edit({ ...draft, conditions: draft.conditions.filter((_, k) => k !== i) })}>{t("Remove", "Hapus")}</button>}
            </div>
          ))}
          <div className="controls">
            {draft.conditions.length < 6 && <button type="button" onClick={() => edit({ ...draft, conditions: [...draft.conditions, { field: "hour", op: "<", value: 5 }] })}>{t("Add condition", "Tambah syarat")}</button>}
            <label>{t("Then", "Maka")}
              <select value={draft.action} onChange={(e) => edit({ ...draft, action: e.target.value as Rule["action"] })}>
                <option value="review">{t("send to review", "kirim ke peninjau")}</option>
                <option value="block">{t("block", "blokir")}</option>
              </select>
            </label>
          </div>
          <div className="controls">
            <button type="button" onClick={() => run(async () => setResult(await call<Backtest>("rules/backtest", "POST", { ...draft, name: draft.name || "test" })))}>{t("Test on history", "Uji pada data lama")}</button>
            <button className="primary">{t("Save rule", "Simpan aturan")}</button>
            {draft.id && <button type="button" onClick={() => edit(EMPTY)}>{t("Cancel", "Batal")}</button>}
          </div>
        </form>
        {result && (
          <blockquote role="status">
            <p>{t(`On ${result.rows} past payments the rule matches ${result.matched}, of which ${result.matched_fraud} fraud (precision ${percent(result.precision)}).`,
              `Pada ${result.rows} transaksi lama, aturan cocok dengan ${result.matched}, ${result.matched_fraud} di antaranya penipuan (precision ${percent(result.precision)}).`)}</p>
            <p>{t(`Beyond the model it adds ${result.new_alerts} reviews and catches ${result.new_fraud} more frauds worth ${rupiah(result.new_amount)}.`,
              `Di luar model, ia menambah ${result.new_alerts} tinjauan dan menangkap ${result.new_fraud} penipuan lagi senilai ${rupiah(result.new_amount)}.`)}</p>
            <strong>{result.cost_change <= 0 ? t(`Saves about ${rupiah(-result.cost_change)}`, `Menghemat sekitar ${rupiah(-result.cost_change)}`) : t(`Costs about ${rupiah(result.cost_change)} more`, `Menambah biaya sekitar ${rupiah(result.cost_change)}`)}</strong>
          </blockquote>
        )}
      </section>

      <h2>{t("Active rules", "Aturan tersimpan")}</h2>
      {rules && !rules.length && <p className="note">{t("No rules yet.", "Belum ada aturan.")}</p>}
      {rules?.map((r) => (
        <div className="card item" key={r.id}>
          <div><b>{r.name}</b><p className="note">{describe(r)}. {r.action === "block" ? t("Blocks.", "Memblokir.") : t("Sends to review.", "Kirim ke peninjau.")} {r.enabled ? "" : t("Paused.", "Dijeda.")}</p></div>
          <div className="controls">
            <button onClick={() => edit(r)}>{t("Edit", "Ubah")}</button>
            <button onClick={() => save({ ...r, enabled: !r.enabled })}>{r.enabled ? t("Pause", "Jeda") : t("Resume", "Aktifkan")}</button>
            <button onClick={() => run(async () => { setRules(await call<Rule[]>(`rules/${r.id}`, "DELETE")); changed(); })}>{t("Delete", "Hapus")}</button>
          </div>
        </div>
      ))}

      <section className="card">
        <h2>{t("Model thresholds", "Ambang model")}</h2>
        <form className="controls" onSubmit={(e) => { e.preventDefault(); run(async () => {
          setWorkspace(await call<Workspace>("workspace", "PATCH", { threshold: Number(review) / 100, block_threshold: Number(block) / 100 }));
        }); }}>
          <label>{t("Review from (%)", "Tinjau mulai (%)")}<input type="number" min={0.01} max={99} step="any" value={review} onChange={(e) => setReview(e.target.value)} /></label>
          <label>{t("Block from (%)", "Blokir mulai (%)")}<input type="number" min={0.01} max={100} step="any" value={block} onChange={(e) => setBlock(e.target.value)} /></label>
          <button className="primary">{t("Save thresholds", "Simpan ambang")}</button>
        </form>
        <p className="note">{t("Applies to payments that arrive from now on.", "Berlaku untuk transaksi yang masuk mulai sekarang.")}</p>
      </section>
    </>
  );
}
