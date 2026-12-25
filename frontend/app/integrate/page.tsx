"use client";
import { useEffect, useState } from "react";
import Title from "@/components/Title";
import { percent } from "@/lib/api";
import { CATEGORY } from "@/lib/labels";
import { useLoad, useSession, type Workspace } from "@/lib/session";
import { useDesk } from "@/lib/store";

type Key = { id: number; prefix: string; revoked: boolean };
type Audit = { id: number; actor: string; kind: string; ref: string | null; created_at: string };
type Scored = { ref: string; score: number; action: string; rule_hits: { id: number; name: string }[] };

const SAMPLE = { customer_id: "CUST-DEMO", amount: 12_500_000, merchant: "Koin Exchange 008", category: "crypto", city: "Bangkok", device_id: "new-phone", online: true, home_city: "Jakarta" };

export default function IntegratePage() {
  const { t, lang } = useDesk();
  const { call, config, workspace, setWorkspace, changed } = useSession();
  const keys = useLoad<Key[]>("keys");
  const audit = useLoad<Audit[]>("audit");
  const [created, setCreated] = useState("");
  const [hook, setHook] = useState("");
  const [payment, setPayment] = useState(SAMPLE);
  const [scored, setScored] = useState<Scored | null>(null);
  const [error, setError] = useState("");
  const [origin, setOrigin] = useState("");

  useEffect(() => setOrigin(location.origin), []);
  useEffect(() => setHook(workspace?.webhook_url ?? ""), [workspace]);
  const run = async (work: () => Promise<void>) => {
    setError("");
    try { await work(); changed(); } catch (e) { setError((e as Error).message); }
  };
  const example = `curl -X POST ${origin}/api/v1/transactions \\
  -H "x-api-key: ${created || "YOUR_KEY"}" \\
  -H "content-type: application/json" \\
  -d '${JSON.stringify(SAMPLE)}'`;
  const text = (name: "customer_id" | "merchant" | "device_id", label: string) => (
    <label className="field">{label}<input required value={payment[name]} maxLength={60} onChange={(e) => setPayment({ ...payment, [name]: e.target.value })} /></label>
  );

  return (
    <>
      <Title text={t("Integrate", "Integrasi")} />
      <p className="lede">{t("Send payments from your own system and get the action back in one call.",
        "Kirim transaksi dari sistemmu dan terima tindakannya dalam satu panggilan.")}</p>
      {(error || keys.failed) && <p role="alert" className="alert">{error || keys.failed}</p>}

      <section className="card">
        <h2>{t("Send a payment", "Kirim transaksi")}</h2>
        <form className="form grid" onSubmit={(e) => { e.preventDefault(); run(async () => setScored(await call<Scored>("payments", "POST", payment))); }}>
          {text("customer_id", t("Customer ID", "ID nasabah"))}
          <label className="field">{t("Amount (Rp)", "Nominal (Rp)")}<input type="number" min={1} required value={payment.amount} onChange={(e) => setPayment({ ...payment, amount: Number(e.target.value) })} /></label>
          {text("merchant", "Merchant")}
          <label className="field">{t("Category", "Kategori")}<select value={payment.category} onChange={(e) => setPayment({ ...payment, category: e.target.value })}>{config?.categories.map((c) => <option key={c} value={c}>{CATEGORY[c][lang === "en" ? 0 : 1]}</option>)}</select></label>
          <label className="field">{t("City", "Kota")}<select value={payment.city} onChange={(e) => setPayment({ ...payment, city: e.target.value })}>{config?.cities.map((c) => <option key={c}>{c}</option>)}</select></label>
          {text("device_id", t("Device ID", "ID perangkat"))}
          <label className="check"><input type="checkbox" checked={payment.online} onChange={(e) => setPayment({ ...payment, online: e.target.checked })} />Online</label>
          <button className="primary">{t("Score it", "Nilai sekarang")}</button>
        </form>
        {scored && <p role="status"><b>{scored.ref}</b>: {percent(scored.score)}, {scored.action === "approve" ? t("approve", "loloskan") : scored.action === "block" ? t("block", "blokir") : t("review", "tinjau")}{scored.rule_hits.map((hit) => <span key={hit.id}> · {t("rule", "aturan")}: {hit.name}</span>)}</p>}
        <p className="note">{t("History for a customer builds up as you send more, so the second payment is judged against the first.", "Riwayat nasabah terbentuk seiring kiriman, jadi transaksi kedua dinilai terhadap yang pertama.")}</p>
      </section>

      <section className="card">
        <h2>{t("API keys", "API key")}</h2>
        <button className="primary" onClick={() => run(async () => setCreated((await call<{ key: string }>("keys", "POST")).key))}>{t("Create key", "Buat key")}</button>
        {created && <p className="note">{t("Copy it now; it is shown once.", "Salin sekarang; hanya ditampilkan sekali.")}<code className="secret">{created}</code></p>}
        <ul className="plain">
          {keys.data?.map((k) => (
            <li key={k.id}><code>{k.prefix}…</code><span className="state">{k.revoked ? t("Revoked", "Dicabut") : t("Active", "Aktif")}</span>
              {!k.revoked && <button onClick={() => run(async () => { await call(`keys/${k.id}`, "DELETE"); })}>{t("Revoke", "Cabut")}</button>}</li>
          ))}
        </ul>
        <pre>{example}</pre>
        <p><a href="/api/docs">{t("Full API reference", "Referensi API lengkap")}</a></p>
      </section>

      <section className="card">
        <h2>Webhook</h2>
        <form className="form" onSubmit={(e) => { e.preventDefault(); run(async () => setWorkspace(await call<Workspace>("workspace", "PATCH", { webhook_url: hook }))); }}>
          <label className="field">{t("https URL to notify when payments are flagged", "URL https yang diberi tahu saat ada transaksi ditandai")}<input type="url" value={hook} placeholder="https://example.com/fraud-hook" onChange={(e) => setHook(e.target.value)} /></label>
          <div className="controls"><button className="primary">{t("Save webhook", "Simpan webhook")}</button></div>
        </form>
        <p className="note">{t("Each request is signed: header x-frauddesk-signature is HMAC-SHA256 of the body with this secret.", "Tiap permintaan ditandatangani: header x-frauddesk-signature berisi HMAC-SHA256 dari isi dengan rahasia ini.")}</p>
        <details><summary>{t("Show signing secret", "Tampilkan rahasia")}</summary><code className="secret">{workspace?.webhook_secret}</code></details>
      </section>

      <section className="card">
        <h2>{t("Workspace audit log", "Riwayat audit ruang kerja")}</h2>
        <ol className="timeline">
          {audit.data?.slice(0, 20).map((e) => <li key={e.id}><b>{e.actor}</b> {e.kind.replace("_", " ")} {e.ref ?? ""} <small>{new Date(e.created_at).toLocaleString(lang === "id" ? "id-ID" : "en-GB", { dateStyle: "short", timeStyle: "short" })}</small></li>)}
        </ol>
        <button onClick={() => confirm(t("Delete all payments in this workspace?", "Hapus semua transaksi di ruang kerja ini?")) && run(async () => { await call("reset", "POST"); })}>{t("Clear workspace data", "Kosongkan data")}</button>
      </section>
    </>
  );
}
