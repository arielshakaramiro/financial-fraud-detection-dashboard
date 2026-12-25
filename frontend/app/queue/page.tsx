"use client";
import { useEffect, useState } from "react";
import CaseFile from "@/components/CaseFile";
import { api, euro, percent, type Txn } from "@/lib/api";
import Title from "@/components/Title";
import { useDesk } from "@/lib/store";

export default function QueuePage() {
  const { threshold, t } = useDesk();
  const [rows, setRows] = useState<Txn[] | null>(null);
  const [failed, setFailed] = useState("");
  const [open, setOpen] = useState<Txn | null>(null);
  const [decisions, setDecisions] = useState<Record<string, "block" | "release">>({});

  useEffect(() => { api<Txn[]>("stream").then(setRows).catch((e: Error) => setFailed(e.message)); }, []);

  if (failed) return <p role="alert" className="alert">{failed}</p>;
  if (!rows) return <p className="note">{t("Loading transactions…", "Memuat transaksi…")}</p>;
  const flagged = rows.filter((r) => r.score >= threshold).sort((a, b) => b.score - a.score);
  const done = flagged.filter((r) => decisions[r.id]);
  const right = done.filter((r) => (decisions[r.id] === "block") === (r.is_fraud === 1)).length;

  return (
    <>
      <Title text={t(`${flagged.length} transactions are waiting for review`, `${flagged.length} transaksi menunggu tinjauan`)} />
      <p className="lede">
        {done.length
          ? t(`You decided ${done.length}; ${right} match the recorded outcome.`, `Kamu memutuskan ${done.length}; ${right} sesuai dengan hasil tercatat.`)
          : t("Open a case, read why it scored high, then decide. The real outcome shows afterwards.",
            "Buka kasus, baca alasan skornya, lalu putuskan. Hasil sebenarnya muncul sesudahnya.")}
      </p>
      {!flagged.length && <p>{t("Nothing is above the threshold. Lower it on the Threshold page.", "Tidak ada yang di atas ambang. Turunkan di halaman Ambang.")}</p>}
      <div className="split">
        <ol className="queue">
          {flagged.map((r) => (
            <li key={r.id}>
              <button aria-pressed={open?.id === r.id} onClick={() => setOpen(r)}>
                <span>{r.id}</span>
                <span className="num">{euro(r.features.amount)}</span>
                <span className="num risk">{percent(r.score)}</span>
                <span className="state">
                  {decisions[r.id] === "block" ? t("Blocked", "Diblokir") : decisions[r.id] === "release" ? t("Released", "Diloloskan") : ""}
                </span>
              </button>
            </li>
          ))}
        </ol>
        {open && (
          <CaseFile key={open.id} txn={open} decision={decisions[open.id]}
            onDecide={(d) => setDecisions((all) => ({ ...all, [open.id]: d }))} />
        )}
      </div>
    </>
  );
}
