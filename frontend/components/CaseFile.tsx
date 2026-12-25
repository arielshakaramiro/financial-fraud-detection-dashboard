"use client";
import { useEffect, useRef, useState } from "react";
import { api, euro, percent, type Explanation, type Txn } from "@/lib/api";
import { useDesk } from "@/lib/store";

type Props = { txn: Txn; decision?: "block" | "release"; onDecide: (d: "block" | "release") => void };

export default function CaseFile({ txn, decision, onDecide }: Props) {
  const { t, lang, threshold } = useDesk();
  const [why, setWhy] = useState<Explanation | null>(null);
  const [note, setNote] = useState<{ note: string; source: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState("");
  const ref = useRef<HTMLElement>(null);

  useEffect(() => {
    ref.current?.scrollIntoView({ block: "nearest" });
    api<Explanation>("explain", { features: txn.features }).then(setWhy).catch((e: Error) => setFailed(e.message));
  }, [txn]);
  useEffect(() => setNote(null), [lang, threshold]);

  const write = async () => {
    setBusy(true);
    setFailed("");
    try {
      setNote(await api("note", { features: txn.features, threshold, lang }));
    } catch (e) {
      setFailed((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const top = why ? Object.entries(why.contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 8) : [];
  const widest = Math.max(1e-9, ...top.map(([, v]) => Math.abs(v)));

  return (
    <article className="case" ref={ref}>
      <h2>{txn.id}</h2>
      <p>{euro(txn.features.amount)}, {t("hour", "jam")} {txn.features.hour}, {t("risk", "risiko")} {percent(txn.score)}</p>
      <h3>{t("Why it scored this way", "Kenapa skornya begini")}</h3>
      {!why && !failed && <p className="note">{t("Working out contributions…", "Menghitung kontribusi…")}</p>}
      <ul className="bars">
        {top.map(([name, value]) => (
          <li key={name}>
            <span>{name}</span>
            <span className="track">
              <i className={value > 0 ? "up" : "down"} style={{ width: `${(Math.abs(value) / widest) * 50}%` }} />
            </span>
            <span className="num">{value > 0 ? "+" : ""}{value.toFixed(2)}</span>
          </li>
        ))}
      </ul>
      <p className="note">
        {t("Exact TreeSHAP values in log-odds. Right raises risk, left lowers it. V1 to V28 are anonymised by the data owner.",
          "Nilai TreeSHAP eksak dalam log-odds. Kanan menaikkan risiko, kiri menurunkan. V1 sampai V28 disamarkan pemilik data.")}
      </p>
      <button className="primary" onClick={write} disabled={busy}>{busy ? t("Writing…", "Menulis…") : t("Write case note", "Tulis catatan kasus")}</button>
      {note && (
        <blockquote>
          {note.note}
          <small>{note.source === "template" ? t("Built from a template", "Dibuat dari templat") : note.source}</small>
        </blockquote>
      )}
      {failed && <p role="alert" className="alert">{failed}</p>}
      {decision ? (
        <p className={txn.is_fraud ? "outcome bad" : "outcome good"} role="status">
          {txn.is_fraud ? t("This was fraud.", "Ini memang penipuan.") : t("This was a normal payment.", "Ini pembayaran normal.")}
        </p>
      ) : (
        <div className="controls">
          <button className="danger" onClick={() => onDecide("block")}>{t("Block payment", "Blokir pembayaran")}</button>
          <button onClick={() => onDecide("release")}>{t("Release payment", "Loloskan pembayaran")}</button>
        </div>
      )}
    </article>
  );
}
