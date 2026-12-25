"use client";
import { useState } from "react";
import CaseDetail, { type Case } from "@/components/CaseDetail";
import Simulate from "@/components/Simulate";
import Title from "@/components/Title";
import { percent, rupiah } from "@/lib/api";
import { STATUS } from "@/lib/labels";
import { useLoad } from "@/lib/session";
import { useDesk } from "@/lib/store";

export default function CasesPage() {
  const { t, lang } = useDesk();
  const [filter, setFilter] = useState("open");
  const [open, setOpen] = useState<number | null>(null);
  const { data, failed } = useLoad<Case[]>(filter ? `cases?status=${filter}` : "cases");
  const pick = (pair: [string, string]) => pair[lang === "en" ? 0 : 1];

  return (
    <>
      <Title text={t("Cases", "Kasus")} />
      <p className="lede">{t("Highest risk first. The simulated outcome shows only after you decide.",
        "Risiko tertinggi di atas. Hasil simulasi muncul setelah kamu memutuskan.")}</p>
      <Simulate drift />
      <div className="tabs">
        {["open", "blocked", "approved", ""].map((s) => (
          <button key={s} aria-pressed={filter === s} onClick={() => { setFilter(s); setOpen(null); }}>
            {s ? pick(STATUS[s]) : t("All", "Semua")}
          </button>
        ))}
      </div>
      {failed && <p role="alert" className="alert">{failed}</p>}
      {!data && !failed && <p className="note">{t("Loading…", "Memuat…")}</p>}
      {data && !data.length && <p>{t("Nothing here yet. Simulate some payments.", "Belum ada apa-apa. Simulasikan transaksi dulu.")}</p>}
      <div className="split">
        <ol className="queue">
          {data?.map((r) => (
            <li key={r.id}>
              <button aria-pressed={open === r.id} onClick={() => setOpen(r.id)}>
                <span className="who">{r.merchant}<small>{r.customer}, {r.city}</small></span>
                <span className="num">{rupiah(r.amount)}</span>
                <span className="num risk">{percent(r.score)}</span>
                <span className="state">{filter ? "" : pick(STATUS[r.status])}</span>
              </button>
            </li>
          ))}
        </ol>
        {open !== null && <CaseDetail key={open} id={open} />}
      </div>
    </>
  );
}
