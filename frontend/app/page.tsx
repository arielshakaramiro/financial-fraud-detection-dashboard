"use client";
import { useEffect, useState } from "react";
import CostChart from "@/components/CostChart";
import Tape from "@/components/Tape";
import { api, euro, nearest, percent, type Txn } from "@/lib/api";
import { useDesk } from "@/lib/store";

export default function ThresholdPage() {
  const { report, threshold, setThreshold, t } = useDesk();
  const [rows, setRows] = useState<Txn[]>([]);
  const [failed, setFailed] = useState("");
  const [reviewCost, setReviewCost] = useState(5);

  useEffect(() => { api<Txn[]>("stream").then(setRows).catch((e: Error) => setFailed(e.message)); }, []);

  if (failed) return <p role="alert" className="alert">{failed}</p>;
  if (!report) return <p className="note">{t("Loading the test period…", "Memuat periode uji…")}</p>;
  const point = nearest(report.curve, threshold);
  const total = report.dataset.test_fraud;

  return (
    <>
      <h1>
        {t(`At ${percent(threshold)}, you catch ${point.tp} of ${total} frauds and hold ${point.fp} honest payments.`,
          `Pada ${percent(threshold)}, ${point.tp} dari ${total} penipuan tertangkap dan ${point.fp} pembayaran jujur ikut tertahan.`)}
      </h1>
      <p className="lede">
        {t(`Drag the red line. ${euro(point.missed_amount)} of fraud would get through.`,
          `Geser garis merah. Penipuan senilai ${euro(point.missed_amount)} akan lolos.`)}
      </p>
      <Tape rows={rows} />
      <div className="controls">
        <button onClick={() => setThreshold(report.threshold)}>
          {t("Use the validated threshold", "Pakai ambang tervalidasi")} ({percent(report.threshold)})
        </button>
        <label>
          {t("Cost of one review (€)", "Biaya satu tinjauan (€)")}
          <input type="number" min={0} max={500} value={reviewCost}
            onChange={(e) => setReviewCost(Math.max(0, Number(e.target.value)))} />
        </label>
      </div>
      <CostChart report={report} reviewCost={reviewCost} />
    </>
  );
}
