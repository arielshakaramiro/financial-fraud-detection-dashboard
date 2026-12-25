"use client";
import { useEffect, useState } from "react";
import ModelTabs from "@/components/ModelTabs";
import CostChart from "@/components/CostChart";
import Stat from "@/components/Stat";
import Tape from "@/components/Tape";
import Title from "@/components/Title";
import { api, nearest, percent, type Txn } from "@/lib/api";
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
      <ModelTabs />
      <Title text={t("Choose a threshold by its cost", "Pilih ambang dari biayanya")} />
      <p className="lede">
        {t(`At ${percent(threshold)}, you catch ${point.tp} of ${total} frauds and hold ${point.fp} honest payments. Drag the red line to change that.`,
          `Pada ${percent(threshold)}, ${point.tp} dari ${total} penipuan tertangkap dan ${point.fp} pembayaran jujur ikut tertahan. Geser garis merah untuk mengubahnya.`)}
      </p>
      <div className="stats">
        <Stat tone="clear" label={t("Frauds caught", "Penipuan tertangkap")} value={point.tp} suffix={` / ${total}`} />
        <Stat label={t("Honest payments held", "Pembayaran jujur tertahan")} value={point.fp} />
        <Stat tone="flag" label={t("Fraud that gets through", "Penipuan yang lolos")} value={Math.round(point.missed_amount)} prefix="€" />
        <Stat label={t("Total cost", "Total biaya")} value={Math.round(point.missed_amount + (point.tp + point.fp) * reviewCost)} prefix="€"
          hint={t("missed fraud plus reviews", "penipuan lolos plus tinjauan")} />
      </div>
      <Tape rows={rows} />
      <div className="controls">
        <button className="primary" onClick={() => setThreshold(report.threshold)}>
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
