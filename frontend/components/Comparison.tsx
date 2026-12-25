"use client";
import { useDesk } from "@/lib/store";

export default function Comparison() {
  const { report, t } = useDesk();
  if (!report) return null;
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>{t("Model", "Model")}</th>
            <th className="num">{t("Validation AP", "AP validasi")}</th>
            <th className="num">{t("Test AP", "AP uji")}</th>
            <th className="num">{t("Test ROC AUC", "ROC AUC uji")}</th>
          </tr>
        </thead>
        <tbody>
          {report.comparison.map((m) => (
            <tr key={m.name}>
              <td>{m.name}</td>
              <td className="num">{m.val_ap.toFixed(3)}</td>
              <td className="num">{m.test_ap.toFixed(3)}</td>
              <td className="num">{m.test_auc.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
