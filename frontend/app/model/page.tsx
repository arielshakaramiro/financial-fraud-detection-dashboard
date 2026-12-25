"use client";
import Comparison from "@/components/Comparison";
import Title from "@/components/Title";
import { useDesk } from "@/lib/store";

export default function ModelPage() {
  const { report, t, lang } = useDesk();
  if (!report) return <p className="note">{t("Loading…", "Memuat…")}</p>;
  const n = (v: number) => v.toLocaleString(lang === "id" ? "id-ID" : "en-GB");
  const d = report.dataset;
  return (
    <>
      <Title text={t("How the model was built and tested", "Cara model dibuat dan diuji")} />
      <p className="lede">
        {t(`LightGBM with ${report.trees} trees on ${n(d.rows)} transactions, ${n(d.fraud)} of them fraud.`,
          `LightGBM dengan ${report.trees} pohon pada ${n(d.rows)} transaksi, ${n(d.fraud)} di antaranya penipuan.`)}
      </p>
      <h2>{t("Split by time", "Dibagi menurut waktu")}</h2>
      <p>
        {t(`The first ${n(d.train)} rows train the model, the next ${n(d.validation)} pick the settings and threshold, and the last ${n(d.test)} are only used for the reported figures. No resampling touches validation or test.`,
          `${n(d.train)} baris pertama untuk melatih, ${n(d.validation)} berikutnya untuk memilih pengaturan dan ambang, dan ${n(d.test)} terakhir hanya untuk angka yang dilaporkan. Data validasi dan uji tidak diubah.`)}
      </p>
      <h2>{t("Compared models", "Model yang dibandingkan")}</h2>
      <p>{t("AP is average precision, the measure that matters when fraud is this rare.", "AP adalah average precision, ukuran yang berarti saat penipuan sejarang ini.")}</p>
      <Comparison />
      <p>
        {t("Random Forest scores slightly higher on test. LightGBM was chosen on validation, and switching after seeing the test figures would make them less trustworthy.",
          "Random Forest sedikit lebih tinggi di data uji. LightGBM dipilih dari data validasi; menggantinya setelah melihat angka uji akan membuat angka itu kurang bisa dipercaya.")}
      </p>
      <h2>{t("Limits", "Batasan")}</h2>
      <ul>
        <li>{t("Two days of data from 2013. Fraud patterns today are different.", "Hanya dua hari data tahun 2013. Pola penipuan sekarang berbeda.")}</li>
        <li>{t(`Only ${d.test_fraud} frauds in the test period, so figures can move a lot with a few cases.`, `Hanya ${d.test_fraud} penipuan di periode uji, jadi angkanya mudah berubah oleh beberapa kasus.`)}</li>
        <li>{t("Features V1 to V28 are anonymised, so explanations cannot name real-world causes.", "Fitur V1 sampai V28 disamarkan, jadi penjelasan tidak bisa menyebut penyebab nyata.")}</li>
        <li>{t("The score is a ranking signal and is not a calibrated probability.", "Skor adalah sinyal peringkat, bukan probabilitas yang terkalibrasi.")}</li>
      </ul>
    </>
  );
}
