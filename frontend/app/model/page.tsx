"use client";
import Comparison from "@/components/Comparison";
import Title from "@/components/Title";
import ModelTabs from "@/components/ModelTabs";
import { percent } from "@/lib/api";
import { useSession } from "@/lib/session";
import { useDesk } from "@/lib/store";

export default function ModelPage() {
  const { report, t, lang } = useDesk();
  const { config } = useSession();
  if (!report) return <p className="note">{t("Loading…", "Memuat…")}</p>;
  const n = (v: number) => v.toLocaleString(lang === "id" ? "id-ID" : "en-GB");
  const d = report.dataset;
  return (
    <>
      <ModelTabs />
      <Title text={t("How the models were built and tested", "Cara model dibuat dan diuji")} />
      {config && (
        <section className="card">
          <h2>{t("Operations model (synthetic data)", "Model operasional (data sintetis)")}</h2>
          <p>
            {t(`Scores the Cases page. Trained on ${n(config.model.rows)} generated payments; on later generated payments: AP ${config.model.test_ap}, AUC ${config.model.test_auc}, recall ${percent(config.model.recall)} at precision ${percent(config.model.precision)}. These figures show it learned the generator's patterns, not how it would do at a bank.`,
              `Menilai halaman Kasus. Dilatih pada ${n(config.model.rows)} transaksi buatan; pada transaksi buatan sesudahnya: AP ${config.model.test_ap}, AUC ${config.model.test_auc}, recall ${percent(config.model.recall)} dengan precision ${percent(config.model.precision)}. Angka ini menunjukkan model mempelajari pola buatan, bukan kinerjanya di bank.`)}
          </p>
        </section>
      )}
      <h2>{t("Benchmark on real card data", "Benchmark pada data kartu asli")}</h2>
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
