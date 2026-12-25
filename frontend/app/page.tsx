"use client";
import Link from "next/link";
import Account from "@/components/Account";
import Simulate from "@/components/Simulate";
import Stat from "@/components/Stat";
import Title from "@/components/Title";
import { useLoad, useSession } from "@/lib/session";
import { useDesk } from "@/lib/store";

type Monitor = { total: number; flagged: number; waiting: number; decided: number; confirmed: number; latency_p95: number };

export default function Overview() {
  const { t } = useDesk();
  const { error } = useSession();
  const { data, failed } = useLoad<Monitor>("monitoring");
  const steps: [string, string, string, string, string][] = [
    ["/cases", "Review the queue", "Tinjau antrean", "See why a payment was flagged, investigate it and decide.", "Lihat alasan transaksi ditandai, selidiki, lalu putuskan."],
    ["/rules", "Add your own rule", "Tambah aturan sendiri", "Test it on past data before it goes live.", "Uji pada data lama sebelum diaktifkan."],
    ["/monitoring", "Watch for drift", "Pantau pergeseran", "Send a new fraud pattern and see the charts move.", "Kirim pola penipuan baru dan lihat grafiknya bergerak."],
    ["/integrate", "Connect a system", "Sambungkan sistem", "Create an API key and receive signed webhooks.", "Buat API key dan terima webhook bertanda tangan."],
  ];
  return (
    <>
      <Title text={t("Catch fraud before it clears.", "Tangkap penipuan sebelum lolos.")} />
      <p className="lede">{t("A working fraud desk: every payment is scored, explained and decided by a person when it matters.",
        "Meja fraud yang bisa dipakai: tiap transaksi diberi skor, dijelaskan, dan diputuskan manusia saat penting.")}</p>
      <Simulate />
      {(error || failed) && <p role="alert" className="alert">{error || failed}</p>}
      <div className="stats">
        <Stat label={t("Payments received", "Transaksi masuk")} value={data?.total ?? 0} />
        <Stat tone="flag" label={t("Waiting for review", "Menunggu tinjauan")} value={data?.waiting ?? 0} />
        <Stat tone="clear" label={t("Confirmed as fraud", "Dikonfirmasi penipuan")} value={data?.confirmed ?? 0} suffix={data ? ` / ${data.decided}` : ""} />
        <Stat label={t("Scoring time, p95 (µs)", "Waktu skor, p95 (µs)")} value={Math.round((data?.latency_p95 ?? 0) * 1000)} />
      </div>
      <div className="tiles">
        {steps.map(([href, en, id, len, lid]) => (
          <Link key={href} href={href} className="card tile"><h3>{t(en, id)}</h3><p>{t(len, lid)}</p></Link>
        ))}
      </div>
      <Account />
    </>
  );
}
