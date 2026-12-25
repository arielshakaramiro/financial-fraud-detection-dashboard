"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import Backdrop from "@/components/Backdrop";
import { motion } from "motion/react";
import { useDesk } from "@/lib/store";

export default function Shell({ children }: { children: ReactNode }) {
  const { t, lang, setLang, error } = useDesk();
  const path = usePathname();
  const pages = [
    ["/", t("Overview", "Ringkasan")],
    ["/cases", t("Cases", "Kasus")],
    ["/rules", t("Rules", "Aturan")],
    ["/monitoring", t("Monitoring", "Pemantauan")],
    ["/integrate", t("Integrate", "Integrasi")],
    ["/model", t("Model", "Model")],
  ];
  const here = (href: string) => (href === "/" ? path === "/" : path.startsWith(href));
  return (
    <>
      <Backdrop />
      <header className="bar">
        <Link href="/" className="brand">Fraud Desk</Link>
        <nav aria-label="Main">
          {pages.map(([href, label]) => (
            <Link key={href} href={href} aria-current={here(href) ? "page" : undefined}>
              {here(href) && <motion.i layoutId="nav-pill" className="pill" transition={{ type: "spring", bounce: 0.18, duration: 0.5 }} />}
              <span>{label}</span>
            </Link>
          ))}
        </nav>
        <button className="quiet" onClick={() => setLang(lang === "en" ? "id" : "en")}>
          {lang === "en" ? "Bahasa Indonesia" : "English"}
        </button>
      </header>
      <main>
        {error && <p role="alert" className="alert">{t("The API did not respond.", "API tidak merespons.")} {error}</p>}
        {children}
      </main>
      <footer>
        {t("Portfolio demo. Cases run on synthetic payments; the model lab also uses the public ULB card dataset. Not for real payment decisions.",
          "Demo portofolio. Kasus memakai transaksi sintetis; lab model juga memakai dataset kartu publik ULB. Bukan untuk keputusan pembayaran sungguhan.")}
        {" "}<a href="https://github.com/arielshakaramiro/financial-fraud-detection-dashboard">GitHub</a>
      </footer>
    </>
  );
}
