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
    ["/", t("Threshold", "Ambang")],
    ["/queue", t("Review queue", "Antrean tinjauan")],
    ["/score", t("Score a file", "Nilai berkas")],
    ["/model", t("About the model", "Tentang model")],
  ];
  return (
    <>
      <Backdrop />
      <header className="bar">
        <Link href="/" className="brand">Fraud Desk</Link>
        <nav aria-label="Main">
          {pages.map(([href, label]) => (
            <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>
              {path === href && <motion.i layoutId="nav-pill" className="pill" transition={{ type: "spring", bounce: 0.18, duration: 0.5 }} />}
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
        {t("Demo on the public ULB card dataset (Europe, September 2013). Not for real payment decisions.",
          "Demo dengan dataset kartu publik ULB (Eropa, September 2013). Bukan untuk keputusan pembayaran sungguhan.")}
        {" "}<a href="https://github.com/arielshakaramiro/financial-fraud-detection-dashboard">GitHub</a>
      </footer>
    </>
  );
}
