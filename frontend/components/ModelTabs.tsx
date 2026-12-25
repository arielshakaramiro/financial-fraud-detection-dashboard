"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useDesk } from "@/lib/store";

export default function ModelTabs() {
  const { t } = useDesk();
  const path = usePathname();
  const tabs = [
    ["/model", t("About", "Tentang")],
    ["/model/threshold", t("Threshold", "Ambang")],
    ["/model/score", t("Score a file", "Nilai berkas")],
  ];
  return (
    <div className="tabs">
      {tabs.map(([href, label]) => (
        <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>{label}</Link>
      ))}
    </div>
  );
}
