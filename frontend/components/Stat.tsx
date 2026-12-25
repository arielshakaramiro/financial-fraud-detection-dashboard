"use client";
import BorderGlow from "@/components/reactbits/BorderGlow";
import CountUp from "@/components/reactbits/CountUp";

type Props = { label: string; value: number; tone?: "flag" | "clear"; prefix?: string; suffix?: string; hint?: string };

export default function Stat({ label, value, tone, prefix, suffix, hint }: Props) {
  return (
    <BorderGlow className={`stat${tone ? ` ${tone}` : ""}`} backgroundColor="#ffffff" borderRadius={22} glowRadius={28}
      glowColor={tone === "flag" ? "350 80 60" : tone === "clear" ? "165 80 40" : "245 85 62"}
      colors={["#6366f1", "#f472b6", "#34d399"]} fillOpacity={0.25} animated>
      <div className="stat-body">
        <span className="stat-label">{label}</span>
        <strong><CountUp to={value} from={value} duration={0.5} separator="," prefix={prefix} suffix={suffix} /></strong>
        {hint && <span className="stat-hint">{hint}</span>}
      </div>
    </BorderGlow>
  );
}
