"use client";
import CountUp from "@/components/reactbits/CountUp";
import SpotlightCard from "@/components/reactbits/SpotlightCard";

type Props = { label: string; value: number; tone?: "flag" | "clear"; prefix?: string; suffix?: string; decimals?: number; hint?: string };

export default function Stat({ label, value, tone, prefix, suffix, decimals = 0, hint }: Props) {
  return (
    <SpotlightCard className={`stat${tone ? ` ${tone}` : ""}`} spotlightColor={tone === "flag" ? "#ff4d6a" : tone === "clear" ? "#3ee6b5" : "#4f8cff"}
      intensity={0.28} ambient={false}>
      <span className="stat-label">{label}</span>
      <strong><CountUp to={value} from={value} duration={0.5} separator="," decimals={decimals} prefix={prefix} suffix={suffix} /></strong>
      {hint && <span className="stat-hint">{hint}</span>}
    </SpotlightCard>
  );
}
