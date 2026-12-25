"use client";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { api, type Report } from "./api";

export type Lang = "en" | "id";
type Desk = {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: (en: string, id: string) => string;
  report: Report | null;
  error: string;
  threshold: number;
  setThreshold: (t: number) => void;
};
const Context = createContext<Desk | null>(null);

const read = (key: string) => { try { return localStorage.getItem(key); } catch { return null; } };
const write = (key: string, value: string) => { try { localStorage.setItem(key, value); } catch {} };

export function DeskProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>("en");
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState("");
  const [threshold, setThresholdState] = useState(0.5);

  useEffect(() => {
    if (read("lang") === "id") setLangState("id");
    api<Report>("report").then((r) => {
      setReport(r);
      const saved = Number(read("threshold"));
      setThresholdState(saved > 0 && saved < 1 ? saved : r.threshold);
    }).catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => { document.documentElement.lang = lang; }, [lang]);

  const value: Desk = {
    lang,
    setLang: (l) => { setLangState(l); write("lang", l); },
    t: (en, id) => (lang === "en" ? en : id),
    report,
    error,
    threshold,
    setThreshold: (v) => { setThresholdState(v); write("threshold", String(v)); },
  };
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export const useDesk = () => useContext(Context)!;
