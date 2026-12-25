"use client";
import { useState } from "react";
import { useSession } from "@/lib/session";
import { useDesk } from "@/lib/store";

type Result = { count: number; flagged: number; webhook: string | null };

/** Feed the workspace with demo traffic. */
export default function Simulate({ drift = false }: { drift?: boolean }) {
  const { call, changed, workspace } = useSession();
  const { t } = useDesk();
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");

  const run = async (kind: "normal" | "drift") => {
    setBusy(true);
    setMessage("");
    try {
      const r = await call<Result>("sim", "POST", { kind, count: kind === "drift" ? 150 : 100 });
      setMessage(t(`${r.count} payments arrived, ${r.flagged} flagged.`, `${r.count} transaksi masuk, ${r.flagged} ditandai.`)
        + (r.webhook ? ` Webhook: ${r.webhook}.` : ""));
      changed();
    } catch (e) {
      setMessage((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="controls">
      <button className="primary" disabled={busy || !workspace} onClick={() => run("normal")}>
        {busy ? t("Receiving…", "Menerima…") : t("Simulate 100 payments", "Simulasikan 100 transaksi")}
      </button>
      {drift && (
        <button disabled={busy || !workspace} onClick={() => run("drift")}>
          {t("Simulate a new fraud pattern", "Simulasikan pola penipuan baru")}
        </button>
      )}
      <span role="status" className="note">{message}</span>
    </div>
  );
}
