"use client";
import { useState, type FormEvent } from "react";
import { useSession } from "@/lib/session";
import { useDesk } from "@/lib/store";

export default function Account() {
  const { actor, setActor, email, signIn, signOut, config } = useSession();
  const { t } = useDesk();
  const [address, setAddress] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");

  const submit = async (create: boolean) => {
    setMessage("");
    try {
      const result = await signIn(address, password, create);
      if (result === "confirm") {
        setMessage(t("Check your email, confirm the account, then sign in here.",
          "Cek email kamu, konfirmasi akunnya, lalu masuk di sini."));
      }
      setPassword("");
    } catch (e) {
      setMessage((e as Error).message);
    }
  };

  return (
    <section className="card">
      <h2>{t("Who is reviewing", "Siapa yang meninjau")}</h2>
      <label className="field">
        {t("Name shown in the audit log", "Nama di riwayat audit")}
        <input value={actor} maxLength={60} onChange={(e) => setActor(e.target.value)} />
      </label>
      {email ? (
        <p>
          {t(`Signed in as ${email}. This workspace is yours and is kept.`, `Masuk sebagai ${email}. Ruang kerja ini milikmu dan tersimpan.`)}{" "}
          <button onClick={signOut}>{t("Sign out", "Keluar")}</button>
        </p>
      ) : (
        <>
          <p className="note">
            {t("You are in a private demo workspace, deleted after 7 days. Sign in to keep one.",
              "Kamu di ruang demo pribadi yang dihapus setelah 7 hari. Masuk kalau ingin menyimpannya.")}
          </p>
          {config?.auth && (
            <form className="form" onSubmit={(e: FormEvent) => { e.preventDefault(); submit(false); }}>
              <label className="field">Email<input type="email" required autoComplete="email" value={address} onChange={(e) => setAddress(e.target.value)} /></label>
              <label className="field">{t("Password", "Kata sandi")}<input type="password" required minLength={8} autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} /></label>
              <div className="controls">
                <button className="primary">{t("Sign in", "Masuk")}</button>
                <button type="button" disabled={!address || password.length < 8} onClick={() => submit(true)}>{t("Create account", "Buat akun")}</button>
              </div>
            </form>
          )}
        </>
      )}
      {message && <p role="status">{message}</p>}
    </section>
  );
}
