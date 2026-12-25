"use client";
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "./api";

export type Config = {
  database: string;
  auth: { url: string; key: string } | null;
  model: { rows: number; test_ap: number; test_auc: number; precision: number; recall: number; threshold: number; block_threshold: number; review_cost: number };
  features: string[];
  categories: string[];
  cities: string[];
  llm: boolean;
};
export type Workspace = {
  id: string; name: string; owned: boolean; review_at: number; block_at: number;
  webhook_url: string | null; webhook_secret: string; calibration: { a: number; b: number } | null;
};
type Login = { access: string; refresh: string; email: string };
type Session = {
  config: Config | null;
  workspace: Workspace | null;
  setWorkspace: (w: Workspace) => void;
  actor: string;
  setActor: (name: string) => void;
  email: string;
  error: string;
  call: <T>(path: string, method?: string, body?: unknown) => Promise<T>;
  signIn: (email: string, password: string, create: boolean) => Promise<"in" | "confirm">;
  signOut: () => void;
  /** Bumped whenever the data behind the pages changes. */
  version: number;
  changed: () => void;
};

const Context = createContext<Session | null>(null);
const read = (key: string) => { try { return localStorage.getItem(key) ?? ""; } catch { return ""; } };
const write = (key: string, value: string) => { try { value ? localStorage.setItem(key, value) : localStorage.removeItem(key); } catch {} };

export function SessionProvider({ children }: { children: ReactNode }) {
  const [config, setConfig] = useState<Config | null>(null);
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [actor, setActorState] = useState("Demo analyst");
  const [email, setEmail] = useState("");
  const [error, setError] = useState("");
  const [version, setVersion] = useState(0);
  const login = useRef<Login | null>(null);
  const opening = useRef(false);

  const keep = (value: Login | null) => {
    login.current = value;
    setEmail(value?.email ?? "");
    write("fd.login", value ? JSON.stringify(value) : "");
  };

  const gotrue = async (auth: NonNullable<Config["auth"]>, path: string, body: unknown) => {
    const response = await fetch(`${auth.url}/auth/v1/${path}`, {
      method: "POST", headers: { apikey: auth.key, "content-type": "application/json" }, body: JSON.stringify(body),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.msg ?? data.error_description ?? "Sign-in failed");
    return data;
  };

  const headers = () => ({
    "x-workspace": read("fd.workspace"),
    "x-actor": encodeURIComponent(read("fd.actor") || "Demo analyst"),
    ...(login.current && { authorization: `Bearer ${login.current.access}` }),
  });

  const open = async (): Promise<Workspace> => {
    if (read("fd.workspace")) {
      try {
        return await api<Workspace>("workspace", undefined, "GET", headers());
      } catch (e) {
        if (!(e as Error).message.includes("does not exist")) throw e;
      }
    }
    const made = await api<Workspace>("workspaces", { name: "Demo desk" }, "POST", headers());
    write("fd.workspace", made.id);
    return made;
  };

  const call = useCallback(async <T,>(path: string, method = "GET", body?: unknown): Promise<T> => {
    try {
      return await api<T>(path, body, method, headers());
    } catch (e) {
      const current = login.current;
      if (!current || !config?.auth || !(e as Error).message.includes("session expired")) throw e;
      try {
        const data = await gotrue(config.auth, "token?grant_type=refresh_token", { refresh_token: current.refresh });
        keep({ access: data.access_token, refresh: data.refresh_token, email: current.email });
      } catch {
        keep(null);
        write("fd.workspace", "");
        throw e;
      }
      return api<T>(path, body, method, headers());
    }
  }, [config]);

  useEffect(() => {
    if (opening.current) return;
    opening.current = true;
    setActorState(read("fd.actor") || "Demo analyst");
    try { keep(JSON.parse(read("fd.login") || "null")); } catch { keep(null); }
    api<Config>("config").then(setConfig).catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!config || workspace) return;
    open().then(setWorkspace).catch((e: Error) => {
      // An expired login must not lock the visitor out of the demo.
      if (e.message.includes("session expired")) {
        keep(null);
        write("fd.workspace", "");
        open().then(setWorkspace).catch((again: Error) => setError(again.message));
      } else setError(e.message);
    });
  }, [config]);

  const enter = async () => {
    write("fd.workspace", "");
    setWorkspace(await open());
    setVersion((v) => v + 1);
  };

  const value: Session = {
    config, workspace, setWorkspace, actor, email, error, call, version,
    changed: () => setVersion((v) => v + 1),
    setActor: (name) => { setActorState(name); write("fd.actor", name); },
    signIn: async (address, password, create) => {
      if (!config?.auth) throw new Error("Sign-in is not configured");
      const data = await gotrue(config.auth, create ? "signup" : "token?grant_type=password", { email: address, password });
      if (!data.access_token) return "confirm";
      keep({ access: data.access_token, refresh: data.refresh_token, email: address });
      await enter();
      return "in";
    },
    signOut: () => { keep(null); enter().catch((e: Error) => setError(e.message)); },
  };
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export const useSession = () => useContext(Context)!;

/** Load something for the current workspace and reload it when data changes. */
export function useLoad<T>(path: string) {
  const { call, workspace, version } = useSession();
  const [data, setData] = useState<T | null>(null);
  const [failed, setFailed] = useState("");
  useEffect(() => {
    if (!workspace) return;
    let live = true;
    call<T>(path).then((d) => live && (setData(d), setFailed(""))).catch((e: Error) => live && setFailed(e.message));
    return () => { live = false; };
  }, [path, workspace?.id, version]);
  return { data, setData, failed };
}
