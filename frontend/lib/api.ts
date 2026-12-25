export type Features = Record<string, number>;
export type Txn = { id: string; seconds: number; is_fraud: number; score: number; features: Features };
export type CurvePoint = { t: number; tp: number; fp: number; missed_amount: number };
export type Report = {
  dataset: { rows: number; fraud: number; train: number; validation: number; test: number; test_fraud: number; test_fraud_amount: number };
  trees: number;
  review_cost: number;
  threshold: number;
  comparison: { name: string; val_ap: number; test_ap: number; test_auc: number }[];
  curve: CurvePoint[];
};
export type Explanation = { score: number; baseline: number; contributions: Record<string, number> };

export async function api<T>(path: string, body?: unknown, method?: string, headers: Record<string, string> = {}): Promise<T> {
  const response = await fetch(`/api/${path}`, {
    method: method ?? (body === undefined ? "GET" : "POST"),
    headers: { ...headers, ...(body !== undefined && { "content-type": "application/json" }) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const detail = await response.json().then((d) => d.detail).catch(() => null);
    const text = Array.isArray(detail) ? detail.map((d) => d.msg).join(", ") : detail;
    throw new Error(typeof text === "string" ? text : `Request failed (${response.status})`);
  }
  return response.json();
}

export const rupiah = (v: number) => `Rp ${Math.round(v).toLocaleString("id-ID")}`;

export const nearest = (curve: CurvePoint[], t: number) =>
  curve.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));

export const percent = (p: number) => `${(p * 100).toFixed(p < 0.01 ? 2 : 1)}%`;
export const euro = (v: number) => `€${v.toLocaleString("en-GB", { maximumFractionDigits: 0 })}`;

/** Position on a log-odds axis, clamped to 0..1, so small scores stay readable. */
export const LOW = -9, HIGH = 5;
export const toAxis = (p: number) => {
  const q = Math.min(Math.max(p, 1e-9), 1 - 1e-9);
  return Math.min(Math.max((Math.log(q / (1 - q)) - LOW) / (HIGH - LOW), 0), 1);
};
export const fromAxis = (x: number) => 1 / (1 + Math.exp(-(LOW + x * (HIGH - LOW))));
