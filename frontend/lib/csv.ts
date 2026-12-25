import type { Features } from "./api";

export const COLUMNS = [...Array.from({ length: 28 }, (_, i) => `V${i + 1}`), "amount", "hour"];
export const MAX_ROWS = 5000;

/** Accepts the original Kaggle headers (Time, Amount) as well as the repo's own. */
export function parse(text: string): Features[] {
  const [head, ...lines] = text.trim().split(/\r?\n/);
  const split = (line: string) => line.split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
  const names = split(head ?? "").map((n) => n.toLowerCase());
  const at = (...options: string[]) => names.findIndex((n) => options.includes(n));
  const time = at("time", "transaction_time", "seconds");
  const index = COLUMNS.map((c) => at(c.toLowerCase()));
  const missing = COLUMNS.filter((c, i) => index[i] < 0 && !(c === "hour" && time >= 0));
  if (missing.length) throw new Error(`Missing columns: ${missing.slice(0, 6).join(", ")}`);
  if (!lines.length) throw new Error("The file has no data rows");
  if (lines.length > MAX_ROWS) throw new Error(`The demo accepts up to ${MAX_ROWS} rows`);

  return lines.map((line, row) => {
    const cells = split(line);
    const number = (i: number) => {
      const value = Number(cells[i]);
      if (cells[i] === "" || !Number.isFinite(value)) throw new Error(`Row ${row + 2} has a value that is not a number`);
      return value;
    };
    return Object.fromEntries(COLUMNS.map((c, k) => {
      if (index[k] >= 0) return [c, number(index[k])];
      const stamp = cells[time];
      const seconds = Number.isFinite(Number(stamp)) ? Number(stamp) : new Date(stamp.replace(" ", "T") + "Z").getTime() / 1000;
      if (!Number.isFinite(seconds)) throw new Error(`Row ${row + 2} has an unreadable time`);
      return [c, Math.floor(seconds / 3600) % 24];
    }));
  });
}
